"""系统配置相关 ORM 模型。"""

from datetime import datetime

from sqlalchemy import JSON, Boolean, DateTime, ForeignKey, Integer, String, Text, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base



_JSON_VARIANT = JSON().with_variant(JSONB(), "postgresql")


class ModelConfig(Base):
    """项目模型注册表：保存各模型启用状态，供超级管理员在模型管理中启停。"""

    __tablename__ = "model_configs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_key: Mapped[str] = mapped_column(String(80), unique=True, index=True, nullable=False, comment="模型唯一标识，如 qwen2.5-14b-instruct")
    display_name: Mapped[str] = mapped_column(String(255), nullable=False, comment="展示名称")
    model_type: Mapped[str] = mapped_column(String(32), index=True, nullable=False, comment="模型类型：llm/vlm/embedding/reranker/ocr")
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False, comment="是否启用，停用后管理员不可选用")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)


class SystemSetting(Base):
    """系统级键值配置：持久化运行时可切换的全局设置（如对话模型选择）。

    与 ModelConfig（逐模型启停状态）不同，这里存的是"全局选择类"配置——
    一行一个键，值存文本，由对应服务负责校验取值合法性。
    """

    __tablename__ = "system_settings"

    key: Mapped[str] = mapped_column(String(64), primary_key=True, comment="设置键，如 chat_model_key")
    value: Mapped[str | None] = mapped_column(Text, nullable=True, comment="设置值；None 表示未配置（跟随部署默认）")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)





SKILL_STAGES = ("output", "review", "classify", "retrieve_route")

SKILL_TYPES = ("prompt_block", "tool", "script")

SKILL_STATUSES = ("draft", "shadow", "active", "disabled", "archived")


SKILL_ACTIVE_LIMIT = 10
SKILL_SHADOW_LIMIT = 20


class AgentSkill(Base):
    """运营 skill 主表：四环节提示词技能块的后台可治理资产。

    命名注意：ORM 属性 `skill_metadata` ↔ DB 列 `metadata`（DeclarativeBase.metadata
    是保留属性，属性名不可叫 metadata；DB 列名钉为 metadata 对齐 SKILL.md frontmatter，
    迁移 0035 手写）。API 层用 serialization_alias 输出 `metadata`。
    """

    __tablename__ = "agent_skills"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    skill_key: Mapped[str] = mapped_column(String(80), unique=True, index=True, nullable=False, comment="skill 唯一标识，运行链路只认 key")
    stage: Mapped[str] = mapped_column(String(32), index=True, nullable=False, comment="环节：output/review/classify/retrieve_route")
    skill_type: Mapped[str] = mapped_column(String(32), nullable=False, default="prompt_block", comment="prompt_block（本期唯一合法）/tool/script（预留）")

    skill_metadata: Mapped[dict] = mapped_column("metadata", _JSON_VARIANT, nullable=False, comment="display_name/description/triggers/priority/category")
    instructions: Mapped[str] = mapped_column(Text, nullable=False, comment="纯静态文本（format-neutral），禁止裸占位符")
    status: Mapped[str] = mapped_column(String(16), index=True, nullable=False, default="draft", comment="draft/shadow/active/disabled/archived")
    current_version: Mapped[int] = mapped_column(Integer, nullable=False, default=1, comment="当前生效版本号；创建即生成 v1")


    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, comment="首次发布时间；非空即有发布历史")
    created_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    updated_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)

    @property
    def has_publish_history(self) -> bool:
        """是否发布过（硬删闸门：仅从未发布的 draft 可 DELETE）。"""
        return self.published_at is not None


class AgentSkillVersion(Base):
    """skill 版本快照：不可变、只插入；发布/回滚都是指针移动。"""

    __tablename__ = "agent_skill_versions"
    __table_args__ = (UniqueConstraint("skill_id", "version", name="uq_agent_skill_versions_skill_version"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    skill_id: Mapped[int] = mapped_column(ForeignKey("agent_skills.id"), index=True, nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False, comment="从 1 起连续")

    skill_metadata: Mapped[dict] = mapped_column("metadata", _JSON_VARIANT, nullable=False, comment="该版本完整快照")
    instructions: Mapped[str] = mapped_column(Text, nullable=False)
    change_note: Mapped[str | None] = mapped_column(String(500), nullable=True)
    created_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class AgentSkillResource(Base):
    """L3 资源层（Phase 5）：skill 的 references/** 落库快照，按触发词按需注入。

    版本化同 AgentSkillVersion：导入/重导入时按 (skill_id, version) 整批写入，
    不可变、只插入；运行链路只加载 current_version 对应资源。
    """

    __tablename__ = "agent_skill_resources"
    __table_args__ = (UniqueConstraint("skill_id", "version", "path", name="uq_agent_skill_resources_key"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    skill_id: Mapped[int] = mapped_column(ForeignKey("agent_skills.id"), index=True, nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False, comment="对齐 agent_skill_versions.version")
    path: Mapped[str] = mapped_column(String(255), nullable=False, comment="references/ 下相对路径，如 ref-skeleton-parallel.md")
    content: Mapped[str] = mapped_column(Text, nullable=False, comment="资源全文（纯静态文本，导入时逐文件过 scanner）")
    triggers: Mapped[list] = mapped_column(_JSON_VARIANT, nullable=False, default=list, comment="按需加载触发词（子串匹配 question）；空列表 = 不自动加载（仅 dry-run 预览）")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)
