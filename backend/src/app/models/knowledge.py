"""知识库相关 ORM 模型。"""




from datetime import date, datetime


from uuid import uuid4


from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)


from sqlalchemy import text as sql_text


from sqlalchemy.dialects.postgresql import JSONB





from sqlalchemy.orm import Mapped, mapped_column, relationship, validates



from app.models.base import Base


def new_prefixed_id(prefix: str) -> str:
    """生成带业务前缀的字符串 ID。"""



    return f"{prefix}_{uuid4().hex}"



def _clip_text(value: str | None, max_len: int) -> str | None:
    """把字符串截断到 max_len 字符，避免超长插入触发 StringDataRightTruncationError。"""


    if value is None:

        return value
    if not isinstance(value, str):


        value = str(value)

    return value[:max_len]

class TimestampMixin:
    """提供通用创建与更新时间字段。"""








    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)


class KnowledgeBase(Base, TimestampMixin):
    """知识库配置表，保存检索、分块、图谱构建与共享配置。"""



    __tablename__ = "knowledge_bases"




    id: Mapped[int] = mapped_column(Integer, primary_key=True)


    kb_id: Mapped[str] = mapped_column(String(80), unique=True, index=True, nullable=False)

    name: Mapped[str] = mapped_column(String(255), index=True, nullable=False)

    description: Mapped[str | None] = mapped_column(Text)

    embedding_model_spec: Mapped[str | None] = mapped_column(String(512))

    llm_model_spec: Mapped[str | None] = mapped_column(String(512))


    query_params: Mapped[dict | None] = mapped_column(JSONB)

    additional_params: Mapped[dict | None] = mapped_column(JSONB)

    share_config: Mapped[dict | None] = mapped_column(JSONB)

    mindmap: Mapped[dict | None] = mapped_column(JSONB)

    mindmap_file_ids: Mapped[list | None] = mapped_column(JSONB)

    sample_questions: Mapped[list | None] = mapped_column(JSONB)





    is_system: Mapped[bool] = mapped_column(Boolean, default=False, server_default=sql_text("false"), nullable=False, comment="系统级知识库（如常用知识库），不可编辑或删除")

    created_by: Mapped[str | None] = mapped_column(String(64))


class KnowledgeFile(Base, TimestampMixin):
    """知识库目录树与物理文件生命周期表，不保存文献业务元数据。"""


    __tablename__ = "knowledge_files"


    __table_args__ = (

        UniqueConstraint("file_id", name="uq_knowledge_files_file_id"),




        Index("uq_knowledge_files_kb_hash", "kb_id", "content_hash", unique=True, postgresql_where=sql_text("kb_id IS NOT NULL")),
    )


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    file_id: Mapped[str] = mapped_column(String(80), nullable=False)





    kb_id: Mapped[str | None] = mapped_column(String(80), ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE"), index=True)


    parent_id: Mapped[str | None] = mapped_column(String(80), ForeignKey("knowledge_files.file_id", ondelete="SET NULL"), index=True)

    filename: Mapped[str] = mapped_column(String(512), nullable=False)

    original_filename: Mapped[str | None] = mapped_column(String(512))

    file_type: Mapped[str | None] = mapped_column(String(64), index=True)

    path: Mapped[str | None] = mapped_column(String(1024))

    minio_url: Mapped[str | None] = mapped_column(String(1024))

    markdown_file: Mapped[str | None] = mapped_column(String(1024))


    status: Mapped[str] = mapped_column(String(32), default="uploaded", index=True, nullable=False)

    content_hash: Mapped[str | None] = mapped_column(String(128), index=True)

    file_size: Mapped[int | None] = mapped_column(BigInteger)

    chunk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    token_count: Mapped[int] = mapped_column(BigInteger, default=0, nullable=False)

    processing_params: Mapped[dict | None] = mapped_column(JSONB)

    is_folder: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    error_message: Mapped[str | None] = mapped_column(Text)

    source_kb_id: Mapped[str | None] = mapped_column(String(80), index=True, comment="来源知识库（从常用知识库导入时）")

    source_file_id: Mapped[str | None] = mapped_column(String(80), index=True, comment="来源文件标识（从常用知识库导入时）")

    is_imported: Mapped[bool] = mapped_column(Boolean, default=False, server_default=sql_text("false"), nullable=False, comment="是否为从常用知识库导入的引用投影")

    is_readonly: Mapped[bool] = mapped_column(Boolean, default=False, server_default=sql_text("false"), nullable=False, comment="导入文件是否只读（禁止修改/入库/图谱等操作，仅允许移除引用）")

    is_shared_ref: Mapped[bool] = mapped_column(Boolean, default=False, server_default=sql_text("false"), nullable=False, comment="是否为共享式引用（不复制分块/图谱/向量，检索时直连源库）")

    created_by: Mapped[str | None] = mapped_column(String(64))
    updated_by: Mapped[str | None] = mapped_column(String(64))






    document: Mapped["Document"] = relationship(back_populates="file", uselist=False)


class Document(Base, TimestampMixin):
    """文献业务元数据与审核状态表，每个非目录文件对应一条记录。"""


    __tablename__ = "documents"

    __table_args__ = (UniqueConstraint("file_id", name="uq_documents_file_id"),)


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    document_id: Mapped[str] = mapped_column(String(80), unique=True, index=True, nullable=False)

    document_version: Mapped[int] = mapped_column(Integer, default=1, server_default=sql_text("1"), nullable=False, comment="文档元数据版本，解析重跑时递增")

    file_id: Mapped[str] = mapped_column(String(80), ForeignKey("knowledge_files.file_id", ondelete="CASCADE"), nullable=False)

    kb_id: Mapped[str | None] = mapped_column(String(80), ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE"), index=True)

    title: Mapped[str | None] = mapped_column(String(512), index=True)

    subtitle: Mapped[str | None] = mapped_column(String(512))

    author: Mapped[list | None] = mapped_column(JSONB)

    organization: Mapped[str | None] = mapped_column(String(512))

    year: Mapped[int | None] = mapped_column(Integer, index=True)

    publication_date: Mapped[date | None] = mapped_column(Date, comment="公开发表日期，用于排序与时间过滤")

    doc_type: Mapped[str | None] = mapped_column(String(64), index=True)

    material_type: Mapped[str | None] = mapped_column(String(64), index=True)

    keywords: Mapped[list | None] = mapped_column(JSONB)

    summary: Mapped[str | None] = mapped_column(Text)

    topics: Mapped[list | None] = mapped_column(JSONB)

    difficulty: Mapped[str | None] = mapped_column(String(32))

    language: Mapped[str | None] = mapped_column(String(16))

    audience_hint: Mapped[list | None] = mapped_column(JSONB, comment="建议受众，仅作提示，不作为权限边界")

    date_range_covered: Mapped[str | None] = mapped_column(String(255), comment="文献覆盖年代范围，高风险字段需人工确认")

    geo_scope: Mapped[list | None] = mapped_column(JSONB)

    related_document_ids: Mapped[list | None] = mapped_column(JSONB)

    page_count: Mapped[int | None] = mapped_column(Integer)

    uploader_id: Mapped[str | None] = mapped_column(String(64), index=True)

    is_scanned: Mapped[bool | None] = mapped_column(Boolean)

    need_ocr: Mapped[bool | None] = mapped_column(Boolean)

    ocr_engine: Mapped[str | None] = mapped_column(String(64), comment="实际使用的 OCR 引擎，用于处理结果审计")

    parse_engine: Mapped[str | None] = mapped_column(String(64), comment="实际使用的解析引擎，用于处理结果审计")

    parse_status: Mapped[str] = mapped_column(String(32), default="pending", index=True, nullable=False)

    contains_table: Mapped[bool] = mapped_column(Boolean, default=False, server_default=sql_text("false"), nullable=False)

    contains_image: Mapped[bool] = mapped_column(Boolean, default=False, server_default=sql_text("false"), nullable=False)

    table_count: Mapped[int] = mapped_column(Integer, default=0, server_default=sql_text("0"), nullable=False)

    image_count: Mapped[int] = mapped_column(Integer, default=0, server_default=sql_text("0"), nullable=False)

    heading_schema_path: Mapped[str | None] = mapped_column(String(1024))

    raw_markdown_path: Mapped[str | None] = mapped_column(String(1024))

    fixed_markdown_path: Mapped[str | None] = mapped_column(String(1024))

    qc_report_path: Mapped[str | None] = mapped_column(String(1024))

    quality_score: Mapped[int | None] = mapped_column(Integer)

    quality_status: Mapped[str | None] = mapped_column(String(32), index=True)

    authority_level: Mapped[str | None] = mapped_column(String(32), index=True)

    permission_level: Mapped[str | None] = mapped_column(String(32), index=True)

    review_status: Mapped[str] = mapped_column(String(32), default="pending", index=True, nullable=False)

    reviewer_id: Mapped[str | None] = mapped_column(String(64))

    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    review_comment: Mapped[str | None] = mapped_column(Text)

    copyright: Mapped[str | None] = mapped_column(Text, comment="展示与传播合规说明，必须人工确认")

    metadata_provenance: Mapped[dict | None] = mapped_column(JSONB)

    source_kb_id: Mapped[str | None] = mapped_column(String(80), index=True, comment="来源知识库（从常用知识库导入时）")

    source_document_id: Mapped[str | None] = mapped_column(String(80), index=True, comment="来源文档标识（从常用知识库导入时）")

    is_imported: Mapped[bool] = mapped_column(Boolean, default=False, server_default=sql_text("false"), nullable=False, comment="是否为从常用知识库导入的引用投影")

    is_shared_ref: Mapped[bool] = mapped_column(Boolean, default=False, server_default=sql_text("false"), nullable=False, comment="是否为共享式引用（不复制分块/图谱/向量，检索时直连源库）")



    file: Mapped["KnowledgeFile"] = relationship(back_populates="document", uselist=False)






    @validates("title", "subtitle", "organization")
    def _truncate_document_text(self, key: str, value: str | None) -> str | None:

        return _clip_text(value, 512)


    @validates("date_range_covered")
    def _truncate_document_date_range(self, key: str, value: str | None) -> str | None:
        return _clip_text(value, 255)

class DocumentProcessTask(Base):
    """文档处理步骤状态表，支持失败定位、重跑、队列排序与幂等恢复。"""




    __tablename__ = "document_process_tasks"



    __table_args__ = (
        Index("ix_document_process_tasks_doc_step", "document_id", "step"),
        Index("ix_document_process_tasks_sort", "status", "sort_order"),
    )


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    task_id: Mapped[str] = mapped_column(String(80), unique=True, index=True, nullable=False)

    document_id: Mapped[str] = mapped_column(String(80), ForeignKey("documents.document_id", ondelete="CASCADE"), nullable=False)

    step: Mapped[str] = mapped_column(String(64), index=True, nullable=False)

    status: Mapped[str] = mapped_column(String(32), index=True, nullable=False)

    error_message: Mapped[str | None] = mapped_column(Text)

    warning_message: Mapped[str | None] = mapped_column(
        Text, comment="任务成功但存在降级/警告时的提示（如关键词索引不可用）"
    )

    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))



    last_heartbeat_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), comment="任务执行心跳时间，执行里程碑周期性刷新"
    )

    celery_task_id: Mapped[str | None] = mapped_column(String(255))

    created_by: Mapped[str | None] = mapped_column(String(64), comment="任务提交人")

    sort_order: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False, comment="任务队列顺序，数字越小越先执行")

    dispatch_kwargs: Mapped[dict | None] = mapped_column(JSONB, comment="重新投递 Celery 任务所需的参数")

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class KnowledgeChunkContext(Base, TimestampMixin):
    """父子分块的父上下文表，只作为检索扩展上下文，不进入审核和派生索引。"""


    __tablename__ = "knowledge_chunk_contexts"




    __table_args__ = (
        UniqueConstraint("context_id", name="uq_knowledge_chunk_contexts_context_id"),
        UniqueConstraint("document_id", "context_index", name="uq_knowledge_chunk_contexts_document_index"),
        Index("ix_knowledge_chunk_contexts_document", "document_id", "context_index"),
    )


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    context_id: Mapped[str] = mapped_column(String(128), nullable=False)

    document_id: Mapped[str] = mapped_column(String(80), ForeignKey("documents.document_id", ondelete="CASCADE"), nullable=False)

    kb_id: Mapped[str] = mapped_column(String(80), ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE"), index=True, nullable=False)

    context_index: Mapped[int] = mapped_column(Integer, nullable=False)

    content: Mapped[str] = mapped_column(Text, nullable=False)

    content_length: Mapped[int] = mapped_column(Integer, nullable=False)

    title_path: Mapped[list | None] = mapped_column(JSONB)

    section_title: Mapped[str | None] = mapped_column(String(512))

    page_start: Mapped[int | None] = mapped_column(Integer)
    page_end: Mapped[int | None] = mapped_column(Integer)

    page_numbers: Mapped[list | None] = mapped_column(JSONB)

    char_start: Mapped[int | None] = mapped_column(Integer)
    char_end: Mapped[int | None] = mapped_column(Integer)

    source_file: Mapped[str | None] = mapped_column(String(512))

    chunk_preset_id: Mapped[str | None] = mapped_column(String(64))




    @validates("section_title", "source_file")
    def _truncate_context_text(self, key: str, value: str | None) -> str | None:
        return _clip_text(value, 512)

class KnowledgeChunk(Base, TimestampMixin):
    """稳定分块结果表，正式检索只发布 approved 且 rag_enabled 的 chunk。"""


    __tablename__ = "knowledge_chunks"




    __table_args__ = (UniqueConstraint("chunk_id", name="uq_knowledge_chunks_chunk_id"), UniqueConstraint("document_id", "chunk_index", name="uq_knowledge_chunks_document_index"), Index("ix_knowledge_chunks_gate", "kb_id", "review_status", "rag_enabled", "permission_level"))


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    chunk_id: Mapped[str] = mapped_column(String(128), nullable=False)




    context_id: Mapped[str | None] = mapped_column(
        String(128),
        ForeignKey("knowledge_chunk_contexts.context_id", ondelete="SET NULL"),
        index=True,
        comment="父子分块命中的父上下文；普通分块为空",
    )

    document_id: Mapped[str] = mapped_column(String(80), ForeignKey("documents.document_id", ondelete="CASCADE"), nullable=False)

    kb_id: Mapped[str] = mapped_column(String(80), ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE"), index=True, nullable=False)

    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)

    content: Mapped[str] = mapped_column(Text, nullable=False)

    content_length: Mapped[int] = mapped_column(Integer, comment="字符长度，用于配额与分块质量统计")

    token_count: Mapped[int] = mapped_column(Integer, comment="模型 token 数，由分块或 embedding 阶段回填")

    start_char_pos: Mapped[int | None] = mapped_column(Integer)
    end_char_pos: Mapped[int | None] = mapped_column(Integer)

    title_path: Mapped[list | None] = mapped_column(JSONB)

    section_title: Mapped[str | None] = mapped_column(String(512))

    page_start: Mapped[int | None] = mapped_column(Integer)
    page_end: Mapped[int | None] = mapped_column(Integer)

    page_numbers: Mapped[list | None] = mapped_column(JSONB)

    source_position: Mapped[dict | None] = mapped_column(JSONB, comment="原始 Markdown 行列定位，用于原文回溯")

    source_text_hash: Mapped[str | None] = mapped_column(String(128), index=True)

    source_file: Mapped[str | None] = mapped_column(String(512))

    title: Mapped[str | None] = mapped_column(String(512), comment="继承自文档的题名，用于列表与检索展示")

    year: Mapped[int | None] = mapped_column(Integer, index=True, comment="继承自文档的发表年份，用于时间过滤")

    material_type: Mapped[str | None] = mapped_column(String(64), index=True)
    doc_type: Mapped[str | None] = mapped_column(String(64), index=True)

    authority_level: Mapped[str | None] = mapped_column(String(32), index=True)
    permission_level: Mapped[str | None] = mapped_column(String(32), index=True)

    review_status: Mapped[str] = mapped_column(String(32), default="pending", index=True, nullable=False)

    quality_score: Mapped[int | None] = mapped_column(Integer)

    rag_enabled: Mapped[bool] = mapped_column(Boolean, default=False, index=True, nullable=False)

    kg_enabled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    archived: Mapped[bool] = mapped_column(Boolean, default=False, index=True, nullable=False)

    chunk_type: Mapped[str | None] = mapped_column(String(64), index=True)

    difficulty: Mapped[str | None] = mapped_column(String(32))

    keywords: Mapped[list | None] = mapped_column(JSONB)

    summary: Mapped[str | None] = mapped_column(Text)

    retrieval_context: Mapped[str | None] = mapped_column(
        Text,
        comment="上下文检索策略生成的文档背景说明；仅用于索引，不替代原文 content",
    )

    topics: Mapped[list | None] = mapped_column(JSONB, comment="chunk 级主题建议，来源与审核状态见 metadata_provenance")

    confidence: Mapped[float | None] = mapped_column(Float)

    related_table_ids: Mapped[list | None] = mapped_column(JSONB)
    related_image_ids: Mapped[list | None] = mapped_column(JSONB)

    graph_structure_indexed: Mapped[bool] = mapped_column(Boolean, default=False, server_default=sql_text("false"), nullable=False)

    graph_indexed: Mapped[bool] = mapped_column(Boolean, default=False, server_default=sql_text("false"), nullable=False)

    ent_ids: Mapped[list | None] = mapped_column(JSONB)

    tags: Mapped[list | None] = mapped_column(JSONB)

    extraction_result: Mapped[dict | None] = mapped_column(JSONB)

    metadata_provenance: Mapped[dict | None] = mapped_column(JSONB)




    @validates("section_title", "source_file", "title")
    def _truncate_chunk_text(self, key: str, value: str | None) -> str | None:
        return _clip_text(value, 512)

class ReviewTask(Base):
    """统一审核队列表，用于字段建议和对象审核。"""


    __tablename__ = "review_tasks"

    __table_args__ = (Index("ix_review_tasks_queue", "target_type", "status", "field"),)


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    review_id: Mapped[str] = mapped_column(String(80), unique=True, index=True, nullable=False)

    target_type: Mapped[str] = mapped_column(String(64), nullable=False)

    target_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)

    field: Mapped[str | None] = mapped_column(String(128), index=True)

    suggested_value: Mapped[dict | None] = mapped_column(JSONB)

    status: Mapped[str] = mapped_column(String(32), default="queued", index=True, nullable=False, comment="queued/running/completed/failed")

    source: Mapped[str | None] = mapped_column(String(32))

    confidence: Mapped[float | None] = mapped_column(Float)

    evidence: Mapped[str | None] = mapped_column(Text)

    reviewer_id: Mapped[str | None] = mapped_column(String(64))
    comment: Mapped[str | None] = mapped_column(Text)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class MetadataChangeLog(Base):
    """字段级元数据变更日志，索引同步任务以此作为可靠事件源。"""


    __tablename__ = "metadata_change_log"

    __table_args__ = (Index("ix_metadata_change_log_target", "target_type", "target_id", "created_at"),)


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    change_id: Mapped[str] = mapped_column(String(80), unique=True, index=True, nullable=False)

    target_type: Mapped[str] = mapped_column(String(64), nullable=False)
    target_id: Mapped[str] = mapped_column(String(128), nullable=False)

    field: Mapped[str] = mapped_column(String(128), nullable=False)

    old_value: Mapped[dict | None] = mapped_column(JSONB)
    new_value: Mapped[dict | None] = mapped_column(JSONB)

    source: Mapped[str] = mapped_column(String(32), nullable=False)

    operator_id: Mapped[str | None] = mapped_column(String(64))

    operation: Mapped[str] = mapped_column(String(32), nullable=False)

    sync_status: Mapped[str] = mapped_column(String(32), default="pending", index=True, nullable=False)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class DocumentPage(Base, TimestampMixin):
    """文献页面质量与页码映射表，是引用定位和分块页码继承的权威来源。"""


    __tablename__ = "document_pages"



    __table_args__ = (
        UniqueConstraint("page_id", name="uq_document_pages_page_id"),
        UniqueConstraint("document_id", "source_page_index", name="uq_document_pages_document_source_index"),
        Index("ix_document_pages_document_page", "document_id", "page_number"),
    )


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    page_id: Mapped[str] = mapped_column(String(80), nullable=False)

    document_id: Mapped[str] = mapped_column(String(80), ForeignKey("documents.document_id", ondelete="CASCADE"), nullable=False)

    page_number: Mapped[int | None] = mapped_column(Integer, comment="印刷页码；无法可靠识别时为空并进入复核")

    source_page_index: Mapped[int] = mapped_column(Integer, nullable=False, comment="物理页序号，从 1 开始")

    page_offset: Mapped[int | None] = mapped_column(Integer, comment="印刷页码与物理页序号的差值")

    text: Mapped[str | None] = mapped_column(Text)

    text_length: Mapped[int] = mapped_column(Integer, default=0, server_default=sql_text("0"), nullable=False)

    chinese_ratio: Mapped[float | None] = mapped_column(Float)
    noise_ratio: Mapped[float | None] = mapped_column(Float)

    has_table: Mapped[bool] = mapped_column(Boolean, default=False, server_default=sql_text("false"), nullable=False)
    has_image: Mapped[bool] = mapped_column(Boolean, default=False, server_default=sql_text("false"), nullable=False)

    has_page_number: Mapped[bool | None] = mapped_column(Boolean)

    heading_candidates: Mapped[list | None] = mapped_column(JSONB)

    quality_score: Mapped[int | None] = mapped_column(Integer)

    processing_engine: Mapped[str | None] = mapped_column(String(64))

    review_status: Mapped[str] = mapped_column(String(32), default="pending", index=True, nullable=False)


class HeadingSchema(Base, TimestampMixin):
    """文献标题结构表，用于标题修复和章节边界分块。"""


    __tablename__ = "heading_schemas"

    __table_args__ = (
        UniqueConstraint("heading_id", name="uq_heading_schemas_heading_id"),
        Index("ix_heading_schemas_document", "document_id", "page", "level"),
    )


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    heading_id: Mapped[str] = mapped_column(String(80), nullable=False)

    document_id: Mapped[str] = mapped_column(String(80), ForeignKey("documents.document_id", ondelete="CASCADE"), nullable=False)

    level: Mapped[int] = mapped_column(Integer, nullable=False, comment="Markdown 标题层级，取值 1-6")

    title: Mapped[str] = mapped_column(String(512), nullable=False)

    normalized_title: Mapped[str | None] = mapped_column(String(512), index=True)

    page: Mapped[int | None] = mapped_column(Integer)

    source: Mapped[str] = mapped_column(String(32), nullable=False, comment="pdf_outline/toc/body_rule/llm/manual")

    confidence: Mapped[float | None] = mapped_column(Float)

    line_number: Mapped[int | None] = mapped_column(Integer, comment="raw Markdown 中的 1 起始行号，用于标题修复重放")

    matched_md_line: Mapped[int | None] = mapped_column(Integer)

    fix_status: Mapped[str] = mapped_column(String(32), default="pending", index=True, nullable=False)







    TITLE_MAX_LENGTH = 512


    @validates("title", "normalized_title")
    def _truncate_heading_text(self, key: str, value: str | None) -> str | None:
        """超长标题截断到列宽，避免 StringDataRightTruncationError 导致整篇解析失败。"""

        if value is None:
            return value

        return _clip_text(value, self.TITLE_MAX_LENGTH)

class MarkdownOutput(Base, TimestampMixin):
    """MinerU 原始 Markdown、修复 Markdown 与页码映射的版本化输出表。"""


    __tablename__ = "markdown_outputs"

    __table_args__ = (
        UniqueConstraint("output_id", name="uq_markdown_outputs_output_id"),
        UniqueConstraint("document_id", "version", name="uq_markdown_outputs_document_version"),
    )


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    output_id: Mapped[str] = mapped_column(String(80), nullable=False)

    document_id: Mapped[str] = mapped_column(String(80), ForeignKey("documents.document_id", ondelete="CASCADE"), nullable=False)

    version: Mapped[int] = mapped_column(Integer, default=1, server_default=sql_text("1"), nullable=False)

    raw_markdown_path: Mapped[str | None] = mapped_column(String(1024))

    fixed_markdown_path: Mapped[str | None] = mapped_column(String(1024))

    heading_schema_path: Mapped[str | None] = mapped_column(String(1024))

    qc_report_path: Mapped[str | None] = mapped_column(String(1024))

    page_mapping: Mapped[list | None] = mapped_column(JSONB, comment="物理页、印刷页与 Markdown 位置的映射")


class DocumentTable(Base, TimestampMixin):
    """结构化表格元数据表，表格本身会生成独立 table chunk。"""


    __tablename__ = "tables"

    __table_args__ = (
        UniqueConstraint("table_id", name="uq_tables_table_id"),
        Index("ix_tables_document_page", "document_id", "page_start", "page_end"),
    )


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    table_id: Mapped[str] = mapped_column(String(80), nullable=False)

    document_id: Mapped[str] = mapped_column(String(80), ForeignKey("documents.document_id", ondelete="CASCADE"), nullable=False)

    table_number: Mapped[str | None] = mapped_column(String(128))

    table_title: Mapped[str | None] = mapped_column(String(512), index=True)

    page_start: Mapped[int | None] = mapped_column(Integer)
    page_end: Mapped[int | None] = mapped_column(Integer)

    markdown_table: Mapped[str | None] = mapped_column(Text)

    json_table: Mapped[list | None] = mapped_column(JSONB)

    column_names: Mapped[list | None] = mapped_column(JSONB)

    row_count: Mapped[int] = mapped_column(Integer, default=0, server_default=sql_text("0"), nullable=False)
    column_count: Mapped[int] = mapped_column(Integer, default=0, server_default=sql_text("0"), nullable=False)

    empty_cell_ratio: Mapped[float | None] = mapped_column(Float)

    has_header: Mapped[bool | None] = mapped_column(Boolean)

    key_columns: Mapped[list | None] = mapped_column(JSONB, comment="核心表格的键列，需人工确认后才可用于图谱抽取")

    quality_score: Mapped[int | None] = mapped_column(Integer)

    review_status: Mapped[str] = mapped_column(String(32), default="pending", index=True, nullable=False)

    raw_ocr_text: Mapped[str | None] = mapped_column(Text)




    @validates("table_title")
    def _truncate_table_title(self, key: str, value: str | None) -> str | None:
        return _clip_text(value, 512)


    @validates("table_number")
    def _truncate_table_number(self, key: str, value: str | None) -> str | None:
        return _clip_text(value, 128)

class KnowledgeImage(Base, TimestampMixin):
    """图片/图版元数据表，用于图文检索、展示和证据关联。"""


    __tablename__ = "images"

    __table_args__ = (
        UniqueConstraint("image_id", name="uq_images_image_id"),
        Index("ix_images_document_page", "document_id", "page"),
    )


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    image_id: Mapped[str] = mapped_column(String(80), nullable=False)

    document_id: Mapped[str] = mapped_column(String(80), ForeignKey("documents.document_id", ondelete="CASCADE"), nullable=False)

    image_path: Mapped[str | None] = mapped_column(String(1024))

    image_type: Mapped[str | None] = mapped_column(String(64), index=True)

    caption: Mapped[str | None] = mapped_column(String(1024), index=True)

    page: Mapped[int | None] = mapped_column(Integer)

    source_position: Mapped[dict | None] = mapped_column(JSONB)

    related_entities: Mapped[list | None] = mapped_column(JSONB)

    ocr_text: Mapped[str | None] = mapped_column(Text)

    copyright: Mapped[str | None] = mapped_column(Text, comment="图片展示合规说明，必须人工确认")

    quality_score: Mapped[int | None] = mapped_column(Integer)

    review_status: Mapped[str] = mapped_column(String(32), default="pending", index=True, nullable=False)


class KnowledgeGraphEntity(Base, TimestampMixin):
    """归一化后的知识图谱实体表，按知识库与本体类型隔离。"""


    __tablename__ = "knowledge_graph_entities"




    __table_args__ = (
        UniqueConstraint("entity_id", name="uq_knowledge_graph_entities_entity_id"),
        UniqueConstraint("kb_id", "normalized_name", "label", name="uq_knowledge_graph_entities_identity"),
        Index("ix_knowledge_graph_entities_vector_pending", "kb_id", "vector_status", "vector_next_retry_at"),
    )


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    entity_id: Mapped[str] = mapped_column(String(80), nullable=False)

    kb_id: Mapped[str] = mapped_column(String(80), ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE"), index=True, nullable=False)

    name: Mapped[str] = mapped_column(String(512), nullable=False)

    normalized_name: Mapped[str] = mapped_column(String(512), nullable=False)

    label: Mapped[str] = mapped_column(String(128), index=True, nullable=False)

    attributes: Mapped[list | None] = mapped_column(JSONB)

    aliases: Mapped[list | None] = mapped_column(JSONB)

    review_status: Mapped[str] = mapped_column(String(32), default="pending", index=True, nullable=False)

    vector_status: Mapped[str] = mapped_column(String(16), default="pending", index=True, nullable=False)

    vector_attempt_count: Mapped[int] = mapped_column(Integer, default=0, server_default=sql_text("0"), nullable=False)

    vector_last_error: Mapped[str | None] = mapped_column(Text)

    vector_next_retry_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    vector_locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    vector_lock_token: Mapped[str | None] = mapped_column(String(32))


class KnowledgeGraphEntityMention(Base):
    """实体在具体 chunk 中的出现记录，用于证据追溯和图谱种子召回。"""



    __tablename__ = "knowledge_graph_entity_mentions"

    __table_args__ = (
        UniqueConstraint("mention_id", name="uq_knowledge_graph_entity_mentions_mention_id"),
        UniqueConstraint("entity_id", "chunk_id", name="uq_knowledge_graph_entity_mentions_entity_chunk"),
        Index("ix_knowledge_graph_entity_mentions_chunk", "chunk_id"),
    )


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    mention_id: Mapped[str] = mapped_column(String(80), nullable=False)

    entity_id: Mapped[str] = mapped_column(String(80), ForeignKey("knowledge_graph_entities.entity_id", ondelete="CASCADE"), nullable=False)

    kb_id: Mapped[str] = mapped_column(String(80), ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE"), index=True, nullable=False)

    document_id: Mapped[str] = mapped_column(String(80), ForeignKey("documents.document_id", ondelete="CASCADE"), nullable=False)

    file_id: Mapped[str] = mapped_column(String(80), ForeignKey("knowledge_files.file_id", ondelete="CASCADE"), nullable=False)

    chunk_id: Mapped[str] = mapped_column(String(128), ForeignKey("knowledge_chunks.chunk_id", ondelete="CASCADE"), nullable=False)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class KnowledgeGraphTriple(Base, TimestampMixin):
    """知识图谱三元组表，保存经归一化和证据绑定后的关系陈述。"""


    __tablename__ = "knowledge_graph_triples"



    __table_args__ = (
        UniqueConstraint("triple_id", name="uq_knowledge_graph_triples_triple_id"),
        UniqueConstraint("kb_id", "source_entity_id", "relation_type", "target_entity_id", name="uq_knowledge_graph_triples_identity"),
        Index("ix_knowledge_graph_triples_vector_pending", "kb_id", "vector_status", "vector_next_retry_at"),
    )


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    triple_id: Mapped[str] = mapped_column(String(80), nullable=False)

    kb_id: Mapped[str] = mapped_column(String(80), ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE"), index=True, nullable=False)

    source_entity_id: Mapped[str] = mapped_column(String(80), ForeignKey("knowledge_graph_entities.entity_id", ondelete="CASCADE"), nullable=False)

    target_entity_id: Mapped[str] = mapped_column(String(80), ForeignKey("knowledge_graph_entities.entity_id", ondelete="CASCADE"), nullable=False)

    relation_type: Mapped[str] = mapped_column(String(128), index=True, nullable=False)

    content: Mapped[str] = mapped_column(Text, nullable=False)

    claim_type: Mapped[str] = mapped_column(String(32), default="claim", nullable=False, comment="fact/claim/disputed；观点不得默认作为事实")

    evidence: Mapped[dict | None] = mapped_column(JSONB, comment="主证据摘要，完整证据列表见 knowledge_graph_evidence")

    review_status: Mapped[str] = mapped_column(String(32), default="pending", index=True, nullable=False)

    vector_status: Mapped[str] = mapped_column(String(16), default="pending", index=True, nullable=False)

    vector_attempt_count: Mapped[int] = mapped_column(Integer, default=0, server_default=sql_text("0"), nullable=False)

    vector_last_error: Mapped[str | None] = mapped_column(Text)

    vector_next_retry_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    vector_locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    vector_lock_token: Mapped[str | None] = mapped_column(String(32))


class KnowledgeGraphTripleMention(Base):
    """三元组在具体 chunk 中的出现记录，用于证据追溯和重抽取。"""


    __tablename__ = "knowledge_graph_triple_mentions"

    __table_args__ = (
        UniqueConstraint("mention_id", name="uq_knowledge_graph_triple_mentions_mention_id"),
        UniqueConstraint("triple_id", "chunk_id", name="uq_knowledge_graph_triple_mentions_triple_chunk"),
        Index("ix_knowledge_graph_triple_mentions_chunk", "chunk_id"),
    )


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    mention_id: Mapped[str] = mapped_column(String(80), nullable=False)

    triple_id: Mapped[str] = mapped_column(String(80), ForeignKey("knowledge_graph_triples.triple_id", ondelete="CASCADE"), nullable=False)

    kb_id: Mapped[str] = mapped_column(String(80), ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE"), index=True, nullable=False)
    document_id: Mapped[str] = mapped_column(String(80), ForeignKey("documents.document_id", ondelete="CASCADE"), nullable=False)
    file_id: Mapped[str] = mapped_column(String(80), ForeignKey("knowledge_files.file_id", ondelete="CASCADE"), nullable=False)

    chunk_id: Mapped[str] = mapped_column(String(128), ForeignKey("knowledge_chunks.chunk_id", ondelete="CASCADE"), nullable=False)

    text: Mapped[str | None] = mapped_column(Text)

    extractor_type: Mapped[str | None] = mapped_column(String(128))

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class KnowledgeGraphEvidence(Base):
    """三元组证据表，每条证据必须指向可回溯的文档位置。"""


    __tablename__ = "knowledge_graph_evidence"



    __table_args__ = (
        UniqueConstraint("evidence_id", name="uq_knowledge_graph_evidence_evidence_id"),
        UniqueConstraint("triple_id", "chunk_id", "source_text_hash", name="uq_knowledge_graph_evidence_identity"),
        Index("ix_knowledge_graph_evidence_document", "document_id", "chunk_id"),
    )


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    evidence_id: Mapped[str] = mapped_column(String(80), nullable=False)

    triple_id: Mapped[str] = mapped_column(String(80), ForeignKey("knowledge_graph_triples.triple_id", ondelete="CASCADE"), nullable=False)

    document_id: Mapped[str] = mapped_column(String(80), ForeignKey("documents.document_id", ondelete="CASCADE"), nullable=False)
    chunk_id: Mapped[str] = mapped_column(String(128), ForeignKey("knowledge_chunks.chunk_id", ondelete="CASCADE"), nullable=False)

    source_file: Mapped[str | None] = mapped_column(String(512))

    page_start: Mapped[int | None] = mapped_column(Integer)
    page_end: Mapped[int | None] = mapped_column(Integer)

    source_text: Mapped[str] = mapped_column(Text, nullable=False)

    source_text_hash: Mapped[str] = mapped_column(String(128), nullable=False)

    evidence_type: Mapped[str] = mapped_column(String(32), default="direct", nullable=False)

    confidence: Mapped[float | None] = mapped_column(Float)

    review_status: Mapped[str] = mapped_column(String(32), default="pending", index=True, nullable=False)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class KnowledgeGraphComponentMember(Base):
    """知识图谱连通块物化缓存（成员表）：按 (kb_id, role) 记录每个实体所属连通块与块内度数。

    连通块总览（overview）曾每次请求全量加载实体/三元组到 Python 做并查集，
    7 万级实体库秒级耗时且内存翻倍。现改为：图谱构建/审核后后台重建 +
    读取时指纹校验（见 KnowledgeGraphComponentMeta），总览退化为索引扫描 + 窗口函数。
    - component_id 取块内最小 entity_id：稳定标识，无需额外生成 ID；
    - 块边数 = SUM(degree) / 2：连通性保证块内节点的边两端必在块内；
    - 角色分区必须分份存：边的可见性取决于分块 permission_level，
      visitor 与 admin 看到的连通块划分不同（visitor 更碎）。
    """


    __tablename__ = "knowledge_graph_component_members"


    __table_args__ = (
        UniqueConstraint("kb_id", "role", "entity_id", name="uq_kg_component_members_identity"),
        Index("ix_kg_component_members_component", "kb_id", "role", "component_id"),
    )


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    kb_id: Mapped[str] = mapped_column(String(80), ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE"), nullable=False)

    role: Mapped[str] = mapped_column(String(32), nullable=False)

    component_id: Mapped[str] = mapped_column(String(80), nullable=False)

    entity_id: Mapped[str] = mapped_column(String(80), ForeignKey("knowledge_graph_entities.entity_id", ondelete="CASCADE"), nullable=False)

    degree: Mapped[int] = mapped_column(Integer, nullable=False)


class KnowledgeGraphComponentMeta(Base):
    """连通块物化缓存元数据（指纹表）：记录构建时的指纹与统计，读取时校验防陈旧。

    指纹 = (合格边数, 可见实体数)：任何结构变更（审核/删除/权限/归档/导入变化）
    都会改变二者之一，失配即触发懒重建——不依赖任何失效钩子，杜绝缓存不一致。
    极端场景（同数交换）由最大年龄兜底强制重建。
    """


    __tablename__ = "knowledge_graph_component_meta"

    __table_args__ = (
        UniqueConstraint("kb_id", "role", name="uq_kg_component_meta_identity"),
    )


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    kb_id: Mapped[str] = mapped_column(String(80), ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE"), index=True, nullable=False)

    role: Mapped[str] = mapped_column(String(32), nullable=False)

    edge_count: Mapped[int] = mapped_column(Integer, nullable=False)

    visible_count: Mapped[int] = mapped_column(Integer, nullable=False)

    components_count: Mapped[int] = mapped_column(Integer, nullable=False)

    isolated_count: Mapped[int] = mapped_column(Integer, nullable=False)

    isolated_deletable_count: Mapped[int] = mapped_column(Integer, nullable=False)

    built_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class EvaluationDataset(Base, TimestampMixin):
    """检索与问答评估数据集表。"""


    __tablename__ = "evaluation_datasets"

    __table_args__ = (UniqueConstraint("dataset_id", name="uq_evaluation_datasets_dataset_id"),)


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    dataset_id: Mapped[str] = mapped_column(String(80), nullable=False)

    kb_id: Mapped[str] = mapped_column(String(80), ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE"), index=True, nullable=False)

    name: Mapped[str] = mapped_column(String(255), index=True, nullable=False)

    description: Mapped[str | None] = mapped_column(Text)

    item_count: Mapped[int] = mapped_column(Integer, default=0, server_default=sql_text("0"), nullable=False)

    has_gold_chunks: Mapped[bool] = mapped_column(Boolean, default=False, server_default=sql_text("false"), nullable=False)

    has_gold_answers: Mapped[bool] = mapped_column(Boolean, default=False, server_default=sql_text("false"), nullable=False)

    build_metadata: Mapped[dict | None] = mapped_column(JSONB, comment="记录上传/自动生成来源、参数与断点状态")

    created_by: Mapped[str | None] = mapped_column(String(64))


class EvaluationDatasetItem(Base):
    """评估数据集题目表，gold_chunk_ids 必须属于同一知识库。"""


    __tablename__ = "evaluation_dataset_items"

    __table_args__ = (
        UniqueConstraint("item_id", name="uq_evaluation_dataset_items_item_id"),
        UniqueConstraint("dataset_id", "item_index", name="uq_evaluation_dataset_items_dataset_index"),
    )


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    item_id: Mapped[str] = mapped_column(String(80), nullable=False)

    dataset_id: Mapped[str] = mapped_column(String(80), ForeignKey("evaluation_datasets.dataset_id", ondelete="CASCADE"), nullable=False)

    kb_id: Mapped[str] = mapped_column(String(80), ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE"), index=True, nullable=False)

    item_index: Mapped[int] = mapped_column(Integer, nullable=False)

    query: Mapped[str] = mapped_column(Text, nullable=False)

    gold_chunk_ids: Mapped[list | None] = mapped_column(JSONB)

    gold_answer: Mapped[str | None] = mapped_column(Text)

    annotation_source: Mapped[str] = mapped_column(String(32), default="manual", nullable=False, comment="manual/generated，用于评估样本溯源")

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class EvaluationRun(Base):
    """评估运行表，保存完整检索配置以保证结果可复现。

    status 取值：queued(排队中) / running(评估中) / completed(已完成) / failed(评估失败)。
    celery_task_id 记录后台 Celery 任务，用于取消、追踪与兜底回收。
    """



    __tablename__ = "evaluation_runs"

    __table_args__ = (UniqueConstraint("run_id", name="uq_evaluation_runs_run_id"),)


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    run_id: Mapped[str] = mapped_column(String(80), nullable=False)

    name: Mapped[str] = mapped_column(String(255), nullable=False)

    kb_id: Mapped[str] = mapped_column(String(80), ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE"), index=True, nullable=False)

    dataset_id: Mapped[str | None] = mapped_column(String(80), ForeignKey("evaluation_datasets.dataset_id", ondelete="SET NULL"), index=True)

    status: Mapped[str] = mapped_column(String(32), default="queued", index=True, nullable=False, comment="queued/running/completed/failed")

    retrieval_config: Mapped[dict | None] = mapped_column(JSONB)

    metrics: Mapped[dict | None] = mapped_column(JSONB)

    overall_score: Mapped[float | None] = mapped_column(Float)

    total_items: Mapped[int] = mapped_column(Integer, default=0, server_default=sql_text("0"), nullable=False)
    completed_items: Mapped[int] = mapped_column(Integer, default=0, server_default=sql_text("0"), nullable=False)

    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), index=True)

    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    celery_task_id: Mapped[str | None] = mapped_column(String(255), comment="评估任务 Celery 任务 ID，用于取消与兜底回收")


    dispatched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    error_message: Mapped[str | None] = mapped_column(Text, comment="评估失败原因")

    created_by: Mapped[str | None] = mapped_column(String(64))

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class EvaluationRunItem(Base):
    """评估逐题结果表，用于成功指标计算与失败样本定位。"""


    __tablename__ = "evaluation_run_items"

    __table_args__ = (
        UniqueConstraint("item_id", name="uq_evaluation_run_items_item_id"),
        UniqueConstraint("run_id", "item_index", name="uq_evaluation_run_items_run_index"),
    )


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    item_id: Mapped[str] = mapped_column(String(80), nullable=False)

    run_id: Mapped[str] = mapped_column(String(80), ForeignKey("evaluation_runs.run_id", ondelete="CASCADE"), nullable=False)

    dataset_item_id: Mapped[str | None] = mapped_column(String(80), ForeignKey("evaluation_dataset_items.item_id", ondelete="SET NULL"), index=True)

    item_index: Mapped[int] = mapped_column(Integer, nullable=False)

    query: Mapped[str] = mapped_column(Text, nullable=False)

    gold_chunk_ids: Mapped[list | None] = mapped_column(JSONB)
    gold_answer: Mapped[str | None] = mapped_column(Text)

    generated_answer: Mapped[str | None] = mapped_column(Text)

    retrieved_chunks: Mapped[list | None] = mapped_column(JSONB)

    metrics: Mapped[dict | None] = mapped_column(JSONB)

    status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False)

    error_message: Mapped[str | None] = mapped_column(Text)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class Dictionary(Base, TimestampMixin):
    """专业领域词典表，为 L1 规则标注和实体归一提供可版本化输入。"""


    __tablename__ = "dictionaries"


    __table_args__ = (
        UniqueConstraint("dictionary_id", name="uq_dictionaries_dictionary_id"),
        UniqueConstraint("dict_type", "normalized_term", "version", name="uq_dictionaries_identity_version"),
    )


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    dictionary_id: Mapped[str] = mapped_column(String(80), nullable=False)

    dict_type: Mapped[str] = mapped_column(String(64), index=True, nullable=False, comment="项目/分期/遗迹/藏品/材质/人物/机构/期刊/编号规则")

    term: Mapped[str] = mapped_column(String(512), nullable=False)

    normalized_term: Mapped[str] = mapped_column(String(512), nullable=False)

    aliases: Mapped[list | None] = mapped_column(JSONB)

    attributes: Mapped[dict | None] = mapped_column(JSONB)

    version: Mapped[int] = mapped_column(Integer, default=1, server_default=sql_text("1"), nullable=False)

    is_active: Mapped[bool] = mapped_column(Boolean, default=True, server_default=sql_text("true"), nullable=False)

    source: Mapped[str | None] = mapped_column(String(128), comment="词表来源或导入批次，写入 provenance")

    created_by: Mapped[str | None] = mapped_column(String(64))


class QaSession(Base, TimestampMixin):
    """问答会话表，记录用户身份、问答角色与实际执行 Agent。"""


    __tablename__ = "qa_sessions"

    __table_args__ = (UniqueConstraint("session_id", name="uq_qa_sessions_session_id"),)


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    session_id: Mapped[str] = mapped_column(String(80), nullable=False)

    user_id: Mapped[str | None] = mapped_column(String(64), index=True)

    title: Mapped[str | None] = mapped_column(String(255))

    role: Mapped[str] = mapped_column(String(32), index=True, nullable=False, comment="visitor/researcher/docent/admin，服务端校验后的问答角色")

    agent_code: Mapped[str | None] = mapped_column(String(64), index=True)

    status: Mapped[str] = mapped_column(String(32), default="active", nullable=False)

    session_summary: Mapped[str | None] = mapped_column(Text, comment="早期历史压缩摘要，超窗时用于补全上下文")


class QaMessage(Base):
    """问答消息表，保存引用与检索轨迹以支撑审计和效果分析。"""



    __tablename__ = "qa_messages"

    __table_args__ = (
        UniqueConstraint("message_id", name="uq_qa_messages_message_id"),
        Index("ix_qa_messages_session_created", "session_id", "created_at"),
    )


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    message_id: Mapped[str] = mapped_column(String(80), nullable=False)

    session_id: Mapped[str] = mapped_column(String(80), ForeignKey("qa_sessions.session_id", ondelete="CASCADE"), nullable=False)

    role: Mapped[str] = mapped_column(String(16), nullable=False, comment="user/assistant/tool")

    content: Mapped[str] = mapped_column(Text, nullable=False)

    citations: Mapped[list | None] = mapped_column(JSONB)

    retrieval_trace: Mapped[dict | None] = mapped_column(JSONB)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class ConversationMemory(Base, TimestampMixin):
    """跨会话长期记忆：用户-实体-偏好 三元组。"""


    __tablename__ = "conversation_memories"

    __table_args__ = (
        UniqueConstraint("memory_id", name="uq_memories_memory_id"),
        Index("ix_memories_user_entity", "user_id", "entity"),
    )


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    memory_id: Mapped[str] = mapped_column(String(80), nullable=False)

    user_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)

    session_id: Mapped[str | None] = mapped_column(String(80), index=True)

    entity: Mapped[str] = mapped_column(String(128), nullable=False, comment="实体，如「设施分期」")

    preference: Mapped[str] = mapped_column(Text, nullable=False, comment="用户对该实体的偏好/事实")


    memory_type: Mapped[str] = mapped_column(String(24), default="semantic", nullable=False,
                          comment="semantic/episodic/preference")

    importance: Mapped[float] = mapped_column(Float, default=0.5, nullable=False)

    confidence: Mapped[float] = mapped_column(Float, default=0.7, nullable=False)

    source: Mapped[str] = mapped_column(String(64), default="llm", nullable=False)

    vector_id: Mapped[str | None] = mapped_column(String(64), comment="Qdrant point id")

    last_active_at: Mapped[datetime] = mapped_column(DateTime(timezone=True),
                          server_default=func.now(), onupdate=func.now())

    access_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False,
                          comment="该记忆被检索/激活的次数，用于热度加权")

    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True),
                          comment="记忆过期时间（TTL），为空表示不自动过期")


class UserMemoryPreference(Base, TimestampMixin):
    """用户级记忆偏好/开关：控制长期记忆的写入、注入与可见性。

    用户身份沿用 JWT 声明（无独立用户表），本表以 user_id 为唯一键，
    不引入用户表外键。缺省全部开启；未创建记录时视为全部开启（向后兼容）。
    """



    __tablename__ = "user_memory_preferences"


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    user_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False, comment="JWT 声明的用户标识")

    memory_enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False, comment="总开关：关闭则不写入也不注入")

    store_preferences: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False, comment="是否将对话抽取为长期记忆写入")

    inject_memories: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False, comment="是否将历史记忆注入到上下文")


class MemoryEntry(Base, TimestampMixin):
    """长期记忆 v2：类型化记忆条目（semantic / episodic / procedural）。

    ⛔ 与 `ConversationMemory`（旧三元组，entity+preference）**并行存在**，不共用表：
    v2 采用「内容形状」建模而非「偏好实体」建模——三类记忆共有同一套生命周期
    （检索 / 衰减 / 去重 / 失效），差异只在 `details` 的结构，
    故用单表 + JSONB 承载类型专属字段，而不拆三张表。
    设计文档：`docs/memory-v2-rebuild-plan-20261006.md`。

    关键差异（相对旧表）：
    - `content` 是**自含完整陈述**，取代 `preference` 的「对某实体的偏好」，是嵌入与注入的唯一文本源；
    - `title` 仅作展示与归并主题，**不再承担 (user_id, entity) 归并键职责**——归并改由向量近重复（≥0.92）承担；
    - 失效走 `status='stale'` + `superseded_by` 回指，而非物理删除（保审计与可回指）；
    - `recurrence_count` 支撑程序记忆的「跨会话复现 ≥2 次」准入门槛。
    """


    __tablename__ = "memory_entries"




    __table_args__ = (
        UniqueConstraint("memory_id", name="uq_memory_entries_memory_id"),
        Index("ix_memory_entries_user_type_status", "user_id", "memory_type", "status"),
        Index("ix_memory_entries_user_status", "user_id", "status"),
    )


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    memory_id: Mapped[str] = mapped_column(String(80), nullable=False)

    user_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)

    session_id: Mapped[str | None] = mapped_column(String(80), index=True)


    memory_type: Mapped[str] = mapped_column(String(16), default="semantic", nullable=False,
                          comment="semantic/episodic/procedural")

    title: Mapped[str] = mapped_column(String(128), nullable=False, comment="短标签，展示与归并主题")

    content: Mapped[str] = mapped_column(Text, nullable=False, comment="自含完整陈述，嵌入与注入源")


    details: Mapped[dict] = mapped_column(JSONB, default=dict, nullable=False,
                          comment="类型专属结构（JSONB）")


    occurred_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True),
                          comment="事件发生时间（情节记忆专用；无法消解为 NULL）")

    importance: Mapped[float] = mapped_column(Float, default=0.5, nullable=False)

    confidence: Mapped[float] = mapped_column(Float, default=0.7, nullable=False)

    recurrence_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False,
                          comment="跨会话复现次数（程序记忆准入 >=2）")

    status: Mapped[str] = mapped_column(String(16), default="active", nullable=False,
                          comment="active/stale/superseded")

    superseded_by: Mapped[str | None] = mapped_column(String(80),
                          comment="被哪条记忆替代（可回指）")

    source: Mapped[str] = mapped_column(String(64), default="llm", nullable=False)

    vector_id: Mapped[str | None] = mapped_column(String(64), comment="Qdrant point id")

    last_active_at: Mapped[datetime] = mapped_column(DateTime(timezone=True),
                          server_default=func.now(), onupdate=func.now())

    access_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False,
                          comment="该记忆被检索/激活的次数，用于热度加权")

    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True),
                          comment="记忆过期时间（TTL），为空表示不自动过期")


class OperationLog(Base):
    """管理操作审计日志表，写操作必须记录操作者与目标对象。"""



    __tablename__ = "operation_logs"


    __table_args__ = (
        UniqueConstraint("log_id", name="uq_operation_logs_log_id"),
        Index("ix_operation_logs_target", "target_type", "target_id", "created_at"),
        Index("ix_operation_logs_user_action", "user_id", "action", "created_at"),
    )


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    log_id: Mapped[str] = mapped_column(String(80), nullable=False)

    user_id: Mapped[str | None] = mapped_column(String(64))

    action: Mapped[str] = mapped_column(String(128), index=True, nullable=False)

    target_type: Mapped[str] = mapped_column(String(64), nullable=False)
    target_id: Mapped[str] = mapped_column(String(128), nullable=False)

    ip: Mapped[str | None] = mapped_column(String(64))

    user_agent: Mapped[str | None] = mapped_column(String(512))

    detail: Mapped[dict | None] = mapped_column(JSONB)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class KnowledgeFileImport(Base, TimestampMixin):
    """从常用知识库导入的引用关系，用于状态最终一致性同步。

    目标知识库通过该记录“引用”常用知识库中的源文件；删除引用只删除本记录和目标投影，
    不触碰源文件数据。源文件状态变化时由异步任务按此表反向同步目标知识库。
    """



    __tablename__ = "knowledge_file_imports"



    __table_args__ = (
        UniqueConstraint("import_id", name="uq_knowledge_file_imports_import_id"),
        UniqueConstraint("target_kb_id", "source_file_id", name="uq_knowledge_file_imports_target_source"),
        Index("ix_knowledge_file_imports_source", "source_kb_id", "source_file_id"),
    )


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    import_id: Mapped[str] = mapped_column(String(80), nullable=False)

    target_kb_id: Mapped[str] = mapped_column(String(80), ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE"), index=True, nullable=False)

    target_file_id: Mapped[str] = mapped_column(String(80), ForeignKey("knowledge_files.file_id", ondelete="CASCADE"), nullable=False)

    target_document_id: Mapped[str | None] = mapped_column(String(80))

    source_kb_id: Mapped[str] = mapped_column(String(80), index=True, nullable=False)
    source_file_id: Mapped[str] = mapped_column(String(80), nullable=False)

    source_document_id: Mapped[str | None] = mapped_column(String(80))

    sync_status: Mapped[str] = mapped_column(String(32), default="pending", index=True, nullable=False, comment="pending/synced/failed")

    last_error: Mapped[str | None] = mapped_column(Text)

    last_synced_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class VisualizationGraphConfig(Base, TimestampMixin):
    """面向游客/讲解员/研究人员配置的可视化图谱展示。

    每个角色可绑定一到多个知识库，图谱探索页据此展示对应知识库图谱；
    管理端可增删该映射（选择现有知识库中的图谱作为展示）。
    """



    __tablename__ = "visualization_graph_configs"


    __table_args__ = (
        UniqueConstraint("role", "kb_id", name="uq_visualization_graph_configs_role_kb"),
        Index("ix_visualization_graph_configs_role", "role"),
    )


    id: Mapped[int] = mapped_column(Integer, primary_key=True)

    role: Mapped[str] = mapped_column(String(32), nullable=False, comment="visitor/docent/researcher")

    kb_id: Mapped[str] = mapped_column(String(80), ForeignKey("knowledge_bases.kb_id", ondelete="CASCADE"), nullable=False)

    sort_order: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)

    enabled: Mapped[bool] = mapped_column(Boolean, default=True, server_default=sql_text("true"), nullable=False)
