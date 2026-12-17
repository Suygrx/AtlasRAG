"""阶段 10 管理功能 Schema。"""

from typing import Any

from pydantic import BaseModel, Field


class DocumentBatchRequest(BaseModel):
    """批量删除或批量操作请求。"""

    document_ids: list[str] = Field(min_length=1)


class DictionaryCreate(BaseModel):
    """新增词典词条请求。"""

    dict_type: str = Field(min_length=1, max_length=64)
    term: str = Field(min_length=1, max_length=512)
    normalized_term: str | None = Field(default=None, max_length=512)
    aliases: list[str] = Field(default_factory=list)
    attributes: dict[str, Any] = Field(default_factory=dict)
    version: int = Field(default=1, ge=1)


class DictionaryUpdate(BaseModel):
    """更新词典词条请求，更新时生成新版本。"""

    term: str | None = Field(default=None, min_length=1, max_length=512)
    normalized_term: str | None = Field(default=None, max_length=512)
    aliases: list[str] | None = None
    attributes: dict[str, Any] | None = None
    is_active: bool | None = None


class SampleQuestionsGenerateRequest(BaseModel):
    """基于文件元数据生成示例问题请求。"""

    file_ids: list[str] | None = Field(default=None)
    count: int = Field(default=5, ge=1, le=20)


class MindmapGenerateRequest(BaseModel):
    """生成知识导图请求。"""

    file_ids: list[str] | None = Field(default=None)
    incremental: bool = False

class MindmapDiffOut(BaseModel):
    """知识导图增量 diff 结果。"""

    tree: dict[str, Any]
    added: list[dict[str, Any]]
    removed: list[str]
