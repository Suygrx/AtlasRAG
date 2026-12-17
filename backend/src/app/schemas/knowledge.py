"""知识库管理接口的 Pydantic Schema。"""


from datetime import datetime


from typing import Any, Literal





from pydantic import BaseModel, Field, model_validator


ReviewStatus = Literal["pending", "approved", "rejected", "needs_revision"]

ParseStatus = Literal["pending", "queued", "parsing", "parsed", "failed", "indexed"]

TaskStatus = Literal["pending", "queued", "running", "success", "failed", "retrying", "skipped"]

TaskType = Literal[
    "parse",
    "extract_headings",
    "quality_check",
    "fix_headings",
    "clean_markdown",
    "chunk_document",
    "annotate_document_metadata",
    "annotate_chunks",
    "sync_metadata_changes",
    "index",
    "graph_extract",
    "graph_vector_index",
]



class KnowledgeBaseCreate(BaseModel):
    """创建知识库请求。"""


    name: str = Field(min_length=1, max_length=255, description="知识库名称")

    description: str | None = Field(default=None, description="知识库说明")

    embedding_model_spec: str | None = Field(default=None, description="嵌入模型规格，缺省使用服务端配置")

    query_params: dict[str, Any] | None = Field(default=None, description="默认检索参数")

    additional_params: dict[str, Any] | None = Field(default=None, description="分块、图谱等扩展配置")

    share_config: dict[str, Any] | None = Field(default=None, description="知识库共享与权限配置")


class KnowledgeBaseUpdate(BaseModel):
    """更新知识库请求。"""


    name: str | None = Field(default=None, min_length=1, max_length=255, description="知识库名称")
    description: str | None = Field(default=None, description="知识库说明")
    query_params: dict[str, Any] | None = Field(default=None, description="默认检索参数")
    additional_params: dict[str, Any] | None = Field(default=None, description="分块、图谱等扩展配置")
    share_config: dict[str, Any] | None = Field(default=None, description="知识库共享与权限配置")


class KnowledgeBaseOut(BaseModel):
    """知识库响应。"""


    kb_id: str

    name: str

    description: str | None = None

    embedding_model_spec: str | None = None

    llm_model_spec: str | None = None

    query_params: dict[str, Any] | None = None

    additional_params: dict[str, Any] | None = None

    share_config: dict[str, Any] | None = None

    sample_questions: list[Any] | None = None

    is_system: bool = False

    created_by: str | None = None

    created_at: datetime

    updated_at: datetime



    model_config = {"from_attributes": True}


class KnowledgeBaseListOut(BaseModel):
    """知识库列表响应。"""


    databases: list[KnowledgeBaseOut]


class SystemKnowledgeBaseInitOut(BaseModel):
    """系统知识库（常用知识库）初始化响应。"""


    kb: KnowledgeBaseOut

    created: bool = False

    storage_ready: bool = True

    storage_error: str | None = None


class QueryParamsUpdate(BaseModel):
    """更新知识库检索参数。"""


    query_params: dict[str, Any] = Field(description="检索参数，包含 search_mode、top_k、rerank 等配置")


class SampleQuestionsUpdate(BaseModel):
    """更新知识库示例问题。"""



    sample_questions: list[str] = Field(default_factory=list, description="用于检索测试的示例问题")


class TaskOut(BaseModel):
    """文档处理任务响应。"""


    task_id: str

    document_id: str

    step: TaskType

    status: TaskStatus

    error_message: str | None = None

    started_at: datetime | None = None

    finished_at: datetime | None = None

    celery_task_id: str | None = None

    created_at: datetime


    model_config = {"from_attributes": True}


class TaskListOut(BaseModel):
    """文档处理任务列表响应。"""


    tasks: list[TaskOut]


class TaskDispatchOut(BaseModel):
    """异步任务投递响应。"""


    document_id: str

    task_type: TaskType

    celery_task_id: str | None = None

    status: TaskStatus

    duplicate: bool = Field(default=False, description="是否为重复提交（同文档同步骤已在执行）")

    message: str | None = Field(default=None, description="给前端的提示信息，如正在解析/正在入库")


class DocumentArchiveRequest(BaseModel):
    """将隔离区文献归档到知识库的请求。"""


    document_ids: list[str] = Field(min_length=1, description="待归档的隔离区文献 ID")


class DocumentFolderCreate(BaseModel):
    """创建文献文件夹。"""


    kb_id: str

    parent_id: str | None = None

    name: str = Field(min_length=1, max_length=255)


class DocumentFolderRename(BaseModel):
    """重命名文献文件夹。"""


    name: str = Field(min_length=1, max_length=255)


class DocumentUploadOut(BaseModel):
    """文献与物理文件登记响应。"""


    document_id: str

    file_id: str

    kb_id: str | None = None

    parent_id: str | None = None

    is_folder: bool = False

    filename: str

    original_filename: str | None = None

    status: str

    parse_status: ParseStatus

    review_status: ReviewStatus

    content_hash: str | None = None

    file_size: int | None = None

    path: str | None = None

    minio_url: str | None = None

    ocr_engine: str | None = Field(default=None, description="选择的 OCR 引擎")

    parse_engine: str | None = Field(default=None, description="实际使用的解析引擎")

    processing_params: dict[str, Any] | None = Field(default=None, description="文件处理参数（含入库分块参数）")

    error_message: str | None = Field(default=None, description="上传/解析/入库失败时的错误信息")

    is_imported: bool = Field(default=False, description="是否为从常用知识库导入的引用投影")

    is_readonly: bool = Field(default=False, description="导入文件是否只读（禁止修改/入库/图谱等操作）")

    created_at: datetime

    updated_at: datetime



class DocumentParseResultOut(DocumentUploadOut):
    """文献解析结果响应。"""


    raw_markdown_path: str | None = Field(default=None, description="MinerU 原始 Markdown 对象地址")

    fixed_markdown_path: str | None = Field(default=None, description="图片引用修复后的 Markdown 对象地址")

    qc_report_path: str | None = Field(default=None, description="质检报告对象地址")

    contains_image: bool | None = Field(default=None, description="解析结果是否包含图片")

    image_count: int | None = Field(default=None, description="解析出的图片数量")

    contains_table: bool | None = Field(default=None, description="解析结果是否包含表格")

    table_count: int | None = Field(default=None, description="解析出的表格数量")

    metadata_provenance: dict[str, Any] = Field(default_factory=dict, description="解析或元数据来源证据")


class DocumentPreviewOut(BaseModel):
    """文献双栏预览元数据与解析文本。"""


    document_id: str

    filename: str

    original_filename: str | None = None

    parse_status: ParseStatus

    original_available: bool = Field(description="原始文件是否可从当前存储读取")

    raw_markdown_path: str | None = Field(default=None, description="MinerU 原始 Markdown 对象地址")

    fixed_markdown_path: str | None = Field(default=None, description="标题修复后的 Markdown 对象地址")

    markdown: str | None = Field(default=None, description="标题修复后的 Markdown 预览内容")

    markdown_truncated: bool = Field(default=False, description="Markdown 是否因体积过大只返回前缀")


class DocumentChunkRequest(BaseModel):
    """文档分块请求。

    目标长度与硬上限分离：目标长度控制常规合并，硬上限保护向量输入；
    资料类型由文档元数据传入，不在请求中由客户端伪造。
    """


    chunk_preset_id: str | None = Field(default=None, description="general/qa/book/laws/semantic/separator/parent_child")

    chunk_strategy: Literal["structured", "parent_child", "context_retrieval", "qa_structure"] | None = Field(
        default=None,
        description="入库分块策略；未指定时使用知识库默认策略",
    )

    chunk_token_num: int | None = Field(default=None, ge=32, le=4096)

    overlapped_percent: int | None = Field(default=None, ge=0, le=50)

    delimiter: str | None = Field(default=None, max_length=64)

    qa_separator: str | None = Field(default=None, max_length=64)

    max_chars: int | None = Field(default=None, ge=160, le=4096)

    hard_max_chars: int | None = Field(default=None, ge=240, le=8192)

    table_group_rows: int | None = Field(default=None, ge=1, le=50)

    enable_parent_child: bool | None = Field(default=None, description="是否在基础分块上附加父子上下文策略")

    parent_context_max_chars: int | None = Field(default=None, ge=320, le=8192)

    parent_context_hard_max_chars: int | None = Field(default=None, ge=480, le=12288)

    retrieval_context_max_chars: int | None = Field(default=None, ge=80, le=2048)

    retrieval_context_hard_max_chars: int | None = Field(default=None, ge=120, le=4096)



    @model_validator(mode="after")
    def reject_qa_parser_overrides(self):

        if self.chunk_strategy != "qa_structure":
            return self

        ordinary_fields = {
            "chunk_preset_id",
            "chunk_token_num",
            "overlapped_percent",
            "delimiter",
            "qa_separator",
            "max_chars",
            "hard_max_chars",
            "table_group_rows",
            "enable_parent_child",
            "parent_context_max_chars",
            "parent_context_hard_max_chars",
            "retrieval_context_max_chars",
            "retrieval_context_hard_max_chars",
        }


        supplied = self.model_fields_set & ordinary_fields

        if supplied:
            raise ValueError(f"qa_structure 分块不支持普通分块参数: {', '.join(sorted(supplied))}")

        return self


class DocumentIndexRequest(BaseModel):
    """文档入库（索引构建）参数配置。

    参考 Yuxi 入库参数：分块策略 preset 与 parser 覆盖参数。
    chunk_parser_config 内的字段沿用 DocumentChunkRequest 的取值约束，
    例如 chunk_token_num、overlapped_percent、delimiter。
    """


    chunk_preset_id: str | None = Field(default=None, description="分块策略 general/qa/book/laws/semantic/separator/parent_child")

    chunk_strategy: Literal["structured", "parent_child", "context_retrieval", "qa_structure"] | None = Field(
        default=None,
        description="本次入库分块策略；未指定时使用知识库默认策略",
    )

    chunk_parser_config: dict[str, Any] | None = Field(
        default=None,
        description="分块解析参数：chunk_token_num、overlapped_percent、delimiter 等",
    )


    @model_validator(mode="after")
    def reject_qa_parser_overrides(self):

        if self.chunk_strategy != "qa_structure":
            return self


        if "chunk_preset_id" in self.model_fields_set or self.chunk_parser_config:
            raise ValueError("qa_structure 分块只允许提交 chunk_strategy，不支持普通分块参数")
        return self


class DocumentListOut(BaseModel):
    """文献列表响应。"""


    documents: list[DocumentUploadOut]

    page: int

    page_size: int

    total: int


class DocumentMetadataUpdate(BaseModel):
    """文献元数据更新请求。"""


    model_config = {"extra": "forbid"}



    title: str | None = None

    author: list[Any] | None = None

    organization: str | None = None

    year: int | None = None

    doc_type: str | None = None

    material_type: str | None = None

    keywords: list[str] | None = None

    summary: str | None = None

    topics: list[str] | None = None

    difficulty: str | None = None

    language: str | None = None

    page_count: int | None = None

    is_scanned: bool | None = None

    need_ocr: bool | None = None


class DocumentOcrEngineUpdate(BaseModel):
    """修改文献使用的 OCR 引擎。"""


    ocr_engine: str = Field(min_length=1, max_length=64, description="OCR 引擎 ID")


class DocumentReviewUpdate(BaseModel):
    """文献审核请求。"""


    review_status: ReviewStatus = Field(description="审核状态：pending/approved/rejected/needs_revision")

    review_comment: str | None = Field(default=None, description="审核说明")


class MetadataReviewOut(BaseModel):
    """字段级审核队列响应。"""


    review_id: str

    target_type: str

    target_id: str

    field: str | None = None

    suggested_value: dict[str, Any] | None = None

    status: str

    source: str | None = None

    confidence: float | None = None

    evidence: str | None = None

    reviewer_id: str | None = None

    comment: str | None = None

    created_at: datetime

    reviewed_at: datetime | None = None


    model_config = {"from_attributes": True}


class MetadataReviewListOut(BaseModel):
    """字段级审核队列列表。"""


    reviews: list[MetadataReviewOut]

    page: int

    page_size: int

    total: int


class MetadataReviewDecisionRequest(BaseModel):
    """字段级审核决策请求。"""


    review_id: str = Field(min_length=1)

    value: Any | None = Field(default=None, description="人工修正值；approve 时优先于建议值")

    comment: str | None = Field(default=None, max_length=2000)


class MetadataProvenanceOut(BaseModel):
    """元数据来源与审核状态响应。"""


    target_type: str

    target_id: str

    metadata_provenance: dict[str, Any] = Field(default_factory=dict)


class MetadataChangeLogOut(BaseModel):
    """元数据变更事件响应。"""


    change_id: str

    target_type: str

    target_id: str

    field: str

    old_value: dict[str, Any] | None = None

    new_value: dict[str, Any] | None = None

    source: str

    operator_id: str | None = None

    operation: str

    sync_status: str

    created_at: datetime


    model_config = {"from_attributes": True}


class MetadataRollbackRequest(BaseModel):
    """按事件或来源回滚元数据。"""


    change_id: str | None = None

    source: str | None = None


class GraphReviewDecisionRequest(BaseModel):
    """图谱实体或三元组人工审核请求。"""


    model_config = {"extra": "forbid"}


    item_type: Literal["entity", "triple"]

    item_id: str = Field(min_length=1, max_length=80)

    review_status: ReviewStatus

    comment: str | None = Field(default=None, max_length=2000)


class KnowledgeFileImportRequest(BaseModel):
    """从常用知识库导入文件的请求。"""


    source_file_ids: list[str] = Field(default_factory=list, max_length=2000, description="常用知识库中要导入的源文件 file_id 列表")


class KnowledgeFileImportOut(BaseModel):
    """从常用知识库导入后的投影文件信息。"""


    file_id: str

    kb_id: str

    document_id: str | None = None

    source_file_id: str

    source_document_id: str | None = None

    filename: str

    status: str

    parse_status: str

    is_readonly: bool = True

    sync_status: str = "pending"


    model_config = {"from_attributes": True}


class VisualizationGraphConfigSet(BaseModel):
    """配置某角色的可视化图谱展示知识库。"""


    role: str = Field(pattern="^(visitor|docent|researcher)$", description="角色：游客/讲解员/研究人员")

    kb_ids: list[str] = Field(default_factory=list, max_length=200, description="用于展示的知识库 kb_id 列表")


class VisualizationGraphConfigItem(BaseModel):
    """单条角色可视化图谱配置。"""


    role: str

    kb_id: str

    sort_order: int = 0

    enabled: bool = True


    model_config = {"from_attributes": True}


class VisualizationGraphConfigOut(BaseModel):
    """角色可视化图谱配置响应。"""


    configs: dict[str, list[VisualizationGraphConfigItem]]
