"""检索请求与响应 Schema。"""

from typing import Any, Literal

from pydantic import BaseModel, Field

SearchMode = Literal["vector", "keyword", "hybrid"]
SearchFusionStrategy = Literal["rrf", "cross_encoder"]


class SearchRequest(BaseModel):
    """统一检索请求。"""

    model_config = {"extra": "forbid"}

    query: str = Field(min_length=1, max_length=2000)
    mode: SearchMode = "hybrid"
    kb_id: str | None = None
    material_type: str | None = Field(default=None, max_length=64)
    authority_level: str | None = Field(default=None, max_length=32)
    year_from: int | None = Field(default=None, ge=1800, le=2200)
    year_to: int | None = Field(default=None, ge=1800, le=2200)
    final_top_k: int = Field(default=10, ge=1, le=50)
    recall_top_k: int = Field(default=50, ge=1, le=200)
    bm25_top_k: int = Field(default=50, ge=1, le=200)
    similarity_threshold: float = Field(default=0.2, ge=0.0, le=1.0)
    use_reranker: bool = True
    fusion_strategy: SearchFusionStrategy = "cross_encoder"
    rerank_top_k: int = Field(default=50, ge=5, le=100)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    use_graph_retrieval: bool = False
    graph_top_k: int = Field(default=20, ge=1, le=100)
    graph_weight: float = Field(default=1.0, ge=0.0, le=10.0)


class SearchHitOut(BaseModel):
    """单个检索结果与结构化元数据。"""

    chunk_id: str
    document_id: str
    kb_id: str
    content: str
    score: float
    vector_score: float | None = None
    keyword_score: float | None = None
    rerank_score: float | None = None
    graph_score: float | None = None
    candidate_type: str = "document_chunk"
    triple_id: str | None = None
    graph_confidence: float | None = None
    sources: list[str] = Field(default_factory=list)
    matched_content: str | None = Field(default=None, description="父子分块中实际命中的子块内容")
    matched_chunk_ids: list[str] = Field(default_factory=list, description="同一父上下文下命中的子块 ID")
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    """检索响应，citations 与 results 一一对应。"""

    query: str
    mode: SearchMode
    kb_ids: list[str]
    total: int
    results: list[SearchHitOut]
    citations: list[dict[str, Any]]
    debug: dict[str, Any] = Field(default_factory=dict)
