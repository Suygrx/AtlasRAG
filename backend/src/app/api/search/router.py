"""公共知识检索接口。"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.deps import get_current_user
from app.db.postgres import get_db
from app.schemas.search import SearchRequest, SearchResponse
from app.services.retrieval_service import (
    KnowledgeBaseNotFound,
    RetrievalError,
    RetrievalService,
)

router = APIRouter(prefix="/search", tags=["知识检索"])
DatabaseSession = Annotated[AsyncSession, Depends(get_db)]
CurrentUser = Annotated[dict, Depends(get_current_user)]


def get_retrieval_service(db: DatabaseSession) -> RetrievalService:
    return RetrievalService(db)


Retriever = Annotated[RetrievalService, Depends(get_retrieval_service)]


@router.get("", response_model=SearchResponse)
async def search(
    q: Annotated[str, Query(min_length=1, max_length=2000)],
    user: CurrentUser,
    service: Retriever,
    type: str = Query(default="all", pattern="^(all|[a-zA-Z0-9_-]{1,64})$"),
    mode: str = Query(default="hybrid", pattern="^(vector|keyword|hybrid)$"),
    kb_id: str | None = Query(default=None, max_length=80),
    authority_level: str | None = Query(default=None, max_length=32),
    year_from: int | None = Query(default=None, ge=1800, le=2200),
    year_to: int | None = Query(default=None, ge=1800, le=2200),
    top_k: int = Query(default=10, ge=1, le=50),
    use_reranker: bool = True,
    fusion_strategy: str = Query(default="cross_encoder", pattern="^(rrf|cross_encoder)$"),
    rerank_top_k: int = Query(default=50, ge=5, le=100),
) -> SearchResponse:
    """执行带召回阶段权限过滤的向量、关键词或混合检索。"""
    request = SearchRequest(
        query=q,
        mode=mode,
        kb_id=kb_id,
        material_type=type,
        authority_level=authority_level,
        year_from=year_from,
        year_to=year_to,
        final_top_k=top_k,
        use_reranker=use_reranker,
        fusion_strategy=fusion_strategy,
        rerank_top_k=rerank_top_k,
    )
    try:
        return SearchResponse.model_validate(await service.search(request, user))
    except KnowledgeBaseNotFound as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except RetrievalError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@router.post("/query-test", response_model=SearchResponse)
async def query_test(request: SearchRequest, user: CurrentUser, service: Retriever) -> SearchResponse:
    """面向联调与验收的检索测试入口，权限逻辑与正式检索一致。"""
    try:
        return SearchResponse.model_validate(await service.search(request, user, debug=True))
    except KnowledgeBaseNotFound as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except RetrievalError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
