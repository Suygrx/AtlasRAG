"""后台图谱审核与图管理接口。"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.deps import require_roles
from app.db.postgres import get_db
from app.schemas.knowledge import GraphReviewDecisionRequest
from app.services.graph_name_index import GraphNameIndexService
from app.services.graph_projection import GraphProjectionService
from app.services.graph_service import GraphService
from app.services.indexing_service import IndexProjectionService

router = APIRouter(prefix="/graph", tags=["后台图谱管理"])
DatabaseSession = Annotated[AsyncSession, Depends(get_db)]
admin_required = Depends(require_roles("knowledge_admin", "system_admin"))


@router.get("/list")
async def list_graph(
    db: DatabaseSession,
    kb_id: Annotated[str, Query(max_length=80)],
    type: str = Query(default="entity", pattern="^(entity|triple)$"),
    keyword: str | None = Query(default=None, max_length=200),
    label: str | None = Query(default=None, max_length=128),
    relation_type: str | None = Query(default=None, max_length=128),
    claim_type: str | None = Query(default=None, max_length=32),
    review_status: str | None = Query(default=None, max_length=32),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
):
    """分页查询候选实体或关系。"""
    service = GraphService(db)
    if type == "entity":
        rows, total = await service.list_entities(
            kb_id,
            role="admin",
            keyword=keyword,
            label=label,
            review_status=review_status,
            page=page,
            page_size=page_size,
        )
    else:
        rows, total = await service.list_triples(
            kb_id,
            role="admin",
            keyword=keyword,
            relation_type=relation_type,
            claim_type=claim_type,
            review_status=review_status or "approved",
            page=page,
            page_size=page_size,
        )
    return {"type": type, "items": rows, "page": page, "page_size": page_size, "total": total}


@router.get("/overview")
async def graph_overview(
    db: DatabaseSession,
    kb_id: Annotated[str, Query(max_length=80)],
    limit: int = Query(default=2000, ge=1, le=10000),
):
    """连通块总览：每个连通块取度数最大实体作为代表节点（大图谱下钻导航入口）。"""
    return await GraphService(db).overview(kb_id, role="admin", limit=limit)


@router.get("/subgraph")
async def graph_subgraph(
    db: DatabaseSession,
    kb_id: Annotated[str, Query(max_length=80)],
    keyword: str | None = Query(default=None, max_length=200),
    entity_id: str | None = Query(default=None, max_length=80),
    component: str | None = Query(default=None, max_length=80),
    depth: int = Query(default=1, ge=1, le=3),
    limit: int = Query(default=200, ge=1, le=10000),
):
    """查询已审核图谱子图（轻量三元组，不含证据原文；证据经 triple-detail 按需获取）。

    component 指定实体 id 时返回该实体所在连通块的全部节点与边（下钻视图）。
    """
    return await GraphService(db).subgraph(
        kb_id,
        role="admin",
        keyword=keyword,
        entity_ids=[entity_id] if entity_id else [],
        depth=depth,
        limit=limit,
        component_entity_id=component,
    )


@router.post("/delete-isolated")
async def graph_delete_isolated(
    db: DatabaseSession,
    kb_id: Annotated[str, Query(max_length=80)],
    user: Annotated[dict, admin_required],
):
    """物理删除本库可见但无任何关系的孤立实体（导入投影与被引用实体自动跳过）。"""
    service = GraphService(
        db,
        projection=GraphProjectionService(),
        index_projection=IndexProjectionService(),
        name_index=GraphNameIndexService(),
    )
    result = await service.delete_isolated_entities(kb_id)
    await db.commit()
    return result


@router.get("/suggest")
async def graph_suggest(
    db: DatabaseSession,
    kb_id: Annotated[str, Query(max_length=80)],
    q: Annotated[str, Query(min_length=1, max_length=200)],
    limit: int = Query(default=10, ge=1, le=20),
):
    """按名/别名实时召回可见实体（管理端 typeahead，ES 快路径 + PG 兜底）。"""
    results = await GraphService(db).suggest_entities(kb_id, q, role="admin", limit=limit)
    return {"query": q, "kb_id": kb_id, "total": len(results), "results": results}


@router.get("/full")
async def graph_full(
    db: DatabaseSession,
    kb_id: Annotated[str, Query(max_length=80)],
    nodes_after: str | None = Query(default=None, max_length=80),
    edges_after: str | None = Query(default=None, max_length=200),
    node_limit: int = Query(default=2000, ge=1, le=5000),
    edge_limit: int = Query(default=4000, ge=1, le=10000),
):
    """全量图谱分页（管理端 GPU 渲染数据源）：节点/边独立 keyset 游标，循环拉取。"""
    return await GraphService(db).full_graph_page(
        kb_id,
        role="admin",
        nodes_after=nodes_after,
        edges_after=edges_after,
        node_limit=node_limit,
        edge_limit=edge_limit,
    )


@router.post("/name-index/rebuild")
async def rebuild_name_index(
    db: DatabaseSession,
    kb_id: Annotated[str, Query(max_length=80)],
    user: Annotated[dict, admin_required],
):
    """全量重建该库的实体名称 ES 投影（suggest 按名检索的快路径数据源）。"""
    await GraphService(db).get_kb(kb_id)
    result = await GraphNameIndexService().rebuild_knowledge_base(db, kb_id)
    await db.commit()
    return {"kb_id": kb_id, **result}


@router.get("/triple-detail")
async def graph_triple_detail(
    db: DatabaseSession,
    kb_id: Annotated[str, Query(max_length=80)],
    triple_id: Annotated[str, Query(max_length=80)],
):
    """按需返回单条三元组完整详情（含证据原文与端点实体），供前端点击边时加载。"""
    detail = await GraphService(db).triple_detail(kb_id, triple_id, role="admin")
    if detail is None:
        raise HTTPException(status_code=404, detail="三元组不存在或不可见")
    return detail


@router.get("/labels")
async def graph_labels(db: DatabaseSession, kb_id: Annotated[str, Query(max_length=80)]):
    """返回实体标签和数量。"""
    return {"labels": await GraphService(db).labels(kb_id)}


@router.get("/stats")
async def graph_stats(db: DatabaseSession, kb_id: Annotated[str, Query(max_length=80)]):
    """返回图谱构建与向量状态统计。"""
    return await GraphService(db).stats(kb_id)


@router.post("/review")
async def review_graph_item(
    payload: GraphReviewDecisionRequest,
    db: DatabaseSession,
    user: Annotated[dict, admin_required],
):
    """人工审核实体或三元组；审核通过后仅变为待索引，不自动投递任务。"""
    service = GraphService(db, projection=GraphProjectionService())
    result = await service.review(
        payload.item_type,
        payload.item_id,
        payload.review_status,
        operator_id=str(user.get("sub") or user.get("uid") or user.get("username") or "") or None,
        comment=payload.comment,
    )
    await db.commit()
    return result
