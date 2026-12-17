"""公共知识图谱查询接口。"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.deps import get_current_user
from app.db.postgres import get_db
from app.repositories.graph import GraphRepository
from app.services.graph_retrieval_service import (
    GraphRetrievalError,
    GraphRetrievalService,
)
from app.services.graph_service import ROLE_PERMISSION_LEVELS, GraphService
from app.services.retrieval_service import _user_role

router = APIRouter(prefix="/graph", tags=["知识图谱"])
DatabaseSession = Annotated[AsyncSession, Depends(get_db)]
CurrentUser = Annotated[dict, Depends(get_current_user)]

@router.get("/search")
async def graph_search(
    q: Annotated[str, Query(min_length=1, max_length=500)],
    kb_id: Annotated[str, Query(max_length=80)],
    user: CurrentUser,
    db: DatabaseSession,
    type: str = Query(default="all", pattern="^(all|entity|triple)$"),
    top_k: int = Query(default=10, ge=1, le=10),
):
    """按当前角色召回已审核实体与三元组。"""
    try:
        rows = await GraphRetrievalService(db).search_items(q, kb_id, _user_role(user), top_k=top_k)
    except GraphRetrievalError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    if type != "all":
        rows = [row for row in rows if row.get("item_type") == type]
    return {"query": q, "kb_id": kb_id, "total": len(rows), "results": rows}

@router.get("/databases")
async def list_graph_databases(user: CurrentUser, db: DatabaseSession):
    """返回当前角色可浏览的知识图谱知识库（有已审核且可见图谱数据的库）。"""
    allowed = ROLE_PERMISSION_LEVELS.get(_user_role(user), ROLE_PERMISSION_LEVELS["visitor"])
    rows = await GraphRepository(db).list_databases(allowed)
    return {"databases": [{"kb_id": kb_id, "name": name} for kb_id, name in rows]}

@router.get("/configured-databases")
async def configured_graph_databases(user: CurrentUser, db: DatabaseSession):
    """返回当前角色配置的可视化图谱知识库（游客/讲解员/研究人员）。"""
    role = _user_role(user)
    allowed = ROLE_PERMISSION_LEVELS.get(role, ROLE_PERMISSION_LEVELS["visitor"])
    rows = await GraphRepository(db).list_configured_databases(role, allowed)
    return {"databases": [{"kb_id": kb_id, "name": name} for kb_id, name in rows]}

@router.get("/subgraph")
async def graph_subgraph(
    kb_id: Annotated[str, Query(max_length=80)],
    user: CurrentUser,
    db: DatabaseSession,
    keyword: str | None = Query(default=None, max_length=200),
    entity_id: str | None = Query(default=None, max_length=80),
    component: str | None = Query(default=None, max_length=80),
    depth: int = Query(default=2, ge=1, le=3),
    limit: int = Query(default=10000, ge=1, le=10000),
):
    """返回当前角色可见的图谱子图（默认整库），供图谱页进入时直接渲染。

    component 指定实体 id 时返回该实体所在连通块的全部节点与边（下钻视图），
    与管理端图谱可视化行为一致。
    """
    return await GraphService(db).subgraph(
        kb_id,
        role=_user_role(user),
        keyword=keyword,
        entity_ids=[entity_id] if entity_id else [],
        depth=depth,
        limit=limit,
        component_entity_id=component,
    )


@router.get("/overview")
async def graph_overview(
    kb_id: Annotated[str, Query(max_length=80)],
    user: CurrentUser,
    db: DatabaseSession,
    limit: int = Query(default=2000, ge=1, le=10000),
):
    """连通块总览（当前角色可见范围）：每个连通块取度数最大实体作为代表节点。

    供图谱探索页大图谱下钻导航使用；不返回孤立实体可删统计（管理端清理概念）。
    """
    return await GraphService(db).overview(
        kb_id,
        role=_user_role(user),
        limit=limit,
        include_deletable=False,
    )

@router.get("/suggest")
async def graph_suggest(
    q: Annotated[str, Query(min_length=1, max_length=200)],
    kb_id: Annotated[str, Query(max_length=80)],
    user: CurrentUser,
    db: DatabaseSession,
    limit: int = Query(default=10, ge=1, le=20),
):
    """按名/别名实时召回当前角色可见实体（typeahead；ES 快路径 + PG 兜底）。"""
    results = await GraphService(db).suggest_entities(kb_id, q, role=_user_role(user), limit=limit)
    return {"query": q, "kb_id": kb_id, "total": len(results), "results": results}


@router.get("/full")
async def graph_full(
    kb_id: Annotated[str, Query(max_length=80)],
    user: CurrentUser,
    db: DatabaseSession,
    nodes_after: str | None = Query(default=None, max_length=80),
    edges_after: str | None = Query(default=None, max_length=200),
    node_limit: int = Query(default=2000, ge=1, le=5000),
    edge_limit: int = Query(default=4000, ge=1, le=10000),
):
    """全量图谱分页（探索页 GPU 渲染数据源）：节点/边独立 keyset 游标，循环拉取。"""
    return await GraphService(db).full_graph_page(
        kb_id,
        role=_user_role(user),
        nodes_after=nodes_after,
        edges_after=edges_after,
        node_limit=node_limit,
        edge_limit=edge_limit,
    )


@router.get("/entities/{entity_id}")
async def entity_detail(entity_id: str, user: CurrentUser, db: DatabaseSession):
    """返回实体详情与出现位置。"""
    return await GraphService(db).entity_detail(entity_id, role=_user_role(user))

@router.get("/entities/{entity_id}/neighbors")
async def entity_neighbors(
    entity_id: str,
    user: CurrentUser,
    db: DatabaseSession,
    depth: int = Query(default=1, ge=1, le=3),
    limit: int = Query(default=100, ge=1, le=10000),
    kb_id: str | None = Query(default=None, max_length=80),
):
    """返回 1-3 跳邻居子图；可指定 kb_id 限定在目标库（含其共享引用范围）。"""
    return await GraphService(db).entity_neighbors(
        entity_id,
        role=_user_role(user),
        depth=depth,
        limit=limit,
        kb_id=kb_id,
    )

@router.get("/relations/{relation_id}")
async def relation_detail(relation_id: str, user: CurrentUser, db: DatabaseSession):
    """返回三元组详情、端点实体和完整证据。"""
    return await GraphService(db).relation_detail(relation_id, role=_user_role(user))
