from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.postgres import get_db
from app.repositories.knowledge import KnowledgeBaseRepository
from app.services.knowledge_service import KnowledgeService

router = APIRouter(prefix="/internal", tags=["内部接口"])
DatabaseSession = Annotated[AsyncSession, Depends(get_db)]


@router.post("/index/rebuild")
async def rebuild_index(db: DatabaseSession, kb_id: str | None = None):
    """批量重新投递已审核文档的索引构建任务。"""
    from app.tasks.knowledge import build_document_index

    documents = await KnowledgeBaseRepository(db).list_documents_for_index_rebuild(kb_id)
    dispatched = []
    for document in documents:
        task = build_document_index.delay(document_id=document.document_id)
        dispatched.append({"document_id": document.document_id, "celery_task_id": task.id})
    return {"kb_id": kb_id, "status": "queued", "document_count": len(dispatched), "tasks": dispatched}


@router.post("/index/sync")
async def sync_index(document_id: str, db: DatabaseSession):
    """按文档幂等同步 Qdrant 与 ES 投影。"""
    service = KnowledgeService(db)
    document = await service.get_document(document_id)
    if document.kb_id is None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="文档尚未归档到知识库")
    if document.review_status != "approved":
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="文档尚未审核通过")
    if document.parse_status not in {"parsed", "indexed"}:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="文档尚未解析完成")
    from app.tasks.knowledge import build_document_index

    task = build_document_index.delay(document_id=document_id)
    return {
        "document_id": document_id,
        "status": "queued",
        "kb_id": document.kb_id if document else None,
        "review_status": document.review_status if document else None,
        "celery_task_id": task.id,
    }


@router.post("/graph/sync")
async def sync_graph(document_id: str, db: DatabaseSession):
    service = KnowledgeService(db)
    document = await service.get_document(document_id)
    if document.kb_id is None:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="文档尚未归档到知识库")
    if document.review_status != "approved":
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="文档尚未审核通过")
    if document.parse_status not in {"parsed", "indexed"}:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="文档尚未解析完成")
    from app.tasks.graph import graph_vector_index

    task = graph_vector_index.delay(document_id=document_id)
    return {
        "document_id": document_id,
        "status": "queued",
        "kb_id": document.kb_id,
        "review_status": document.review_status,
        "celery_task_id": task.id,
    }


@router.post("/agent/test")
async def test_agent(message: str, role: str = "visitor"):
    from app.agent.chain import run_agent

    return await run_agent(message, None, role)


@router.get("/agent/tools")
async def list_tools():
    from app.agent.tools import document_search, graph_query, image_search

    tools = [document_search, graph_query, image_search]
    return {"tools": [{"name": t.name, "description": t.description} for t in tools]}
