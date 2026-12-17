"""知识图谱投影与向量索引异步任务。"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import select

from app.db.postgres import async_session
from app.models.knowledge import Document, DocumentProcessTask
from app.services.common_kb_service import notify_common_kb_change
from app.services.graph_index_service import GraphVectorIndexService
from app.tasks.celery_app import celery_app
from app.tasks.runtime import run_async as _run_async


@celery_app.task(name="tasks.graph_vector_index", bind=True, max_retries=5)
def graph_vector_index(
    self,
    *,
    kb_id: str | None = None,
    document_id: str | None = None,
    rebuild: bool = False,
):
    """按租约消费 approved 图谱项；失败保留 failed 状态和重试时间。"""
    celery_task_id = getattr(self.request, "id", None)
    try:
        return _run_async(_graph_vector_index(kb_id, document_id, rebuild, celery_task_id))
    except Exception as exc:
        raise self.retry(exc=exc, countdown=30) from exc


async def _claim_graph_vector_task(session, celery_task_id: str | None):
    """把服务层落库的 queued 向量索引任务推进为 running（无行时兼容历史直投）。"""
    if not celery_task_id:
        return None
    task_row = (
        await session.execute(
            select(DocumentProcessTask)
            .where(
                DocumentProcessTask.step == "graph_vector_index",
                DocumentProcessTask.celery_task_id == celery_task_id,
                DocumentProcessTask.status.in_(["queued", "running", "failed"]),
            )
            .order_by(DocumentProcessTask.id.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if task_row is None:
        return None
    task_row.status = "running"
    task_row.started_at = datetime.now(UTC)
    task_row.error_message = None
    return task_row


async def _graph_vector_index(
    kb_id: str | None,
    document_id: str | None,
    rebuild: bool,
    celery_task_id: str | None,
) -> dict[str, int]:
    async with async_session() as session:
        task_row = await _claim_graph_vector_task(session, celery_task_id)
        try:
            result = await GraphVectorIndexService(session).run(
                kb_id=kb_id,
                document_id=document_id,
                rebuild=rebuild,
            )
            if task_row is not None:
                task_row.status = "success"
                task_row.finished_at = datetime.now(UTC)
                task_row.error_message = None
            await session.commit()
            await _notify_vector_index_changes(session, kb_id, document_id)
            return result
        except Exception as exc:
            if task_row is not None:
                task_row.status = "failed"
                task_row.finished_at = datetime.now(UTC)
                task_row.error_message = str(exc)[:500]
            await session.commit()
            await _notify_vector_index_changes(session, kb_id, document_id)
            raise
async def _notify_vector_index_changes(session, kb_id: str | None, document_id: str | None) -> None:
    """图谱向量索引成功后，通知常用知识库源文件，异步同步所有引用库（最终一致性）。"""
    stmt = select(Document)
    if document_id is not None:
        stmt = stmt.where(Document.document_id == document_id)
    elif kb_id is not None:
        stmt = stmt.where(Document.kb_id == kb_id)
    else:
        return
    docs = (await session.execute(stmt)).scalars().all()
    for doc in docs:
        await notify_common_kb_change(doc.kb_id, doc.file_id, "vector_index", session=session)
