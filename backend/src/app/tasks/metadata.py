"""元数据标注与变更事件同步任务。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import PurePath
from typing import Any

from sqlalchemy import select

from app.db.postgres import async_session
from app.models.knowledge import (
    Document,
    DocumentProcessTask,
    KnowledgeChunk,
    KnowledgeFile,
    MetadataChangeLog,
    new_prefixed_id,
)
from app.services.indexing_service import IndexProjectionService
from app.services.llm_client import LLMAnnotationClient
from app.services.metadata_service import MetadataService
from app.tasks.celery_app import celery_app
from app.tasks.runtime import run_async as _run_async

DocumentAnnotator = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]
ChunkAnnotator = Callable[[str], Awaitable[dict[str, Any]]]
metadata_projection_service = IndexProjectionService()


async def _get_document(session, document_id: str) -> Document:
    result = await session.execute(select(Document).where(Document.document_id == document_id))
    document = result.scalar_one_or_none()
    if document is None:
        raise ValueError(f"文档不存在: {document_id}")
    if document.kb_id is None:
        raise ValueError("上传隔离区文档未归档到知识库，不允许执行元数据标注")
    return document


async def _start_task(document_id: str, step: str, celery_task_id: str | None) -> str:
    async with async_session() as session:
        await _get_document(session, document_id)
        if step == "annotate_chunks":
            latest = await session.execute(
                select(DocumentProcessTask)
                .where(
                    DocumentProcessTask.document_id == document_id,
                    DocumentProcessTask.step == "chunk_document",
                    DocumentProcessTask.status == "success",
                )
                .order_by(DocumentProcessTask.id.desc())
                .limit(1)
            )
            if latest.scalar_one_or_none() is None:
                raise ValueError("步骤 chunk_document 尚未成功完成，不能执行 annotate_chunks")
        else:
            latest = await session.execute(
                select(DocumentProcessTask)
                .where(
                    DocumentProcessTask.document_id == document_id,
                    DocumentProcessTask.step == "parse",
                    DocumentProcessTask.status == "success",
                )
                .order_by(DocumentProcessTask.id.desc())
                .limit(1)
            )
            if latest.scalar_one_or_none() is None:
                raise ValueError("步骤 parse 尚未成功完成，不能执行 annotate_document_metadata")
        task = DocumentProcessTask(
            task_id=new_prefixed_id("task"),
            document_id=document_id,
            step=step,
            status="running",
            started_at=datetime.now(UTC),
            celery_task_id=celery_task_id,
        )
        session.add(task)
        await session.commit()
        return task.task_id


async def _finish_task(task_id: str, result_status: str, error_message: str | None = None) -> None:
    async with async_session() as session:
        result = await session.execute(select(DocumentProcessTask).where(DocumentProcessTask.task_id == task_id))
        task = result.scalar_one_or_none()
        if task is not None:
            task.status = result_status
            task.error_message = error_message
            task.finished_at = datetime.now(UTC)
        await session.commit()


async def _finish_active_tasks(session, document_id: str, step: str, error_message: str) -> None:
    """把同文档同步骤仍处于 running/queued 的任务落为 failed，避免残留活跃任务阻塞重试。"""
    result = await session.execute(
        select(DocumentProcessTask)
        .where(
            DocumentProcessTask.document_id == document_id,
            DocumentProcessTask.step == step,
            DocumentProcessTask.status.in_(["running", "queued"]),
        )
    )
    now = datetime.now(UTC)
    for task in result.scalars().all():
        task.status = "failed"
        task.error_message = error_message
        task.finished_at = now
        if task.started_at is None:
            task.started_at = now
    await session.flush()


async def _record_failure(
    document_id: str,
    step: str,
    error_message: str,
    celery_task_id: str | None,
    terminal: bool = False,
) -> None:
    async with async_session() as session:
        document = await _get_document(session, document_id)
        file_result = await session.execute(select(KnowledgeFile).where(KnowledgeFile.file_id == document.file_id))
        knowledge_file = file_result.scalar_one_or_none()
        await _finish_active_tasks(session, document_id, step, error_message)
        if knowledge_file is not None:

            knowledge_file.status = "manual_review"
            knowledge_file.error_message = error_message
        session.add(
            DocumentProcessTask(
                task_id=new_prefixed_id("task"),
                document_id=document_id,
                step=step,
                status="failed",
                started_at=datetime.now(UTC),
                finished_at=datetime.now(UTC),
                celery_task_id=celery_task_id,
                error_message=error_message,
            )
        )
        await session.commit()


async def _annotate_document_metadata_from_storage(
    document_id: str,
    celery_task_id: str | None,
    annotator: DocumentAnnotator | None = None,
) -> dict[str, Any]:
    """读取解析文本并执行文档级 L2 标注。"""
    task_id = await _start_task(document_id, "annotate_document_metadata", celery_task_id)
    async with async_session() as session:
        document = await _get_document(session, document_id)
        file_result = await session.execute(select(KnowledgeFile).where(KnowledgeFile.file_id == document.file_id))
        knowledge_file = file_result.scalar_one_or_none()
        if knowledge_file is None:
            raise ValueError("文档缺少物理文件记录")
        fixed_markdown_path = document.fixed_markdown_path
    markdown = ""
    if fixed_markdown_path:
        from app.services.minio_client import object_storage

        markdown = (await object_storage.get_object(fixed_markdown_path)).decode("utf-8")
    async with async_session() as session:
        document = await _get_document(session, document_id)
        file_result = await session.execute(select(KnowledgeFile).where(KnowledgeFile.file_id == document.file_id))
        knowledge_file = file_result.scalar_one_or_none()
        if knowledge_file is None:
            raise ValueError("文档缺少物理文件记录")
        filename = knowledge_file.original_filename or knowledge_file.filename
        context = {
            "document_id": document_id,
            "title": (PurePath(filename).stem or document.title)[:512],
            "filename": filename,
            "file_type": knowledge_file.file_type,
            "markdown_excerpt": markdown[:4000],
        }
    if annotator is None:
        annotator = LLMAnnotationClient().annotate_document
    annotations = await annotator(context)
    async with async_session() as session:
        document = await _get_document(session, document_id)
        file_result = await session.execute(select(KnowledgeFile).where(KnowledgeFile.file_id == document.file_id))
        knowledge_file = file_result.scalar_one_or_none()
        if knowledge_file is None:
            raise ValueError("文档缺少物理文件记录")
        counts = await MetadataService(session).apply_document_annotations(document, knowledge_file, markdown, annotations)
        knowledge_file.error_message = None
        await _finish_task_in_session(session, task_id, "success")
        await session.commit()
    return {"document_id": document_id, "status": "annotated", **counts}


async def _annotate_chunks_from_storage(
    document_id: str,
    celery_task_id: str | None,
    annotator: ChunkAnnotator | None = None,
) -> dict[str, Any]:
    """对已分块文本执行 chunk 级语义标注。"""
    task_id = await _start_task(document_id, "annotate_chunks", celery_task_id)
    async with async_session() as session:
        result = await session.execute(
            select(KnowledgeChunk).where(KnowledgeChunk.document_id == document_id).order_by(KnowledgeChunk.chunk_index)
        )
        contents = [(chunk.chunk_id, chunk.content) for chunk in result.scalars().all()]
    if not contents:
        await _finish_task(task_id, "skipped", "没有可标注的 chunk")
        return {"document_id": document_id, "status": "skipped", "chunks": 0}
    if annotator is None:
        client = LLMAnnotationClient()
        annotator = client.annotate_chunk

    applied = queued = 0
    async with async_session() as session:
        document = await _get_document(session, document_id)
        for chunk_id, _ in contents:
            chunk_result = await session.execute(select(KnowledgeChunk).where(KnowledgeChunk.chunk_id == chunk_id))
            chunk = chunk_result.scalar_one_or_none()
            if chunk is None:
                continue
            annotations = await annotator(chunk.content)
            counts = await MetadataService(session).apply_chunk_annotations(chunk, annotations)
            applied += counts["applied"]
            queued += counts["queued"]
        file_result = await session.execute(select(KnowledgeFile).where(KnowledgeFile.file_id == document.file_id))
        knowledge_file = file_result.scalar_one_or_none()
        if knowledge_file is not None:
            knowledge_file.error_message = None
        await _finish_task_in_session(session, task_id, "success")
        await session.commit()
    return {
        "document_id": document_id,
        "status": "annotated",
        "chunks": len(contents),
        "applied": applied,
        "queued": queued,
    }


async def _finish_task_in_session(session, task_id: str, result_status: str) -> None:
    result = await session.execute(select(DocumentProcessTask).where(DocumentProcessTask.task_id == task_id))
    task = result.scalar_one_or_none()
    if task is not None:
        task.status = result_status
        task.finished_at = datetime.now(UTC)


async def _sync_metadata_changes_from_storage(
    batch_size: int = 200,
    projection_service: IndexProjectionService | None = None,
) -> dict[str, int]:
    """按事件顺序同步 Qdrant/ES，失败事件保留 failed 状态等待重试。"""
    projection = projection_service or metadata_projection_service
    async with async_session() as session:
        result = await session.execute(
            select(MetadataChangeLog)
            .where(MetadataChangeLog.sync_status.in_(["pending", "failed"]))
            .order_by(MetadataChangeLog.id)
            .limit(batch_size)
        )
        changes = list(result.scalars().all())
        synced = failed = skipped = 0
        for change in changes:
            try:
                target, document = await _resolve_change_target(session, change)
                if target is None or document is None:
                    change.sync_status = "skipped"
                    skipped += 1
                    continue
                updates = change.new_value.get("value") if isinstance(change.new_value, dict) else None
                if change.target_type == "document":
                    await projection.sync_document_metadata(document.kb_id, document, {change.field: updates})
                else:
                    await projection.sync_chunk_metadata(document.kb_id, target, {change.field: updates})
                change.sync_status = "synced"
                synced += 1
            except Exception:
                change.sync_status = "failed"
                failed += 1
        await session.commit()
    return {"synced": synced, "failed": failed, "skipped": skipped, "status": "partial" if failed else "synced"}


async def _resolve_change_target(session, change):
    document_result = await session.execute(select(Document).where(Document.document_id == change.target_id))
    if change.target_type == "document":
        document = document_result.scalar_one_or_none()
        return document, document
    chunk_result = await session.execute(select(KnowledgeChunk).where(KnowledgeChunk.chunk_id == change.target_id))
    chunk = chunk_result.scalar_one_or_none()
    if chunk is None:
        return None, None
    document_result = await session.execute(select(Document).where(Document.document_id == chunk.document_id))
    return chunk, document_result.scalar_one_or_none()


@celery_app.task(name="tasks.annotate_document_metadata", bind=True, max_retries=2)
def annotate_document_metadata(self, document_id: str):
    """显式文档级 L2 标注；不自动投递标题、清洗或分块任务。"""
    celery_task_id = getattr(self.request, "id", None)
    try:
        result = _run_async(_annotate_document_metadata_from_storage(document_id, celery_task_id))
        return result
    except Exception as exc:
        terminal = self.request.retries >= self.max_retries
        _run_async(_record_failure(document_id, "annotate_document_metadata", str(exc), celery_task_id, terminal=terminal))
        if not terminal:
            raise self.retry(exc=exc, countdown=5)
        raise


@celery_app.task(name="tasks.annotate_chunks", bind=True, max_retries=2)
def annotate_chunks(self, document_id: str):
    """chunk 级 L2 标注；低风险自动采纳，其余进入字段审核。"""
    celery_task_id = getattr(self.request, "id", None)
    try:
        return _run_async(_annotate_chunks_from_storage(document_id, celery_task_id))
    except Exception as exc:
        terminal = self.request.retries >= self.max_retries
        _run_async(_record_failure(document_id, "annotate_chunks", str(exc), celery_task_id, terminal=terminal))
        if not terminal:
            raise self.retry(exc=exc, countdown=5)
        raise


@celery_app.task(name="tasks.sync_metadata_changes", queue="light")
def sync_metadata_changes(batch_size: int = 200):
    """消费事件日志并同步外部索引投影。"""
    return _run_async(_sync_metadata_changes_from_storage(batch_size))
