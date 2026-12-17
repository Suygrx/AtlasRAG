"""阶段 10 文档管理与知识库统计服务。"""

from __future__ import annotations

import asyncio
import logging
from collections import Counter
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import case, delete, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.knowledge import (
    Document,
    DocumentProcessTask,
    EvaluationDataset,
    EvaluationRun,
    EvaluationRunItem,
    KnowledgeBase,
    KnowledgeChunk,
    KnowledgeFile,
)
from app.services.common_kb_service import CommonKnowledgeBaseService
from app.services.knowledge_service import KnowledgeService
from app.services.mineru_client import mineru_client
from app.services.minio_client import ObjectStorageError, object_storage
from app.tasks.celery_app import celery_app

MATERIAL_TYPES = [
    "archaeological_report",
    "excavation_report",
    "academic_paper",
    "monograph",
    "news",
    "exhibition",
    "other",
]
DOC_TYPES = [
    "report",
    "paper",
    "book",
    "news",
    "manual",
    "catalog",
    "other",
]
PERMISSION_LEVELS = ["public", "internal", "research_only", "admin_only"]
AUTHORITY_LEVELS = ["official", "academic", "secondary", "unofficial"]


QUEUE_ACTIVE_STATUSES = ("queued", "running")
PARSE_PIPELINE_STEPS = {
    "parse",
    "extract_headings",
    "quality_check",
    "fix_headings",
    "clean_markdown",
    "chunk_document",
    "annotate_document_metadata",
    "annotate_chunks",
}


EVALUATION_ACTIVE_STATUSES = ("queued", "running")
EVALUATION_TERMINAL_STATUSES = ("completed", "failed")

GENERATION_ACTIVE_STATUSES = ("queued", "running")
GENERATION_TERMINAL_STATUSES = ("completed", "failed")


TASK_ID_PREFIX_RUN = "run_"
TASK_ID_PREFIX_GENERATE = "gen_"

@dataclass(frozen=True)
class DocumentDownloadStream:
    """原始文件流式下载信息；iterator 在响应阶段逐块读取。"""

    iterator: AsyncIterator[bytes]
    filename: str
    content_type: str
    content_hash: str | None
    file_size: int | None


class ManagementService:
    """文档检索、下载、批量删除与知识库统计。"""

    def __init__(self, session: AsyncSession, *, knowledge_service: Any | None = None):
        self.session = session
        self.knowledge_service = knowledge_service or KnowledgeService(session)

    async def search_documents(
        self,
        *,
        kb_id: str | None = None,
        keyword: str | None = None,
        parent_id: str | None = None,
        root_only: bool = False,
        review_status: str | None = None,
        parse_status: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[Document], int]:
        stmt = (
            select(Document)
            .join(KnowledgeFile, KnowledgeFile.file_id == Document.file_id)
            .options(selectinload(Document.file))
            .order_by(KnowledgeFile.is_folder.desc(), Document.created_at.desc())
        )
        count_stmt = select(func.count()).select_from(Document).join(
            KnowledgeFile, KnowledgeFile.file_id == Document.file_id
        )
        if keyword:


            if parent_id:
                subtree_ids = await self._folder_subtree_file_ids(kb_id, parent_id)
                if not subtree_ids:
                    return [], 0
                stmt = stmt.where(KnowledgeFile.file_id.in_(subtree_ids))
                count_stmt = count_stmt.where(KnowledgeFile.file_id.in_(subtree_ids))
        elif root_only:
            stmt = stmt.where(KnowledgeFile.parent_id.is_(None))
            count_stmt = count_stmt.where(KnowledgeFile.parent_id.is_(None))
        elif parent_id:
            stmt = stmt.where(KnowledgeFile.parent_id == parent_id)
            count_stmt = count_stmt.where(KnowledgeFile.parent_id == parent_id)
        if kb_id:
            stmt = stmt.where(Document.kb_id == kb_id)
            count_stmt = count_stmt.where(Document.kb_id == kb_id)
        if review_status:
            stmt = stmt.where(Document.review_status == review_status)
            count_stmt = count_stmt.where(Document.review_status == review_status)
        if parse_status:
            stmt = stmt.where(Document.parse_status == parse_status)
            count_stmt = count_stmt.where(Document.parse_status == parse_status)
        if keyword:
            like = f"%{keyword}%"
            condition = or_(
                Document.title.ilike(like), KnowledgeFile.filename.ilike(like), Document.document_id.ilike(like)
            )
            stmt = stmt.where(condition)
            count_stmt = count_stmt.where(condition)
        total = int((await self.session.execute(count_stmt)).scalar_one())
        rows = (
            await self.session.execute(
                stmt.offset((page - 1) * page_size).limit(page_size)
            )
        ).scalars().all()
        return list(rows), total

    async def document_exists(
        self,
        *,
        document_id: str | None = None,
        title: str | None = None,
        content_hash: str | None = None,
    ) -> dict[str, Any]:
        conditions = []
        if document_id:
            conditions.append(Document.document_id == document_id)
        if title:
            conditions.append(Document.title == title)
        if content_hash:
            conditions.append(KnowledgeFile.content_hash == content_hash)
        if not conditions:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="必须提供查询条件")
        stmt = select(Document).join(KnowledgeFile, KnowledgeFile.file_id == Document.file_id).where(*conditions)
        row = (await self.session.execute(stmt)).scalar_one_or_none()
        return {"exists": row is not None, "document_id": row.document_id if row else None}

    async def document_basic(self, document_id: str) -> dict[str, Any]:
        document = await self.knowledge_service.get_document(document_id)
        chunk_document_id = self._shared_source_document_id(document, document_id)
        chunk_count = int(
            (
                await self.session.execute(
                    select(func.count()).select_from(KnowledgeChunk).where(
                        KnowledgeChunk.document_id == chunk_document_id
                    )
                )
            ).scalar_one()
        )
        parse_result = await self.knowledge_service.get_parse_result(document_id)
        return {**parse_result, "chunk_count": chunk_count}

    async def document_content(
        self, document_id: str, *, page: int = 1, page_size: int = 20
    ) -> dict[str, Any]:
        document = await self.knowledge_service.get_document(document_id)
        chunk_document_id = self._shared_source_document_id(document, document_id)
        conditions = KnowledgeChunk.document_id == chunk_document_id

        total = (
            await self.session.execute(select(func.count()).select_from(KnowledgeChunk).where(conditions))
        ).scalar_one()
        rows = (
            (
                await self.session.execute(
                    select(KnowledgeChunk)
                    .where(conditions)
                    .order_by(KnowledgeChunk.chunk_index)
                    .limit(page_size)
                    .offset((page - 1) * page_size)
                )
            )
            .scalars()
            .all()
        )
        return {
            "document_id": document_id,
            "title": document.title,
            "chunks": [
                {
                    "chunk_id": row.chunk_id,
                    "chunk_index": row.chunk_index,
                    "content": row.content,
                    "retrieval_context": row.retrieval_context,
                    "chunk_strategy": (row.metadata_provenance or {}).get("chunk_strategy"),
                    "title_path": row.title_path or [],
                    "page_start": row.page_start,
                    "page_end": row.page_end,
                    "source_file": row.source_file,
                    "review_status": row.review_status,
                }
                for row in rows
            ],
            "total": total,
            "page": page,
            "page_size": page_size,
        }

    @staticmethod
    def _shared_source_document_id(document: Document, default_document_id: str) -> str:
        """共享式引用不复制分块；管理端读取时直连源文档。"""
        if getattr(document, "is_shared_ref", False) and document.source_document_id:
            return document.source_document_id
        return getattr(document, "document_id", default_document_id) or default_document_id

    async def download_document(self, document_id: str) -> tuple[bytes, str, str, str | None]:
        document = await self.knowledge_service.get_document(document_id)
        file = getattr(document, "file", None)
        if file is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="文件不存在")
        filename = file.original_filename or file.filename or document_id
        content_type = "application/octet-stream"
        content_hash = getattr(file, "content_hash", None)
        minio_url = file.minio_url
        file_path = file.path

        await self.session.commit()
        if minio_url and minio_url.startswith("minio://"):
            content = await object_storage.get_object(minio_url)
        elif file_path:
            path = Path(file_path)
            if not path.is_file():
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="文件不存在")
            content = path.read_bytes()
        else:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="缺少可下载文件")
        return content, filename, content_type, content_hash

    async def download_document_stream(self, document_id: str) -> DocumentDownloadStream:
        """以流式方式输出原始文件，避免大文件预览/下载占用双份完整内存。"""
        document = await self.knowledge_service.get_document(document_id)
        file = getattr(document, "file", None)
        if file is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="文件不存在")

        filename = file.original_filename or file.filename or document_id
        content_type = "application/octet-stream"
        content_hash = getattr(file, "content_hash", None)
        minio_url = file.minio_url
        file_path = file.path

        await self.session.commit()

        if minio_url and minio_url.startswith("minio://"):
            try:
                file_size = await object_storage.object_size(minio_url)
                iterator = object_storage.iter_object(minio_url)
            except ObjectStorageError as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="原始文件暂时无法读取",
                ) from exc
            return DocumentDownloadStream(iterator, filename, content_type, content_hash, file_size)

        if file_path:
            path = Path(file_path)
            try:
                stat_result = await asyncio.to_thread(path.stat)
                file_size = stat_result.st_size
            except FileNotFoundError as exc:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="文件不存在") from exc
            except OSError as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="原始文件暂时无法读取",
                ) from exc

            async def read_local_file() -> AsyncIterator[bytes]:
                handle = await asyncio.to_thread(path.open, "rb")
                try:
                    while True:
                        chunk = await asyncio.to_thread(handle.read, 512 * 1024)
                        if not chunk:
                            break
                        yield chunk
                finally:
                    await asyncio.to_thread(handle.close)

            return DocumentDownloadStream(
                read_local_file(), filename, content_type, content_hash, file_size
            )

        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="缺少可下载文件")

    async def delete_documents(self, document_ids: list[str]) -> dict[str, Any]:
        deleted = 0
        service = self.knowledge_service
        common_service = CommonKnowledgeBaseService(self.session)
        for document_id in document_ids:
            document = await service.get_document(document_id)
            if document.is_imported or (document.file is not None and document.file.is_readonly):
                await common_service.remove_imported_file(document.kb_id, document.file_id)
            else:
                await service.delete_document(document_id)
            deleted += 1
        return {"deleted": deleted}

    async def pending_documents(
        self,
        *,
        kb_id: str | None = None,
        kind: str = "parse",
        page: int = 1,
        page_size: int = 50,
        parent_id: str | None = None,
    ) -> tuple[list[Document], int]:
        stmt = (
            select(Document)
            .join(KnowledgeFile, KnowledgeFile.file_id == Document.file_id)
            .options(selectinload(Document.file))
            .where(
                KnowledgeFile.is_folder.is_(False),
                Document.is_imported.is_(False),
                KnowledgeFile.is_readonly.is_(False),
            )
            .order_by(Document.created_at)
        )
        count_stmt = (
            select(func.count())
            .select_from(Document)
            .join(KnowledgeFile, KnowledgeFile.file_id == Document.file_id)
            .where(
                KnowledgeFile.is_folder.is_(False),
                Document.is_imported.is_(False),
                KnowledgeFile.is_readonly.is_(False),
            )
        )
        if kb_id:
            stmt = stmt.where(Document.kb_id == kb_id)
            count_stmt = count_stmt.where(Document.kb_id == kb_id)
        if parent_id:
            file_ids = await self._folder_subtree_file_ids(kb_id, parent_id)
            stmt = stmt.where(KnowledgeFile.file_id.in_(file_ids))
            count_stmt = count_stmt.where(KnowledgeFile.file_id.in_(file_ids))
        if kind == "parse":
            stmt = stmt.where(Document.kb_id.is_not(None), Document.parse_status == "pending")
            count_stmt = count_stmt.where(Document.kb_id.is_not(None), Document.parse_status == "pending")
        else:
            stmt = stmt.where(
                Document.kb_id.is_not(None),
                Document.review_status == "approved",
                Document.parse_status.in_(["parsed", "indexed"]),
                Document.parse_status != "indexed",
            )
            count_stmt = count_stmt.where(
                Document.kb_id.is_not(None),
                Document.review_status == "approved",
                Document.parse_status.in_(["parsed", "indexed"]),
                Document.parse_status != "indexed",
            )
        total = int((await self.session.execute(count_stmt)).scalar_one())
        rows = (
            await self.session.execute(stmt.offset((page - 1) * page_size).limit(page_size))
        ).scalars().all()
        return list(rows), total

    async def _folder_subtree_file_ids(self, kb_id: str | None, parent_id: str) -> set[str]:
        """返回当前文件夹及所有子孙文件夹/文件的 file_id。"""
        result = await self.session.execute(
            select(KnowledgeFile.file_id, KnowledgeFile.parent_id).where(KnowledgeFile.kb_id == kb_id)
        )
        children: dict[str | None, list[str]] = {}
        for file_id, parent in result.all():
            children.setdefault(parent, []).append(file_id)
        if parent_id not in children and parent_id not in {
            file_id
            for child_ids in children.values()
            for file_id in child_ids
        }:
            return set()
        ids: set[str] = set()
        queue = [parent_id]
        while queue:
            current = queue.pop()
            if current in ids:
                continue
            ids.add(current)
            queue.extend(children.get(current, []))
        return ids

    async def _index_rebuild_documents(
        self, *, kb_id: str | None = None, parent_id: str | None = None
    ) -> list[Document]:
        """返回当前范围内可参与“全部重新入库”的完整文档集合。

        与 pending_documents(kind="index") 不同，这里必须包含 indexed 文档；
        批量入库语义是按本次配置重建当前范围，而不是只补齐尚未入库的文档。
        """
        conditions = [
            Document.kb_id.is_not(None),
            Document.review_status == "approved",
            Document.parse_status.in_(["parsed", "indexed"]),
            KnowledgeFile.is_folder.is_(False),
            Document.is_imported.is_(False),
            KnowledgeFile.is_readonly.is_(False),
        ]
        if kb_id:
            conditions.append(Document.kb_id == kb_id)
        if parent_id:
            file_ids = await self._folder_subtree_file_ids(kb_id, parent_id)
            conditions.append(KnowledgeFile.file_id.in_(file_ids))

        result = await self.session.execute(
            select(Document)
            .join(KnowledgeFile, KnowledgeFile.file_id == Document.file_id)
            .options(selectinload(Document.file))
            .where(*conditions)
            .order_by(Document.created_at)
        )
        return list(result.scalars().all())

    async def _ensure_documents_idle(self, documents: list[Document]) -> None:
        """清理前检查选中文档不存在排队/执行中的任一流水线任务。"""
        document_ids = [document.document_id for document in documents]
        if not document_ids:
            return
        active_tasks = (
            await self.session.execute(
                select(DocumentProcessTask.document_id, DocumentProcessTask.step)
                .where(
                    DocumentProcessTask.document_id.in_(document_ids),
                    DocumentProcessTask.status.in_(QUEUE_ACTIVE_STATUSES),
                )
                .order_by(DocumentProcessTask.sort_order)
                .limit(1)
            )
        ).first()
        if active_tasks is None:
            return
        active_document_id, active_step = active_tasks
        active_document = next(
            (document for document in documents if document.document_id == active_document_id),
            None,
        )
        label = (active_document.title or active_document_id) if active_document is not None else active_document_id
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"文献「{label}」存在排队/执行中的 {active_step} 任务，请先等待完成或清空队列后再重新入库",
        )

    async def dispatch_pending_parse(self, *, kb_id: str | None = None, parent_id: str | None = None) -> dict[str, Any]:
        documents, total = await self.pending_documents(
            kb_id=kb_id, kind="parse", page_size=1000, parent_id=parent_id
        )
        tasks = []
        service = self.knowledge_service
        for document in documents:
            file = getattr(document, "file", None)
            file_path = getattr(file, "minio_url", None) or getattr(file, "path", None) if file else None
            if not file_path:
                continue
            tasks.append(await service.start_parse_document(document.document_id, file_path))
        return {"total": total, "dispatched": len(tasks), "tasks": tasks}

    async def dispatch_pending_index(
        self, *, kb_id: str | None = None, params: dict | None = None, parent_id: str | None = None
    ) -> dict[str, Any]:
        documents = await self._index_rebuild_documents(kb_id=kb_id, parent_id=parent_id)
        await self._ensure_documents_idle(documents)





        try:
            for document in documents:
                await self.knowledge_service.reset_document_index(document)
            await self.session.commit()
        except HTTPException:
            raise
        except Exception as exc:
            await self.session.rollback()
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    "清空旧入库数据失败，请确认 Qdrant / Elasticsearch / Neo4j 服务"
                    f"可用且索引未处于只读状态后重试: {exc}"
                ),
            ) from exc

        tasks = []
        service = self.knowledge_service


        try:
            for document in documents:
                tasks.append(await service.start_build_document_index(document.document_id, params))
        except HTTPException:
            raise
        except Exception as exc:
            await self.session.rollback()
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"任务队列暂不可用，部分文献已清空旧数据但尚未重新入库，请恢复任务队列后重试: {exc}",
            ) from exc
        return {
            "total": len(documents),
            "dispatched": len(tasks),
            "reset_documents": len(documents),
            "rebuild": True,
            "tasks": tasks,
        }

    async def stats(self, kb_id: str | None = None) -> dict[str, Any]:
        async def count_documents(extra=None):
            stmt = select(func.count()).select_from(Document)
            if kb_id:
                stmt = stmt.where(Document.kb_id == kb_id)
            if extra:
                stmt = stmt.where(*extra)
            return int((await self.session.execute(stmt)).scalar_one())

        async def count_chunks(extra=None):
            stmt = select(func.count()).select_from(KnowledgeChunk)
            if kb_id:
                stmt = stmt.where(KnowledgeChunk.kb_id == kb_id)
            if extra:
                stmt = stmt.where(*extra)
            return int((await self.session.execute(stmt)).scalar_one())

        kb_count = int(
            (
                await self.session.execute(
                    select(func.count()).select_from(KnowledgeBase).where(
                        KnowledgeBase.kb_id == kb_id if kb_id else True
                    )
                )
            ).scalar_one()
        )
        file_count = int(
            (
                await self.session.execute(
                    select(func.count()).select_from(KnowledgeFile).where(
                        KnowledgeFile.kb_id == kb_id if kb_id else True
                    )
                )
            ).scalar_one()
        )
        task_count = int(
            (
                await self.session.execute(
                    select(func.count()).select_from(DocumentProcessTask).where(
                        DocumentProcessTask.document_id != "" if kb_id else True
                    )
                )
            ).scalar_one()
        )
        return {
            "knowledge_bases": kb_count,
            "files": file_count,
            "documents": {
                "total": await count_documents(),
                "approved": await count_documents([Document.review_status == "approved"]),
                "pending_review": await count_documents([Document.review_status == "pending"]),
                "parsed": await count_documents([Document.parse_status.in_(["parsed", "indexed"])]),
            },
            "chunks": {
                "total": await count_chunks(),
                "approved": await count_chunks([KnowledgeChunk.review_status == "approved"]),
                "rag_enabled": await count_chunks([KnowledgeChunk.rag_enabled.is_(True)]),
            },
            "tasks": task_count,
        }





    async def list_platform_tasks(
        self, *, status: str | None = None, page: int = 1, page_size: int = 50
    ) -> dict[str, Any]:
        """分页列出平台任务：文档处理（解析/入库/图谱等）+ RAG 评估任务。

        统一包含 document（解析/入库/图谱等）与 evaluation（运行/题生成）
        两类任务，按“进行中/排队中靠前，历史任务按提交时间倒序”
        排序。前端必须分页拉取，避免一次性渲染全部历史任务导致页面卡顿。
        """
        document_status_counts = await self._document_task_status_counts()
        document_rows = await self._list_document_task_rows(
            status=status,

            row_limit=max(1, page * page_size),
        )
        evaluation_rows = await self._list_evaluation_task_rows()
        rows = document_rows + evaluation_rows
        evaluation_status_counts = Counter(row["status"] for row in evaluation_rows)
        status_counts_counter = Counter(document_status_counts)
        status_counts_counter.update(evaluation_status_counts)
        status_counts = {
            "all": sum(status_counts_counter.values()),
            "active": status_counts_counter["queued"] + status_counts_counter["running"],
            "success": status_counts_counter["success"],
            "completed": status_counts_counter["completed"],
            "failed": status_counts_counter["failed"],
            "skipped": status_counts_counter["skipped"],
        }


        def _sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
            active = row["status"] in QUEUE_ACTIVE_STATUSES or row["status"] in EVALUATION_ACTIVE_STATUSES
            return (
                0 if active else 1,

                0 if active and row["task_kind"] == "document" else 1,
                row["sort_order"] if active and row["task_kind"] == "document" else 0,

                _as_timestamp(row["created_at"]) if active else -_as_timestamp(row["created_at"]),
            )

        rows.sort(key=_sort_key)
        if status == "active":
            rows = [row for row in rows if row["status"] in {"queued", "running"}]
        elif status:
            rows = [row for row in rows if row["status"] == status]
        if status == "active":
            total = status_counts["active"]
        elif status is None:
            total = status_counts["all"]
        else:
            total = status_counts.get(status, 0)
        start = (page - 1) * page_size
        tasks = rows[start : start + page_size]
        return {
            "tasks": tasks,
            "total": total,
            "running_count": document_status_counts["running"],
            "evaluation_running_count": evaluation_status_counts["running"],
            "status_counts": status_counts,
            "page": page,
            "page_size": page_size,
        }

    async def _document_task_status_counts(self) -> Counter[str]:
        rows = (
            await self.session.execute(
                select(DocumentProcessTask.status, func.count())
                .group_by(DocumentProcessTask.status)
            )
        ).all()
        return Counter({status: int(count or 0) for status, count in rows})

    async def _list_document_task_rows(
        self,
        *,
        status: str | None = None,
        row_limit: int,
    ) -> list[dict[str, Any]]:
        """按当前视图限量查询文档任务，避免轮询接口读取全部历史。"""
        active = DocumentProcessTask.status.in_(QUEUE_ACTIVE_STATUSES)
        stmt = (
            select(
                DocumentProcessTask,
                Document.title,
                KnowledgeFile.filename,
            )
            .outerjoin(Document, Document.document_id == DocumentProcessTask.document_id)
            .outerjoin(KnowledgeFile, KnowledgeFile.file_id == Document.file_id)
            .order_by(
                case((active, 0), else_=1),
                case((active, DocumentProcessTask.sort_order), else_=0).asc(),
                case((active, DocumentProcessTask.id), else_=0).asc(),
                DocumentProcessTask.created_at.desc(),
            )
        )
        if status == "active":
            stmt = stmt.where(active)
        elif status in {"queued", "running", "success", "completed", "failed", "skipped"}:
            stmt = stmt.where(DocumentProcessTask.status == status)
        stmt = stmt.limit(row_limit)
        rows = (await self.session.execute(stmt)).all()
        tasks = []
        for task, title, filename in rows:
            tasks.append(
                {
                    "task_id": task.task_id,
                    "task_kind": "document",
                    "document_id": task.document_id,
                    "document_title": title or filename or task.document_id,
                    "task_type": task.step,
                    "status": task.status,
                    "created_by": task.created_by,
                    "created_at": task.created_at,
                    "sort_order": task.sort_order,
                    "started_at": task.started_at,
                    "finished_at": task.finished_at,

                    "error_message": _short_error(task.error_message),
                    "warning_message": _short_error(task.warning_message),
                    "celery_task_id": task.celery_task_id,
                }
            )
        return tasks

    async def _list_evaluation_task_rows(self) -> list[dict[str, Any]]:
        """查询评估任务（评估运行 + 题生成）并转换为统一任务行（不限定条数）。"""
        runs = (
            (
                await self.session.execute(
                    select(EvaluationRun).order_by(EvaluationRun.created_at.desc())
                )
            )
            .scalars()
            .all()
        )
        run_rows: list[dict[str, Any]] = []
        for run in runs:

            run_rows.append(
                {
                    "task_id": run.run_id,
                    "task_kind": "evaluation_run",
                    "document_id": None,
                    "document_title": run.name or run.run_id,
                    "task_type": _evaluation_run_task_type(run),
                    "status": _normalize_evaluation_status(run.status),
                    "created_by": run.created_by,
                    "created_at": run.created_at,
                    "sort_order": 0,
                    "started_at": run.started_at,
                    "finished_at": run.completed_at,
                    "error_message": _short_error(run.error_message),
                    "celery_task_id": run.celery_task_id,
                    "evaluation": {"run_id": run.run_id, "dataset_id": run.dataset_id},
                }
            )

        datasets = (
            (
                await self.session.execute(
                    select(EvaluationDataset).order_by(EvaluationDataset.created_at.desc())
                )
            )
            .scalars()
            .all()
        )
        generation_rows: list[dict[str, Any]] = []
        for dataset in datasets:
            metadata = dict(dataset.build_metadata or {})
            gen_status = metadata.get("status")
            if gen_status not in EVALUATION_ACTIVE_STATUSES and gen_status not in GENERATION_TERMINAL_STATUSES:
                continue
            generation_rows.append(
                {
                    "task_id": f"{TASK_ID_PREFIX_GENERATE}{dataset.dataset_id}",
                    "task_kind": "evaluation_generate",
                    "document_id": None,
                    "document_title": f"{dataset.name or dataset.dataset_id} · 题生成",
                    "task_type": "generate_benchmark_dataset",
                    "status": _normalize_evaluation_status(gen_status),
                    "created_by": dataset.created_by,
                    "created_at": dataset.created_at,
                    "sort_order": 0,
                    "started_at": None,
                    "finished_at": None,
                    "error_message": _short_error(metadata.get("last_error") or metadata.get("error_message")),
                    "celery_task_id": metadata.get("celery_task_id"),
                    "evaluation": {"dataset_id": dataset.dataset_id, "kb_id": dataset.kb_id},
                }
            )
        return run_rows + generation_rows

    async def delete_platform_task(
        self, task_id: str, operator_id: str | None = None
    ) -> dict[str, Any]:
        """删除任务（支持文档处理与评估任务）。

        - 文档排队任务：取消 Celery 投递并删除排队行，同时回滚文档状态。
        - 文档执行中任务：终止 Celery 执行，标记为失败，同时回滚文档状态。
        - 文档历史任务：直接删除记录。
        - 评估运行任务：取消/终止 Celery 执行并删除运行及其子项。
        - 评估题生成任务：取消/终止 Celery 执行并把状态标记为失败。
        """
        if task_id.startswith(TASK_ID_PREFIX_RUN):
            return await self._delete_evaluation_run(task_id)
        if task_id.startswith(TASK_ID_PREFIX_GENERATE):
            return await self._delete_generation_task(task_id)
        return await self._delete_document_task(task_id)

    async def _delete_document_task(self, task_id: str) -> dict[str, Any]:
        task = (
            await self.session.execute(
                select(DocumentProcessTask).where(DocumentProcessTask.task_id == task_id)
            )
        ).scalar_one_or_none()
        if task is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="任务不存在")

        task_step = task.step
        result_status = None
        rollback_status = None
        if task.status == "running":

            if task.celery_task_id:
                try:
                    celery_app.control.revoke(task.celery_task_id, terminate=True)
                except Exception:
                    pass


            if task.step == "parse":
                mineru_task_id = (task.dispatch_kwargs or {}).get("mineru_task_id")
                if mineru_task_id:
                    try:
                        await mineru_client.cancel_task(mineru_task_id)
                    except Exception:
                        logging.getLogger(__name__).warning(
                            "MinerU 任务取消失败（可稍后清理） task_id=%s mineru_task_id=%s",
                            task.task_id,
                            mineru_task_id,
                        )
            rollback_status = await self._rollback_task_document(
                task, error_message="任务已被删除，事务回滚"
            )
            task.status = "failed"
            task.error_message = "任务已被删除，事务回滚"
            task.finished_at = datetime.now(UTC)
            if task.started_at is None:
                task.started_at = task.finished_at
            result_status = "failed"
        elif task.status == "queued":

            if task.celery_task_id:
                try:
                    celery_app.control.revoke(task.celery_task_id, terminate=False)
                except Exception:
                    pass
            rollback_status = await self._rollback_task_document(
                task, error_message="任务已删除，事务回滚"
            )
            await self.session.delete(task)
        else:
            await self.session.delete(task)

        await self._renumber_active_tasks()
        await self.session.commit()
        return {
            "deleted": task_id,
            "rollback_status": rollback_status,
            "task_type": task_step,
            "task_status": result_status,
        }

    async def _delete_evaluation_run(self, run_id: str) -> dict[str, Any]:
        """删除评估运行：取消/终止 Celery 执行后删除运行及其子项。"""
        run = (
            await self.session.execute(select(EvaluationRun).where(EvaluationRun.run_id == run_id))
        ).scalar_one_or_none()
        if run is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="评估运行任务不存在")
        result_status = None
        if run.status in EVALUATION_ACTIVE_STATUSES and run.celery_task_id:
            try:
                celery_app.control.revoke(
                    run.celery_task_id,
                    terminate=run.status == "running",
                )
            except Exception:
                pass
            result_status = "failed"
        task_type = _evaluation_run_task_type(run)
        await self.session.execute(
            delete(EvaluationRunItem).where(EvaluationRunItem.run_id == run.run_id)
        )
        await self.session.delete(run)
        await self.session.commit()
        return {
            "deleted": run_id,
            "rollback_status": None,
            "task_type": task_type,
            "task_status": result_status,
        }

    async def _delete_generation_task(self, task_id: str) -> dict[str, Any]:
        """删除评估题生成任务：取消/终止 Celery 执行并把状态标记为失败。"""
        dataset_id = task_id[len(TASK_ID_PREFIX_GENERATE):]
        dataset = (
            await self.session.execute(
                select(EvaluationDataset).where(EvaluationDataset.dataset_id == dataset_id)
            )
        ).scalar_one_or_none()
        if dataset is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="评估题生成任务不存在")
        metadata = dict(dataset.build_metadata or {})
        result_status = None
        if metadata.get("status") in GENERATION_ACTIVE_STATUSES and metadata.get("celery_task_id"):
            try:
                celery_app.control.revoke(
                    metadata["celery_task_id"],
                    terminate=metadata.get("status") == "running",
                )
            except Exception:
                pass
            result_status = "failed"
        metadata["status"] = "failed"
        metadata["last_error"] = "评估题生成任务已被删除"
        dataset.build_metadata = metadata
        await self.session.commit()
        return {
            "deleted": task_id,
            "rollback_status": None,
            "task_type": "generate_benchmark_dataset",
            "task_status": result_status,
        }

    async def _rollback_task_document(
        self, task: DocumentProcessTask, *, error_message: str
    ) -> str | None:
        """删除/取消任务后回滚文档与文件状态：解析类回滚为解析失败，入库回滚为入库失败。"""
        document = (
            await self.session.execute(
                select(Document).where(Document.document_id == task.document_id)
            )
        ).scalar_one_or_none()
        knowledge_file = None
        if document is not None:
            knowledge_file = (
                await self.session.execute(
                    select(KnowledgeFile).where(KnowledgeFile.file_id == document.file_id)
                )
            ).scalar_one_or_none()
        if task.step in PARSE_PIPELINE_STEPS:
            if document is not None:
                document.parse_status = "failed"
            if knowledge_file is not None:
                knowledge_file.status = "error_parsing"
                knowledge_file.error_message = error_message
            return "parse_failed"
        if task.step == "index":
            if document is not None and document.parse_status == "indexed":
                document.parse_status = "parsed"
            if knowledge_file is not None:
                knowledge_file.status = "error_indexing"
                knowledge_file.error_message = error_message
            return "index_failed"
        if task.step == "graph_extract":

            await self.session.execute(
                update(KnowledgeChunk)
                .where(
                    KnowledgeChunk.document_id == task.document_id,
                    KnowledgeChunk.review_status == "approved",
                    KnowledgeChunk.kg_enabled.is_(True),
                    KnowledgeChunk.archived.is_(False),
                    KnowledgeChunk.graph_structure_indexed.is_(False),
                )
                .values(extraction_result={"status": "failed", "last_error": error_message, "attempt_count": 1}),
            )
            return "graph_failed"

    async def _renumber_active_tasks(self) -> None:
        """删除任务后重排剩余进行中/排队任务的顺序，保持队列连续。"""
        active = (
            (
                await self.session.execute(
                    select(DocumentProcessTask)
                    .where(DocumentProcessTask.status.in_(QUEUE_ACTIVE_STATUSES))
                    .order_by(DocumentProcessTask.sort_order.asc(), DocumentProcessTask.id.asc())
                )
            )
            .scalars()
            .all()
        )
        for index, task in enumerate(active):
            task.sort_order = index + 1
def _short_error(message: str | None, limit: int = 300) -> str | None:
    """截断任务错误信息，仅用于列表展示。"""
    if not message:
        return message
    message = message.strip()
    if len(message) <= limit:
        return message
    return message[:limit] + "…（已截断）"

def _normalize_evaluation_status(status: str | None) -> str:
    """把评估任务状态归一为四状态：queued/running/completed/failed。"""
    if status in {"queued", "running", "completed", "failed"}:
        return status
    if status in {"pending", "ready", "empty"}:
        return "queued"
    return status or "queued"

def _evaluation_run_task_type(run: EvaluationRun) -> str:
    """评估运行任务类型：检索/答案生成与 ragas 指标计算已并为单一任务。"""
    return "run_evaluation"

def _as_timestamp(value: Any) -> float:
    """排序用的时间戳；缺失值排到最前（保持活动任务在前）。"""
    if value is None:
        return 0.0
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        return value.timestamp()
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except (TypeError, ValueError):
        return 0.0
