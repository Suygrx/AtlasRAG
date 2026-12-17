"""知识库相关 Repository。"""

from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.knowledge import (
    Document,
    DocumentPage,
    DocumentProcessTask,
    DocumentTable,
    HeadingSchema,
    KnowledgeBase,
    KnowledgeChunk,
    KnowledgeChunkContext,
    KnowledgeFile,
    KnowledgeImage,
    MarkdownOutput,
    ReviewTask,
    new_prefixed_id,
)


class KnowledgeBaseRepository:
    """封装 knowledge_bases、knowledge_files、documents 与任务表访问。"""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def list_all(self) -> list[KnowledgeBase]:
        """返回全部知识库：系统知识库置顶，其余按创建时间倒序。"""
        result = await self.session.execute(
            select(KnowledgeBase).order_by(KnowledgeBase.is_system.desc(), KnowledgeBase.created_at.desc())
        )
        return list(result.scalars().all())

    async def get_by_kb_id(self, kb_id: str) -> KnowledgeBase | None:
        """按 kb_id 查询知识库。"""
        result = await self.session.execute(select(KnowledgeBase).where(KnowledgeBase.kb_id == kb_id))
        return result.scalar_one_or_none()

    async def create(self, *, name: str, created_by: str | None, defaults: dict) -> KnowledgeBase:
        """创建知识库配置记录。"""
        kb = KnowledgeBase(kb_id=new_prefixed_id("kb"), name=name, created_by=created_by, **defaults)
        self.session.add(kb)
        await self.session.flush()
        await self.session.refresh(kb)
        return kb

    async def delete(self, kb: KnowledgeBase) -> None:
        """删除知识库及其级联资源。"""
        await self.session.delete(kb)

    async def delete_document(self, document: Document) -> None:
        """删除文献及其级联业务记录。"""
        await self.session.delete(document)

    async def delete_file(self, knowledge_file: KnowledgeFile) -> None:
        """删除物理文件登记记录。"""
        await self.session.delete(knowledge_file)

    async def delete_chunks_for_document(self, document_id: str) -> int:
        """删除文档对应的旧 chunk。"""
        result = await self.session.execute(delete(KnowledgeChunk).where(KnowledgeChunk.document_id == document_id))
        await self.session.execute(delete(KnowledgeChunkContext).where(KnowledgeChunkContext.document_id == document_id))
        return int(result.rowcount or 0)

    async def add_chunks(self, chunks: list[KnowledgeChunk]) -> list[KnowledgeChunk]:
        """批量登记分块结果。"""
        self.session.add_all(chunks)
        await self.session.flush()
        for chunk in chunks:
            await self.session.refresh(chunk)
        return chunks

    async def get_document(self, document_id: str) -> Document | None:
        """按 document_id 查询文档元数据，并预加载关联文件。"""
        result = await self.session.execute(
            select(Document).options(selectinload(Document.file)).where(Document.document_id == document_id)
        )
        return result.scalar_one_or_none()

    async def get_document_by_file_id(self, file_id: str) -> Document | None:
        """按 file_id 查询文档元数据，并预加载关联文件。"""
        result = await self.session.execute(select(Document).options(selectinload(Document.file)).where(Document.file_id == file_id))
        return result.scalar_one_or_none()

    async def list_documents(
        self,
        *,
        kb_id: str | None = None,
        review_status: str | None = None,
        parse_status: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[Document], int]:
        """分页查询文档与总数。"""
        stmt = select(Document).options(selectinload(Document.file)).order_by(Document.created_at.desc())
        count_stmt = select(func.count()).select_from(Document)
        if kb_id is not None:
            stmt = stmt.where(Document.kb_id == kb_id)
            count_stmt = count_stmt.where(Document.kb_id == kb_id)
        if review_status is not None:
            stmt = stmt.where(Document.review_status == review_status)
            count_stmt = count_stmt.where(Document.review_status == review_status)
        if parse_status is not None:
            stmt = stmt.where(Document.parse_status == parse_status)
            count_stmt = count_stmt.where(Document.parse_status == parse_status)
        stmt = stmt.offset((page - 1) * page_size).limit(page_size)
        result = await self.session.execute(stmt)
        total_result = await self.session.execute(count_stmt)
        return list(result.scalars().all()), int(total_result.scalar_one() or 0)

    async def get_file(self, file_id: str) -> KnowledgeFile | None:
        """按 file_id 查询知识库文件。"""
        result = await self.session.execute(select(KnowledgeFile).where(KnowledgeFile.file_id == file_id))
        return result.scalar_one_or_none()

    async def get_file_by_hash(self, kb_id: str | None, content_hash: str) -> KnowledgeFile | None:
        """按归档知识库与内容哈希查询已存在文件。"""
        stmt = select(KnowledgeFile).where(KnowledgeFile.content_hash == content_hash)
        if kb_id is None:
            stmt = stmt.where(KnowledgeFile.kb_id.is_(None))
        else:
            stmt = stmt.where(KnowledgeFile.kb_id == kb_id)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def count_documents(self, *, kb_id: str | None = None) -> int:
        """统计文档总数。"""
        stmt = select(func.count()).select_from(Document)
        if kb_id is not None:
            stmt = stmt.where(Document.kb_id == kb_id)
        result = await self.session.execute(stmt)
        return int(result.scalar_one() or 0)

    async def list_tasks(
        self,
        *,
        task_type: str | None = None,
        status: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> list[DocumentProcessTask]:
        """分页查询文档处理任务。"""
        stmt = select(DocumentProcessTask).order_by(DocumentProcessTask.created_at.desc())
        if task_type:
            stmt = stmt.where(DocumentProcessTask.step == task_type)
        if status:
            stmt = stmt.where(DocumentProcessTask.status == status)
        stmt = stmt.offset((page - 1) * page_size).limit(page_size)
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def search_published_chunks(
        self,
        *,
        query: str,
        kb_id: str | None = None,
        material_type: str | None = None,
        mode: str = "hybrid",
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[KnowledgeChunk], int]:
        """查询已发布且允许检索的 chunk。"""
        filters = [
            KnowledgeChunk.review_status == "approved",
            KnowledgeChunk.rag_enabled.is_(True),
            KnowledgeChunk.archived.is_(False),
        ]
        if kb_id is not None:
            filters.append(KnowledgeChunk.kb_id == kb_id)
        if material_type and material_type != "all":
            filters.append(KnowledgeChunk.material_type == material_type)
        if query:
            like_query = f"%{query}%"
            filters.append(
                or_(
                    KnowledgeChunk.content.ilike(like_query),
                    KnowledgeChunk.section_title.ilike(like_query),
                    KnowledgeChunk.source_file.ilike(like_query),
                )
            )

        count_stmt = select(func.count()).select_from(KnowledgeChunk).where(*filters)
        stmt = (
            select(KnowledgeChunk)
            .where(*filters)
            .order_by(KnowledgeChunk.quality_score.desc().nullslast(), KnowledgeChunk.created_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        result = await self.session.execute(stmt)
        total_result = await self.session.execute(count_stmt)
        return list(result.scalars().all()), int(total_result.scalar_one() or 0)

    async def get_task(self, task_id: str) -> DocumentProcessTask | None:
        """按 task_id 查询处理任务。"""
        result = await self.session.execute(select(DocumentProcessTask).where(DocumentProcessTask.task_id == task_id))
        return result.scalar_one_or_none()

    async def list_source_file_ids(self, kb_id: str) -> list[str]:
        """列出知识库下全部物理文件 ID（图谱构建状态变更通知用）。"""
        result = await self.session.execute(select(KnowledgeFile.file_id).where(KnowledgeFile.kb_id == kb_id))
        return list(result.scalars().all())

    async def get_files_by_ids(self, file_ids: list[str]) -> list[KnowledgeFile]:
        """按 file_id 批量查询文件记录（IN 查询）。"""
        result = await self.session.execute(select(KnowledgeFile).where(KnowledgeFile.file_id.in_(file_ids)))
        return list(result.scalars().all())

    async def count_by_kb_ids(self, kb_ids: list[str]) -> int:
        """统计给定 kb_id 中真实存在的知识库数量（配置校验用）。"""
        result = await self.session.execute(select(KnowledgeBase).where(KnowledgeBase.kb_id.in_(kb_ids)))
        return len(list(result.scalars().all()))

    async def review_task_status_counts(self) -> list:
        """按状态分组统计审核任务，返回 (status, count) 行。"""
        result = await self.session.execute(select(ReviewTask.status, func.count()).group_by(ReviewTask.status))
        return list(result.all())

    async def count_chunks_pending_review(self) -> int:
        """统计待审核 chunk 数。"""
        result = await self.session.execute(
            select(func.count()).select_from(KnowledgeChunk).where(KnowledgeChunk.review_status == "pending")
        )
        return int(result.scalar_one())

    async def count_chunks_missing_permission(self) -> int:
        """统计缺失权限级别的 chunk 数。"""
        result = await self.session.execute(
            select(func.count()).select_from(KnowledgeChunk).where(KnowledgeChunk.permission_level.is_(None))
        )
        return int(result.scalar_one())

    async def list_documents_for_index_rebuild(self, kb_id: str | None = None) -> list[Document]:
        """列出可重建索引的文档（已审核且解析完成），按 document_id 排序。"""
        stmt = select(Document).where(
            Document.review_status == "approved",
            Document.parse_status.in_(["parsed", "indexed"]),
        )
        if kb_id is not None:
            stmt = stmt.where(Document.kb_id == kb_id)
        result = await self.session.execute(stmt.order_by(Document.document_id))
        return list(result.scalars().all())

    async def count_tasks_by_status(self, statuses: list[str]) -> int:
        """统计处于给定状态集合中的文档处理任务数。"""
        result = await self.session.execute(
            select(func.count()).select_from(DocumentProcessTask).where(DocumentProcessTask.status.in_(statuses))
        )
        return int(result.scalar_one_or_none() or 0)

    async def count_tasks_by_status_exact(self, status: str) -> int:
        """统计处于指定状态的文档处理任务数。"""
        result = await self.session.execute(
            select(func.count()).select_from(DocumentProcessTask).where(DocumentProcessTask.status == status)
        )
        return int(result.scalar_one_or_none() or 0)

    async def recent_tasks(self, limit: int = 8) -> list[DocumentProcessTask]:
        """按创建时间倒序取最近的文档处理任务。"""
        result = await self.session.execute(
            select(DocumentProcessTask).order_by(DocumentProcessTask.created_at.desc()).limit(limit)
        )
        return list(result.scalars().all())

    async def get_task_by_celery_id(self, celery_task_id: str) -> DocumentProcessTask | None:
        """按 Celery 任务 ID 查询处理任务（投递失败补偿用）。"""
        result = await self.session.execute(
            select(DocumentProcessTask).where(DocumentProcessTask.celery_task_id == celery_task_id)
        )
        return result.scalar_one_or_none()

    async def get_documents_by_ids(self, document_ids: list[str]) -> list[Document]:
        """按 document_id 批量查询文献记录（IN 查询）。"""
        result = await self.session.execute(select(Document).where(Document.document_id.in_(document_ids)))
        return list(result.scalars().all())

    async def list_documents_by_file_ids(self, file_ids: set[str]) -> list[Document]:
        """按 file_id 集合批量查询文献，并预加载关联文件。"""
        result = await self.session.execute(
            select(Document).options(selectinload(Document.file)).where(Document.file_id.in_(file_ids))
        )
        return list(result.scalars().all())

    async def list_files_by_kb(self, kb_id: str) -> list[KnowledgeFile]:
        """查询某知识库下全部文件记录（含文件夹）。"""
        result = await self.session.execute(select(KnowledgeFile).where(KnowledgeFile.kb_id == kb_id))
        return list(result.scalars().all())

    async def find_folder(self, kb_id: str | None, parent_id: str | None, name: str) -> Document | None:
        """按知识库 + 父目录 + 名称查找已存在的文件夹文献（预加载 file 关系）。"""
        result = await self.session.execute(
            select(Document)
            .join(KnowledgeFile, KnowledgeFile.file_id == Document.file_id)
            .options(selectinload(Document.file))
            .where(
                KnowledgeFile.kb_id == kb_id,
                KnowledgeFile.parent_id == parent_id,
                KnowledgeFile.filename == name,
                KnowledgeFile.is_folder.is_(True),
            )
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def find_sibling_folder_id(
        self, kb_id: str | None, parent_id: str | None, name: str, exclude_document_id: str
    ) -> str | None:
        """查找同级同名文件夹的 file_id（排除指定文献自身），用于重命名查重。"""
        result = await self.session.execute(
            select(Document.file_id)
            .join(KnowledgeFile, KnowledgeFile.file_id == Document.file_id)
            .where(
                KnowledgeFile.kb_id == kb_id,
                KnowledgeFile.parent_id == parent_id,
                KnowledgeFile.filename == name,
                KnowledgeFile.is_folder.is_(True),
                Document.document_id != exclude_document_id,
            )
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def delete_documents_by_file_ids(self, file_ids: set[str]) -> None:
        """按 file_id 集合批量删除文献记录。"""
        await self.session.execute(delete(Document).where(Document.file_id.in_(file_ids)))

    async def delete_files_by_file_ids(self, file_ids: set[str]) -> None:
        """按 file_id 集合批量删除文件记录。"""
        await self.session.execute(delete(KnowledgeFile).where(KnowledgeFile.file_id.in_(file_ids)))

    async def add_document_with_file(self, knowledge_file: KnowledgeFile, document: Document) -> None:
        """成对登记文件与文献记录（只 add 不 flush，flush 时机由调用方控制）。"""
        self.session.add(knowledge_file)
        self.session.add(document)

    async def add_process_task(self, process_task: DocumentProcessTask) -> None:
        """登记文档处理任务（add 不 flush，flush 时机由调用方控制）。"""
        self.session.add(process_task)

    async def list_active_parse_document_ids(self, document_ids: list[str]) -> set[str]:
        """查询给定文献中存在进行中（running/queued）解析任务的文献 ID 集合。"""
        rows = (
            await self.session.execute(
                select(DocumentProcessTask.document_id).where(
                    DocumentProcessTask.document_id.in_(document_ids),
                    DocumentProcessTask.step == "parse",
                    DocumentProcessTask.status.in_(["running", "queued"]),
                )
            )
        ).scalars().all()
        return set(rows)

    async def get_active_task(self, document_id: str, step: str) -> DocumentProcessTask | None:
        """查询文档同步骤的进行中任务（running/queued），取最新一条。"""
        result = await self.session.execute(
            select(DocumentProcessTask)
            .where(
                DocumentProcessTask.document_id == document_id,
                DocumentProcessTask.step == step,
                DocumentProcessTask.status.in_(["running", "queued"]),
            )
            .order_by(DocumentProcessTask.id.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def max_active_task_sort_order(self) -> int | None:
        """进行中任务（queued/running）的最大队列顺序号；无任务时为 None。"""
        result = await self.session.execute(
            select(func.max(DocumentProcessTask.sort_order)).where(
                DocumentProcessTask.status.in_(["queued", "running"])
            )
        )
        return result.scalar_one()

    async def list_queued_tasks(self) -> list[DocumentProcessTask]:
        """查询全部排队中的处理任务。"""
        result = await self.session.execute(
            select(DocumentProcessTask).where(DocumentProcessTask.status == "queued")
        )
        return list(result.scalars().all())

    async def clear_parse_artifacts(self, document_id: str) -> None:
        """重新解析前清除旧分块与全部解析产物，并清理孤儿审核任务。"""
        await self.session.execute(delete(KnowledgeChunk).where(KnowledgeChunk.document_id == document_id))
        await self.session.execute(delete(KnowledgeChunkContext).where(KnowledgeChunkContext.document_id == document_id))
        await self.session.execute(delete(MarkdownOutput).where(MarkdownOutput.document_id == document_id))
        await self.session.execute(delete(DocumentPage).where(DocumentPage.document_id == document_id))
        await self.session.execute(delete(DocumentTable).where(DocumentTable.document_id == document_id))
        await self.session.execute(delete(KnowledgeImage).where(KnowledgeImage.document_id == document_id))
        await self.session.execute(delete(HeadingSchema).where(HeadingSchema.document_id == document_id))

        orphan_chunk_reviews = select(ReviewTask.review_id).where(
            ReviewTask.target_type == "chunk",
            ReviewTask.target_id.in_(
                select(KnowledgeChunk.chunk_id).where(KnowledgeChunk.document_id == document_id)
            ),
        )
        await self.session.execute(delete(ReviewTask).where(ReviewTask.review_id.in_(orphan_chunk_reviews)))

    async def reset_chunks_and_reviews(self, document_id: str) -> None:
        """重新入库前清理孤儿审核任务与全部分块/分块上下文。"""
        orphan_chunk_reviews = select(ReviewTask.review_id).where(
            ReviewTask.target_type == "chunk",
            ReviewTask.target_id.in_(
                select(KnowledgeChunk.chunk_id).where(KnowledgeChunk.document_id == document_id)
            ),
        )
        await self.session.execute(delete(ReviewTask).where(ReviewTask.review_id.in_(orphan_chunk_reviews)))
        await self.session.execute(delete(KnowledgeChunk).where(KnowledgeChunk.document_id == document_id))
        await self.session.execute(delete(KnowledgeChunkContext).where(KnowledgeChunkContext.document_id == document_id))

    async def list_buildable_document_rows(self, kb_id: str) -> list:
        """联表聚合查询可构建图谱的文档（document_id, title, 待建块数）。"""
        result = await self.session.execute(
            select(Document.document_id, Document.title, func.count(KnowledgeChunk.chunk_id))
            .join(KnowledgeChunk, KnowledgeChunk.document_id == Document.document_id)
            .where(
                Document.kb_id == kb_id,
                Document.is_imported.is_(False),
                Document.review_status == "approved",
                Document.parse_status.in_(("parsed", "indexed")),
                KnowledgeChunk.review_status == "approved",
                KnowledgeChunk.kg_enabled.is_(True),
                KnowledgeChunk.archived.is_(False),
                KnowledgeChunk.graph_structure_indexed.is_(False),
            )
            .group_by(Document.document_id, Document.title)
            .order_by(Document.title)
        )
        return list(result.all())

    async def list_buildable_documents(self, kb_id: str) -> list[Document]:
        """查询存在未构建分块的已审核文献（去重，按 document_id 排序）。"""
        result = await self.session.execute(
            select(Document)
            .join(KnowledgeChunk, KnowledgeChunk.document_id == Document.document_id)
            .where(
                Document.kb_id == kb_id,
                Document.is_imported.is_(False),
                Document.review_status == "approved",
                Document.parse_status.in_(("parsed", "indexed")),
                KnowledgeChunk.review_status == "approved",
                KnowledgeChunk.kg_enabled.is_(True),
                KnowledgeChunk.archived.is_(False),
                KnowledgeChunk.graph_structure_indexed.is_(False),
            )
            .distinct()
            .order_by(Document.document_id)
        )
        return list(result.scalars().all())

    async def count_pending_graph_chunks(self, document_id: str) -> int:
        """统计文档中尚未构建图谱结构的 approved/kg_enabled 分块数。"""
        result = await self.session.execute(
            select(func.count(KnowledgeChunk.chunk_id)).where(
                KnowledgeChunk.document_id == document_id,
                KnowledgeChunk.review_status == "approved",
                KnowledgeChunk.kg_enabled.is_(True),
                KnowledgeChunk.archived.is_(False),
                KnowledgeChunk.graph_structure_indexed.is_(False),
            )
        )
        return int(result.scalar_one())

    async def reset_unbuilt_chunk_extraction(self, document_id: str) -> None:
        """清除未构建分块上残留的旧抽取结果，让图谱构建从零开始。"""
        await self.session.execute(
            update(KnowledgeChunk)
            .where(
                KnowledgeChunk.document_id == document_id,
                KnowledgeChunk.review_status == "approved",
                KnowledgeChunk.kg_enabled.is_(True),
                KnowledgeChunk.archived.is_(False),
                KnowledgeChunk.graph_structure_indexed.is_(False),
                KnowledgeChunk.extraction_result.isnot(None),
            )
            .values(extraction_result=None),
        )
