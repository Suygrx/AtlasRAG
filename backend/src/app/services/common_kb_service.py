"""常用知识库（系统知识库）的文件导入与状态同步。

常用知识库由系统创建、不可编辑或删除。其他知识库可以从中导入文件，
导入后在目标知识库形成“引用投影”（KnowledgeFile + Document + Chunk + 图谱数据），
这些投影被标记为只读，禁止修改/入库/图谱等操作，但可以被“移除引用”。

源文件状态变化（解析/入库/重新解析/重新入库/构建图谱/向量索引/删除）时，
通过异步任务（见 tasks.knowledge.propagate_common_kb_file_change）反向同步所有引用库，
采用最终一致性，不要求严格实时。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.knowledge import (
    Document,
    KnowledgeBase,
    KnowledgeChunk,
    KnowledgeChunkContext,
    KnowledgeFile,
    KnowledgeFileImport,
    KnowledgeGraphEntity,
    KnowledgeGraphEntityMention,
    KnowledgeGraphEvidence,
    KnowledgeGraphTriple,
    KnowledgeGraphTripleMention,
    new_prefixed_id,
)

logger = logging.getLogger(__name__)

COMMON_KB_NAME = "常用知识库"


EVENT_PARSE = "parse"
EVENT_INDEX = "index"
EVENT_REPARSE = "reparse"
EVENT_REINDEX = "reindex"
EVENT_GRAPH_BUILD = "graph_build"
EVENT_VECTOR_INDEX = "vector_index"
EVENT_DELETE = "delete"


class CommonKbError(RuntimeError):
    """常用知识库导入/同步错误。"""


class CommonKbNotFound(CommonKbError):
    """找不到常用知识库。"""


@dataclass
class ImportResult:
    """单文件导入结果。"""

    file_id: str
    document_id: str | None
    source_file_id: str
    status: str
    parse_status: str


class CommonKnowledgeBaseService:
    """常用知识库导入、引用移除与源状态同步服务。"""

    def __init__(self, session: AsyncSession):
        self.session = session




    async def get_common_kb(self) -> KnowledgeBase:
        """返回系统级常用知识库；不存在时抛 CommonKbNotFound。"""
        kb = (
            await self.session.execute(
                select(KnowledgeBase)
                .where(KnowledgeBase.is_system.is_(True))
                .order_by(KnowledgeBase.id.asc())
                .limit(1)
            )
        ).scalar_one_or_none()
        if kb is None:

            kb = (
                await self.session.execute(
                    select(KnowledgeBase).where(KnowledgeBase.name == COMMON_KB_NAME).order_by(KnowledgeBase.id.asc()).limit(1)
                )
            ).scalar_one_or_none()
        if kb is None:
            raise CommonKbNotFound("常用知识库不存在")
        return kb

    async def is_common_kb(self, kb: KnowledgeBase | None) -> bool:
        if kb is None:
            return False
        if kb.is_system:
            return True
        return kb.name == COMMON_KB_NAME




    async def list_importable_files(self, target_kb_id: str | None = None) -> list[dict[str, Any]]:
        """返回常用知识库中可导入的源文件（非目录、非未完成上传）。

        Args:
            target_kb_id: 目标知识库 ID。若提供，会基于 KnowledgeFileImport 映射
                标记已导入到该库的文件，并按 ``include_imported`` 策略决定是否返回。
        """
        common = await self.get_common_kb()
        rows = (
            await self.session.execute(
                select(KnowledgeFile)
                .where(KnowledgeFile.kb_id == common.kb_id)
                .order_by(KnowledgeFile.is_folder.asc(), KnowledgeFile.filename.asc())
            )
        ).scalars().all()
        doc_map: dict[str, Document] = {}
        if rows:
            docs = (
                await self.session.execute(
                    select(Document).where(Document.file_id.in_([r.file_id for r in rows]))
                )
            ).scalars().all()
            doc_map = {d.file_id: d for d in docs}

        imported_source_ids: set[str] = set()
        if target_kb_id is not None:
            imported_rows = (
                await self.session.execute(
                    select(KnowledgeFileImport.source_file_id).where(
                        KnowledgeFileImport.target_kb_id == target_kb_id,
                        KnowledgeFileImport.source_kb_id == common.kb_id,
                    )
                )
            ).scalars().all()
            imported_source_ids = set(imported_rows)
        result = []
        for f in rows:
            doc = doc_map.get(f.file_id)

            display_name = (f.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
            is_imported = f.file_id in imported_source_ids
            result.append(
                {
                    "file_id": f.file_id,
                    "filename": f.filename,
                    "name": display_name,
                    "is_folder": bool(f.is_folder),
                    "parent_id": f.parent_id,
                    "file_type": f.file_type,
                    "status": f.status,
                    "file_size": f.file_size,
                    "parse_status": doc.parse_status if doc else "pending",
                    "review_status": doc.review_status if doc else "pending",
                    "has_document": doc is not None,
                    "is_imported": is_imported,
                }
            )
        return result




    async def import_files(self, target_kb_id: str, source_file_ids: list[str]) -> list[ImportResult]:
        """从常用知识库导入文件，在目标知识库生成只读引用投影。

        若源文件已解析/入库/构建图谱，投影会同步携带解析与入库状态及图谱数据；
        实际向量索引在源文件已入库时同步写入目标知识库向量库。
        """
        common = await self.get_common_kb()
        target = (
            await self.session.execute(select(KnowledgeBase).where(KnowledgeBase.kb_id == target_kb_id))
        ).scalar_one_or_none()
        if target is None:
            raise CommonKbError("目标知识库不存在")
        if target.kb_id == common.kb_id:
            raise CommonKbError("不能从常用知识库导入到自身")


        all_rows = (
            (
                await self.session.execute(
                    select(KnowledgeFile).where(KnowledgeFile.kb_id == common.kb_id)
                )
            )
            .scalars()
            .all()
        )
        row_by_id = {row.file_id: row for row in all_rows}
        children_by_folder: dict[str, list[str]] = {}
        for row in all_rows:
            if row.is_folder:
                children_by_folder.setdefault(row.file_id, [])
            if row.parent_id:
                children_by_folder.setdefault(row.parent_id, []).append(row.file_id)

        def expand(requested_id: str) -> list[str]:
            row = row_by_id.get(requested_id)
            if row is None:
                return []
            if not row.is_folder:
                return [requested_id]
            found: list[str] = []
            stack = list(children_by_folder.get(requested_id, []))
            while stack:
                node_id = stack.pop()
                node = row_by_id.get(node_id)
                if node is None:
                    continue
                if node.is_folder:
                    stack.extend(children_by_folder.get(node_id, []))
                else:
                    found.append(node_id)
            return found

        flat_source_ids: list[str] = []
        for requested_id in source_file_ids:
            for file_id in expand(requested_id):
                if file_id not in flat_source_ids:
                    flat_source_ids.append(file_id)

        results: list[ImportResult] = []
        for source_file_id in flat_source_ids:
            source_file = row_by_id.get(source_file_id)
            if source_file is None:
                results.append(
                    ImportResult(source_file_id, None, source_file_id, "skipped", "pending")
                )
                continue
            source_doc = (
                await self.session.execute(select(Document).where(Document.file_id == source_file.file_id))
            ).scalar_one_or_none()

            exists = (
                await self.session.execute(
                    select(KnowledgeFileImport).where(
                        KnowledgeFileImport.target_kb_id == target_kb_id,
                        KnowledgeFileImport.source_file_id == source_file_id,
                    )
                )
            ).scalar_one_or_none()
            if exists is not None:
                results.append(ImportResult(exists.target_file_id, exists.target_document_id, source_file_id, "duplicated", ""))
                continue

            imported = await self._build_projection(
                common_kb_id=common.kb_id,
                target_kb_id=target_kb_id,
                source_file=source_file,
                source_doc=source_doc,
                created_by=None,
            )
            results.append(
                ImportResult(
                    imported["target_file_id"],
                    imported["target_document_id"],
                    source_file_id,
                    imported["status"],
                    imported["parse_status"],
                )
            )

        await self.session.commit()
        return results

    async def _build_projection(
        self,
        *,
        common_kb_id: str,
        target_kb_id: str,
        source_file: KnowledgeFile,
        source_doc: Document | None,
        created_by: str | None,
    ) -> dict[str, Any]:
        """在目标知识库创建单文件的引用投影（文件/文档/分块/图谱）。"""
        target_file_id = new_prefixed_id("kf")
        target_file = KnowledgeFile(
            file_id=target_file_id,
            kb_id=target_kb_id,
            parent_id=None,
            filename=source_file.filename,
            original_filename=source_file.original_filename,
            file_type=source_file.file_type,
            path=source_file.path,
            minio_url=source_file.minio_url,
            markdown_file=source_file.markdown_file,
            status=source_file.status,
            content_hash=source_file.content_hash,
            file_size=source_file.file_size,
            chunk_count=0,
            token_count=0,
            processing_params=source_file.processing_params,
            is_folder=False,
            error_message=source_file.error_message,
            source_kb_id=common_kb_id,
            source_file_id=source_file.file_id,
            is_imported=True,
            is_readonly=True,
            created_by=created_by,
            updated_by=created_by,
        )
        self.session.add(target_file)
        await self.session.flush()

        if source_doc is None:


            self.session.add(
                KnowledgeFileImport(
                    import_id=new_prefixed_id("imp"),
                    target_kb_id=target_kb_id,
                    target_file_id=target_file_id,
                    target_document_id=None,
                    source_kb_id=common_kb_id,
                    source_file_id=source_file.file_id,
                    source_document_id=None,
                    sync_status="synced",
                )
            )
            return {"target_file_id": target_file_id, "target_document_id": None, "status": source_file.status, "parse_status": "pending"}

        target_document_id = new_prefixed_id("doc")
        target_doc = Document(
            document_id=target_document_id,
            document_version=source_doc.document_version,
            file_id=target_file_id,
            kb_id=target_kb_id,
            title=source_doc.title,
            subtitle=source_doc.subtitle,
            author=source_doc.author,
            organization=source_doc.organization,
            year=source_doc.year,
            publication_date=source_doc.publication_date,
            doc_type=source_doc.doc_type,
            material_type=source_doc.material_type,
            keywords=source_doc.keywords,
            summary=source_doc.summary,
            topics=source_doc.topics,
            difficulty=source_doc.difficulty,
            language=source_doc.language,
            audience_hint=source_doc.audience_hint,
            date_range_covered=source_doc.date_range_covered,
            geo_scope=source_doc.geo_scope,
            related_document_ids=source_doc.related_document_ids,
            page_count=source_doc.page_count,
            is_scanned=source_doc.is_scanned,
            need_ocr=source_doc.need_ocr,
            ocr_engine=source_doc.ocr_engine,
            parse_engine=source_doc.parse_engine,
            parse_status=source_doc.parse_status,
            contains_table=source_doc.contains_table,
            contains_image=source_doc.contains_image,
            table_count=source_doc.table_count,
            image_count=source_doc.image_count,
            heading_schema_path=source_doc.heading_schema_path,
            raw_markdown_path=source_doc.raw_markdown_path,
            fixed_markdown_path=source_doc.fixed_markdown_path,
            qc_report_path=source_doc.qc_report_path,
            quality_score=source_doc.quality_score,
            quality_status=source_doc.quality_status,
            authority_level=source_doc.authority_level,
            permission_level=source_doc.permission_level,
            review_status=source_doc.review_status,
            copyright=source_doc.copyright,
            metadata_provenance=source_doc.metadata_provenance,
            source_kb_id=common_kb_id,
            source_document_id=source_doc.document_id,
            is_imported=True,
            uploader_id=created_by,
        )
        self.session.add(target_doc)
        await self.session.flush()


        chunk_map = await self._copy_chunks(source_doc, target_doc, target_kb_id)


        await self._copy_graph(source_doc, target_doc, target_file, target_kb_id, chunk_map)
        await self._publish_graph_projection(target_kb_id, target_doc)


        indexed = source_doc.parse_status in {"indexed"}
        if indexed and chunk_map:
            from app.services.indexing_service import IndexProjectionService

            await IndexProjectionService().publish_document(target_kb_id, chunk_map.values())

        target_file.status = source_file.status
        target_file.chunk_count = len(chunk_map)
        target_file.token_count = source_doc.token_count if hasattr(source_doc, "token_count") else 0
        await self.session.flush()


        self.session.add(
            KnowledgeFileImport(
                import_id=new_prefixed_id("imp"),
                target_kb_id=target_kb_id,
                target_file_id=target_file_id,
                target_document_id=target_document_id,
                source_kb_id=common_kb_id,
                source_file_id=source_file.file_id,
                source_document_id=source_doc.document_id,
                sync_status="synced",
            )
        )
        return {
            "target_file_id": target_file_id,
            "target_document_id": target_document_id,
            "status": target_file.status,
            "parse_status": target_doc.parse_status,
        }

    async def import_files_shared(self, target_kb_id: str, source_file_ids: list[str]) -> list[ImportResult]:
        """共享式引用导入：目标库只登记引用 + 占位 file/doc，不复制分块/图谱/向量。

        目标库检索时由 RetrievalService 展开到源库对应文档；删除引用只移除占位与映射。
        """
        common = await self.get_common_kb()
        target = (
            await self.session.execute(select(KnowledgeBase).where(KnowledgeBase.kb_id == target_kb_id))
        ).scalar_one_or_none()
        if target is None:
            raise CommonKbError("目标知识库不存在")
        if target.kb_id == common.kb_id:
            raise CommonKbError("不能从常用知识库导入到自身")

        all_rows = (
            (
                await self.session.execute(
                    select(KnowledgeFile).where(KnowledgeFile.kb_id == common.kb_id)
                )
            )
            .scalars()
            .all()
        )
        row_by_id = {row.file_id: row for row in all_rows}
        children_by_folder: dict[str, list[str]] = {}
        for row in all_rows:
            if row.is_folder:
                children_by_folder.setdefault(row.file_id, [])
            if row.parent_id:
                children_by_folder.setdefault(row.parent_id, []).append(row.file_id)

        def expand(requested_id: str) -> list[str]:
            row = row_by_id.get(requested_id)
            if row is None:
                return []
            if not row.is_folder:
                return [requested_id]
            found: list[str] = []
            stack = list(children_by_folder.get(requested_id, []))
            while stack:
                node_id = stack.pop()
                node = row_by_id.get(node_id)
                if node is None:
                    continue
                if node.is_folder:
                    stack.extend(children_by_folder.get(node_id, []))
                else:
                    found.append(node_id)
            return found

        flat_source_ids: list[str] = []
        for requested_id in source_file_ids:
            for file_id in expand(requested_id):
                if file_id not in flat_source_ids:
                    flat_source_ids.append(file_id)

        results: list[ImportResult] = []
        for source_file_id in flat_source_ids:
            source_file = row_by_id.get(source_file_id)
            if source_file is None:
                results.append(ImportResult(source_file_id, None, source_file_id, "skipped", "pending"))
                continue
            exists = (
                await self.session.execute(
                    select(KnowledgeFileImport).where(
                        KnowledgeFileImport.target_kb_id == target_kb_id,
                        KnowledgeFileImport.source_file_id == source_file_id,
                    )
                )
            ).scalar_one_or_none()
            if exists is not None:
                results.append(ImportResult(exists.target_file_id, exists.target_document_id, source_file_id, "duplicated", ""))
                continue


            if source_file.content_hash:
                dup_file = (
                    await self.session.execute(
                        select(KnowledgeFile).where(
                            KnowledgeFile.kb_id == target_kb_id,
                            KnowledgeFile.content_hash == source_file.content_hash,
                        )
                    )
                ).scalar_one_or_none()
                if dup_file is not None:
                    dup_doc = (
                        await self.session.execute(
                            select(Document).where(Document.file_id == dup_file.file_id)
                        )
                    ).scalar_one_or_none()
                    results.append(
                        ImportResult(
                            dup_file.file_id,
                            dup_doc.document_id if dup_doc else None,
                            source_file_id,
                            "duplicated",
                            "目标知识库已存在相同内容的文件",
                        )
                    )
                    continue
            source_doc = (
                await self.session.execute(select(Document).where(Document.file_id == source_file.file_id))
            ).scalar_one_or_none()

            target_parent_id = None
            if source_file.parent_id:
                target_parent_id = await self._ensure_imported_folder_chain(
                    common_kb_id=common.kb_id,
                    target_kb_id=target_kb_id,
                    source_rows=row_by_id,
                    source_folder_id=source_file.parent_id,
                )

            target_file_id = new_prefixed_id("kf")
            target_file = KnowledgeFile(
                file_id=target_file_id,
                kb_id=target_kb_id,
                parent_id=target_parent_id,
                filename=source_file.filename,
                original_filename=source_file.original_filename,
                file_type=source_file.file_type,
                path=source_file.path,
                minio_url=source_file.minio_url,
                markdown_file=source_file.markdown_file,
                status=source_file.status,
                content_hash=source_file.content_hash,
                file_size=source_file.file_size,
                chunk_count=0,
                token_count=0,
                processing_params=source_file.processing_params,
                is_folder=False,
                error_message=source_file.error_message,
                source_kb_id=common.kb_id,
                source_file_id=source_file.file_id,
                is_imported=True,
                is_readonly=True,
                is_shared_ref=True,
            )
            self.session.add(target_file)
            await self.session.flush()

            target_document_id: str | None = None
            if source_doc is not None:
                target_document_id = new_prefixed_id("doc")
                self.session.add(
                    Document(
                        document_id=target_document_id,
                        document_version=source_doc.document_version,
                        file_id=target_file_id,
                        kb_id=target_kb_id,
                        title=source_doc.title,
                        doc_type=source_doc.doc_type,
                        material_type=source_doc.material_type,
                        year=source_doc.year,
                        publication_date=source_doc.publication_date,
                        keywords=source_doc.keywords,
                        summary=source_doc.summary,
                        authority_level=source_doc.authority_level,
                        permission_level=source_doc.permission_level,
                        parse_status=source_doc.parse_status,
                        review_status=source_doc.review_status,
                        raw_markdown_path=source_doc.raw_markdown_path,
                        fixed_markdown_path=source_doc.fixed_markdown_path,
                        heading_schema_path=source_doc.heading_schema_path,
                        source_kb_id=common.kb_id,
                        source_document_id=source_doc.document_id,
                        is_imported=True,
                        is_shared_ref=True,
                    )
                )
                await self.session.flush()

            self.session.add(
                KnowledgeFileImport(
                    import_id=new_prefixed_id("imp"),
                    target_kb_id=target_kb_id,
                    target_file_id=target_file_id,
                    target_document_id=target_document_id,
                    source_kb_id=common.kb_id,
                    source_file_id=source_file.file_id,
                    source_document_id=source_doc.document_id if source_doc else None,
                    sync_status="synced",
                )
            )
            results.append(
                ImportResult(
                    target_file_id,
                    target_document_id,
                    source_file_id,
                    source_file.status,
                    source_doc.parse_status if source_doc else "pending",
                )
            )

        await self.session.commit()
        return results

    async def _ensure_imported_folder_chain(
        self,
        *,
        common_kb_id: str,
        target_kb_id: str,
        source_rows: dict[str, KnowledgeFile],
        source_folder_id: str,
        cache: dict[str, str] | None = None,
    ) -> str | None:
        """为源文件保留其在目标库中的完整文件夹层级。"""
        cache = cache if cache is not None else {}
        if source_folder_id in cache:
            return cache[source_folder_id]

        source_folder = source_rows.get(source_folder_id)
        if source_folder is None or not source_folder.is_folder:
            return None

        target_parent_id = None
        if source_folder.parent_id:
            target_parent_id = await self._ensure_imported_folder_chain(
                common_kb_id=common_kb_id,
                target_kb_id=target_kb_id,
                source_rows=source_rows,
                source_folder_id=source_folder.parent_id,
                cache=cache,
            )

        existing = (
            await self.session.execute(
                select(KnowledgeFileImport).where(
                    KnowledgeFileImport.target_kb_id == target_kb_id,
                    KnowledgeFileImport.source_kb_id == common_kb_id,
                    KnowledgeFileImport.source_file_id == source_folder.file_id,
                )
            )
        ).scalar_one_or_none()
        if existing is not None:
            cache[source_folder.file_id] = existing.target_file_id
            return existing.target_file_id


        target_folder = (
            await self.session.execute(
                select(KnowledgeFile).where(
                    KnowledgeFile.kb_id == target_kb_id,
                    KnowledgeFile.source_kb_id == common_kb_id,
                    KnowledgeFile.source_file_id == source_folder.file_id,
                    KnowledgeFile.is_folder.is_(True),
                )
            )
        ).scalar_one_or_none()
        target_folder_id = target_folder.file_id if target_folder else new_prefixed_id("kf")
        target_document_id: str | None = None

        if target_folder is None:
            target_folder = KnowledgeFile(
                file_id=target_folder_id,
                kb_id=target_kb_id,
                parent_id=target_parent_id,
                filename=source_folder.filename,
                original_filename=source_folder.original_filename,
                status="folder",
                processing_params={},
                is_folder=True,
                source_kb_id=common_kb_id,
                source_file_id=source_folder.file_id,
                is_imported=True,
                is_readonly=True,
                is_shared_ref=True,
            )
            self.session.add(target_folder)
            await self.session.flush()
        elif target_folder.parent_id != target_parent_id:
            target_folder.parent_id = target_parent_id

        target_doc = (
            await self.session.execute(select(Document).where(Document.file_id == target_folder_id))
        ).scalar_one_or_none()
        if target_doc is None:
            target_document_id = new_prefixed_id("doc")
            target_doc = Document(
                document_id=target_document_id,
                file_id=target_folder_id,
                kb_id=target_kb_id,
                title=source_folder.filename,
                parse_status="pending",
                review_status="pending",
                source_kb_id=common_kb_id,
                is_imported=True,
                is_shared_ref=True,
            )
            self.session.add(target_doc)
            await self.session.flush()
        else:
            target_document_id = target_doc.document_id

        source_doc = (
            await self.session.execute(select(Document).where(Document.file_id == source_folder.file_id))
        ).scalar_one_or_none()
        self.session.add(
            KnowledgeFileImport(
                import_id=new_prefixed_id("imp"),
                target_kb_id=target_kb_id,
                target_file_id=target_folder_id,
                target_document_id=target_document_id,
                source_kb_id=common_kb_id,
                source_file_id=source_folder.file_id,
                source_document_id=source_doc.document_id if source_doc else None,
                sync_status="synced",
            )
        )
        await self.session.flush()
        cache[source_folder.file_id] = target_folder_id
        return target_folder_id

    async def repair_shared_import_folders(self, *, target_kb_id: str | None = None) -> int:
        """为历史共享引用补齐目标库文件夹占位与 parent_id。"""
        stmt = (
            select(KnowledgeFileImport)
            .join(KnowledgeFile, KnowledgeFile.file_id == KnowledgeFileImport.target_file_id)
            .where(
                KnowledgeFile.is_imported.is_(True),
                KnowledgeFile.is_shared_ref.is_(True),
                KnowledgeFile.is_folder.is_(False),
            )
        )
        if target_kb_id:
            stmt = stmt.where(KnowledgeFileImport.target_kb_id == target_kb_id)
        imports = (await self.session.execute(stmt)).scalars().all()
        if not imports:
            return 0

        source_kb_ids = sorted({imp.source_kb_id for imp in imports if imp.source_kb_id})
        source_rows = (
            (
                await self.session.execute(
                    select(KnowledgeFile).where(KnowledgeFile.kb_id.in_(source_kb_ids))
                )
            )
            .scalars()
            .all()
        )
        source_by_id = {row.file_id: row for row in source_rows}

        repaired = 0
        for imp in imports:
            source_file = source_by_id.get(imp.source_file_id)
            if source_file is None or not source_file.parent_id:
                continue
            target_file = (
                await self.session.execute(
                    select(KnowledgeFile).where(KnowledgeFile.file_id == imp.target_file_id)
                )
            ).scalar_one_or_none()
            if target_file is None:
                continue
            parent_id = await self._ensure_imported_folder_chain(
                common_kb_id=imp.source_kb_id,
                target_kb_id=imp.target_kb_id,
                source_rows=source_by_id,
                source_folder_id=source_file.parent_id,
            )
            if target_file.parent_id != parent_id:
                target_file.parent_id = parent_id
                repaired += 1
        await self.session.flush()
        await self.session.commit()
        return repaired

    async def legacy_import_summary(self, *, target_kb_id: str | None = None) -> dict[str, Any]:
        """统计历史复制式导入（is_imported=True 且 is_shared_ref=False）的规模。"""
        stmt = (
            select(
                KnowledgeFileImport.target_kb_id,
                KnowledgeFileImport.target_file_id,
                KnowledgeFileImport.target_document_id,
            )
            .join(KnowledgeFile, KnowledgeFile.file_id == KnowledgeFileImport.target_file_id)
            .where(
                KnowledgeFile.is_imported.is_(True),
                KnowledgeFile.is_shared_ref.is_(False),
            )
        )
        if target_kb_id:
            stmt = stmt.where(KnowledgeFileImport.target_kb_id == target_kb_id)
        rows = (await self.session.execute(stmt)).all()
        by_target: dict[str, int] = {}
        for row in rows:
            by_target[str(row[0])] = by_target.get(str(row[0]), 0) + 1
        return {
            "legacy_count": len(rows),
            "targets": [{"kb_id": kb, "files": count} for kb, count in sorted(by_target.items())],
        }

    async def convert_legacy_copy_to_shared(self, *, target_kb_id: str | None = None) -> dict[str, Any]:
        """把历史复制式导入转换为共享引用：删除目标库副本数据，保留占位 + 引用。

        删除目标库内该文件的分块/上下文/图谱/向量/ES 投影，只保留占位 file/doc 并标记
        is_shared_ref=True；源库数据不受影响。返回本次转换统计。
        """
        stmt = (
            select(KnowledgeFileImport)
            .join(KnowledgeFile, KnowledgeFile.file_id == KnowledgeFileImport.target_file_id)
            .where(
                KnowledgeFile.is_imported.is_(True),
                KnowledgeFile.is_shared_ref.is_(False),
            )
        )
        if target_kb_id:
            stmt = stmt.where(KnowledgeFileImport.target_kb_id == target_kb_id)
        imports = (await self.session.execute(stmt)).scalars().all()
        converted = 0
        skipped: list[str] = []
        for imp in imports:
            target_file = (
                await self.session.execute(
                    select(KnowledgeFile).where(KnowledgeFile.file_id == imp.target_file_id)
                )
            ).scalar_one_or_none()
            target_doc = None
            if imp.target_document_id:
                target_doc = (
                    await self.session.execute(
                        select(Document).where(Document.document_id == imp.target_document_id)
                    )
                ).scalar_one_or_none()
            if target_file is None:
                skipped.append(imp.target_file_id)
                continue
            source_file = (
                await self.session.execute(
                    select(KnowledgeFile).where(
                        KnowledgeFile.kb_id == imp.source_kb_id,
                        KnowledgeFile.file_id == imp.source_file_id,
                    )
                )
            ).scalar_one_or_none()
            if source_file is None or source_file.is_folder:
                skipped.append(imp.target_file_id)
                continue

            if target_doc is not None:
                from app.services.indexing_service import IndexProjectionService

                await self._delete_graph_projection(imp.target_kb_id, target_doc.document_id)
                await IndexProjectionService().delete_document(imp.target_kb_id, target_doc, strict=False)
                await self._delete_chunks_for_document(target_doc.document_id)
                await self._delete_graph_for_document(target_doc.document_id)
                target_doc.is_shared_ref = True
            target_file.is_shared_ref = True
            target_file.chunk_count = 0
            target_file.token_count = 0
            converted += 1

        await self.session.commit()
        return {"scanned": len(imports), "converted": converted, "skipped": skipped}

    async def _copy_chunks(
        self,
        source_doc: Document,
        target_doc: Document,
        target_kb_id: str,
    ) -> dict[str, KnowledgeChunk]:
        """把源文档的分块复制到目标知识库，返回 源chunk_id -> 目标chunk 映射。"""
        source_chunks = (
            await self.session.execute(
                select(KnowledgeChunk).where(KnowledgeChunk.document_id == source_doc.document_id).order_by(KnowledgeChunk.chunk_index.asc())
            )
        ).scalars().all()
        if not source_chunks:
            return {}


        source_context_ids = {c.context_id for c in source_chunks if c.context_id}
        context_map: dict[str, str] = {}
        if source_context_ids:
            contexts = (
                await self.session.execute(
                    select(KnowledgeChunkContext).where(KnowledgeChunkContext.context_id.in_(source_context_ids))
                )
            ).scalars().all()
            for ctx in contexts:
                new_ctx_id = new_prefixed_id("ctx")
                context_map[ctx.context_id] = new_ctx_id
                self.session.add(
                    KnowledgeChunkContext(
                        context_id=new_ctx_id,
                        document_id=target_doc.document_id,
                        kb_id=target_kb_id,
                        context_index=ctx.context_index,
                        content=ctx.content,
                        content_length=ctx.content_length,
                        title_path=ctx.title_path,
                        section_title=ctx.section_title,
                        page_start=ctx.page_start,
                        page_end=ctx.page_end,
                        page_numbers=ctx.page_numbers,
                        char_start=ctx.char_start,
                        char_end=ctx.char_end,
                        source_file=ctx.source_file,
                        chunk_preset_id=ctx.chunk_preset_id,
                    )
                )


        await self.session.flush()

        chunk_map: dict[str, KnowledgeChunk] = {}
        for src in source_chunks:
            new_chunk_id = new_prefixed_id("ck")
            target = KnowledgeChunk(
                chunk_id=new_chunk_id,
                context_id=context_map.get(src.context_id) if src.context_id else None,
                document_id=target_doc.document_id,
                kb_id=target_kb_id,
                chunk_index=src.chunk_index,
                content=src.content,
                content_length=src.content_length,
                token_count=src.token_count,
                start_char_pos=src.start_char_pos,
                end_char_pos=src.end_char_pos,
                title_path=src.title_path,
                section_title=src.section_title,
                page_start=src.page_start,
                page_end=src.page_end,
                page_numbers=src.page_numbers,
                source_position=src.source_position,
                source_text_hash=src.source_text_hash,
                source_file=src.source_file,
                title=src.title,
                year=src.year,
                material_type=src.material_type,
                doc_type=src.doc_type,
                authority_level=src.authority_level,
                permission_level=src.permission_level,
                review_status=src.review_status,
                quality_score=src.quality_score,
                rag_enabled=src.rag_enabled,
                kg_enabled=src.kg_enabled,
                archived=src.archived,
                chunk_type=src.chunk_type,
                difficulty=src.difficulty,
                keywords=src.keywords,
                summary=src.summary,
                retrieval_context=src.retrieval_context,
                topics=src.topics,
                confidence=src.confidence,
                related_table_ids=src.related_table_ids,
                related_image_ids=src.related_image_ids,
                graph_structure_indexed=src.graph_structure_indexed,
                graph_indexed=src.graph_indexed,
                ent_ids=src.ent_ids,
                tags=src.tags,
                extraction_result=src.extraction_result,
                metadata_provenance=src.metadata_provenance,
            )
            self.session.add(target)
            chunk_map[src.chunk_id] = target
        await self.session.flush()
        return chunk_map

    async def _copy_graph(
        self,
        source_doc: Document,
        target_doc: Document,
        target_file: KnowledgeFile,
        target_kb_id: str,
        chunk_map: dict[str, KnowledgeChunk],
    ) -> None:
        """把源文档关联的图谱实体/三元组/证据复制到目标知识库。"""


        triple_rows = (
            await self.session.execute(
                select(KnowledgeGraphTriple)
                .join(KnowledgeGraphTripleMention, KnowledgeGraphTripleMention.triple_id == KnowledgeGraphTriple.triple_id)
                .where(KnowledgeGraphTripleMention.document_id == source_doc.document_id)
                .distinct()
            )
        ).scalars().all()
        entity_ids = {
            row_id
            for row_id in (
                await self.session.execute(
                    select(KnowledgeGraphEntityMention.entity_id).where(
                        KnowledgeGraphEntityMention.document_id == source_doc.document_id
                    )
                )
            ).scalars()
        }
        for triple in triple_rows:
            entity_ids.add(triple.source_entity_id)
            entity_ids.add(triple.target_entity_id)
        entity_rows: list[KnowledgeGraphEntity] = []
        if entity_ids:
            entity_rows = (
                await self.session.execute(
                    select(KnowledgeGraphEntity).where(KnowledgeGraphEntity.entity_id.in_(entity_ids))
                )
            ).scalars().all()

        entity_map: dict[str, str] = {}
        for src in entity_rows:
            new_id = new_prefixed_id("ent")
            entity_map[src.entity_id] = new_id
            self.session.add(
                KnowledgeGraphEntity(
                    entity_id=new_id,
                    kb_id=target_kb_id,
                    name=src.name,
                    normalized_name=src.normalized_name,
                    label=src.label,
                    attributes=src.attributes,
                    aliases=src.aliases,
                    review_status=src.review_status,
                    vector_status=src.vector_status,
                    vector_attempt_count=0,
                )
            )

        triple_map: dict[str, str] = {}
        for src in triple_rows:
            new_id = new_prefixed_id("tri")
            triple_map[src.triple_id] = new_id
            self.session.add(
                KnowledgeGraphTriple(
                    triple_id=new_id,
                    kb_id=target_kb_id,
                    source_entity_id=entity_map.get(src.source_entity_id, src.source_entity_id),
                    target_entity_id=entity_map.get(src.target_entity_id, src.target_entity_id),
                    relation_type=src.relation_type,
                    content=src.content,
                    claim_type=src.claim_type,
                    evidence=src.evidence,
                    review_status=src.review_status,
                    vector_status=src.vector_status,
                    vector_attempt_count=0,
                )
            )
        await self.session.flush()


        evidence_rows = (
            await self.session.execute(
                select(KnowledgeGraphEvidence).where(KnowledgeGraphEvidence.document_id == source_doc.document_id)
            )
        ).scalars().all()
        for ev in evidence_rows:
            new_triple_id = triple_map.get(ev.triple_id, ev.triple_id)
            new_chunk_id = chunk_map.get(ev.chunk_id, ev.chunk_id)
            self.session.add(
                KnowledgeGraphEvidence(
                    evidence_id=new_prefixed_id("evi"),
                    triple_id=new_triple_id,
                    document_id=target_doc.document_id,
                    chunk_id=new_chunk_id,
                    source_file=ev.source_file,
                    page_start=ev.page_start,
                    page_end=ev.page_end,
                    source_text=ev.source_text,
                    source_text_hash=ev.source_text_hash,
                    evidence_type=ev.evidence_type,
                    confidence=ev.confidence,
                )
            )

        entity_mentions = (
            await self.session.execute(
                select(KnowledgeGraphEntityMention).where(
                    KnowledgeGraphEntityMention.document_id == source_doc.document_id
                )
            )
        ).scalars().all()
        for mention in entity_mentions:
            new_chunk_id = chunk_map.get(mention.chunk_id, mention.chunk_id)
            self.session.add(
                KnowledgeGraphEntityMention(
                    mention_id=new_prefixed_id("men"),
                    entity_id=entity_map.get(mention.entity_id, mention.entity_id),
                    kb_id=target_kb_id,
                    document_id=target_doc.document_id,
                    file_id=target_file.file_id,
                    chunk_id=new_chunk_id,
                )
            )

        triple_mentions = (
            await self.session.execute(
                select(KnowledgeGraphTripleMention).where(
                    KnowledgeGraphTripleMention.document_id == source_doc.document_id
                )
            )
        ).scalars().all()
        for mention in triple_mentions:
            new_chunk_id = chunk_map.get(mention.chunk_id, mention.chunk_id)
            self.session.add(
                KnowledgeGraphTripleMention(
                    mention_id=new_prefixed_id("tme"),
                    triple_id=triple_map.get(mention.triple_id, mention.triple_id),
                    kb_id=target_kb_id,
                    document_id=target_doc.document_id,
                    file_id=target_file.file_id,
                    chunk_id=new_chunk_id,
                    text=mention.text,
                    extractor_type=mention.extractor_type,
                )
            )
        await self.session.flush()




    async def remove_imported_file(self, target_kb_id: str, file_id: str) -> bool:
        """从目标知识库移除对常用知识库文件/文件夹的引用投影。

        仅删除目标知识库内的投影（文件/文档/分块/图谱），保留源文件及其解析/入库数据。
        """
        target_file = (
            await self.session.execute(
                select(KnowledgeFile).where(
                    KnowledgeFile.kb_id == target_kb_id,
                    KnowledgeFile.file_id == file_id,
                    KnowledgeFile.is_imported.is_(True),
                )
            )
        ).scalar_one_or_none()
        if target_file is None:
            raise CommonKbError("文件不存在或不是导入文件")
        if target_file.is_folder:
            return await self.remove_imported_folder(target_kb_id, file_id)

        parent_id = target_file.parent_id
        await self._remove_imported_projection(target_kb_id, target_file)
        await self._prune_empty_imported_folders(target_kb_id, parent_id)
        await self.session.commit()
        return True

    async def remove_imported_folder(self, target_kb_id: str, file_id: str) -> bool:
        """移除目标库中的导入文件夹及其全部引用子节点，不触碰源数据。"""
        root = (
            await self.session.execute(
                select(KnowledgeFile).where(
                    KnowledgeFile.kb_id == target_kb_id,
                    KnowledgeFile.file_id == file_id,
                    KnowledgeFile.is_folder.is_(True),
                    KnowledgeFile.is_imported.is_(True),
                )
            )
        ).scalar_one_or_none()
        if root is None:
            raise CommonKbError("文件夹不存在或不是导入文件夹")

        all_files = (
            (
                await self.session.execute(select(KnowledgeFile).where(KnowledgeFile.kb_id == target_kb_id))
            )
            .scalars()
            .all()
        )
        file_by_id = {row.file_id: row for row in all_files}
        subtree = {root.file_id}
        changed = True
        while changed:
            changed = False
            for row in all_files:
                if row.parent_id in subtree and row.file_id not in subtree:
                    subtree.add(row.file_id)
                    changed = True

        documents = (
            (
                await self.session.execute(select(Document).where(Document.file_id.in_(subtree)))
            )
            .scalars()
            .all()
        )
        for target_file in (file_by_id[file_id] for file_id in subtree):
            if target_file.is_folder:
                continue
            await self._remove_projection_resources(
                target_kb_id,
                target_file,
                next((doc for doc in documents if doc.file_id == target_file.file_id), None),
            )
        if root.kb_id is not None:
            from app.services.mindmap_service import MindmapService

            await MindmapService(self.session).prune_removed_files(root.kb_id, list(subtree))
        await self.session.execute(delete(Document).where(Document.file_id.in_(subtree)))
        await self.session.execute(delete(KnowledgeFile).where(KnowledgeFile.file_id.in_(subtree)))
        await self.session.execute(
            delete(KnowledgeFileImport).where(
                KnowledgeFileImport.target_kb_id == target_kb_id,
                KnowledgeFileImport.target_file_id.in_(subtree),
            )
        )
        await self.session.commit()
        return True

    async def _remove_imported_projection(
        self,
        target_kb_id: str,
        target_file: KnowledgeFile,
    ) -> None:
        target_doc = (
            await self.session.execute(select(Document).where(Document.file_id == target_file.file_id))
        ).scalar_one_or_none()
        await self._remove_projection_resources(target_kb_id, target_file, target_doc)
        if target_file.kb_id is not None:
            from app.services.mindmap_service import MindmapService

            await MindmapService(self.session).prune_removed_files(target_file.kb_id, [target_file.file_id])
        if target_doc is not None:
            await self.session.delete(target_doc)
        await self.session.delete(target_file)
        await self.session.execute(
            delete(KnowledgeFileImport).where(
                KnowledgeFileImport.target_kb_id == target_kb_id,
                KnowledgeFileImport.target_file_id == target_file.file_id,
            )
        )
        await self.session.flush()

    async def _remove_projection_resources(
        self,
        target_kb_id: str,
        target_file: KnowledgeFile,
        target_doc: Document | None,
    ) -> None:
        target_document_id = target_doc.document_id if target_doc else None



        if getattr(target_file, "is_shared_ref", False):
            return


        if target_document_id:
            try:
                from app.services.indexing_service import IndexProjectionService

                await IndexProjectionService().delete_document(
                    target_kb_id,
                    target_document_id,
                    strict=False,
                )
            except Exception:
                logger.warning(
                    "Remove imported projection cleanup failed: kb=%s document=%s",
                    target_kb_id,
                    target_document_id,
                    exc_info=True,
                )
            try:
                await self._delete_graph_projection(target_kb_id, target_document_id)
            except Exception:
                logger.warning(
                    "Remove imported graph projection cleanup failed: kb=%s document=%s",
                    target_kb_id,
                    target_document_id,
                    exc_info=True,
                )
            await self._delete_graph_for_document(target_document_id)

    async def _prune_empty_imported_folders(self, target_kb_id: str, parent_id: str | None) -> None:
        """删除文件后向上清理已经为空的导入文件夹占位。"""
        if not parent_id:
            return
        files = (
            (
                await self.session.execute(select(KnowledgeFile).where(KnowledgeFile.kb_id == target_kb_id))
            )
            .scalars()
            .all()
        )
        by_id = {row.file_id: row for row in files}
        current_id = parent_id
        visited: set[str] = set()
        while current_id and current_id not in visited:
            visited.add(current_id)
            folder = by_id.get(current_id)
            if (
                folder is None
                or not folder.is_folder
                or not folder.is_imported
                or not folder.is_readonly
            ):
                return
            if any(row.parent_id == current_id and row.file_id != current_id for row in files):
                return

            folder_doc = (
                await self.session.execute(select(Document).where(Document.file_id == folder.file_id))
            ).scalar_one_or_none()
            if folder_doc is not None:
                await self.session.delete(folder_doc)
            await self.session.delete(folder)
            await self.session.execute(
                delete(KnowledgeFileImport).where(
                    KnowledgeFileImport.target_kb_id == target_kb_id,
                    KnowledgeFileImport.target_file_id == folder.file_id,
                )
            )
            await self.session.flush()
            files = [row for row in files if row.file_id != folder.file_id]
            current_id = folder.parent_id

    async def _delete_graph_for_document(self, document_id: str) -> None:
        triple_ids = (
            await self.session.execute(select(KnowledgeGraphTriple.triple_id).join(KnowledgeGraphTripleMention).where(KnowledgeGraphTripleMention.document_id == document_id))
        ).scalars().all()
        entity_ids = (
            await self.session.execute(select(KnowledgeGraphEntity.entity_id).join(KnowledgeGraphEntityMention).where(KnowledgeGraphEntityMention.document_id == document_id))
        ).scalars().all()
        if triple_ids:
            await self.session.execute(
                delete(KnowledgeGraphEvidence).where(KnowledgeGraphEvidence.triple_id.in_(triple_ids))
            )
            await self.session.execute(
                delete(KnowledgeGraphTripleMention).where(KnowledgeGraphTripleMention.triple_id.in_(triple_ids))
            )
        if entity_ids:
            await self.session.execute(
                delete(KnowledgeGraphEntityMention).where(KnowledgeGraphEntityMention.entity_id.in_(entity_ids))
            )
        await self.session.flush()
        if triple_ids:
            await self.session.execute(delete(KnowledgeGraphTriple).where(KnowledgeGraphTriple.triple_id.in_(triple_ids)))
        if entity_ids:
            await self.session.execute(delete(KnowledgeGraphEntity).where(KnowledgeGraphEntity.entity_id.in_(entity_ids)))
        await self.session.flush()




    async def sync_imports_for_source_change(self, source_kb_id: str, source_file_id: str, event: str) -> int:
        """根据常用知识库源文件的单次状态变化，同步所有引用库。

        返回受影响的目标投影数量。事件驱动，允许并发重入，成功后标记 sync_status=synced。
        """
        imports = (
            await self.session.execute(
                select(KnowledgeFileImport).where(
                    KnowledgeFileImport.source_kb_id == source_kb_id,
                    KnowledgeFileImport.source_file_id == source_file_id,
                )
            )
        ).scalars().all()
        if not imports:
            return 0

        source_file = (
            await self.session.execute(
                select(KnowledgeFile).where(KnowledgeFile.kb_id == source_kb_id, KnowledgeFile.file_id == source_file_id)
            )
        ).scalar_one_or_none()
        source_doc = (
            await self.session.execute(select(Document).where(Document.file_id == source_file_id))
        ).scalar_one_or_none()

        affected = 0
        for imp in imports:
            try:
                if event == EVENT_DELETE:

                    await self.remove_imported_file(imp.target_kb_id, imp.target_file_id)
                    affected += 1
                    continue
                if source_file is None:
                    imp.sync_status = "failed"
                    imp.last_error = "源文件不存在"
                    affected += 1
                    continue
                await self._sync_target_projection(imp, source_file, source_doc)
                imp.sync_status = "synced"
                imp.last_error = None
                affected += 1
            except Exception as exc:
                logger.exception("同步导入投影失败 %s", imp.import_id)
                imp.sync_status = "failed"
                imp.last_error = str(exc)
            finally:
                imp.last_synced_at = _utcnow()

        await self.session.commit()
        return affected

    async def _sync_target_projection(
        self,
        imp: KnowledgeFileImport,
        source_file: KnowledgeFile,
        source_doc: Document | None,
    ) -> None:
        """把单个目标投影更新到与源一致的状态（异步最终一致）。"""
        target_file = (
            await self.session.execute(
                select(KnowledgeFile).where(KnowledgeFile.file_id == imp.target_file_id, KnowledgeFile.kb_id == imp.target_kb_id)
            )
        ).scalar_one_or_none()
        target_doc = (
            await self.session.execute(select(Document).where(Document.document_id == imp.target_document_id))
        ).scalar_one_or_none()
        if target_file is None:
            raise CommonKbError("目标投影文件不存在")
        if getattr(target_file, "is_shared_ref", False):

            target_file.status = source_file.status
            target_file.markdown_file = source_file.markdown_file
            target_file.content_hash = source_file.content_hash
            target_file.file_size = source_file.file_size
            target_file.filename = source_file.filename
            target_file.path = source_file.path
            target_file.minio_url = source_file.minio_url
            imp.source_document_id = source_doc.document_id if source_doc else None
            if target_doc is not None:
                if source_doc is None:
                    target_doc.parse_status = "pending"
                    target_doc.review_status = "pending"
                else:
                    target_doc.parse_status = source_doc.parse_status
                    target_doc.review_status = source_doc.review_status
                    target_doc.permission_level = source_doc.permission_level
                    target_doc.authority_level = source_doc.authority_level
                    target_doc.title = source_doc.title or target_doc.title
                    target_doc.raw_markdown_path = source_doc.raw_markdown_path
                    target_doc.fixed_markdown_path = source_doc.fixed_markdown_path
                    target_doc.source_document_id = source_doc.document_id
            await self.session.flush()
            return
        if source_doc is None:

            target_file.status = source_file.status
            target_file.markdown_file = source_file.markdown_file
            target_file.content_hash = source_file.content_hash
            target_file.file_size = source_file.file_size
            if target_doc is None:
                await self.session.flush()
                return
            target_doc.parse_status = "pending"
            target_doc.review_status = "pending"
            from app.services.indexing_service import IndexProjectionService

            await self._delete_graph_projection(imp.target_kb_id, target_doc.document_id)
            await IndexProjectionService().delete_document(imp.target_kb_id, target_doc, strict=False)
            await self._delete_chunks_for_document(target_doc.document_id)
            await self._delete_graph_for_document(target_doc.document_id)
            target_file.chunk_count = 0
            target_file.token_count = 0
            await self.session.flush()
            return


        if target_doc is None:

            target_document_id = new_prefixed_id("doc")
            target_doc = Document(
                document_id=target_document_id,
                file_id=target_file.file_id,
                kb_id=imp.target_kb_id,
                title=source_doc.title or source_file.filename,
                parse_status="pending",
                review_status="pending",
                source_kb_id=imp.source_kb_id,
                source_document_id=source_doc.document_id,
                is_imported=True,
            )
            self.session.add(target_doc)
            await self.session.flush()
            imp.target_document_id = target_document_id
        else:
            imp.target_document_id = target_doc.document_id
        imp.source_document_id = source_doc.document_id


        target_doc.document_version = source_doc.document_version
        target_doc.title = source_doc.title
        target_doc.subtitle = source_doc.subtitle
        target_doc.author = source_doc.author
        target_doc.organization = source_doc.organization
        target_doc.year = source_doc.year
        target_doc.publication_date = source_doc.publication_date
        target_doc.doc_type = source_doc.doc_type
        target_doc.material_type = source_doc.material_type
        target_doc.keywords = source_doc.keywords
        target_doc.summary = source_doc.summary
        target_doc.topics = source_doc.topics
        target_doc.difficulty = source_doc.difficulty
        target_doc.language = source_doc.language
        target_doc.audience_hint = source_doc.audience_hint
        target_doc.date_range_covered = source_doc.date_range_covered
        target_doc.geo_scope = source_doc.geo_scope
        target_doc.related_document_ids = source_doc.related_document_ids
        target_doc.page_count = source_doc.page_count
        target_doc.is_scanned = source_doc.is_scanned
        target_doc.need_ocr = source_doc.need_ocr
        target_doc.ocr_engine = source_doc.ocr_engine
        target_doc.parse_engine = source_doc.parse_engine
        target_doc.contains_table = source_doc.contains_table
        target_doc.contains_image = source_doc.contains_image
        target_doc.table_count = source_doc.table_count
        target_doc.image_count = source_doc.image_count
        target_doc.heading_schema_path = source_doc.heading_schema_path
        target_doc.raw_markdown_path = source_doc.raw_markdown_path
        target_doc.fixed_markdown_path = source_doc.fixed_markdown_path
        target_doc.qc_report_path = source_doc.qc_report_path
        target_doc.quality_score = source_doc.quality_score
        target_doc.quality_status = source_doc.quality_status
        target_doc.authority_level = source_doc.authority_level
        target_doc.permission_level = source_doc.permission_level
        target_doc.review_status = source_doc.review_status
        target_doc.copyright = source_doc.copyright
        target_doc.metadata_provenance = source_doc.metadata_provenance
        target_doc.source_kb_id = imp.source_kb_id
        target_doc.source_document_id = source_doc.document_id
        target_doc.is_imported = True

        target_file.filename = source_file.filename
        target_file.original_filename = source_file.original_filename
        target_file.file_type = source_file.file_type
        target_file.path = source_file.path
        target_file.minio_url = source_file.minio_url
        target_doc.parse_status = source_doc.parse_status
        target_file.status = source_file.status
        target_file.markdown_file = source_file.markdown_file
        target_file.content_hash = source_file.content_hash
        target_file.file_size = source_file.file_size
        target_file.processing_params = source_file.processing_params
        target_file.error_message = source_file.error_message
        target_file.source_kb_id = imp.source_kb_id
        target_file.source_file_id = source_file.file_id
        target_file.is_imported = True
        target_file.is_readonly = True

        if source_doc.parse_status not in {"parsed", "indexed"}:

            from app.services.indexing_service import IndexProjectionService

            await self._delete_graph_projection(imp.target_kb_id, target_doc.document_id)
            await IndexProjectionService().delete_document(imp.target_kb_id, target_doc, strict=False)
            await self._delete_chunks_for_document(target_doc.document_id)
            await self._delete_graph_for_document(target_doc.document_id)
            target_file.chunk_count = 0
            target_file.token_count = 0
        else:

            await self._delete_graph_projection(imp.target_kb_id, target_doc.document_id)
            await self._delete_chunks_for_document(target_doc.document_id)
            await self._delete_graph_for_document(target_doc.document_id)
            chunk_map = await self._copy_chunks(source_doc, target_doc, imp.target_kb_id)
            await self._copy_graph(source_doc, target_doc, target_file, imp.target_kb_id, chunk_map)
            await self._publish_graph_projection(imp.target_kb_id, target_doc)
            target_file.chunk_count = len(chunk_map)
        await self.session.flush()


        if source_doc.parse_status in {"indexed"}:
            from app.services.indexing_service import IndexProjectionService

            target_chunks = (
                await self.session.execute(select(KnowledgeChunk).where(KnowledgeChunk.document_id == target_doc.document_id))
            ).scalars().all()
            await IndexProjectionService().publish_document(imp.target_kb_id, target_chunks)

    async def _delete_chunks_for_document(self, document_id: str) -> None:


        await self.session.execute(
            delete(KnowledgeChunkContext).where(KnowledgeChunkContext.document_id == document_id)
        )
        chunk_ids = (
            await self.session.execute(select(KnowledgeChunk.chunk_id).where(KnowledgeChunk.document_id == document_id))
        ).scalars().all()
        if chunk_ids:
            await self.session.execute(delete(KnowledgeChunk).where(KnowledgeChunk.document_id == document_id))
        await self.session.flush()

    async def _publish_graph_projection(self, kb_id: str, document: Document) -> None:
        """把已随源库完成向量索引的图谱数据发布到目标库外部投影。"""
        entity_rows = (
            await self.session.execute(
                select(KnowledgeGraphEntity)
                .join(KnowledgeGraphEntityMention, KnowledgeGraphEntityMention.entity_id == KnowledgeGraphEntity.entity_id)
                .where(KnowledgeGraphEntityMention.document_id == document.document_id)
                .distinct()
            )
        ).scalars().all()
        triple_rows = (
            await self.session.execute(
                select(KnowledgeGraphTriple)
                .join(KnowledgeGraphTripleMention, KnowledgeGraphTripleMention.triple_id == KnowledgeGraphTriple.triple_id)
                .where(KnowledgeGraphTripleMention.document_id == document.document_id)
                .distinct()
            )
        ).scalars().all()
        if not triple_rows:
            return

        from app.services.graph_projection import GraphProjectionService

        projection = GraphProjectionService()
        await projection.delete_document(kb_id, document.document_id)
        indexed_triples = [
            row for row in triple_rows
            if row.review_status == "approved" and row.vector_status == "indexed"
        ]
        if indexed_triples:
            await projection.publish_document(kb_id, document.document_id, entity_rows, indexed_triples)

    async def _delete_graph_projection(self, kb_id: str, document_id: str) -> None:
        has_graph = (
            await self.session.execute(
                select(KnowledgeGraphEntityMention.mention_id)
                .where(KnowledgeGraphEntityMention.document_id == document_id)
                .limit(1)
            )
        ).first() is not None
        has_graph = has_graph or (
            await self.session.execute(
                select(KnowledgeGraphTripleMention.mention_id)
                .where(KnowledgeGraphTripleMention.document_id == document_id)
                .limit(1)
            )
        ).first() is not None
        if not has_graph:
            return

        from app.services.graph_projection import GraphProjectionService

        await GraphProjectionService().delete_document(kb_id, document_id)


async def notify_common_kb_change(
    kb_id: str,
    file_id: str,
    event: str,
    *,
    session: AsyncSession | None = None,
) -> None:
    """当源文件状态变化时，若其属于系统“常用知识库”，异步调度所有引用库的最终一致性同步。

    常用库之外的知识库直接返回，避免为普通文档产生无意义任务。
    """
    if not kb_id or not file_id:
        return
    if session is not None:
        service = CommonKnowledgeBaseService(session)
        try:
            common = await service.get_common_kb()
        except CommonKbError:
            return
        if common.kb_id != kb_id:
            return
        pending_count = (
            await session.execute(
                select(KnowledgeFileImport.id)
                .where(
                    KnowledgeFileImport.source_kb_id == kb_id,
                    KnowledgeFileImport.source_file_id == file_id,
                )
                .limit(1)
            )
        ).first()
        if pending_count is None:
            return
        await session.execute(
            update(KnowledgeFileImport)
            .where(
                KnowledgeFileImport.source_kb_id == kb_id,
                KnowledgeFileImport.source_file_id == file_id,
            )
            .values(sync_status="pending")
        )
        await session.commit()
    else:
        from app.db.postgres import async_session

        async with async_session() as independent_session:
            service = CommonKnowledgeBaseService(independent_session)
            try:
                common = await service.get_common_kb()
            except CommonKbError:
                return
            if common.kb_id != kb_id:
                return
            exists = (
                await independent_session.execute(
                    select(KnowledgeFileImport.id)
                    .where(
                        KnowledgeFileImport.source_kb_id == kb_id,
                        KnowledgeFileImport.source_file_id == file_id,
                    )
                    .limit(1)
                )
            ).first()
            if exists is None:
                return
            await independent_session.execute(
                update(KnowledgeFileImport)
                .where(
                    KnowledgeFileImport.source_kb_id == kb_id,
                    KnowledgeFileImport.source_file_id == file_id,
                )
                .values(sync_status="pending")
            )
            await independent_session.commit()
    try:
        from app.tasks.celery_app import celery_app

        celery_app.send_task(
            "tasks.propagate_common_kb_file_change",
            args=[kb_id, file_id, event],
        )
    except Exception:
        logger.exception("调度常用知识库同步失败 kb=%s file=%s event=%s", kb_id, file_id, event)


def _utcnow():
    from datetime import datetime, timezone

    return datetime.now(timezone.utc)
