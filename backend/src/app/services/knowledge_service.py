"""知识库管理服务。

负责知识库配置的默认值、权限边界和 Repository 编排，后续解析、索引、图谱构建均以此处
创建的 kb_id 作为租户隔离边界。
"""

import asyncio
import hashlib
import io
import logging
import mimetypes
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from uuid import uuid4

from fastapi import HTTPException, status
from sqlalchemy import event
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.postgres import async_session
from app.knowledge.manager import KnowledgeBaseManager
from app.models.knowledge import (
    Document,
    DocumentProcessTask,
    KnowledgeBase,
    KnowledgeFile,
    new_prefixed_id,
)
from app.repositories.graph_persistence import GraphPersistenceRepository
from app.repositories.knowledge import KnowledgeBaseRepository
from app.schemas.knowledge import (
    DocumentMetadataUpdate,
    KnowledgeBaseCreate,
    KnowledgeBaseUpdate,
)
from app.services.gpu_monitor import gpu_gate_blocked
from app.services.common_kb_service import (
    COMMON_KB_NAME,
    CommonKbNotFound,
    CommonKnowledgeBaseService,
    notify_common_kb_change,
)
from app.services.graph_projection import GraphProjectionService
from app.services.indexing_service import IndexProjectionService
from app.services.metadata_service import MetadataService
from app.services.mindmap_service import MindmapService
from app.services.minio_client import (
    MinioObjectStorage,
    ObjectStorageError,
    object_storage,
)
from app.tasks.celery_app import celery_app

settings = get_settings()
logger = logging.getLogger(__name__)


DOCUMENT_PREVIEW_MARKDOWN_MAX_BYTES = 256 * 1024

DEFAULT_QUERY_PARAMS = {
    "search_mode": "hybrid",
    "final_top_k": 10,
    "recall_top_k": 50,
    "bm25_top_k": 50,
    "similarity_threshold": 0.2,
    "use_reranker": True,
    "use_graph_retrieval": False,
    "graph_top_k": 20,
    "graph_weight": 1.0,
    "rrf_k": 60,
}

DEFAULT_ADDITIONAL_PARAMS = {
    "chunk_preset_id": "book",
    "chunk_parser_config": {
        "chunk_token_num": 512,
        "overlapped_percent": 15,
    },
}

DEFAULT_SHARE_CONFIG = {"access_level": "admin", "roles": ["knowledge_admin", "system_admin"]}
DEFAULT_REVIEW_STATUS = "pending"
DEFAULT_PARSE_STATUS = "pending"
PREVIEW_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
MAX_ZIP_ENTRY_BYTES = 512 * 1024 * 1024


@dataclass
class SystemKbInitResult:
    """系统知识库初始化结果。

    storage_ready 为 False 表示知识库记录已就绪，但 Qdrant/ES 等外部存储尚未可用，
    需要待存储恢复后重试（对外表现为可继续使用，但检索/入库暂不可用）。
    """

    kb: KnowledgeBase
    created: bool
    storage_ready: bool
    storage_error: str | None = None


async def _revert_dispatch_failure(
    document_id: str,
    celery_task_id: str,
    *,
    parse_status: str | None,
    file_status: str | None,
    error_message: str,
) -> None:
    """Celery 提交失败后的补偿事务，避免文档停留在排队中。"""

    async with async_session() as session:
        repo = KnowledgeBaseRepository(session)

        task = await repo.get_task_by_celery_id(celery_task_id)

        if task is not None and task.status in {"queued", "running"}:
            task.status = "failed"
            task.error_message = error_message
            task.finished_at = datetime.now(UTC)

        document = await repo.get_document(document_id)

        if document is not None and parse_status is not None and document.parse_status == "queued":
            document.parse_status = parse_status

        if document is not None:
            knowledge_file = await repo.get_file(document.file_id)
            if knowledge_file is not None and knowledge_file.status == "queued":
                knowledge_file.status = file_status or "uploaded"
                knowledge_file.error_message = error_message
        await session.commit()


class KnowledgeService:
    """知识库管理应用服务。"""

    def __init__(
        self,
        session: AsyncSession,
        *,
        manager: KnowledgeBaseManager | None = None,
        storage: MinioObjectStorage | None = None,
        graph_projection: GraphProjectionService | None = None,
        index_projection: IndexProjectionService | None = None,
    ):
        self.session = session
        self.repo = KnowledgeBaseRepository(session)
        self.manager = manager or KnowledgeBaseManager(session)
        self.storage = storage or object_storage
        self.graph_projection = graph_projection or GraphProjectionService()
        self.index_projection = index_projection or IndexProjectionService()
        self._uncommitted_object_urls: list[str] = []

    async def list_databases(self):
        """列出全部知识库。"""
        return await self.repo.list_all()

    async def initialize_system_kb(self) -> "SystemKbInitResult":
        """幂等初始化系统知识库（常用知识库）：已存在则复用，并重试外部存储初始化。

        返回是否本次新建、以及外部存储（Qdrant/ES）是否就绪。识别口径与
        CommonKnowledgeBaseService.get_common_kb 一致（is_system 标记或名称匹配）。
        外部存储暂不可用时仅告警不回滚记录，待存储就绪后由后续操作重试，
        避免"存储抖动导致系统库创建失败、管理端无库可用"。
        """
        created = False
        try:
            kb = await CommonKnowledgeBaseService(self.session).get_common_kb()
        except CommonKbNotFound:
            defaults = {
                "description": COMMON_KB_NAME,
                "embedding_model_spec": settings.embedding_model,
                "llm_model_spec": settings.llm_model,
                "query_params": {**DEFAULT_QUERY_PARAMS},
                "additional_params": _deep_merge(DEFAULT_ADDITIONAL_PARAMS, {"kb_type": "qdrant"}),
                "share_config": DEFAULT_SHARE_CONFIG,
                "is_system": True,
            }
            kb = await self.repo.create(name=COMMON_KB_NAME, created_by=None, defaults=defaults)
            created = True

        storage_ready = True
        storage_error: str | None = None
        try:
            await self.manager.initialize_database_storage(kb)
        except Exception as exc:
            storage_ready = False
            storage_error = str(exc)
            logger.warning("系统知识库外部存储初始化失败，待存储就绪后由后续操作重试", exc_info=True)
        await self.session.commit()
        if created:
            logger.info("系统知识库「%s」已自动创建：%s", COMMON_KB_NAME, kb.kb_id)
        return SystemKbInitResult(
            kb=kb,
            created=created,
            storage_ready=storage_ready,
            storage_error=storage_error,
        )

    async def ensure_common_kb(self):
        """启动时确保系统知识库（常用知识库）存在：已存在则原样返回，否则自动创建。

        兼容旧调用点，行为与 initialize_system_kb 一致（外部存储失败仅告警）。
        """
        return (await self.initialize_system_kb()).kb

    async def get_database(self, kb_id: str):
        """获取知识库，不存在时返回 404。"""
        kb = await self.repo.get_by_kb_id(kb_id)
        if kb is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="知识库不存在")
        return kb

    async def create_database(self, payload: KnowledgeBaseCreate, user: dict):
        """创建知识库，默认绑定当前配置中的模型服务规格。"""
        defaults = {
            "description": payload.description,
            "embedding_model_spec": payload.embedding_model_spec or settings.embedding_model,
            "llm_model_spec": settings.llm_model,
            "query_params": {**DEFAULT_QUERY_PARAMS, **(payload.query_params or {})},
            "additional_params": _deep_merge(
                DEFAULT_ADDITIONAL_PARAMS,
                {**(payload.additional_params or {}), "kb_type": "qdrant"},
            ),
            "share_config": payload.share_config or DEFAULT_SHARE_CONFIG,
        }
        kb = await self.repo.create(name=payload.name, created_by=_user_id(user), defaults=defaults)
        try:
            await self.manager.initialize_database_storage(kb)
            await self.session.commit()
        except Exception:
            await self.session.rollback()
            raise
        return kb

    async def update_database(self, kb_id: str, payload: KnowledgeBaseUpdate):
        """更新知识库基础配置。"""
        kb = await self.get_database(kb_id)
        self._ensure_editable_database(kb)
        data = payload.model_dump(exclude_unset=True)
        for field, value in data.items():
            setattr(kb, field, value)
        await self.session.commit()
        await self.session.refresh(kb)
        return kb

    async def delete_database(self, kb_id: str) -> None:
        """删除知识库；数据库外部投影删除将在后续同步任务中补齐。"""
        kb = await self.get_database(kb_id)
        self._ensure_editable_database(kb)
        await self.manager.delete_database_storage(kb)
        await self.repo.delete(kb)
        await self.session.commit()

    async def update_query_params(self, kb_id: str, query_params: dict):
        """替换知识库默认检索参数。"""
        kb = await self.get_database(kb_id)
        self._ensure_editable_database(kb)
        kb.query_params = query_params
        await self.session.commit()
        await self.session.refresh(kb)
        return kb

    async def update_sample_questions(self, kb_id: str, sample_questions: list[str]):
        """更新知识库示例问题。"""
        kb = await self.get_database(kb_id)
        self._ensure_editable_database(kb)
        kb.sample_questions = sample_questions
        await self.session.commit()
        await self.session.refresh(kb)
        return kb

    async def register_document(
        self,
        *,
        filename: str,
        file_content: bytes | None = None,
        created_by: str | None,
        source_file: BinaryIO | None = None,
        content_type: str | None = None,
        kb_id: str | None = None,
        parent_id: str | None = None,
        processing_params: dict | None = None,
        storage_path: str | None = None,
        ocr_engine: str | None = None,
        relative_path: str | None = None,
    ) -> Document:
        """登记上传文件并同步创建知识文件与文献记录。

        未指定 kb_id 时保持隔离态，不允许进入解析和索引。
        ocr_engine 记录上传时选择的 OCR 引擎，供后续解析任务使用。
        """
        from app.schemas.ocr import OCR_ENGINE_IDS

        if (file_content is None) == (source_file is None):
            raise ValueError("register_document 必须提供 file_content 或 source_file 之一")
        target_parent_id = await self._validate_parent(kb_id, parent_id)

        for folder_name in self._relative_folder_parts(relative_path or filename):

            target_parent_id = (await self._ensure_folder(kb_id, target_parent_id, folder_name, created_by)).file_id
        if source_file is not None:
            content_hash, file_size = _inspect_source_file(source_file)
        else:
            content = file_content or b""
            content_hash, file_size = _sha256(content), len(content)
            source_file = io.BytesIO(content)

        if ocr_engine is not None and ocr_engine not in OCR_ENGINE_IDS:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"不支持的 OCR 引擎: {ocr_engine}",
            )
        existing = await self.repo.get_file_by_hash(kb_id, content_hash)
        if existing is not None:
            document = await self.repo.get_document_by_file_id(existing.file_id)
            if document is None:
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="已存在物理文件，但缺少对应文献记录")
            await self.session.refresh(document)
            return document

        stored_path = storage_path
        stored_minio_url = storage_path
        uploaded_object_url: str | None = None
        if stored_path is None:
            try:
                object_name = _upload_object_name(filename, kb_id)
                guessed_type = content_type or mimetypes.guess_type(filename)[0]
                effective_content_type = guessed_type or "application/octet-stream"
                uploaded_object_url = await self.storage.put_file(
                    object_name,
                    source_file,
                    length=file_size,
                    content_type=effective_content_type,
                )
                stored_path = object_name
                stored_minio_url = uploaded_object_url
                self._uncommitted_object_urls.append(uploaded_object_url)
            except ObjectStorageError:
                if settings.app_env == "production":
                    raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="对象存储不可用")
                local_path = _persist_local_upload(filename, source_file, kb_id)
                stored_path = str(local_path)
                stored_minio_url = str(local_path)
                self._uncommitted_object_urls.append(str(local_path))

        processing_params = {**(processing_params or {})}
        if ocr_engine:
            processing_params["ocr_engine"] = ocr_engine

        knowledge_file = KnowledgeFile(
            file_id=new_prefixed_id("file"),
            kb_id=kb_id,
            parent_id=target_parent_id,
            filename=filename,
            original_filename=filename,
            file_type=_suffix(filename),
            path=stored_path,
            minio_url=stored_minio_url,
            markdown_file=None,
            status="uploaded",
            content_hash=content_hash,
            file_size=file_size,
            chunk_count=0,
            token_count=0,
            processing_params=processing_params or {},
            is_folder=False,
            created_by=created_by,
            updated_by=created_by,
        )
        document = Document(
            document_id=new_prefixed_id("doc"),
            file_id=knowledge_file.file_id,
            kb_id=kb_id,
            title=Path(filename).stem,
            uploader_id=created_by,
            parse_status=DEFAULT_PARSE_STATUS,
            review_status=DEFAULT_REVIEW_STATUS,
            ocr_engine=ocr_engine,
        )
        await self.repo.add_document_with_file(knowledge_file, document)
        await MetadataService(self.session).initialize_document(document, knowledge_file)
        try:
            await self.session.flush()
        except Exception:
            if uploaded_object_url is not None:
                try:
                    await self.storage.delete_object(uploaded_object_url)
                except ObjectStorageError:

                    pass
            raise
        await self.session.refresh(document)


        document.file = knowledge_file
        return document

    async def cleanup_uncommitted_objects(self, *, since: int | None = None) -> list[str]:
        """请求取消、提交失败或客户端断开时，清理本次服务实例新写入的对象。"""
        pending = list(dict.fromkeys(self._uncommitted_object_urls))
        selected = pending if since is None else pending[since:]
        remaining = [url for url in pending if url not in set(selected)]
        self._uncommitted_object_urls.clear()
        self._uncommitted_object_urls.extend(remaining)
        for url in selected:
            try:
                if url.startswith("minio://"):
                    await self.storage.delete_object(url)
                    continue
                await _delete_local_upload(url)
            except Exception:

                continue
        return selected

    def mark_objects_committed(self) -> None:
        self._uncommitted_object_urls.clear()

    @property
    def uncommitted_count(self) -> int:
        return len(self._uncommitted_object_urls)

    @staticmethod
    def _normalize_folder_name(name: str) -> str:
        value = name.strip()

        if not value or value in {".", ".."} or any(char in value for char in "/\\"):
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="文件夹名称不能为空且不能包含 / 或 \\")
        return value

    @staticmethod
    def _relative_folder_parts(relative_path: str) -> tuple[str, ...]:
        path = PurePosixPath(relative_path.replace("\\", "/"))
        if path.is_absolute() or ".." in path.parts:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=f"上传路径非法: {relative_path}")

        return tuple(part for part in path.parts[:-1] if part not in {"", "."})

    async def _validate_parent(self, kb_id: str | None, parent_id: str | None) -> str | None:
        if parent_id is None:
            return None
        parent = await self.repo.get_file(parent_id)
        if parent is None or not parent.is_folder or parent.kb_id != kb_id:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="目标文件夹不存在")
        return parent.file_id

    async def _ensure_folder(self, kb_id: str | None, parent_id: str | None, name: str, created_by: str | None) -> Document:
        folder_name = self._normalize_folder_name(name)
        existing = await self.repo.find_folder(kb_id, parent_id, folder_name)
        if existing is not None:
            return existing

        knowledge_file = KnowledgeFile(
            file_id=new_prefixed_id("file"),
            kb_id=kb_id,
            parent_id=parent_id,
            filename=folder_name,
            original_filename=folder_name,
            status="folder",
            is_folder=True,
            processing_params={},
            created_by=created_by,
            updated_by=created_by,
        )
        document = Document(
            document_id=new_prefixed_id("doc"),
            file_id=knowledge_file.file_id,
            kb_id=kb_id,
            title=folder_name,
            uploader_id=created_by,
            parse_status=DEFAULT_PARSE_STATUS,
            review_status=DEFAULT_REVIEW_STATUS,
        )
        await self.repo.add_document_with_file(knowledge_file, document)
        await self.session.flush()
        await self.session.refresh(document)
        document.file = knowledge_file
        return document

    async def create_folder(self, *, kb_id: str, parent_id: str | None, name: str, created_by: str | None) -> Document:
        await self.get_database(kb_id)
        parent_id = await self._validate_parent(kb_id, parent_id)
        document = await self._ensure_folder(kb_id, parent_id, name, created_by)
        await self.session.commit()
        return document

    async def rename_folder(self, document_id: str, name: str) -> Document:
        document = await self.get_document(document_id)
        folder = document.file
        if folder is None or not folder.is_folder:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="目标不是文件夹")
        folder_name = self._normalize_folder_name(name)
        existing = await self.repo.find_sibling_folder_id(folder.kb_id, folder.parent_id, folder_name, document_id)
        if existing is not None:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="同级文件夹已存在")
        folder.filename = folder_name
        folder.original_filename = folder_name
        document.title = folder_name
        await self.session.commit()
        await self.session.refresh(document)
        document.file = folder
        return document

    async def delete_folder(self, document_id: str) -> None:
        root = await self.get_document(document_id)
        root_folder = root.file
        if root_folder is None or not root_folder.is_folder:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="目标不是文件夹")

        files = await self.repo.list_files_by_kb(root_folder.kb_id)
        children = {root_folder.file_id}
        changed = True
        while changed:
            changed = False
            for file in files:
                if file.parent_id in children and file.file_id not in children:
                    children.add(file.file_id)
                    changed = True



        imported_children = {
            file.file_id
            for file in files
            if file.file_id in children
            and (
                getattr(file, "is_imported", False)
                or getattr(file, "is_shared_ref", False)
                or getattr(file, "is_readonly", False)
            )
        }
        own_children = children - imported_children

        documents = await self.repo.list_documents_by_file_ids(own_children)
        file_by_id = {file.file_id: file for file in files}
        deleted_source_refs = [
            (document.kb_id, document.file_id)
            for document in documents
            if document.kb_id is not None
        ]

        for document in documents:
            if document.kb_id is not None and document.file is not None and not document.file.is_folder:
                await self.graph_projection.delete_document(document.kb_id, document.document_id)
                await self.index_projection.delete_document(document.kb_id, document)

        for file in files:
            if file.file_id not in own_children and file.parent_id in own_children:
                file.parent_id = root_folder.parent_id
        if root_folder.kb_id is not None:
            await MindmapService(self.session).prune_removed_files(root_folder.kb_id, list(own_children))
        for file in file_by_id.values():
            if file.file_id in own_children:
                await self._cleanup_file_objects(file, file.file_id)

        await self.repo.delete_documents_by_file_ids(own_children)
        await self.repo.delete_files_by_file_ids(own_children)
        await self.session.commit()
        for kb_id, file_id in deleted_source_refs:
            await notify_common_kb_change(kb_id, file_id, "delete", session=self.session)

    async def register_zip_archive(
        self,
        *,
        content: bytes | None = None,
        source_file: BinaryIO | None = None,
        filename: str,
        created_by: str | None,
        kb_id: str | None = None,
        parent_id: str | None = None,
        ocr_engine: str | None = None,
    ) -> list[Document]:
        """解压 ZIP 压缩包并逐个登记为文献；单个成员失败不阻断整包，登记为上传失败记录。

        仅展开一层：压缩包内成员为普通文件时逐个登记；嵌套 zip 成员会按失败记录提示。
        """

        if (content is None) == (source_file is None):
            raise ValueError("register_zip_archive 必须提供 content 或 source_file 之一")
        if source_file is None:
            source_file = io.BytesIO(content or b"")
        source_file.seek(0)
        try:
            archive = zipfile.ZipFile(source_file)
        except zipfile.BadZipFile as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"无效的 ZIP 压缩包: {exc}") from exc

        created: list[Document] = []
        with archive:
            members = [member for member in archive.infolist() if not member.is_dir()]
            if not members:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="ZIP 压缩包内没有文件")
            for member in members:
                entry_name = member.filename
                try:
                    member_path = PurePosixPath(entry_name)
                    if member_path.is_absolute() or ".." in member_path.parts:
                        raise ValueError(f"压缩包包含非法路径: {entry_name}")
                    if member_path.suffix.lower() == ".zip":
                        raise ValueError("不支持压缩包内嵌套 zip，请单独上传")
                    if member.file_size > MAX_ZIP_ENTRY_BYTES:
                        raise ValueError(f"压缩包成员超过大小上限 {MAX_ZIP_ENTRY_BYTES} 字节")
                    member_temp_path: Path | None = None
                    try:
                        with tempfile.NamedTemporaryFile(delete=False) as target:
                            member_temp_path = Path(target.name)
                            with archive.open(member) as member_source:
                                copied = 0
                                while chunk := member_source.read(1024 * 1024):
                                    copied += len(chunk)
                                    if copied > MAX_ZIP_ENTRY_BYTES:
                                        raise ValueError(f"压缩包成员超过大小上限 {MAX_ZIP_ENTRY_BYTES} 字节")
                                    target.write(chunk)
                            target.flush()
                            target.seek(0)
                            document = await self.register_document(
                                filename=member_path.name,
                                source_file=target,
                                created_by=created_by,
                                kb_id=kb_id,
                                parent_id=parent_id,
                                ocr_engine=ocr_engine,
                                relative_path=entry_name,
                            )
                    finally:
                        if member_temp_path is not None:
                            member_temp_path.unlink(missing_ok=True)
                    created.append(document)
                except Exception as exc:
                    created.append(
                        await self.register_failed_upload(
                            filename=PurePosixPath(entry_name).name,
                            error_message=f"解压登记失败: {exc}",
                            created_by=created_by,
                            kb_id=kb_id,
                            parent_id=parent_id,
                        )
                    )
        return created

    async def register_failed_upload(
        self,
        *,
        filename: str,
        error_message: str,
        created_by: str | None,
        kb_id: str | None = None,
        parent_id: str | None = None,
    ) -> Document:
        """登记一次失败的上传，让前端列表展示“上传失败”状态并可重试/删除。"""
        knowledge_file = KnowledgeFile(
            file_id=new_prefixed_id("file"),
            kb_id=kb_id,
            parent_id=parent_id,
            filename=filename,
            original_filename=filename,
            file_type=_suffix(filename),
            path=None,
            minio_url=None,
            markdown_file=None,
            status="error_uploading",
            content_hash=None,
            file_size=None,
            chunk_count=0,
            token_count=0,
            processing_params={},
            is_folder=False,
            error_message=error_message,
            created_by=created_by,
            updated_by=created_by,
        )
        document = Document(
            document_id=new_prefixed_id("doc"),
            file_id=knowledge_file.file_id,
            kb_id=kb_id,
            title=Path(filename).stem,
            uploader_id=created_by,
            parse_status="pending",
            review_status="pending",
        )
        await self.repo.add_document_with_file(knowledge_file, document)
        await self.session.flush()
        await self.session.refresh(document)
        document.file = knowledge_file
        return document

    async def archive_document(self, kb_id: str, document_id: str) -> Document:
        """将隔离区文献原子归档到目标知识库。

        同内容文献已存在时返回目标库中的既有记录，并移除隔离区重复登记；已归属其他
        知识库的文献不允许直接迁移。
        """
        if await self.repo.get_by_kb_id(kb_id) is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="知识库不存在")
        document = await self.get_document(document_id)
        if document.kb_id == kb_id:
            return document
        if document.kb_id is not None:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="文献已归属其他知识库")

        knowledge_file = await self.repo.get_file(document.file_id)
        if knowledge_file is None:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="文献缺少物理文件记录")
        content_hash = knowledge_file.content_hash
        if not content_hash:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="文献缺少内容哈希，无法安全归档")

        existing_file = await self.repo.get_file_by_hash(kb_id, content_hash)
        if existing_file is not None and existing_file.file_id != knowledge_file.file_id:
            existing = await self.repo.get_document_by_file_id(existing_file.file_id)
            if existing is None:
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="目标知识库存在无文献记录的重复文件")
            await self._cleanup_file_objects(knowledge_file, document_id)
            await self.repo.delete_document(document)
            await self.repo.delete_file(knowledge_file)
            await self.session.commit()
            return existing

        document.kb_id = kb_id
        knowledge_file.kb_id = kb_id
        try:
            await self.session.commit()
        except IntegrityError:
            await self.session.rollback()
            existing_file = await self.repo.get_file_by_hash(kb_id, content_hash)
            if existing_file is None:
                raise
            existing = await self.repo.get_document_by_file_id(existing_file.file_id)
            if existing is None:
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="目标知识库存在无文献记录的重复文件")
            return existing
        await self.session.refresh(document)
        return document

    async def delete_document(self, document_id: str) -> None:
        """删除文献登记、业务记录及其对象存储产物。

        Qdrant/ES/Neo4j 投影由后续同步任务统一清理；本方法先保证 PostgreSQL
        权威记录与 MinIO 原始/解析对象不残留。
        """
        document = await self.get_document(document_id)
        knowledge_file = await self.repo.get_file(document.file_id)
        self._ensure_not_imported(document)
        if knowledge_file is not None and knowledge_file.is_folder:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="请使用文件夹删除接口")
        if document.kb_id is not None:
            await MindmapService(self.session).prune_removed_files(document.kb_id, [document.file_id])
            await self.graph_projection.delete_document(document.kb_id, document.document_id)
            await self.index_projection.delete_document(document.kb_id, document)
        if knowledge_file is not None:
            await self._cleanup_file_objects(knowledge_file, document_id)
        await self.repo.delete_document(document)
        if knowledge_file is not None:
            await self.repo.delete_file(knowledge_file)
        if document.kb_id is not None:

            await self.session.flush()
            await GraphPersistenceRepository(self.session).delete_orphan_graph_items(document.kb_id)
        await self.session.commit()
        await notify_common_kb_change(document.kb_id, document.file_id, "delete", session=self.session)

    async def list_documents(
        self,
        *,
        kb_id: str | None = None,
        review_status: str | None = None,
        parse_status: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ):
        """分页查询文档与总数。"""
        documents, total = await self.repo.list_documents(
            kb_id=kb_id,
            review_status=review_status,
            parse_status=parse_status,
            page=page,
            page_size=page_size,
        )
        return documents, total

    async def get_document(self, document_id: str):
        """获取单篇文档详情。"""
        document = await self.repo.get_document(document_id)
        if document is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="文档不存在")
        return document

    @staticmethod
    def _ensure_editable_database(kb) -> None:
        if getattr(kb, "is_system", False) or kb.name == COMMON_KB_NAME:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="系统知识库（常用知识库）不可编辑或删除")

    @staticmethod
    def _ensure_not_imported(document) -> None:
        file = getattr(document, "file", None)
        if (
            getattr(document, "is_imported", False)
            or getattr(file, "is_imported", False)
            or getattr(file, "is_readonly", False)
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="常用知识库导入文件为只读引用，仅允许移除引用",
            )

    async def get_parse_result(self, document_id: str) -> dict:
        """返回文档解析状态与对应文件信息。"""
        document = await self.get_document(document_id)
        file = getattr(document, "file", None)
        return {
            "document_id": document.document_id,
            "file_id": document.file_id,
            "kb_id": document.kb_id,
            "filename": getattr(file, "filename", document.title or document.document_id),
            "original_filename": getattr(file, "original_filename", None),
            "status": getattr(file, "status", document.parse_status),
            "parse_status": document.parse_status,
            "review_status": document.review_status,
            "content_hash": getattr(file, "content_hash", None),
            "file_size": getattr(file, "file_size", None),
            "path": getattr(file, "path", None),
            "minio_url": getattr(file, "minio_url", None),
            "raw_markdown_path": document.raw_markdown_path,
            "fixed_markdown_path": document.fixed_markdown_path,
            "qc_report_path": document.qc_report_path,
            "contains_image": document.contains_image,
            "image_count": document.image_count,
            "contains_table": document.contains_table,
            "table_count": document.table_count,
            "metadata_provenance": document.metadata_provenance or {},
            "created_at": document.created_at,
            "updated_at": document.updated_at,
        }

    async def get_document_preview(self, document_id: str) -> dict:
        """返回文档预览信息，并读取当前修复版 Markdown。"""
        document = await self.get_document(document_id)
        file = getattr(document, "file", None)
        filename = getattr(file, "filename", document.title or document.document_id)
        markdown: str | None = None
        fixed_markdown_path = document.fixed_markdown_path
        original_filename = getattr(file, "original_filename", None)
        original_available = bool(getattr(file, "minio_url", None) or getattr(file, "path", None))

        await self.session.commit()

        markdown_truncated = False
        if document.parse_status in {"parsed", "indexed"} and fixed_markdown_path:
            try:

                if hasattr(self.storage, "get_object_prefix"):
                    raw = await self.storage.get_object_prefix(
                        fixed_markdown_path, DOCUMENT_PREVIEW_MARKDOWN_MAX_BYTES + 1
                    )
                    markdown_truncated = len(raw) > DOCUMENT_PREVIEW_MARKDOWN_MAX_BYTES
                    raw = raw[:DOCUMENT_PREVIEW_MARKDOWN_MAX_BYTES]
                else:
                    raw = await self.storage.get_object(fixed_markdown_path)
                    markdown_truncated = len(raw) > DOCUMENT_PREVIEW_MARKDOWN_MAX_BYTES
                    raw = raw[:DOCUMENT_PREVIEW_MARKDOWN_MAX_BYTES]
                try:
                    markdown = raw.decode("utf-8")
                except UnicodeDecodeError:

                    while raw:
                        raw = raw[:-1]
                        try:
                            markdown = raw.decode("utf-8")
                            markdown_truncated = True
                            break
                        except UnicodeDecodeError:
                            continue
                    else:
                        markdown = ""
                        markdown_truncated = bool(raw)
            except ObjectStorageError as exc:
                raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="解析产物暂时无法读取") from exc

        return {
            "document_id": document.document_id,
            "filename": filename,
            "original_filename": original_filename,
            "parse_status": document.parse_status,
            "original_available": original_available,
            "raw_markdown_path": document.raw_markdown_path,
            "fixed_markdown_path": fixed_markdown_path,
            "markdown": markdown,
            "markdown_truncated": markdown_truncated,
        }

    async def get_document_preview_asset(self, document_id: str, asset_path: str) -> tuple[bytes, str]:
        """读取当前文档解析目录内的图片，供双栏预览安全代理。"""
        document = await self.get_document(document_id)
        if document.parse_status not in {"parsed", "indexed"}:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="文献尚未解析完成")
        if not document.fixed_markdown_path:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="文献缺少解析后的 Markdown")

        normalized_path = asset_path.replace("\\", "/").lstrip("/")
        path_parts = PurePosixPath(normalized_path).parts
        if not normalized_path or any(part in {"", ".", ".."} for part in path_parts):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="图片路径不合法")

        allowed_prefixes = [f"parsed/{document_id}/"]
        if getattr(document, "is_imported", False) and document.source_document_id:

            allowed_prefixes.append(f"parsed/{document.source_document_id}/")
        object_name = (
            normalized_path
            if any(normalized_path.startswith(prefix) for prefix in allowed_prefixes)
            else f"parsed/{document_id}/{normalized_path}"
        )
        object_path = PurePosixPath(object_name)
        if not any(object_name.startswith(prefix) for prefix in allowed_prefixes) or object_path.suffix.lower() not in PREVIEW_IMAGE_EXTENSIONS:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="仅允许读取当前文献的解析图片")


        await self.session.commit()
        try:
            content = await self.storage.get_object(self.storage.object_url(object_name))
        except ObjectStorageError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="解析图片暂时无法读取") from exc

        content_type = mimetypes.guess_type(object_name)[0] or "application/octet-stream"
        return content, content_type

    async def get_document_markdown(self, document_id: str) -> dict:
        """返回完整（非截断）的 fixed_markdown 内容，供编辑器加载。"""
        document = await self.get_document(document_id)
        if document.parse_status not in {"parsed", "indexed"}:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="文献尚未解析完成")
        if document.parse_status == "indexed":
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="已入库文档不支持编辑 Markdown")
        fixed_markdown_path = document.fixed_markdown_path
        if not fixed_markdown_path:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="文献缺少解析后的 Markdown")

        await self.session.commit()
        try:
            raw = await self.storage.get_object(fixed_markdown_path)
        except ObjectStorageError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="解析产物暂时无法读取") from exc

        return {
            "document_id": document.document_id,
            "markdown": raw.decode("utf-8"),
            "fixed_markdown_path": fixed_markdown_path,
        }

    async def save_document_markdown(self, document_id: str, content: str) -> dict:
        """将编辑后的 Markdown 写回 MinIO，覆盖 fixed_markdown_path。

        编辑后 review_status 重置为 pending，需重新审核才进检索/图谱。
        """
        document = await self.get_document(document_id)
        self._ensure_not_imported(document)
        if document.parse_status not in {"parsed", "indexed"}:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="文献尚未解析完成")
        if document.parse_status == "indexed":
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="已入库文档不支持编辑 Markdown")
        fixed_markdown_path = document.fixed_markdown_path
        if not fixed_markdown_path:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="文献缺少解析后的 Markdown")


        _, object_name = self.storage.parse_object_url(fixed_markdown_path)
        try:
            await self.storage.put_object(
                object_name,
                content.encode("utf-8"),
                content_type="text/markdown",
            )
        except ObjectStorageError as exc:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Markdown 保存失败") from exc


        document.review_status = "pending"
        await self.session.commit()

        return {
            "document_id": document.document_id,
            "fixed_markdown_path": fixed_markdown_path,
        }

    async def update_document_metadata(
        self,
        document_id: str,
        payload: DocumentMetadataUpdate,
        *,
        operator_id: str | None = None,
    ):
        """更新普通元数据；L3 字段只能走字段审核接口。"""
        document = await self.get_document(document_id)
        self._ensure_not_imported(document)
        fields = payload.model_dump(exclude_unset=True)
        if fields:
            await MetadataService(self.session).manual_update(document, fields, operator_id)
        await self.session.commit()
        await self.session.refresh(document)

        await notify_common_kb_change(document.kb_id, document.file_id, "review", session=self.session)
        await self.session.refresh(document)
        return document

    async def update_document_ocr_engine(
        self,
        document_id: str,
        ocr_engine: str,
        *,
        operator_id: str | None = None,
    ) -> Document:
        """修改文献后续解析使用的 OCR 引擎。"""
        from app.schemas.ocr import OCR_ENGINE_IDS

        if ocr_engine not in OCR_ENGINE_IDS:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=f"不支持的 OCR 引擎: {ocr_engine}")
        document = await self.get_document(document_id)
        self._ensure_not_imported(document)
        active = await self._find_active_task(document_id, "parse")
        if active is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="文档正在解析中，不能修改 OCR 引擎",
            )
        knowledge_file = await self.repo.get_file(document.file_id)
        document.ocr_engine = ocr_engine
        if knowledge_file is not None:
            processing_params = dict(knowledge_file.processing_params or {})
            processing_params["ocr_engine"] = ocr_engine
            knowledge_file.processing_params = processing_params
        await self.session.commit()
        await self.session.refresh(document)
        if knowledge_file is not None:
            document.file = knowledge_file
        return document

    async def update_folder_ocr_engine(
        self,
        document_id: str,
        ocr_engine: str,
        *,
        operator_id: str | None = None,
    ) -> Document:
        """批量修改文件夹下所有文献后续解析使用的 OCR 引擎。

        递归收集目标文件夹及其所有子文件夹下的文献，统一更新 document.ocr_engine，
        并同步记录 processing_params 便于后续解析任务读取。文件夹自身也记录该引擎，
        供前端进入目录后高亮展示。
        """
        from app.schemas.ocr import OCR_ENGINE_IDS

        if ocr_engine not in OCR_ENGINE_IDS:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"不支持的 OCR 引擎: {ocr_engine}",
            )

        folder_document = await self.get_document(document_id)
        folder = folder_document.file
        if folder is None or not folder.is_folder:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="目标不是文件夹")


        files = await self.repo.list_files_by_kb(folder.kb_id)
        children = {folder.file_id}
        changed = True
        while changed:
            changed = False
            for file in files:
                if file.parent_id in children and file.file_id not in children:
                    children.add(file.file_id)
                    changed = True

        target_documents = await self.repo.list_documents_by_file_ids(children)


        active_parse_ids = await self.repo.list_active_parse_document_ids(
            [d.document_id for d in target_documents]
        )
        if active_parse_ids:
            active = next((d for d in target_documents if d.document_id in active_parse_ids), None)
            label = (active.title or active.document_id) if active is not None else ""
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"文件夹内文献「{label}」正在解析中，不能修改 OCR 引擎",
            )

        file_by_id = {file.file_id: file for file in files}
        for target in target_documents:
            if getattr(target, "is_imported", False) or getattr(target.file, "is_readonly", False):
                continue
            target.ocr_engine = ocr_engine
            knowledge_file = file_by_id.get(target.file_id)
            if knowledge_file is not None:
                params = dict(knowledge_file.processing_params or {})
                params["ocr_engine"] = ocr_engine
                knowledge_file.processing_params = params

        await self.session.commit()
        await self.session.refresh(folder_document)
        folder_document.file = folder
        return folder_document

    async def review_document(
        self,
        document_id: str,
        review_status: str,
        review_comment: str | None = None,
        *,
        operator_id: str | None = None,
    ):
        """人工审核文档；approved 前强制完成 L3 必审字段。"""
        document = await self.get_document(document_id)
        self._ensure_not_imported(document)
        await MetadataService(self.session).record_document_review(
            document,
            review_status,
            review_comment=review_comment,
            operator_id=operator_id,
        )
        if review_status != "approved" and document.kb_id is not None:
            await self.graph_projection.delete_document(document.kb_id, document.document_id)
            await self.index_projection.delete_document(document.kb_id, document)
        await self.session.commit()
        await self.session.refresh(document)

        await notify_common_kb_change(document.kb_id, document.file_id, "review", session=self.session)
        await self.session.refresh(document)
        return document

    async def _get_dispatchable_document(self, document_id: str, *, require_approved: bool = False, require_parsed: bool = False) -> Document:
        """校验异步处理任务的文档归属与前置状态。"""
        document = await self.get_document(document_id)
        self._ensure_not_imported(document)
        if document.kb_id is None:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="文档尚未归档到知识库")
        if require_parsed and document.parse_status not in {"parsed", "indexed"}:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="文档尚未解析完成")
        if require_approved and document.review_status != "approved":
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="文档尚未审核通过")
        return document
    async def _clear_parse_artifacts(self, document_id: str) -> None:
        """重新解析前清除旧的分块与解析产物，避免残留旧数据。"""
        await self.repo.clear_parse_artifacts(document_id)

    async def reset_document_index(self, document: Document) -> None:
        """重新入库前清空该文档的分块、检索投影与图谱权威数据。

        解析产物必须保留：重新入库只重新分块/向量化，不重新 OCR。图谱权威
        数据需在 chunk 删除前重置，因为该过程会回写 chunk 的图谱构建状态。
        """
        document_id = document.document_id
        kb_id = document.kb_id
        if kb_id is None:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="文档尚未归档到知识库")


        await self.index_projection.delete_document(kb_id, document_id, strict=True)
        await self.graph_projection.delete_document(kb_id, document_id)
        await GraphPersistenceRepository(self.session).reset_document(document)


        await self.repo.reset_chunks_and_reviews(document_id)

        knowledge_file = await self.repo.get_file(document.file_id)
        document.parse_status = "parsed"
        if knowledge_file is not None:
            knowledge_file.status = "parsed"
            knowledge_file.chunk_count = 0
            knowledge_file.token_count = 0
            knowledge_file.error_message = None

    async def _find_active_task(self, document_id: str, step: str) -> DocumentProcessTask | None:
        """查询文档同步骤的进行中任务，用于重复提交拦截。"""
        return await self.repo.get_active_task(document_id, step)

    def _register_after_commit_dispatch(
        self,
        signature,
        *,
        document_id: str,
        celery_task_id: str,
        fallback_parse_status: str | None,
        fallback_file_status: str | None,
    ) -> None:
        """数据库提交成功后才发送 Celery 任务；回滚则取消回调。"""
        if not hasattr(self.session, "sync_session"):
            signature.apply_async()
            return
        sync_session = self.session.sync_session
        dispatch_state = {"finished": False}

        def after_commit(_) -> None:
            if dispatch_state["finished"]:
                return
            dispatch_state["finished"] = True
            try:
                signature.apply_async()
            except Exception as exc:

                try:
                    celery_app.control.revoke(celery_task_id, terminate=False)
                except Exception:
                    pass
                error_message = f"任务投递失败，已回退文档状态: {exc}"
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    loop = None
                if loop is not None:
                    loop.create_task(
                        _revert_dispatch_failure(
                            document_id,
                            celery_task_id,
                            parse_status=fallback_parse_status,
                            file_status=fallback_file_status,
                            error_message=error_message,
                        )
                    )
                raise

        def after_rollback(_) -> None:
            if dispatch_state["finished"]:
                return
            dispatch_state["finished"] = True

        event.listen(sync_session, "after_commit", after_commit)
        event.listen(sync_session, "after_rollback", after_rollback)

    async def _next_sort_order(self) -> int:
        """返回当前任务队列中的下一个顺序号（队尾追加）。"""
        current = await self.repo.max_active_task_sort_order()
        return int(current or 0) + 1

    async def _has_running_task(self) -> bool:
        """是否存在正在执行的任务；串行队列下新任务必须等它完成后再投递。"""
        return await self.repo.count_tasks_by_status_exact("running") > 0

    async def _queue_process_task(
        self,
        task,
        *,
        document: Document,
        knowledge_file: KnowledgeFile | None,
        step: str,
        kwargs: dict,
        parse_status: str | None = None,
        file_status: str = "queued",
        created_by: str | None = None,
        dispatch_extra: dict | None = None,
    ) -> str:
        """先落库 queued 任务，再通过事务回调投递。

        created_by 记录任务提交人；sort_order 决定串行队列中的执行顺序。
        如果当前已有任务正在执行，则不立即投递，等待队列调度器在任务完成后再
        投递，保证同一时刻最多只有一个任务在运行、不打断正在执行的任务。
        """
        signature = task.s(**kwargs) if hasattr(task, "s") else None
        frozen_result = signature.freeze() if signature is not None else None
        if frozen_result is None:
            celery_task_id = None
        elif hasattr(frozen_result, "id"):
            celery_task_id = frozen_result.id
        else:
            celery_task_id = frozen_result
        fallback_parse_status = "pending" if parse_status == "queued" else None
        fallback_file_status = knowledge_file.status if knowledge_file is not None else None

        process_task = DocumentProcessTask(
            task_id=new_prefixed_id("task"),
            document_id=document.document_id,
            step=step,
            status="queued",
            celery_task_id=celery_task_id,
            created_by=created_by,
            sort_order=await self._next_sort_order(),
            dispatch_kwargs={**dict(kwargs), **(dispatch_extra or {})},
        )
        await self.repo.add_process_task(process_task)
        if parse_status is not None:
            document.parse_status = parse_status
        if knowledge_file is not None:
            knowledge_file.status = file_status
            knowledge_file.error_message = None

        if signature is None:
            try:
                celery_task_id = task.delay(**kwargs).id
            except Exception:
                await self.session.rollback()
                raise
            process_task.celery_task_id = celery_task_id

        if hasattr(self.session, "flush"):
            await self.session.flush()


        running = await self._has_running_task()
        gpu_blocked = gpu_gate_blocked(step)
        if signature is not None and not running and not gpu_blocked:
            self._register_after_commit_dispatch(
                signature,
                document_id=document.document_id,
                celery_task_id=celery_task_id,
                fallback_parse_status=fallback_parse_status,
                fallback_file_status=fallback_file_status,
            )
        await self.session.commit()
        return celery_task_id

    async def start_parse_document(
        self,
        document_id: str,
        file_path: str,
        mode: str = "ocr",
        backend: str | None = None,
        created_by: str | None = None,
    ) -> dict:
        """投递文档解析任务；backend 缺省时使用文献登记时选择的 OCR 引擎。

        同文档已有排队/解析中任务时直接返回重复提示。任务先落库为 queued，
        数据库事务提交成功后才发送到 Celery，避免状态与队列不一致。
        created_by 记录任务提交人，供任务管理展示。
        """
        from app.schemas.ocr import normalize_ocr_backend
        from app.tasks.knowledge import parse_document as parse_document_task

        document = await self._get_dispatchable_document(document_id)
        ocr_backend = normalize_ocr_backend(backend or document.ocr_engine)

        existing = await self._find_active_task(document_id, "parse")

        if document.parse_status in {"queued", "parsing"} or existing is not None:
            return {
                "document_id": document_id,
                "task_type": "parse",
                "celery_task_id": existing.celery_task_id if existing else None,
                "status": "running",
                "duplicate": True,
                "message": "该文献正在解析中，请勿重复提交",
            }

        active_index = await self._find_active_task(document_id, "index")
        if active_index is not None:
            return {
                "document_id": document_id,
                "task_type": "parse",
                "celery_task_id": active_index.celery_task_id,
                "status": "running",
                "duplicate": True,
                "message": "该文献正在入库中，不能同时启动解析",
            }


        await self._clear_parse_artifacts(document_id)
        document.raw_markdown_path = None
        document.fixed_markdown_path = None
        document.qc_report_path = None
        document.heading_schema_path = None
        document.page_count = None
        document.contains_image = False
        document.contains_table = False
        document.image_count = 0
        document.table_count = 0
        document.quality_status = None



        document.review_status = "pending"
        document.reviewer_id = None
        document.reviewed_at = None
        document.review_comment = None
        document.document_version = (getattr(document, "document_version", 1) or 1) + 1
        if getattr(document, "metadata_provenance", None):
            provenance = dict(document.metadata_provenance)
            old_review = provenance.get("review_status")
            if old_review is not None:
                provenance["review_status"] = {
                    "source": old_review.get("source", "manual"),
                    "confidence": old_review.get("confidence", 1.0),
                    "evidence": "重新解析触发，需重新人工审核",
                    "review_status": "pending",
                    "value": "pending",
                    "updated_at": datetime.now(UTC).isoformat(),
                }
            document.metadata_provenance = provenance


        if getattr(document, "kb_id", None) is not None and getattr(document, "parse_status", None) == "indexed":
            try:
                await self.index_projection.delete_document(document.kb_id, document.document_id)
                await self.graph_projection.delete_document(document.kb_id, document.document_id)
            except Exception:
                logger.exception("重新解析撤下索引/图谱投影失败 document_id=%s", document_id)

        knowledge_file = await self.repo.get_file(document.file_id)
        celery_task_id = await self._queue_process_task(
            parse_document_task,
            document=document,
            knowledge_file=knowledge_file,
            step="parse",
            kwargs={
                "document_id": document_id,
                "file_path": file_path,
                "mode": mode,
                "backend": ocr_backend,
            },
            parse_status="queued",
            created_by=created_by,
        )
        return {"document_id": document_id, "task_type": "parse", "celery_task_id": celery_task_id, "status": "queued"}

    async def start_build_document_index(
        self, document_id: str, params: dict | None = None, created_by: str | None = None
    ) -> dict:
        """投递文档索引构建任务。

        params 为可选的入库参数配置（参考 Yuxi 入库参数：chunk_preset_id +
        chunk_parser_config），会持久化到文件处理参数并在本次入库时立即生效。

        同文档已有排队/入库中任务时直接返回重复提示；入库参数、queued 任务
        和文档状态在同一事务内提交，提交成功后再投递 Celery。
        created_by 记录任务提交人，供任务管理展示。
        """
        from app.tasks.knowledge import (
            ingest_document as ingest_document_task,
        )

        document = await self._get_dispatchable_document(document_id, require_approved=True, require_parsed=True)
        knowledge_file = await self.repo.get_file(document.file_id)
        existing = await self._find_active_task(document_id, "index")

        if (knowledge_file is not None and knowledge_file.status in {"queued", "indexing"}) or existing is not None:
            return {
                "document_id": document_id,
                "task_type": "index",
                "celery_task_id": existing.celery_task_id if existing else None,
                "status": "running",
                "duplicate": True,
                "message": "该文献正在入库中，请勿重复提交",
            }

        if params:
            await self._persist_index_params(document, params)
        celery_task_id = await self._queue_process_task(
            ingest_document_task,
            document=document,
            knowledge_file=knowledge_file,
            step="index",
            kwargs={"document_id": document_id, "override_params": params or None},
            created_by=created_by,
        )
        return {"document_id": document_id, "task_type": "index", "celery_task_id": celery_task_id, "status": "queued"}

    async def _persist_index_params(self, document: Document, params: dict) -> None:
        """把入库分块参数合并到文件 processing_params，供重入库沿用。"""
        knowledge_file = await self.repo.get_file(document.file_id)
        if knowledge_file is None:
            return
        merged = _merge_index_params(knowledge_file.processing_params, params)
        knowledge_file.processing_params = merged

    async def start_annotate_document_metadata(self, document_id: str) -> dict:
        """投递文档级 L2 元数据标注任务。"""
        from app.tasks.metadata import annotate_document_metadata

        await self._get_dispatchable_document(document_id, require_parsed=True)
        task = annotate_document_metadata.delay(document_id=document_id)
        return {
            "document_id": document_id,
            "task_type": "annotate_document_metadata",
            "celery_task_id": task.id,
            "status": "queued",
        }

    async def start_annotate_chunks(self, document_id: str) -> dict:
        """投递 chunk 级 L2 语义标注任务。"""
        from app.tasks.metadata import annotate_chunks

        await self._get_dispatchable_document(document_id, require_parsed=True)
        task = annotate_chunks.delay(document_id=document_id)
        return {"document_id": document_id, "task_type": "annotate_chunks", "celery_task_id": task.id, "status": "queued"}

    async def start_extract_entities(self, document_id: str, created_by: str | None = None) -> dict:
        """投递图谱抽取任务；先落库 queued 任务行再投递（与 parse/index 一致，任务管理立即可见）。"""
        from app.tasks.knowledge import extract_entities as extract_entities_task

        document = await self._get_dispatchable_document(document_id, require_approved=True, require_parsed=True)
        celery_task_id = await self._queue_process_task(
            extract_entities_task,
            document=document,
            knowledge_file=None,
            step="graph_extract",
            kwargs={"document_id": document_id},
            created_by=created_by,
        )
        return {"document_id": document_id, "task_type": "graph_extract", "celery_task_id": celery_task_id, "status": "queued"}

    async def list_buildable_documents(self, kb_id: str) -> list[dict]:
        """返回当前知识库中可构建图谱的文档（存在未构建的 approved/kg_enabled chunk）。"""
        await self.get_database(kb_id)
        rows = await self.repo.list_buildable_document_rows(kb_id)
        return [
            {"document_id": row[0], "title": row[1] or row[0], "pending_chunks": row[2]}
            for row in rows
        ]

    async def start_extract_kb_entities(
        self,
        kb_id: str,
        document_ids: list[str] | None = None,
        created_by: str | None = None,
    ) -> dict:
        """为一个知识库批量投递可执行的知识图谱抽取任务，可只构建指定文档。

        document_ids 为空时构建全部「存在未构建 chunk」的文档；否则只构建选中文档；
        每个任务先落库 queued 任务行再投递，任务管理立即可见。
        """
        from app.tasks.knowledge import extract_entities as extract_entities_task

        await self.get_database(kb_id)
        documents = await self.repo.list_buildable_documents(kb_id)
        if document_ids:
            selected = set(document_ids)
            documents = [document for document in documents if document.document_id in selected]
        if not documents:
            return {
                "kb_id": kb_id,
                "task_type": "graph_extract_batch",
                "queued_count": 0,
                "document_ids": [],
                "celery_task_ids": [],
                "status": "empty",
                "message": "没有可构建的文档：需要已解析且审核通过的文档，且分块已开启 kg_enabled（图谱）。",
            }
        task_ids = []
        for document in documents:

            remaining = await self.repo.count_pending_graph_chunks(document.document_id)

            await self.repo.reset_unbuilt_chunk_extraction(document.document_id)
            celery_task_id = await self._queue_process_task(
                extract_entities_task,
                document=document,
                knowledge_file=None,
                step="graph_extract",
                kwargs={"document_id": document.document_id},
                dispatch_extra={"graph_build_total": int(remaining)},
                created_by=created_by,
            )
            task_ids.append(celery_task_id)
        return {
            "kb_id": kb_id,
            "task_type": "graph_extract_batch",
            "queued_count": len(task_ids),
            "document_ids": [document.document_id for document in documents],
            "celery_task_ids": task_ids,
            "status": "queued",
        }

    async def clear_task_queue(self) -> dict:
        """清空 Celery 当前待执行队列，并回退数据库中的排队状态。"""
        purged_result = celery_app.control.purge()
        if isinstance(purged_result, dict):
            purged = sum(int(value or 0) for value in purged_result.values())
        else:
            purged = int(purged_result or 0)

        queued_tasks = await self.repo.list_queued_tasks()
        if queued_tasks:
            document_ids = {task.document_id for task in queued_tasks}
            documents = {row.document_id: row for row in await self.repo.get_documents_by_ids(list(document_ids))}
            file_ids = {row.file_id for row in documents.values()}
            files = {row.file_id: row for row in await self.repo.get_files_by_ids(list(file_ids))}

            for task in queued_tasks:
                task.status = "failed"
                task.error_message = "任务队列已清空，排队任务已取消"
                task.finished_at = datetime.now(UTC)
                if task.started_at is None:
                    task.started_at = task.finished_at

                document = documents.get(task.document_id)
                if document is None:
                    continue
                knowledge_file = files.get(document.file_id)
                if document.parse_status == "queued":
                    document.parse_status = "pending"
                if knowledge_file is not None and knowledge_file.status == "queued":
                    knowledge_file.status = "indexed" if document.parse_status == "indexed" else (
                        "parsed" if document.parse_status in {"parsed", "failed"} else "uploaded"
                    )
                    knowledge_file.error_message = "任务队列已清空，排队任务已取消"

        await self.session.commit()
        return {"purged_messages": purged, "cancelled_tasks": len(queued_tasks), "status": "cleared"}

    async def list_tasks(self, *, task_type: str | None = None, status: str | None = None, page: int = 1, page_size: int = 20):
        """查询文档处理任务列表。"""
        return await self.repo.list_tasks(task_type=task_type, status=status, page=page, page_size=page_size)

    async def get_task(self, task_id: str):
        """查询单个文档处理任务。"""
        task = await self.repo.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="任务不存在")
        return task

    async def retry_task(self, task_id: str) -> dict:
        """根据历史任务类型重新投递异步任务。"""
        from app.tasks.knowledge import (
            clean_markdown as clean_markdown_task,
        )
        from app.tasks.knowledge import (
            extract_headings as extract_headings_task,
        )
        from app.tasks.knowledge import (
            fix_headings as fix_headings_task,
        )
        from app.tasks.knowledge import (
            quality_check as quality_check_task,
        )
        from app.tasks.metadata import (
            annotate_chunks as annotate_chunks_task,
        )
        from app.tasks.metadata import (
            annotate_document_metadata as annotate_document_metadata_task,
        )

        pipeline_retry_tasks = {
            "extract_headings": extract_headings_task,
            "quality_check": quality_check_task,
            "fix_headings": fix_headings_task,
            "clean_markdown": clean_markdown_task,
            "annotate_document_metadata": annotate_document_metadata_task,
            "annotate_chunks": annotate_chunks_task,
        }
        task = await self.get_task(task_id)
        document = await self.repo.get_document(task.document_id)
        if document is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="文档不存在")

        if task.step == "parse":
            knowledge_file = await self.repo.get_file(document.file_id)
            file_path = knowledge_file.minio_url or knowledge_file.path if knowledge_file else None
            if not file_path:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="缺少可重试的文件路径")
            queued = await self.start_parse_document(
                document.document_id, file_path, created_by=task.created_by
            )
        elif task.step == "index":
            queued = await self.start_build_document_index(
                document.document_id, created_by=task.created_by
            )
        elif task.step == "chunk_document":

            queued = await self.start_build_document_index(
                document.document_id, created_by=task.created_by
            )
        elif task.step == "graph_extract":
            queued = await self.start_extract_entities(document.document_id)
        elif task.step in pipeline_retry_tasks:
            queued_task = pipeline_retry_tasks[task.step].delay(document_id=document.document_id)
            queued = {
                "document_id": document.document_id,
                "task_type": task.step,
                "celery_task_id": queued_task.id,
                "status": "queued",
            }
        else:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="不支持的任务类型")

        return {**queued, "retry_of": task_id}

    async def _cleanup_file_objects(self, knowledge_file: KnowledgeFile, document_id: str) -> None:
        """清理上传对象与解析产物；失败不阻断数据库删除。

        导入/共享引用文件的对象存储与解析产物属于源知识库，绝不能在此处删除，
        否则会破坏源文件。此方法只清理本知识库自有上传的产物。
        """
        if (
            getattr(knowledge_file, "is_imported", False)
            or getattr(knowledge_file, "is_shared_ref", False)
            or getattr(knowledge_file, "is_readonly", False)
        ):
            return
        try:
            minio_url = getattr(knowledge_file, "minio_url", None)
            file_path = getattr(knowledge_file, "path", None)
            if minio_url and minio_url.startswith("minio://"):
                await self.storage.delete_object(minio_url)
                await self.storage.delete_prefix(f"parsed/{document_id}/")
            elif file_path:
                local_path = Path(file_path)
                local_root = Path(__file__).resolve().parents[2] / "data" / "knowledge_uploads"
                if local_root in local_path.resolve().parents:
                    local_path.unlink(missing_ok=True)
        except ObjectStorageError:

            pass


def _user_id(user: dict) -> str | None:

    return str(user.get("sub") or user.get("uid") or user.get("username") or "") or None


def _merge_index_params(existing: dict | None, params: dict) -> dict:
    """合并入库参数到文件 processing_params（Yuxi 风格：chunk_preset_id + chunk_parser_config）。"""
    merged = dict(existing or {})
    if params.get("chunk_strategy") == "qa_structure":
        return {"chunk_strategy": "qa_structure"}
    if params.get("chunk_strategy") in {"structured", "parent_child", "context_retrieval"}:
        merged["chunk_strategy"] = params["chunk_strategy"]
    if params.get("chunk_preset_id"):
        merged["chunk_preset_id"] = params["chunk_preset_id"]
    incoming_parser = params.get("chunk_parser_config")
    if isinstance(incoming_parser, dict) and incoming_parser:
        parser = dict(merged.get("chunk_parser_config") or {})
        for key, value in incoming_parser.items():
            if value is not None:
                parser[key] = value
        merged["chunk_parser_config"] = parser
    return merged


def _deep_merge(base: dict, override: dict) -> dict:
    """合并嵌套配置，保证默认分块与图谱配置不会被部分覆盖清空。"""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _inspect_source_file(source_file: BinaryIO) -> tuple[str, int]:
    """流式计算哈希与大小，并把文件指针复位供对象存储二次读取。"""
    digest = hashlib.sha256()
    size = 0
    source_file.seek(0)
    while chunk := source_file.read(1024 * 1024):
        digest.update(chunk)
        size += len(chunk)
    source_file.seek(0)
    return digest.hexdigest(), size


def _upload_object_name(filename: str, kb_id: str | None) -> str:
    """生成不可预测且无路径逃逸的上传对象键。"""
    safe_filename = re.sub(r"[\\/]+", "_", filename.strip()) or "upload"
    safe_filename = re.sub(r"[\r\n\x00]+", "", safe_filename)
    scope = kb_id or "isolated"
    return f"knowledge_uploads/{scope}/{uuid4().hex}/{safe_filename}"


def _persist_local_upload(filename: str, source_file: BinaryIO, kb_id: str | None) -> Path:
    """开发环境 MinIO 不可用时的本地回退，不用于生产。"""
    base_dir = Path(__file__).resolve().parents[2] / "data" / "knowledge_uploads"
    target_dir = base_dir / (kb_id or "isolated") / uuid4().hex
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / Path(filename).name
    source_file.seek(0)
    with target_path.open("wb") as target:
        shutil.copyfileobj(source_file, target, length=1024 * 1024)
    source_file.seek(0)
    return target_path


async def _delete_local_upload(path_value: str) -> None:
    """只允许删除开发回退目录内的上传文件，避免清理函数变成任意文件删除。"""
    base_dir = (Path(__file__).resolve().parents[2] / "data" / "knowledge_uploads").resolve()
    target = Path(path_value).resolve()
    if not target.is_relative_to(base_dir) or target == base_dir or not target.is_file():
        return
    target.unlink()


def _suffix(filename: str) -> str | None:
    suffix = Path(filename).suffix.lower().lstrip(".")
    return suffix or None
