"""阶段 10 管理功能补充接口。"""

from typing import Annotated, Any
from urllib.parse import quote

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.responses import StreamingResponse

from app.core.config import get_settings
from app.core.deps import require_roles
from app.db.postgres import get_db
from app.knowledge.chunking import list_chunk_presets, resolve_chunking_config
from app.repositories.knowledge import KnowledgeBaseRepository
from app.schemas.knowledge import DocumentChunkRequest, DocumentIndexRequest
from app.schemas.management import (
    DictionaryCreate,
    DictionaryUpdate,
    DocumentBatchRequest,
    MindmapGenerateRequest,
    SampleQuestionsGenerateRequest,
)
from app.services.common_kb_service import CommonKnowledgeBaseService
from app.services.dictionary_service import DictionaryService
from app.services.knowledge_service import KnowledgeService
from app.services.management_service import (
    AUTHORITY_LEVELS,
    DOC_TYPES,
    MATERIAL_TYPES,
    PERMISSION_LEVELS,
    ManagementService,
)
from app.services.metadata_service import MetadataService
from app.services.minio_client import ObjectStorageError, object_storage
from app.services.mindmap_service import MindmapService

router = APIRouter(tags=["后台管理补充"])
DatabaseSession = Annotated[AsyncSession, Depends(get_db)]
admin_required = Depends(require_roles("knowledge_admin", "system_admin"))


@router.get("/knowledge/chunk-presets", summary="列出分块预设")
async def chunk_presets(_user: dict = admin_required):
    return {"presets": list_chunk_presets()}


@router.post("/knowledge/chunk-presets", summary="校验分块参数")
async def validate_chunk_preset(payload: DocumentChunkRequest, _user: dict = admin_required):
    config = resolve_chunking_config(payload.model_dump(exclude_unset=True))
    return {
        "preset_id": config.preset_id,
        "chunk_strategy": config.strategy,
        "chunk_token_num": config.chunk_token_num,
        "overlapped_percent": config.overlapped_percent,
        "max_heading_depth": config.max_heading_depth,
        "delimiter": config.delimiter,
        "qa_separator": config.qa_separator,
        "material_type": config.material_type,
        "max_chars": config.max_chars,
        "hard_max_chars": config.hard_max_chars,
        "table_group_rows": config.table_group_rows,
        "strategy": config.strategy,
        "enable_parent_child": config.enable_parent_child,
        "parent_context_max_chars": config.parent_context_max_chars,
        "parent_context_hard_max_chars": config.parent_context_hard_max_chars,
        "retrieval_context_max_chars": config.retrieval_context_max_chars,
        "retrieval_context_hard_max_chars": config.retrieval_context_hard_max_chars,
    }


@router.get("/knowledge/types", summary="查询知识库元数据枚举")
async def knowledge_types(_user: dict = admin_required):
    return {
        "material_types": MATERIAL_TYPES,
        "doc_types": DOC_TYPES,
        "permission_levels": PERMISSION_LEVELS,
        "authority_levels": AUTHORITY_LEVELS,
    }


@router.get("/knowledge/stats", summary="查询知识库统计")
async def knowledge_stats(db: DatabaseSession, _user: dict = admin_required, kb_id: str | None = None):
    return await ManagementService(db).stats(kb_id)


@router.get("/documents/search", summary="搜索文献")
async def search_documents(
    db: DatabaseSession,
    _user: dict = admin_required,
    kb_id: str | None = None,
    keyword: str | None = None,
    parent_id: str | None = None,
    root_only: bool = False,
    review_status: str | None = None,
    parse_status: str | None = None,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
):
    documents, total = await ManagementService(db).search_documents(
        kb_id=kb_id,
        keyword=keyword,
        parent_id=parent_id,
        root_only=root_only,
        review_status=review_status,
        parse_status=parse_status,
        page=page,
        page_size=page_size,
    )
    return {"documents": [_doc_out(row) for row in documents], "page": page, "page_size": page_size, "total": total}


@router.get("/documents/exists", summary="检查文献是否存在")
async def document_exists(
    db: DatabaseSession,
    _user: dict = admin_required,
    document_id: str | None = None,
    title: str | None = None,
    content_hash: str | None = None,
):
    return await ManagementService(db).document_exists(
        document_id=document_id,
        title=title,
        content_hash=content_hash,
    )


@router.get("/documents/{document_id}/basic", summary="获取文献基础信息")
async def document_basic(document_id: str, db: DatabaseSession, _user: dict = admin_required):
    return await ManagementService(db).document_basic(document_id)


@router.get("/documents/{document_id}/content", summary="获取文献分块内容")
async def document_content(
    document_id: str,
    db: DatabaseSession,
    _user: dict = admin_required,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
):
    """按分页返回文献分块内容，避免大文档一次性返回导致响应过大。"""
    return await ManagementService(db).document_content(document_id, page=page, page_size=page_size)


@router.get("/documents/{document_id}/download", summary="下载原始文献文件")
async def document_download(document_id: str, db: DatabaseSession, _user: dict = admin_required):
    download = await ManagementService(db).download_document_stream(document_id)
    encoded = quote(download.filename)
    headers = {
        "Content-Disposition": f"attachment; filename*=UTF-8''{encoded}",
        "Cache-Control": "private, max-age=3600",
    }
    if download.content_hash:
        headers["ETag"] = f'"{download.content_hash}"'
    if download.file_size is not None:
        headers["Content-Length"] = str(download.file_size)
    return StreamingResponse(
        download.iterator,
        media_type=download.content_type,
        headers=headers,
    )


@router.get("/documents/{document_id}/preview-url", summary="获取原始文献预签名直连 URL")
async def document_preview_url(document_id: str, db: DatabaseSession, _user: dict = admin_required):
    """返回短期预签名 URL，浏览器直连 MinIO 预览原文（支持 Range 渐进加载）。

    文件流量不再经过后端进程，大文件预览不会占满业务带宽；
    URL 由持管理员凭据的后端签发且带过期时间，权限口径不变。
    """
    if not get_settings().minio_direct_preview_enabled:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="使用后端文件预览")
    document = await KnowledgeService(db).get_document(document_id)
    file = getattr(document, "file", None)
    minio_url = getattr(file, "minio_url", None) if file else None
    if not minio_url or not minio_url.startswith("minio://"):

        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="原始文件不支持预签名直连预览",
        )
    filename = getattr(file, "original_filename", None) or getattr(file, "filename", None) or document_id
    file_size = getattr(file, "file_size", None)

    await db.commit()
    ttl = get_settings().document_preview_url_ttl_seconds
    try:
        url = await object_storage.presigned_get_url(minio_url, expires_seconds=ttl)
    except ObjectStorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="预签名 URL 生成失败",
        ) from exc
    return {"url": url, "expires_in": ttl, "file_size": file_size, "filename": filename}


@router.post("/documents/batch", summary="批量删除文献")
async def batch_delete_documents(payload: DocumentBatchRequest, db: DatabaseSession, _user: dict = admin_required):
    return await ManagementService(db).delete_documents(payload.document_ids)


@router.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT, summary="删除文献")
async def delete_document(document_id: str, db: DatabaseSession, _user: dict = admin_required):
    service = KnowledgeService(db)
    document = await service.get_document(document_id)

    if document.is_imported or (document.file is not None and document.file.is_readonly):
        await CommonKnowledgeBaseService(db).remove_imported_file(document.kb_id, document.file_id)
    else:
        await service.delete_document(document_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/documents/task-queue/clear", summary="清空当前文档任务队列")
async def clear_document_task_queue(db: DatabaseSession, _user: dict = admin_required):
    """清空 Celery 待执行消息，并回退数据库内仍为 queued 的文档状态。"""
    try:
        return await KnowledgeService(db).clear_task_queue()
    except Exception as exc:
        await db.rollback()
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=f"任务队列暂不可用: {exc}") from exc


@router.get("/documents/parse-pending", summary="查询待解析文献")
async def list_parse_pending(
    db: DatabaseSession,
    _user: dict = admin_required,
    kb_id: str | None = None,
    parent_id: str | None = None,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
):
    documents, total = await ManagementService(db).pending_documents(
        kb_id=kb_id, kind="parse", page=page, page_size=page_size, parent_id=parent_id
    )
    return {"documents": [_doc_out(row) for row in documents], "page": page, "page_size": page_size, "total": total}


@router.post("/documents/parse-pending", summary="批量投递待解析文献")
async def dispatch_parse_pending(
    db: DatabaseSession,
    _user: dict = admin_required,
    kb_id: str | None = None,
    parent_id: str | None = None,
):
    return await ManagementService(db).dispatch_pending_parse(kb_id=kb_id, parent_id=parent_id)


@router.get("/documents/index-pending", summary="查询待索引文献")
async def list_index_pending(
    db: DatabaseSession,
    _user: dict = admin_required,
    kb_id: str | None = None,
    parent_id: str | None = None,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=200),
):
    documents, total = await ManagementService(db).pending_documents(
        kb_id=kb_id, kind="index", page=page, page_size=page_size, parent_id=parent_id
    )
    return {"documents": [_doc_out(row) for row in documents], "page": page, "page_size": page_size, "total": total}


@router.post("/documents/index-pending", summary="清空旧数据并批量重建索引")
async def dispatch_index_pending(
    db: DatabaseSession,
    _user: dict = admin_required,
    kb_id: str | None = None,
    parent_id: str | None = None,
    payload: DocumentIndexRequest | None = None,
):
    """先清空范围内旧入库数据，再按本次配置批量投递重建任务。"""
    return await ManagementService(db).dispatch_pending_index(
        kb_id=kb_id,
        params=payload.model_dump(exclude_unset=True) if payload else None,
        parent_id=parent_id,
    )


@router.post("/knowledge/databases/{kb_id}/documents/index", summary="批量构建知识库索引")
async def build_kb_index(
    kb_id: str,
    db: DatabaseSession,
    _user: dict = admin_required,
    parent_id: str | None = None,
    payload: DocumentIndexRequest | None = None,
):
    """批量构建知识库索引；payload 为可选的入库参数配置。"""
    return await ManagementService(db).dispatch_pending_index(
        kb_id=kb_id,
        params=payload.model_dump(exclude_unset=True) if payload else None,
        parent_id=parent_id,
    )


@router.get("/metadata/quality-report", summary="查询元数据质量报告")
async def metadata_quality_report(db: DatabaseSession, _user: dict = admin_required):
    repo = KnowledgeBaseRepository(db)
    review_rows = await repo.review_task_status_counts()
    pending_chunks = await repo.count_chunks_pending_review()
    missing_permission = await repo.count_chunks_missing_permission()
    return {
        "review_tasks": {row[0]: int(row[1]) for row in review_rows},
        "pending_chunks": pending_chunks,
        "missing_permission": missing_permission,
    }


@router.post("/metadata/review-queue/{item_id}/approve", summary="通过字段审核")
async def metadata_approve_item(
    item_id: str,
    db: DatabaseSession,
    user: dict = admin_required,
    value: Any | None = Form(default=None),
    comment: str | None = Form(default=None),
):
    review = await MetadataService(db).decide_review(
        item_id,
        decision="approved",
        operator_id=_operator_id(user),
        comment=comment,
        value=value,
    )
    await db.commit()
    return review


@router.post("/metadata/review-queue/{item_id}/reject", summary="拒绝字段审核")
async def metadata_reject_item(
    item_id: str,
    db: DatabaseSession,
    user: dict = admin_required,
    comment: str | None = Form(default=None),
):
    review = await MetadataService(db).decide_review(
        item_id,
        decision="rejected",
        operator_id=_operator_id(user),
        comment=comment,
    )
    await db.commit()
    return review


@router.post("/metadata/review-queue/{item_id}/needs-revision", summary="退回字段审核")
async def metadata_needs_revision_item(
    item_id: str,
    db: DatabaseSession,
    user: dict = admin_required,
    comment: str | None = Form(default=None),
):
    review = await MetadataService(db).decide_review(
        item_id,
        decision="needs_revision",
        operator_id=_operator_id(user),
        comment=comment,
    )
    await db.commit()
    return review


@router.get("/dictionaries", summary="列出词典")
async def list_dictionaries(
    db: DatabaseSession,
    _user: dict = admin_required,
    dict_type: str | None = None,
    keyword: str | None = None,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
):
    items, total = await DictionaryService(db).list(dict_type=dict_type, keyword=keyword, page=page, page_size=page_size)
    return {"items": items, "page": page, "page_size": page_size, "total": total}


@router.post("/dictionaries", status_code=status.HTTP_201_CREATED, summary="新增词典词条")
async def create_dictionary(
    payload: DictionaryCreate,
    db: DatabaseSession,
    user: dict = admin_required,
):
    row = await DictionaryService(db).create(
        dict_type=payload.dict_type,
        term=payload.term,
        normalized_term=payload.normalized_term,
        aliases=payload.aliases,
        attributes=payload.attributes,
        version=payload.version,
        source="manual",
        created_by=_operator_id(user),
    )
    await db.commit()
    return DictionaryService.out(row)


@router.get("/dictionaries/{dictionary_id}", summary="获取最新词典词条")
async def get_dictionary(dictionary_id: str, db: DatabaseSession, _user: dict = admin_required):
    return DictionaryService.out(await DictionaryService(db).get_latest(dictionary_id))


@router.put("/dictionaries/{dictionary_id}", summary="更新词典并生成新版本")
async def update_dictionary(
    dictionary_id: str,
    payload: DictionaryUpdate,
    db: DatabaseSession,
    user: dict = admin_required,
):
    row = await DictionaryService(db).update(
        dictionary_id,
        term=payload.term,
        normalized_term=payload.normalized_term,
        aliases=payload.aliases,
        attributes=payload.attributes,
        is_active=payload.is_active,
        created_by=_operator_id(user),
    )
    await db.commit()
    return DictionaryService.out(row)


@router.delete("/dictionaries/{dictionary_id}", status_code=status.HTTP_204_NO_CONTENT, summary="停用词典词条")
async def delete_dictionary(dictionary_id: str, db: DatabaseSession, _user: dict = admin_required):
    await DictionaryService(db).deactivate(dictionary_id)
    await db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/dictionaries/{dictionary_id}/versions", summary="查询词典版本记录")
async def dictionary_versions(dictionary_id: str, db: DatabaseSession, _user: dict = admin_required):
    return {"versions": await DictionaryService(db).versions(dictionary_id)}


@router.post("/dictionaries/import", summary="CSV 导入词典")
async def import_dictionary_csv(
    db: DatabaseSession,
    user: dict = admin_required,
    file: UploadFile = File(..., description="CSV 文件"),
):
    content = (await file.read()).decode("utf-8-sig")
    count = await DictionaryService(db).import_csv(content, source=file.filename, created_by=_operator_id(user))
    await db.commit()
    return {"imported": count, "status": "success"}


@router.post("/knowledge/databases/{kb_id}/mindmap/generate", summary="生成知识导图")
async def generate_mindmap(
    kb_id: str,
    db: DatabaseSession,
    payload: MindmapGenerateRequest | None = None,
    _user: dict = admin_required,
):
    result = await MindmapService(db).generate(
        kb_id,
        file_ids=payload.file_ids if payload else None,
        incremental=payload.incremental if payload else False,
    )
    await db.commit()
    return result


@router.get("/knowledge/databases/{kb_id}/mindmap", summary="获取知识导图")
async def get_mindmap(kb_id: str, db: DatabaseSession, _user: dict = admin_required):
    return await MindmapService(db).get(kb_id)


@router.post("/knowledge/databases/{kb_id}/mindmap/diff", summary="计算知识导图增量")
async def diff_mindmap(
    kb_id: str,
    db: DatabaseSession,
    payload: MindmapGenerateRequest | None = None,
    _user: dict = admin_required,
):
    result = await MindmapService(db).diff(kb_id, file_ids=payload.file_ids if payload else None)
    await db.commit()
    return result


@router.post("/knowledge/databases/{kb_id}/sample-questions/generate", summary="生成示例问题")
async def generate_sample_questions(
    kb_id: str,
    payload: SampleQuestionsGenerateRequest,
    db: DatabaseSession,
    _user: dict = admin_required,
):
    questions = await MindmapService(db).generate_sample_questions(
        kb_id,
        file_ids=payload.file_ids,
        count=payload.count,
    )
    await db.commit()
    return {"sample_questions": questions}


def _doc_out(document) -> dict[str, Any]:
    file = getattr(document, "file", None)
    return {
        "document_id": document.document_id,
        "file_id": document.file_id,
        "kb_id": document.kb_id,
        "parent_id": getattr(file, "parent_id", None),
        "is_folder": bool(getattr(file, "is_folder", False)),
        "filename": getattr(file, "filename", document.title or document.document_id),
        "original_filename": getattr(file, "original_filename", None),
        "status": getattr(file, "status", document.parse_status),
        "parse_status": document.parse_status,
        "review_status": document.review_status,
        "content_hash": getattr(file, "content_hash", None),
        "file_size": getattr(file, "file_size", None),
        "path": getattr(file, "path", None),
        "minio_url": getattr(file, "minio_url", None),
        "ocr_engine": document.ocr_engine,
        "processing_params": getattr(file, "processing_params", None),
        "error_message": getattr(file, "error_message", None),
        "is_imported": bool(getattr(document, "is_imported", False) or getattr(file, "is_imported", False)),
        "is_readonly": bool(getattr(file, "is_readonly", False)),
        "created_at": document.created_at,
        "updated_at": document.updated_at,
    }


def _operator_id(user: dict) -> str | None:
    value = user.get("sub") or user.get("uid") or user.get("username")
    return str(value) if value else None
