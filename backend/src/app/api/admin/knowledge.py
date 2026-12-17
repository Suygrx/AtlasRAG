"""后台知识库与文献管理接口。"""


from typing import Annotated





from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)


from pydantic import BaseModel, Field


from sqlalchemy.ext.asyncio import AsyncSession


from app.core.deps import require_roles


from app.db.postgres import get_db


from app.models.knowledge import KnowledgeFile


from app.repositories.knowledge import KnowledgeBaseRepository
from app.repositories.visualization import VisualizationGraphRepository



from app.schemas.knowledge import (
    DocumentArchiveRequest,
    DocumentFolderCreate,
    DocumentFolderRename,
    DocumentIndexRequest,
    DocumentListOut,
    DocumentMetadataUpdate,
    DocumentOcrEngineUpdate,
    DocumentParseResultOut,
    DocumentPreviewOut,
    DocumentUploadOut,
    KnowledgeBaseCreate,
    KnowledgeBaseListOut,
    KnowledgeBaseOut,
    KnowledgeBaseUpdate,
    KnowledgeFileImportOut,
    KnowledgeFileImportRequest,
    MetadataChangeLogOut,
    MetadataProvenanceOut,
    MetadataReviewDecisionRequest,
    MetadataReviewListOut,
    MetadataReviewOut,
    MetadataRollbackRequest,
    ParseStatus,
    QueryParamsUpdate,
    ReviewStatus,
    SampleQuestionsUpdate,
    SystemKnowledgeBaseInitOut,
    TaskDispatchOut,
    TaskListOut,
    TaskOut,
    TaskStatus,
    TaskType,
    VisualizationGraphConfigItem,
    VisualizationGraphConfigOut,
    VisualizationGraphConfigSet,
)


from app.schemas.search import SearchRequest, SearchResponse


from app.services.common_kb_service import (
    CommonKbError,
    CommonKnowledgeBaseService,
    notify_common_kb_change,
)


from app.services.graph_projection import GraphProjectionService


from app.services.graph_service import GraphService


from app.services.knowledge_service import KnowledgeService


from app.services.metadata_service import MetadataService


from app.services.model_registry import (
    list_chat_models as list_chat_models_for_admin,
)
from app.services.model_registry import (
    list_embedding_models as list_embedding_models_for_admin,
)


from app.services.retrieval_service import RetrievalError, RetrievalService


router = APIRouter(tags=["后台管理"])


class GraphBuildStartRequest(BaseModel):
    """图谱构建启动请求：可选指定只构建的文档。"""


    document_ids: list[str] | None = Field(default=None, max_length=200)


class MarkdownUpdateRequest(BaseModel):
    """编辑后 Markdown 保存请求体。"""

    content: str = Field(min_length=1, max_length=2_000_000)





admin_required = Depends(require_roles("knowledge_admin", "system_admin"))



class UploadClientDisconnected(Exception):
    """客户端在上传提交前断开连接。"""



@router.get("/knowledge/embedding-models", summary="列出嵌入模型并探测可用性")




async def list_embedding_models(db: Annotated[AsyncSession, Depends(get_db)], _user: dict = admin_required):
    """返回当前环境配置的嵌入模型，并探测健康状态供前端下拉展示。

    超级管理员停用的模型会被标记为不可用（available=False），管理员不可选用。
    """

    models = await list_embedding_models_for_admin(db)

    return {"models": models}


@router.get("/knowledge/llm-models", summary="列出对话模型并探测可用性")
async def list_llm_models(db: Annotated[AsyncSession, Depends(get_db)], _user: dict = admin_required):
    """返回当前环境配置的对话模型及健康状态，供图谱抽取配置选择。"""

    models = await list_chat_models_for_admin(db)
    return {"models": models}



@router.get("/knowledge/databases", response_model=KnowledgeBaseListOut, summary="列出知识库")
async def list_knowledge_databases(db: Annotated[AsyncSession, Depends(get_db)], _user: dict = admin_required):
    """返回管理员可管理的知识库列表。"""

    rows = await KnowledgeService(db).list_databases()

    return {"databases": rows}



@router.get("/knowledge/databases/{kb_id}/graph-build/documents", summary="列出可构建图谱的文档")
async def list_graph_build_documents(
    kb_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
):
    """返回当前知识库中可构建图谱的文档列表（含待构建 chunk 数），供前端勾选。"""

    return {"documents": await KnowledgeService(db).list_buildable_documents(kb_id)}


@router.post("/knowledge/databases", response_model=KnowledgeBaseOut, status_code=status.HTTP_201_CREATED, summary="创建知识库")
async def create_knowledge_database(
    payload: KnowledgeBaseCreate,
    db: Annotated[AsyncSession, Depends(get_db)],
    user: dict = admin_required,
):
    """创建统一知识底座配置，模型规格来自服务端环境配置。"""

    return await KnowledgeService(db).create_database(payload, user)


@router.get("/knowledge/databases/accessible", response_model=KnowledgeBaseListOut, summary="列出可访问知识库")
async def list_accessible_databases(db: Annotated[AsyncSession, Depends(get_db)], _user: dict = admin_required):
    """当前阶段管理端与可访问列表一致，后续按 share_config 细化。"""

    rows = await KnowledgeService(db).list_databases()
    return {"databases": rows}


@router.post(
    "/knowledge/common-kb/init",
    response_model=SystemKnowledgeBaseInitOut,
    summary="初始化系统知识库（常用知识库）",
)
async def init_common_knowledge_base(db: Annotated[AsyncSession, Depends(get_db)], _user: dict = admin_required):
    """幂等初始化系统知识库：不存在时自动创建「常用知识库」，已存在则复用并重试外部存储。

    供管理端"暂无知识库"空态的一键初始化使用。外部存储（Qdrant/ES）暂不可用时
    不阻断创建，仅通过 storage_ready/storage_error 返回可诊断的状态。
    """
    result = await KnowledgeService(db).initialize_system_kb()
    return SystemKnowledgeBaseInitOut(
        kb=KnowledgeBaseOut.model_validate(result.kb),
        created=result.created,
        storage_ready=result.storage_ready,
        storage_error=result.storage_error,
    )


@router.get("/knowledge/databases/{kb_id}", response_model=KnowledgeBaseOut, summary="获取知识库详情")
async def get_knowledge_database(kb_id: str, db: Annotated[AsyncSession, Depends(get_db)], _user: dict = admin_required):
    """按 kb_id 查询知识库详情。"""

    return await KnowledgeService(db).get_database(kb_id)


@router.put("/knowledge/databases/{kb_id}", response_model=KnowledgeBaseOut, summary="更新知识库")
async def update_knowledge_database(
    kb_id: str,
    payload: KnowledgeBaseUpdate,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
):
    """更新知识库名称、检索参数、分块配置或共享配置。"""

    kb = await KnowledgeService(db).get_database(kb_id)

    if kb.is_system:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="系统知识库（常用知识库）不可编辑")

    return await KnowledgeService(db).update_database(kb_id, payload)



@router.delete("/knowledge/databases/{kb_id}", status_code=status.HTTP_204_NO_CONTENT, summary="删除知识库")
async def delete_knowledge_database(kb_id: str, db: Annotated[AsyncSession, Depends(get_db)], _user: dict = admin_required):
    """删除知识库元数据；外部索引清理在同步任务阶段补齐。"""

    kb = await KnowledgeService(db).get_database(kb_id)
    if kb.is_system:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="系统知识库（常用知识库）不可删除")

    await KnowledgeService(db).delete_database(kb_id)

    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/knowledge/databases/{kb_id}/query-params", summary="获取检索参数")
async def get_query_params(kb_id: str, db: Annotated[AsyncSession, Depends(get_db)], _user: dict = admin_required):
    """获取知识库默认检索参数。"""
    kb = await KnowledgeService(db).get_database(kb_id)

    return {"query_params": kb.query_params or {}}


@router.put("/knowledge/databases/{kb_id}/query-params", response_model=KnowledgeBaseOut, summary="更新检索参数")
async def update_query_params(
    kb_id: str,
    payload: QueryParamsUpdate,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
):
    """替换知识库默认检索参数。"""

    return await KnowledgeService(db).update_query_params(kb_id, payload.query_params)



@router.post(
    "/knowledge/databases/{kb_id}/query",
    response_model=SearchResponse,
    summary="知识库检索测试",
)
async def query_knowledge_database(
    kb_id: str,
    payload: SearchRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    user: dict = admin_required,
):
    """按知识库配置执行检索测试，返回召回计数与权限范围调试信息。"""

    payload.kb_id = kb_id
    try:

        return SearchResponse.model_validate(await RetrievalService(db).search(payload, user, debug=True))
    except RetrievalError as exc:

        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc


@router.get("/knowledge/databases/{kb_id}/sample-questions", summary="获取示例问题")
async def get_sample_questions(kb_id: str, db: Annotated[AsyncSession, Depends(get_db)], _user: dict = admin_required):
    """获取知识库示例问题。"""
    kb = await KnowledgeService(db).get_database(kb_id)

    return {"sample_questions": kb.sample_questions or []}


@router.put("/knowledge/databases/{kb_id}/sample-questions", response_model=KnowledgeBaseOut, summary="更新示例问题")
async def update_sample_questions(
    kb_id: str,
    payload: SampleQuestionsUpdate,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
):
    """更新用于检索测试的示例问题。"""
    return await KnowledgeService(db).update_sample_questions(kb_id, payload.sample_questions)


@router.post(
    "/knowledge/databases/{kb_id}/documents/add",
    response_model=list[DocumentUploadOut],
    summary="归档隔离区文献",
)
async def archive_documents(
    kb_id: str,
    payload: DocumentArchiveRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
):
    """将隔离区文献归档到目标知识库，并按内容哈希幂等去重。"""

    service = KnowledgeService(db)

    archived = []

    for document_id in payload.document_ids:

        archived.append(_document_response(await service.archive_document(kb_id, document_id)))
    return archived


@router.post("/documents/folders", response_model=DocumentUploadOut, summary="创建文献文件夹")
async def create_document_folder(
    payload: DocumentFolderCreate,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
):

    document = await KnowledgeService(db).create_folder(
        kb_id=payload.kb_id,
        parent_id=payload.parent_id,
        name=payload.name,
        created_by=_operator_id(_user),
    )

    return _document_response(document)


@router.put("/documents/folders/{document_id}", response_model=DocumentUploadOut, summary="重命名文献文件夹")
async def rename_document_folder(
    document_id: str,
    payload: DocumentFolderRename,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
):

    return _document_response(await KnowledgeService(db).rename_folder(document_id, payload.name))


@router.delete("/documents/folders/{document_id}", status_code=status.HTTP_204_NO_CONTENT, summary="删除文献文件夹")
async def delete_document_folder(
    document_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
):
    service = KnowledgeService(db)
    folder = await service.get_document(document_id)

    if folder.is_imported or (folder.file is not None and folder.file.is_readonly):
        await CommonKnowledgeBaseService(db).remove_imported_folder(folder.kb_id, folder.file_id)
    else:

        await service.delete_folder(document_id)

    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/documents/upload", response_model=DocumentUploadOut, summary="上传文献并登记元数据")
async def upload_document(
    request: Request,

    file: UploadFile = File(..., description="待登记文献文件"),

    kb_id: str | None = Form(default=None, description="归属知识库，可为空表示隔离区"),
    parent_id: str | None = Form(default=None, description="父文件 ID，用于目录树"),
    relative_path: str | None = Form(default=None, description="文件夹上传保留的相对路径"),
    ocr_engine: str | None = Form(default=None, description="选择的 OCR 引擎"),


    db: Annotated[AsyncSession, Depends(get_db)] = None,
    _user: dict = admin_required,
):
    """将上传文件登记到 knowledge_files 与 documents，并保存可重试本地副本。"""
    service = KnowledgeService(db)

    if (file.filename or "").lower().endswith(".zip"):

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="ZIP 压缩包请使用批量上传接口 /documents/batch-upload 或前端文件夹/压缩包上传",
        )
    try:

        if await request.is_disconnected():
            raise UploadClientDisconnected

        document = await service.register_document(
            filename=file.filename or "upload",
            source_file=file.file,
            content_type=file.content_type,

            created_by=str(_user.get("sub") or _user.get("uid") or _user.get("username") or "") or None,
            kb_id=kb_id,
            parent_id=parent_id,
            ocr_engine=ocr_engine,
            relative_path=relative_path,
        )

        if await request.is_disconnected():
            raise UploadClientDisconnected
        await db.commit()
    except UploadClientDisconnected:

        await db.rollback()

        await service.cleanup_uncommitted_objects()

        raise HTTPException(status_code=499, detail="上传已取消") from None
    except Exception:

        await db.rollback()
        await service.cleanup_uncommitted_objects()
        raise

    service.mark_objects_committed()

    return _document_response(document)


@router.post("/documents/batch-upload", response_model=list[DocumentUploadOut], summary="批量上传文献并登记元数据")
async def batch_upload_documents(
    request: Request,

    files: list[UploadFile] = File(..., description="待登记文献文件列表"),
    kb_id: str | None = Form(default=None, description="归属知识库，可为空表示隔离区"),
    parent_id: str | None = Form(default=None, description="父文件 ID，用于目录树"),
    relative_paths: str | None = Form(default=None, description="多个文件保留的相对路径，按换行分隔"),
    ocr_engine: str | None = Form(default=None, description="选择的 OCR 引擎"),
    db: Annotated[AsyncSession, Depends(get_db)] = None,
    _user: dict = admin_required,
):
    """批量登记文件，返回每个文件的文献记录。"""
    service = KnowledgeService(db)

    created: list[DocumentUploadOut] = []

    operator_id = str(_user.get("sub") or _user.get("uid") or _user.get("username") or "") or None


    relative_paths = [value for value in (relative_paths or "").splitlines() if value]
    try:

        for index, upload_file in enumerate(files):

            if await request.is_disconnected():
                raise UploadClientDisconnected
            filename = upload_file.filename or "upload"
            marker = service.uncommitted_count
            try:
                if filename.lower().endswith(".zip"):

                    documents = await service.register_zip_archive(
                        source_file=upload_file.file,
                        filename=filename,
                        created_by=operator_id,
                        kb_id=kb_id,
                        parent_id=parent_id,
                        ocr_engine=ocr_engine,
                    )
                    await db.commit()
                    service.mark_objects_committed()

                    created.extend(_document_response(doc) for doc in documents)
                else:

                    document = await service.register_document(
                        filename=filename,
                        source_file=upload_file.file,
                        content_type=upload_file.content_type,
                        created_by=operator_id,
                        kb_id=kb_id,
                        parent_id=parent_id,
                        ocr_engine=ocr_engine,

                        relative_path=relative_paths[index] if index < len(relative_paths) else None,
                    )
                    await db.commit()
                    service.mark_objects_committed()
                    created.append(_document_response(document))
            except Exception as exc:
                await db.rollback()
                await service.cleanup_uncommitted_objects(since=marker)

                document = await service.register_failed_upload(
                    filename=filename,
                    error_message=f"上传失败: {exc}",
                    created_by=operator_id,
                    kb_id=kb_id,
                    parent_id=parent_id,
                )
                await db.commit()
                service.mark_objects_committed()
                created.append(_document_response(document))

        if await request.is_disconnected():
            raise UploadClientDisconnected
    except UploadClientDisconnected:

        await db.rollback()
        await service.cleanup_uncommitted_objects()
        raise HTTPException(status_code=499, detail="上传已取消") from None
    except Exception:

        await db.rollback()
        await service.cleanup_uncommitted_objects()
        raise
    return created


@router.get("/documents", response_model=DocumentListOut, summary="列出文献")
async def list_documents(
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,

    kb_id: str | None = None,
    review_status: Annotated[ReviewStatus | None, Query(description="审核状态")] = None,
    parse_status: Annotated[ParseStatus | None, Query(description="解析状态")] = None,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
):
    """分页列出文献，可按知识库、审核与解析状态筛选。"""
    service = KnowledgeService(db)

    documents, total = await service.list_documents(
        kb_id=kb_id,
        review_status=review_status,
        parse_status=parse_status,
        page=page,
        page_size=page_size,
    )

    return {
        "documents": [_document_response(document) for document in documents],
        "page": page,
        "page_size": page_size,
        "total": total,
    }


@router.get("/documents/{document_id}", response_model=DocumentUploadOut, summary="获取文献详情")
async def document_detail(document_id: str, db: Annotated[AsyncSession, Depends(get_db)], _user: dict = admin_required):
    """获取单篇文献详情。"""
    document = await KnowledgeService(db).get_document(document_id)
    return _document_response(document)


@router.put("/documents/{document_id}/metadata", response_model=DocumentUploadOut, summary="更新文献元数据")
async def update_metadata(
    document_id: str,
    payload: DocumentMetadataUpdate,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
):
    """更新文献的业务元数据与审核字段。"""
    document = await KnowledgeService(db).update_document_metadata(
        document_id,
        payload,
        operator_id=_operator_id(_user),
    )
    return _document_response(document)


@router.put("/documents/{document_id}/ocr-engine", response_model=DocumentUploadOut, summary="修改文献 OCR 引擎")
async def update_document_ocr_engine(
    document_id: str,
    payload: DocumentOcrEngineUpdate,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
):
    """修改文献后续解析使用的 OCR 引擎。"""
    document = await KnowledgeService(db).update_document_ocr_engine(
        document_id,
        payload.ocr_engine,
        operator_id=_operator_id(_user),
    )
    return _document_response(document)


@router.put("/documents/folders/{document_id}/ocr-engine", response_model=DocumentUploadOut, summary="批量修改文件夹下文献 OCR 引擎")
async def update_folder_ocr_engine(
    document_id: str,
    payload: DocumentOcrEngineUpdate,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
):
    """修改文件夹（含子文件夹）下所有文献后续解析使用的 OCR 引擎。"""
    document = await KnowledgeService(db).update_folder_ocr_engine(
        document_id,
        payload.ocr_engine,
        operator_id=_operator_id(_user),
    )
    return _document_response(document)


@router.post("/documents/{document_id}/review", response_model=DocumentUploadOut, summary="审核文献")
async def review_document(
    document_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,

    review_status: ReviewStatus = Form(..., description="审核状态"),
    review_comment: str | None = Form(default=None, description="审核意见"),
):
    """更新文献审核状态，审核通过后才能进入正式索引发布。"""
    document = await KnowledgeService(db).review_document(
        document_id,
        review_status,
        review_comment,
        operator_id=_operator_id(_user),
    )
    return _document_response(document)


@router.post("/documents/{document_id}/parse", response_model=TaskDispatchOut, summary="启动文档解析")
async def parse_document(
    document_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
    file_path: str = Form(...),
    mode: str = Form(default="ocr"),
    backend: str | None = Form(default=None, description="OCR 引擎，缺省使用文献登记时选择的引擎"),
):
    """对已归档文档启动 MinerU 解析。"""

    return await KnowledgeService(db).start_parse_document(
        document_id, file_path, mode, backend, created_by=_operator_id(_user)
    )


@router.get("/documents/{document_id}/parse-result", response_model=DocumentParseResultOut, summary="获取文献解析结果")
async def parse_result(document_id: str, db: Annotated[AsyncSession, Depends(get_db)], _user: dict = admin_required):
    """返回文献当前解析状态与对应文件信息。"""
    return await KnowledgeService(db).get_parse_result(document_id)


@router.get("/documents/{document_id}/preview", response_model=DocumentPreviewOut, summary="获取文献预览")
async def document_preview(document_id: str, db: Annotated[AsyncSession, Depends(get_db)], _user: dict = admin_required):
    """返回原始文件可用性以及标题修复后的 Markdown 内容。"""
    return await KnowledgeService(db).get_document_preview(document_id)



@router.get(
    "/documents/{document_id}/preview-assets/{asset_path:path}",
    summary="获取文献预览图片",
    response_class=Response,
)
async def document_preview_asset(
    document_id: str,
    asset_path: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
):
    """受授权代理当前文献解析目录中的 Markdown 图片。"""

    content, content_type = await KnowledgeService(db).get_document_preview_asset(document_id, asset_path)

    return Response(
        content=content,
        media_type=content_type,
        headers={"Cache-Control": "private, max-age=3600"},
    )


@router.get("/documents/{document_id}/markdown", summary="获取文档完整 Markdown")
async def get_document_markdown(
    document_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
):
    """返回完整（非截断）的 fixed_markdown 内容，供编辑器加载。"""
    return await KnowledgeService(db).get_document_markdown(document_id)


@router.put("/documents/{document_id}/markdown", summary="保存编辑后的 Markdown")
async def update_document_markdown(
    document_id: str,
    payload: MarkdownUpdateRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
):
    """将编辑后的 Markdown 写回 MinIO，覆盖 fixed_markdown_path。

    编辑后 review_status 重置为 pending，需重新审核才进检索/图谱。
    """
    return await KnowledgeService(db).save_document_markdown(document_id, payload.content)


@router.post("/documents/{document_id}/annotate-metadata", response_model=TaskDispatchOut, summary="启动文档级元数据标注")
async def annotate_document_metadata(
    document_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
):
    """解析完成后执行 L0/L1 复检与 L2 语义标注。"""
    return await KnowledgeService(db).start_annotate_document_metadata(document_id)


@router.post("/documents/{document_id}/annotate-chunks", response_model=TaskDispatchOut, summary="启动 chunk 语义标注")
async def annotate_document_chunks(
    document_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
):
    """分块完成后标注 keywords/summary/difficulty/topics，并生成审核队列。"""
    return await KnowledgeService(db).start_annotate_chunks(document_id)


@router.get("/metadata/review-queue", response_model=MetadataReviewListOut, summary="查询元数据审核队列")
async def list_metadata_review_queue(
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,

    target_type: str | None = None,
    target_id: str | None = None,
    status: str = "pending",
    source: str | None = None,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
):
    """分页查询字段级审核建议。"""

    reviews, total = await MetadataService(db).list_review_queue(
        target_type=target_type,
        target_id=target_id,
        status=status,
        source=source,
        page=page,
        page_size=page_size,
    )
    return {"reviews": reviews, "page": page, "page_size": page_size, "total": total}


@router.post("/metadata/approve", response_model=MetadataReviewOut, summary="通过元数据建议")
async def approve_metadata(
    payload: MetadataReviewDecisionRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    user: dict = admin_required,
):
    """人工采纳建议或修正值，并写入 provenance/change log。"""
    review = await MetadataService(db).decide_review(
        payload.review_id,
        decision="approved",
        operator_id=_operator_id(user),
        comment=payload.comment,
        value=payload.value,
    )
    await db.commit()
    return review


@router.post("/metadata/reject", response_model=MetadataReviewOut, summary="拒绝元数据建议")
async def reject_metadata(
    payload: MetadataReviewDecisionRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    user: dict = admin_required,
):
    """拒绝字段建议，目标权威字段保持不变。"""
    review = await MetadataService(db).decide_review(
        payload.review_id,
        decision="rejected",
        operator_id=_operator_id(user),
        comment=payload.comment,
    )
    await db.commit()
    return review


@router.post("/metadata/needs-revision", response_model=MetadataReviewOut, summary="退回元数据建议")
async def metadata_needs_revision(
    payload: MetadataReviewDecisionRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    user: dict = admin_required,
):
    """退回字段建议并保留待修订状态。"""
    review = await MetadataService(db).decide_review(
        payload.review_id,
        decision="needs_revision",
        operator_id=_operator_id(user),
        comment=payload.comment,
    )
    await db.commit()
    return review


@router.get("/metadata/provenance", response_model=MetadataProvenanceOut, summary="查询元数据来源")
async def get_metadata_provenance(
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,

    target_type: str = Query(description="document 或 chunk"),
    target_id: str = Query(description="document_id 或 chunk_id"),
):
    """返回字段级来源、置信度、证据与审核状态。"""
    return await MetadataService(db).get_provenance(target_type=target_type, target_id=target_id)


@router.get("/metadata/change-log", summary="查询元数据变更日志")
async def list_metadata_change_log(
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
    target_type: str | None = None,
    target_id: str | None = None,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
):
    """查询可追溯事件，回滚接口按 change_id 或 source 消费这些事件。"""
    logs, total = await MetadataService(db).list_change_logs(
        target_type=target_type,
        target_id=target_id,
        page=page,
        page_size=page_size,
    )

    return {"changes": [MetadataChangeLogOut.model_validate(log) for log in logs], "page": page, "page_size": page_size, "total": total}


@router.post("/metadata/rollback", summary="回滚元数据变更")
async def rollback_metadata(
    payload: MetadataRollbackRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    user: dict = admin_required,
):
    """按单条事件或来源反向写回，并生成新的 rollback 事件。"""
    count = await MetadataService(db).rollback(
        change_id=payload.change_id,
        source=payload.source,
        operator_id=_operator_id(user),
    )
    await db.commit()

    return {"rolled_back": count}


@router.post("/documents/{document_id}/build-index", response_model=TaskDispatchOut, summary="启动文档索引构建")
async def build_document_index(
    document_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,

    payload: DocumentIndexRequest | None = None,
):
    """启动文档入库：分块并发布索引；payload 为可选分块参数。"""
    return await KnowledgeService(db).start_build_document_index(
        document_id,

        payload.model_dump(exclude_unset=True) if payload else None,
        created_by=_operator_id(_user),
    )


@router.get("/tasks", response_model=TaskListOut, summary="查询文档处理任务")
async def list_document_tasks(
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
    task_type: Annotated[TaskType | None, Query(description="任务类型")] = None,
    status: Annotated[TaskStatus | None, Query(description="任务状态")] = None,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
):
    """分页查询解析、索引与图谱抽取任务。"""
    tasks = await KnowledgeService(db).list_tasks(task_type=task_type, status=status, page=page, page_size=page_size)
    return {"tasks": tasks}


@router.get("/tasks/{task_id}", response_model=TaskOut, summary="获取文档处理任务详情")
async def get_document_task(task_id: str, db: Annotated[AsyncSession, Depends(get_db)], _user: dict = admin_required):
    """按 task_id 查询单个任务。"""
    return await KnowledgeService(db).get_task(task_id)


@router.post("/tasks/{task_id}/retry", response_model=TaskDispatchOut, summary="重试文档处理任务")
async def retry_document_task(task_id: str, db: Annotated[AsyncSession, Depends(get_db)], _user: dict = admin_required):
    """根据历史步骤重新投递同类任务。"""
    return await KnowledgeService(db).retry_task(task_id)


@router.post("/documents/{document_id}/extract-entities", response_model=TaskDispatchOut, summary="启动图谱抽取")
async def extract_entities(
    document_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
):
    """对已审核 chunk 启动实体和关系抽取。"""
    return await KnowledgeService(db).start_extract_entities(document_id, created_by=_operator_id(_user))


@router.post(
    "/knowledge/databases/{kb_id}/graph-build/extract",
    summary="批量启动图谱构建（可按文档勾选）",
)
async def extract_kb_entities(
    kb_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
    payload: GraphBuildStartRequest | None = None,
):
    """为库内已审核且开启图谱的文档批量投递实体关系抽取任务。

    图谱抽取配置已固定化（内置领域 Schema、并发 1、自适应超时），无需预先配置；
    请求体可传 document_ids 只构建选中文档，缺省构建全部未构建文档。
    """
    return await KnowledgeService(db).start_extract_kb_entities(
        kb_id,

        document_ids=payload.document_ids if payload else None,
        created_by=_operator_id(_user),
    )


@router.get("/knowledge/databases/{kb_id}/graph-build/status", summary="查询图谱构建状态")
async def get_graph_build_status(kb_id: str, db: Annotated[AsyncSession, Depends(get_db)], _user: dict = admin_required):
    """返回抽取进度、审核数量、实体/关系数量与向量状态。"""
    return await GraphService(db).build_status(kb_id)


@router.post("/knowledge/databases/{kb_id}/graph-build/index", summary="启动图谱向量索引")
async def build_graph_vector_index(
    kb_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
    rebuild: bool = False,
):
    """消费 pending/failed approved 图谱项，可选择整体重建。"""
    return await GraphService(db).queue_vector_index(
        kb_id,
        rebuild=rebuild,

        created_by=_user.get("id") or _user.get("username"),
    )


@router.get("/knowledge/databases/{kb_id}/graph-build/failed-chunks", summary="查询图谱抽取失败样本")
async def list_graph_failed_chunks(
    kb_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,

    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
):
    """返回失败 chunk、尝试次数和最近错误。"""
    chunks, total = await GraphService(db).failed_chunks(kb_id, page=page, page_size=page_size)
    return {"chunks": chunks, "page": page, "page_size": page_size, "total": total}


@router.post("/knowledge/databases/{kb_id}/graph-build/reset", summary="重置图谱构建结果")
async def reset_graph_build(
    kb_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
):
    """删除图谱投影并清空该库抽取结果。"""

    from app.services.graph_name_index import GraphNameIndexService

    service = GraphService(
        db,
        projection=GraphProjectionService(),
        name_index=GraphNameIndexService(),
    )
    result = await service.reset(kb_id)
    await db.commit()

    source_files = await KnowledgeBaseRepository(db).list_source_file_ids(kb_id)

    for file_id in source_files:
        await notify_common_kb_change(kb_id, file_id, "graph_build", session=db)
    return result


@router.post("/knowledge/databases/{kb_id}/graph-build/reconcile", summary="对账图谱投影状态")
async def reconcile_graph_build(
    kb_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
):
    """对账图谱项状态；仅重置待索引状态，不自动投递向量索引任务。"""
    service = GraphService(db)
    result = await service.reconcile(kb_id)
    await db.commit()
    return result






@router.get("/knowledge/common-kb/importable", summary="列出常用知识库可导入文件")
async def list_common_kb_importable(
    db: Annotated[AsyncSession, Depends(get_db)],
    kb_id: str | None = None,
    _user: dict = admin_required,
):
    """返回系统“常用知识库”中可导入到其他知识库的文件。

    查询参数 ``kb_id`` 指定目标知识库，服务会根据 ``KnowledgeFileImport`` 映射
    标记已导入到该库的文件（``is_imported=true``），便于前端区分可导入/已导入项。
    """
    try:
        files = await CommonKnowledgeBaseService(db).list_importable_files(target_kb_id=kb_id)
    except CommonKbError as exc:

        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return {"files": files}


@router.post(
    "/knowledge/databases/{kb_id}/import-common-kb",
    response_model=list[KnowledgeFileImportOut],
    summary="从常用知识库导入文件",
)
async def import_common_kb_files(
    kb_id: str,
    payload: KnowledgeFileImportRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
):
    """将常用知识库源文件导入目标库，形成只读引用投影。"""
    try:

        results = await CommonKnowledgeBaseService(db).import_files_shared(kb_id, payload.source_file_ids)
    except CommonKbError as exc:

        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


    created_ids = [r.file_id for r in results if r.file_id]

    file_map: dict[str, KnowledgeFile] = {}
    if created_ids:

        rows = await KnowledgeBaseRepository(db).get_files_by_ids(created_ids)

        file_map = {f.file_id: f for f in rows}

    out = []

    for res in results:

        f = file_map.get(res.file_id)
        out.append(
            KnowledgeFileImportOut(
                file_id=res.file_id,
                kb_id=kb_id,
                document_id=res.document_id,
                source_file_id=res.source_file_id,
                source_document_id=None,

                filename=(f.filename if f else res.source_file_id) or res.source_file_id,
                status=res.status,
                parse_status=res.parse_status,
                is_readonly=True,

                sync_status="pending" if res.status == "imported" else "n/a",
            )
        )
    return out


@router.post(
    "/knowledge/databases/{kb_id}/files/{file_id}/remove-import",
    summary="移除常用知识库导入引用",
)
async def remove_common_kb_import(
    kb_id: str,
    file_id: str,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
):
    """移除目标库对该文件的引用：仅删除目标库投影，不删除常用知识库源数据。"""
    try:
        removed = await CommonKnowledgeBaseService(db).remove_imported_file(kb_id, file_id)
    except CommonKbError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"removed": removed}






@router.get("/knowledge/imports/legacy-summary", summary="统计历史复制式导入")
async def legacy_import_summary(
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,

    kb_id: str | None = Query(default=None, max_length=80),
):
    """统计仍为复制式（非共享引用）的导入文件规模。"""
    return await CommonKnowledgeBaseService(db).legacy_import_summary(target_kb_id=kb_id)


@router.post("/knowledge/imports/convert-legacy", summary="复制式导入转换为共享引用")
async def convert_legacy_imports(
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
    kb_id: str | None = Query(default=None, max_length=80),
):
    """把目标库中历史复制式导入转换为共享引用：删副本，保留占位+引用。"""
    return await CommonKnowledgeBaseService(db).convert_legacy_copy_to_shared(target_kb_id=kb_id)






@router.get("/visualization-graph/config", response_model=VisualizationGraphConfigOut, summary="获取可视化图谱配置")
async def get_visualization_graph_config(
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
):
    """返回按角色分组的可视化图谱知识库配置。"""

    rows = await VisualizationGraphRepository(db).list_all()

    configs: dict[str, list[VisualizationGraphConfigItem]] = {}
    for row in rows:

        configs.setdefault(row.role, []).append(
            VisualizationGraphConfigItem(
                role=row.role,
                kb_id=row.kb_id,
                sort_order=row.sort_order,
                enabled=row.enabled,
            )
        )
    return {"configs": configs}


@router.put("/visualization-graph/config", response_model=VisualizationGraphConfigOut, summary="设置可视化图谱配置")
async def set_visualization_graph_config(
    payload: VisualizationGraphConfigSet,
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
):
    """设置某角色展示的可视化图谱知识库（可绑定一到多个库，按配置顺序展示）。"""
    if payload.kb_ids:

        kb_count = await KnowledgeBaseRepository(db).count_by_kb_ids(payload.kb_ids)

        if kb_count != len(set(payload.kb_ids)):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="存在无效知识库")

    await VisualizationGraphRepository(db).replace_for_role(payload.role, payload.kb_ids)
    await db.commit()

    return await get_visualization_graph_config(db, _user)




def _document_response(document) -> DocumentUploadOut:
    """将 ORM 文档对象转换为上传/详情响应。"""

    file = getattr(document, "file", None)
    return DocumentUploadOut(
        document_id=document.document_id,
        file_id=document.file_id,
        kb_id=document.kb_id,

        parent_id=getattr(file, "parent_id", None),
        is_folder=bool(getattr(file, "is_folder", False)),

        filename=getattr(file, "filename", document.title or document.document_id),
        original_filename=getattr(file, "original_filename", None),
        status=getattr(file, "status", document.parse_status),
        parse_status=document.parse_status,
        review_status=document.review_status,
        content_hash=getattr(file, "content_hash", None),
        file_size=getattr(file, "file_size", None),
        path=getattr(file, "path", None),
        minio_url=getattr(file, "minio_url", None),
        ocr_engine=document.ocr_engine,
        parse_engine=document.parse_engine,
        processing_params=getattr(file, "processing_params", None),
        error_message=getattr(file, "error_message", None),
        is_imported=bool(getattr(document, "is_imported", False)),
        is_readonly=bool(getattr(file, "is_readonly", False)),
        created_at=document.created_at,
        updated_at=document.updated_at,
    )


def _operator_id(user: dict) -> str | None:
    """从 JWT payload 提取稳定操作者 ID。"""

    value = user.get("sub") or user.get("uid") or user.get("username")

    return str(value) if value else None
