from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

import httpx
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import Response

from app.core.deps import require_roles
from app.schemas.ocr import (
    OcrBackend,
    OcrMode,
    OCR_ENGINES,
    ParseExistingDocumentRequest,
)
from app.services.mineru_client import MineruError, mineru_client

router = APIRouter(tags=["MinerU OCR"])

admin_required = Depends(require_roles("knowledge_admin", "system_admin"))

ALLOWED_OCR_CONTENT_TYPES = {
    "application/pdf",
    "image/jpeg",
    "image/png",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}
ALLOWED_OCR_SUFFIXES = {".pdf", ".jpg", ".jpeg", ".png", ".docx", ".pptx", ".xlsx"}



OFFICE_SUFFIXES = {".docx", ".pptx", ".xlsx"}


def _effective_ocr_mode(suffix: str, mode: OcrMode) -> OcrMode:
    """Office 文件强制使用 MinerU 原生解析（auto），其余按用户选择。"""
    if suffix.lower() in OFFICE_SUFFIXES:
        return "auto"
    return mode

MAX_UPLOAD_BYTES = 512 * 1024 * 1024


def _api_response(data, message: str = "success") -> dict:
    return {
        "code": "OK",
        "message": message,
        "data": data,
        "request_id": None,
    }


def _validate_upload(file: UploadFile) -> None:
    suffix = PurePosixPath(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_OCR_SUFFIXES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="仅支持 PDF/JPG/JPEG/PNG/DOCX/PPTX/XLSX 文件",
        )
    if file.content_type not in ALLOWED_OCR_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="文件 MIME 类型不受支持",
        )


def _validate_output_file_path(file_path: str) -> None:
    path = PurePosixPath(file_path)
    if path.is_absolute() or ".." in path.parts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="输出文件路径不合法",
        )


async def _raise_model_unavailable(exc: httpx.HTTPError) -> None:
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail=f"MinerU OCR 服务不可用: {exc.__class__.__name__}",
    ) from exc


async def _raise_mineru_protocol_error(exc: MineruError) -> None:
    raise HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail=f"MinerU OCR 服务响应异常: {exc}",
    ) from exc


def _raise_upstream_http_error(exc: httpx.HTTPStatusError) -> None:
    status_code = exc.response.status_code if 400 <= exc.response.status_code < 500 else status.HTTP_502_BAD_GATEWAY
    raise HTTPException(
        status_code=status_code,
        detail="MinerU OCR 服务返回错误",
    ) from exc


@router.get("/ocr/health", summary="检查 MinerU OCR 服务健康状态")
async def ocr_health_check(_user: dict = admin_required):
    try:
        data = await mineru_client.health_check()
    except MineruError as exc:
        await _raise_mineru_protocol_error(exc)
    except httpx.HTTPStatusError as exc:
        _raise_upstream_http_error(exc)
    except httpx.HTTPError as exc:
        await _raise_model_unavailable(exc)
    return _api_response(data)


@router.get("/ocr/engines", summary="列出 OCR 引擎并探测健康状态")
async def list_ocr_engines(_user: dict = admin_required):
    """返回 OCR 引擎目录及实时健康状态，供上传表单选择与展示。

    优先使用 MinerU 上游 /health 返回的按后端粒度探测结果（engines 字段）：
    只有依赖就绪（模型已下载 + 对应加速运行时已安装）的引擎才标记为可用；
    上游未提供该字段时，回退为单体健康检查（服务不可用时全部置灰）。
    """
    service_available = True
    service_error = ""
    upstream_engines: dict[str, dict] = {}
    try:
        health = await mineru_client.health_check()
        service_available = isinstance(health, dict) and health.get("status") == "ok"
        if not service_available:
            service_error = "MinerU OCR 服务健康检查未通过"
        elif isinstance(health, dict) and isinstance(health.get("engines"), list):
            upstream_engines = {e.get("engine_id"): e for e in health["engines"] if isinstance(e, dict)}
    except MineruError as exc:
        service_available = False
        service_error = f"MinerU OCR 服务响应异常: {exc}"
    except httpx.HTTPError as exc:
        service_available = False
        service_error = f"MinerU OCR 服务不可用: {exc.__class__.__name__}"

    engines = []
    for engine in OCR_ENGINES:
        engine_id = engine["engine_id"]
        upstream = upstream_engines.get(engine_id, {})
        per_engine_available = bool(upstream.get("available"))
        per_engine_error = upstream.get("error") or ""
        engines.append(
            {
                "engine_id": engine_id,
                "display_name": upstream.get("display_name") or engine["display_name"],
                "description": upstream.get("description") or engine.get("description", ""),
                "available": service_available and (per_engine_available if upstream_engines else True),
                "error": (per_engine_error or service_error) if upstream_engines else service_error,
                "runtime": upstream.get("runtime") or "",
            }
        )
    return {"engines": engines}


@router.post("/ocr/tasks", summary="上传文件并创建 OCR 识别任务")
async def create_ocr_task(
    file: UploadFile = File(..., description="PDF/JPG/JPEG/PNG 文件"),
    document_id: str | None = Form(default=None, description="关联文献 ID"),
    mode: OcrMode = Form(default="ocr", description="解析模式"),
    backend: OcrBackend = Form(default="pipeline", description="解析后端"),
    language: str = Form(default="ch", min_length=1, max_length=16, description="识别语言"),
    _user: dict = admin_required,
):
    _validate_upload(file)

    size = 0
    suffix = PurePosixPath(file.filename or "upload").suffix
    mode = _effective_ocr_mode(suffix, mode)
    temp_path: Path | None = None
    try:
        with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            temp_path = Path(tmp.name)
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail="上传文件超过 512MB 限制",
                    )
                tmp.write(chunk)

        try:
            data = await mineru_client.submit_task(
                temp_path,
                document_id=document_id,
                mode=mode,
                backend=backend,
                language=language,
            )
        except MineruError as exc:
            await _raise_mineru_protocol_error(exc)
        except httpx.HTTPStatusError as exc:
            _raise_upstream_http_error(exc)
        except httpx.HTTPError as exc:
            await _raise_model_unavailable(exc)

        return _api_response(data)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


@router.get("/ocr/tasks/{task_id}", summary="查询 OCR 任务状态")
async def get_ocr_task_status(task_id: str, _user: dict = admin_required):
    try:
        data = await mineru_client.get_task_status(task_id)
    except MineruError as exc:
        await _raise_mineru_protocol_error(exc)
    except httpx.HTTPStatusError as exc:
        _raise_upstream_http_error(exc)
    except httpx.HTTPError as exc:
        await _raise_model_unavailable(exc)
    return _api_response(data)


@router.get("/ocr/tasks/{task_id}/result", summary="获取 OCR Markdown 解析结果")
async def get_ocr_task_result(task_id: str, _user: dict = admin_required):
    try:
        data = await mineru_client.get_result(task_id)
    except MineruError as exc:
        await _raise_mineru_protocol_error(exc)
    except httpx.HTTPStatusError as exc:
        _raise_upstream_http_error(exc)
    except httpx.HTTPError as exc:
        await _raise_model_unavailable(exc)
    return _api_response(data)


@router.get("/ocr/tasks/{task_id}/logs", summary="获取 OCR 任务日志")
async def get_ocr_task_logs(task_id: str, _user: dict = admin_required):
    try:
        data = await mineru_client.get_logs(task_id)
    except MineruError as exc:
        await _raise_mineru_protocol_error(exc)
    except httpx.HTTPStatusError as exc:
        _raise_upstream_http_error(exc)
    except httpx.HTTPError as exc:
        await _raise_model_unavailable(exc)
    return Response(content=data, media_type="text/plain; charset=utf-8")


@router.get("/ocr/files/{file_path:path}", summary="下载 OCR 输出文件")
async def download_ocr_file(file_path: str, _user: dict = admin_required):
    _validate_output_file_path(file_path)
    try:
        content = await mineru_client.download_file(file_path)
    except MineruError as exc:
        await _raise_mineru_protocol_error(exc)
    except httpx.HTTPStatusError as exc:
        _raise_upstream_http_error(exc)
    except httpx.HTTPError as exc:
        await _raise_model_unavailable(exc)
    return Response(content=content, media_type="application/octet-stream")


@router.post("/documents/{document_id}/parse/mineru", summary="对已存在文献启动 MinerU OCR 解析")
async def parse_existing_document_with_mineru(
    document_id: str,
    payload: ParseExistingDocumentRequest,
    _user: dict = admin_required,
):
    mode = _effective_ocr_mode(PurePosixPath(payload.file_name or "").suffix, payload.mode)
    try:
        data = await mineru_client.parse_existing_document(
            document_id=document_id,
            file_name=payload.file_name,
            mode=mode,
            backend=payload.backend,
            language=payload.language,
        )
    except MineruError as exc:
        await _raise_mineru_protocol_error(exc)
    except httpx.HTTPStatusError as exc:
        _raise_upstream_http_error(exc)
    except httpx.HTTPError as exc:
        await _raise_model_unavailable(exc)
    return _api_response(data)
