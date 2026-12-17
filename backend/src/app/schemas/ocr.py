from typing import Any, Literal

from pydantic import BaseModel, Field

OcrMode = Literal["auto", "ocr", "txt"]
OcrBackend = Literal["pipeline", "hybrid-engine", "vlm-engine"]



OCR_ENGINES: list[dict[str, str]] = [
    {
        "engine_id": "pipeline",
        "display_name": "标准流水线",
        "description": "MinerU 标准解析流水线，适用于通用 PDF / 图片文档。",
    },
    {
        "engine_id": "hybrid-engine",
        "display_name": "混合引擎",
        "description": "结合传统版面分析与视觉模型的混合解析，识别精度更高。",
    },
    {
        "engine_id": "vlm-engine",
        "display_name": "VLM 视觉引擎",
        "description": "基于视觉大模型的版面理解，适合复杂扫描件与表格。",
    },
]
OCR_ENGINE_IDS = {engine["engine_id"] for engine in OCR_ENGINES}


LEGACY_OCR_ENGINE_BACKENDS = {
    "mineru": "pipeline",
    "mineru-ocr": "pipeline",
}


def normalize_ocr_backend(backend: str | None) -> str:
    """Normalize stored OCR selectors to a backend accepted by MinerU."""
    if not backend:
        return "pipeline"
    return LEGACY_OCR_ENGINE_BACKENDS.get(backend.strip().lower(), backend.strip())


class ApiResponse(BaseModel):
    code: str = Field(default="OK", description="业务状态码")
    message: str = Field(default="success", description="响应消息")
    data: Any | None = Field(default=None, description="响应数据")
    request_id: str | None = Field(default=None, description="请求追踪 ID")


class OcrTaskSubmitResponse(BaseModel):
    task_id: str = Field(description="OCR 任务 ID")
    status: str | None = Field(default=None, description="任务状态")


class OcrTaskStatusResponse(BaseModel):
    task_id: str = Field(description="OCR 任务 ID")
    status: str = Field(description="任务状态：pending/running/success/failed")
    error: str | None = Field(default=None, description="失败原因")


class OcrTaskResultResponse(BaseModel):
    task_id: str | None = Field(default=None, description="OCR 任务 ID")
    markdown: str | None = Field(default=None, description="Markdown 解析结果")
    files: list[str] = Field(default_factory=list, description="输出文件列表")


class ParseExistingDocumentRequest(BaseModel):
    file_name: str = Field(min_length=1, max_length=255, description="MinerU input 目录中的文件名")
    mode: OcrMode = Field(default="ocr", description="解析模式")
    backend: OcrBackend = Field(default="pipeline", description="解析后端")
    language: str = Field(default="ch", min_length=1, max_length=16, description="识别语言")
