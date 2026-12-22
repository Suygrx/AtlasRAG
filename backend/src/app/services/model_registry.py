"""项目模型注册表服务。

集中维护当前项目部署的全部模型（LLM / 视觉 / Embedding / Rerank / OCR），
并提供启用状态持久化与在线健康探测，供超级管理员在“模型管理”中启停模型，
同时供管理员选择模型时标记停用模型为不可用。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from httpx import AsyncClient, HTTPError, HTTPStatusError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.llm_thinking import thinking_payload
from app.models.system import ModelConfig
from app.repositories.knowledge import KnowledgeBaseRepository
from app.repositories.system import ModelConfigRepository
from app.services.embedding_service import EmbeddingService
from app.services.gpu_monitor import gpu_gate_blocked, gpu_status
from app.services.mineru_client import MineruClient
from app.services.reranker_service import RerankerService

logger = logging.getLogger(__name__)

MODEL_TYPE_LABELS = {
    "llm": "文本大模型",
    "vlm": "视觉大模型",
    "embedding": "向量模型",
    "reranker": "重排模型",
    "ocr": "OCR 文档解析",
}

DISABLED_REASON = "模型已被停用"




MODEL_TYPE_GPU_INDEX_FIELD = {
    "llm": "gpu_llm_device",
    "vlm": "gpu_vlm_device",
    "embedding": "gpu_embedding_device",
    "reranker": "gpu_reranker_device",
    "ocr": "gpu_ocr_device",
}




MODEL_ESTIMATED_VRAM_MB = {
    "qwen3-32b-instruct": 19660,
    "deepseek-r1-distill-qwen-14b": 14336,
    "deepseek-r1-distill-qwen-32b": 24576,
    "qwen2.5-vl": 12288,
    "bge-m3": 2048,
    "bge-reranker-v2-m3": 2048,
    "mineru-ocr": 12288,
}

MODEL_TYPE_DEFAULT_VRAM_MB = {
    "llm": 14336,
    "vlm": 12288,
    "embedding": 2048,
    "reranker": 2048,
    "ocr": 12288,
}


@dataclass(frozen=True)
class ModelEntry:
    """单个项目模型的静态定义。"""

    key: str
    display_name: str
    model_type: str
    spec: str
    base_url: str
    probe: Callable[[], Awaitable[dict[str, Any]]]
    api_key: str | None = None
    cloud: bool = False


async def _probe_openai_compatible(base_url: str, spec: str, api_key: str | None = None) -> dict[str, Any]:
    """通过 OpenAI 兼容 /v1/models 探测模型是否在服务列表中。"""
    try:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        async with AsyncClient(timeout=8, verify=False) as client:
            response = await client.get(f"{base_url.rstrip('/')}/models", headers=headers)
            response.raise_for_status()
            payload = response.json()
        ids = [str(item.get("id")) for item in payload.get("data", []) if isinstance(item, dict) and item.get("id")]
        if any(spec == mid or spec in mid or mid in spec for mid in ids):
            return {"available": True, "error": None}
        if ids:
            return {"available": False, "error": f"模型服务中未找到 {spec}，当前提供：{', '.join(ids[:5])}"}
        return {"available": True, "error": None}
    except (HTTPError, KeyError, TypeError, ValueError) as exc:
        return {"available": False, "error": f"模型服务不可达: {exc}"}


def _deepseek_endpoint(settings) -> str:
    """返回 DeepSeek 云端 OpenAI 兼容端点。

    当前部署 llm_base_url 即指向云端（历史决策），优先复用以保证与
    实际生效配置一致；本地部署形态下回退 deepseek_base_url。
    """
    if "deepseek" in settings.llm_base_url.lower():
        return settings.llm_base_url
    return settings.deepseek_base_url


def _deepseek_api_key(settings) -> str | None:
    """返回云端密钥：跟随全局端点时取 llm_api_key，否则取专用 deepseek_api_key。"""
    if "deepseek" in settings.llm_base_url.lower():
        return settings.llm_api_key or settings.deepseek_api_key or None
    return settings.deepseek_api_key or None


def _build_registry() -> list[ModelEntry]:
    """构建项目全部模型注册表（与 llm_base_url 指向解耦）。

    LLM 条目固定注册全部可切换的对话模型，供超级管理员在"对话管理"中
    运行时选择（2026-09-12 起，替代此前"按 llm_base_url 自适应二选一"）：
    - 本地 vLLM：Qwen3-32B-AWQ（多卡张量并行容器，端点 llm_vllm_base_url）；
    - 本地 Ollama：两个 R1 蒸馏档（历史条目，保留兼容）；
    - DeepSeek 云端：V4 Flash（轻量档）/ V4 Pro（旗舰档）。
    （2026-10-26 起移除 Qwen2.5-14B / 32B 两档，Ollama 端点仅保留 R1 蒸馏档。）
    端点来源：本地 Ollama 走 llm_local_base_url，本地 vLLM 走 llm_vllm_base_url，
    云端走 _deepseek_endpoint()。
    """
    settings = get_settings()
    local_base = settings.llm_local_base_url
    vllm_base = settings.llm_vllm_base_url
    cloud_base = _deepseek_endpoint(settings)
    cloud_key = _deepseek_api_key(settings)
    return [
        ModelEntry(


            key="qwen3-32b-instruct",
            display_name="Qwen3-32B-Instruct (vLLM)",
            model_type="llm",
            spec="qwen3-32b",
            base_url=vllm_base,
            probe=lambda: _probe_openai_compatible(vllm_base, "qwen3-32b"),
        ),
        ModelEntry(
            key="deepseek-r1-distill-qwen-14b",
            display_name="DeepSeek-R1-Distill-Qwen-14B",
            model_type="llm",
            spec="deepseek-r1:14b",
            base_url=local_base,
            probe=lambda: _probe_openai_compatible(local_base, "deepseek-r1:14b"),
        ),
        ModelEntry(
            key="deepseek-r1-distill-qwen-32b",
            display_name="DeepSeek-R1-Distill-Qwen-32B",
            model_type="llm",
            spec="deepseek-r1:32b",
            base_url=local_base,
            probe=lambda: _probe_openai_compatible(local_base, "deepseek-r1:32b"),
        ),
        ModelEntry(



            key="deepseek-v4-flash",
            display_name="DeepSeek V4 Flash",
            model_type="llm",
            spec="deepseek-flash",
            base_url=cloud_base,
            api_key=cloud_key,
            cloud=True,
            probe=lambda: _probe_openai_compatible(cloud_base, "deepseek-flash", cloud_key),
        ),
        ModelEntry(
            key="deepseek-v4-pro",
            display_name="DeepSeek V4 Pro",
            model_type="llm",
            spec="deepseek-v4-pro",
            base_url=cloud_base,
            api_key=cloud_key,
            cloud=True,
            probe=lambda: _probe_openai_compatible(cloud_base, "deepseek-v4-pro", cloud_key),
        ),
        ModelEntry(
            key="qwen2.5-vl",
            display_name="Qwen2.5-VL",
            model_type="vlm",
            spec=getattr(settings, "vlm_model", "qwen2.5-vl"),
            base_url=getattr(settings, "vlm_base_url", "http://localhost:8030/v1"),
            probe=lambda: _probe_openai_compatible(
                getattr(settings, "vlm_base_url", "http://localhost:8030/v1"),
                getattr(settings, "vlm_model", "qwen2.5-vl"),
                settings.llm_api_key,
            ),
        ),
        ModelEntry(
            key="bge-m3",
            display_name="bge-m3",
            model_type="embedding",
            spec=settings.embedding_model,
            base_url=settings.embedding_base_url,
            probe=lambda: EmbeddingService().check_health(),
        ),
        ModelEntry(
            key="bge-reranker-v2-m3",
            display_name="bge-reranker-v2-m3",
            model_type="reranker",
            spec=settings.reranker_model,
            base_url=settings.reranker_base_url,
            probe=lambda: _probe_reranker(settings.reranker_base_url, settings.reranker_model, settings.resolved_reranker_api_key),
        ),
        ModelEntry(
            key="mineru-ocr",
            display_name="MinerU OCR",
            model_type="ocr",
            spec="mineru-ocr",
            base_url=settings.mineru_api_url,
            probe=lambda: _probe_mineru(settings.mineru_api_url),
        ),
    ]


async def _probe_reranker(base_url: str, spec: str, api_key: str | None = None) -> dict[str, Any]:
    """通过 /rerank 小请求探测重排服务可用性。"""
    try:
        scores = await RerankerService(base_url=base_url, model=spec, api_key=api_key).rerank(
            "健康检查", ["健康检查"], top_n=1
        )
        if scores and scores[0] is not None:
            return {"available": True, "error": None}
        return {"available": True, "error": None}
    except Exception as exc:
        return {"available": False, "error": f"重排模型服务不可达: {exc}"}


async def _probe_mineru(base_url: str) -> dict[str, Any]:
    """通过 /health 探测 MinerU OCR 服务可用性。"""
    try:
        await MineruClient(base_url=base_url).health_check()
        return {"available": True, "error": None}
    except Exception as exc:
        return {"available": False, "error": f"OCR 服务不可达: {exc}"}


class ModelNotFoundError(KeyError):
    """模型注册表中不存在指定模型。"""


class ChatModelTypeError(ValueError):
    """指定模型不是对话（LLM）模型。"""


CHAT_TEST_TIMEOUT_SECONDS = 60.0
CHAT_TEST_MAX_TOKENS = 512


async def _request_chat_completion(
    *,
    base_url: str,
    model: str,
    message: str,
    api_key: str | None = None,
) -> tuple[str, dict[str, Any] | None]:
    """调用 OpenAI 兼容 /chat/completions 完成一次对话测试。"""
    request = {
        "model": model,
        "temperature": 0.2,
        "max_tokens": CHAT_TEST_MAX_TOKENS,
        "stream": False,
        "messages": [
            {"role": "system", "content": "这是一次对话模型连通性测试，请用简体中文简洁回答。"},
            {"role": "user", "content": message},
        ],
    }
    thinking = thinking_payload(base_url)
    if thinking:
        request.update(thinking)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    client_kwargs: dict[str, Any] = {"timeout": CHAT_TEST_TIMEOUT_SECONDS}
    if not str(base_url).startswith("https://"):
        client_kwargs["verify"] = False
    async with AsyncClient(**client_kwargs) as client:
        response = await client.post(
            f"{base_url.rstrip('/')}/chat/completions",
            json=request,
            headers=headers,
        )
        response.raise_for_status()
        payload = response.json()
    message_payload = payload["choices"][0]["message"]
    content = message_payload.get("content") if isinstance(message_payload, dict) else None
    usage = payload.get("usage")
    return str(content or "").strip(), usage if isinstance(usage, dict) else None


async def test_chat_model(db: AsyncSession, model_key: str, message: str) -> dict[str, Any]:
    """向注册表中的对话模型发送测试消息，返回连通结果与耗时。"""
    registry = get_registry()
    entry = registry.get(model_key)
    if entry is None:
        raise ModelNotFoundError(model_key)
    if entry.model_type != "llm":
        raise ChatModelTypeError(model_key)

    started = time.perf_counter()

    def _result(
        *,
        available: bool,
        error: str | None = None,
        content: str = "",
        usage: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "model_key": entry.key,
            "display_name": entry.display_name,
            "model": entry.spec,
            "available": available,
            "content": content,
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "usage": {
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
            }
            if usage
            else None,
            "error": error,
        }

    if not await get_model_enabled(db, model_key):
        return _result(available=False, error=DISABLED_REASON)
    try:
        content, usage = await _request_chat_completion(
            base_url=entry.base_url,
            model=entry.spec,
            message=message,
            api_key=entry.api_key,
        )
    except HTTPStatusError as exc:
        snippet = exc.response.text[:300].strip()
        return _result(available=False, error=f"模型服务返回 {exc.response.status_code}: {snippet}")
    except (HTTPError, KeyError, TypeError, ValueError) as exc:
        return _result(available=False, error=f"模型服务请求失败: {exc}")
    if not content:
        return _result(available=False, error="模型未返回内容")
    return _result(available=True, content=content, usage=usage)


def get_registry() -> dict[str, ModelEntry]:
    """返回模型注册表（key -> 定义）。"""
    return {entry.key: entry for entry in _build_registry()}


async def _load_enabled_map(db: AsyncSession) -> dict[str, bool]:
    rows = await ModelConfigRepository(db).list_all()
    return {row.model_key: row.enabled for row in rows}


_PROBE_TIMEOUT_SECONDS = 6.0


async def list_model_statuses(
    db: AsyncSession,
    *,
    model_types: set[str] | None = None,
) -> list[dict[str, Any]]:
    """返回项目模型的启用状态与健康状态（在线探测并发执行）。

    model_types 为 None 时返回全部模型；否则只探测指定类型（如 embedding）。
    """
    registry = get_registry()
    enabled_map = await _load_enabled_map(db)

    async def _probe_with_timeout(probe: Callable[[], Awaitable[dict[str, Any]]]) -> dict[str, Any]:
        try:
            return await asyncio.wait_for(probe(), timeout=_PROBE_TIMEOUT_SECONDS)
        except TimeoutError:
            return {"available": False, "error": "模型健康探测超时"}

    selected = [
        (key, entry)
        for key, entry in registry.items()
        if model_types is None or entry.model_type in model_types
    ]
    tasks = {
        key: _probe_with_timeout(entry.probe) if enabled_map.get(key, True) else None
        for key, entry in selected
    }
    probes = await asyncio.gather(*(task for task in tasks.values() if task is not None))

    results: list[dict[str, Any]] = []
    probe_iter = iter(probes)
    for key, entry in selected:
        enabled = enabled_map.get(key, True)
        if enabled:
            probe = next(probe_iter)
            available = bool(probe.get("available"))
            error = probe.get("error")
        else:
            available = False
            error = DISABLED_REASON
        results.append(
            {
                "model_key": key,
                "display_name": entry.display_name,
                "model_type": entry.model_type,
                "model_type_label": MODEL_TYPE_LABELS.get(entry.model_type, entry.model_type),
                "spec": entry.spec,
                "base_url": entry.base_url,
                "enabled": enabled,
                "available": available,
                "error": error,
            }
        )
    return results


async def get_model_enabled(db: AsyncSession, model_key: str) -> bool:
    """查询单个模型是否启用；未登记默认启用。"""
    registry = get_registry()
    if model_key not in registry:
        raise ModelNotFoundError(model_key)
    enabled_map = await _load_enabled_map(db)
    return enabled_map.get(model_key, True)


async def set_model_enabled(db: AsyncSession, model_key: str, enabled: bool) -> dict[str, Any]:
    """启用或停用模型，并返回最新状态。"""
    registry = get_registry()
    entry = registry.get(model_key)
    if entry is None:
        raise ModelNotFoundError(model_key)
    row = await ModelConfigRepository(db).get_by_model_key(model_key)
    if row is None:
        row = ModelConfig(model_key=entry.key, display_name=entry.display_name, model_type=entry.model_type, enabled=enabled)
        await ModelConfigRepository(db).add(row)
    else:
        row.enabled = enabled
    await db.commit()
    return {"model_key": entry.key, "enabled": row.enabled, "display_name": entry.display_name, "model_type": entry.model_type}


async def list_embedding_models(db: AsyncSession) -> list[dict[str, Any]]:
    """返回向量模型列表（含启停状态），供管理员创建知识库时选择。"""
    statuses = await list_model_statuses(db, model_types={"embedding"})
    return [
        {
            "spec": item["spec"],
            "display_name": item["display_name"],
            "available": item["enabled"] and item["available"],
            "error": item["error"],
        }
        for item in statuses
        if item["model_type"] == "embedding"
    ]


async def list_chat_models(db: AsyncSession) -> list[dict[str, Any]]:
    """返回对话/LLM 模型列表（含启停状态），供图谱抽取器等选择抽取模型。"""
    statuses = await list_model_statuses(db, model_types={"llm"})
    return [
        {
            "spec": item["spec"],
            "display_name": item["display_name"],
            "available": item["enabled"] and item["available"],
            "error": item["error"],
        }
        for item in statuses
        if item["model_type"] == "llm"
    ]








_PROCESS_MODEL_HINTS = {
    "embedding": ("text-embeddings-router", "text_embeddings", "bge-m3", "embedding"),
    "reranker": ("rerank", "bge-reranker"),
    "ocr": ("mineru", "enginecore"),
}


def _process_matches_model_type(process_name: str, model_type: str) -> bool:
    hints = _PROCESS_MODEL_HINTS.get(model_type)
    if not hints:
        return False
    name = process_name.lower()
    return any(hint in name for hint in hints)


async def list_model_allocations(db: AsyncSession | None = None) -> list[dict[str, Any]]:
    """返回项目全部模型的 GPU 卡位、估算显存与在线探测的占用（如有）。"""
    registry = get_registry()
    settings = get_settings()
    status_by_key: dict[str, dict[str, Any]] = {}
    if db is not None:
        statuses = await list_model_statuses(db)
        status_by_key = {item["model_key"]: item for item in statuses}
    gpu_info = gpu_status()
    processes = gpu_info.get("processes", [])

    rows: list[dict[str, Any]] = []
    for key, entry in registry.items():
        field = MODEL_TYPE_GPU_INDEX_FIELD.get(entry.model_type)
        gpu_index = None if entry.cloud else (getattr(settings, field, None) if field else None)
        estimated = (
            0
            if entry.cloud
            else MODEL_ESTIMATED_VRAM_MB.get(key, MODEL_TYPE_DEFAULT_VRAM_MB.get(entry.model_type))
        )
        detected: dict[str, Any] | None = None
        for proc in processes:
            if _process_matches_model_type(proc.get("process_name", ""), entry.model_type):
                detected = proc
                break
        status = status_by_key.get(key, {})
        rows.append(
            {
                "model_key": key,
                "display_name": entry.display_name,
                "model_type": entry.model_type,
                "model_type_label": MODEL_TYPE_LABELS.get(entry.model_type, entry.model_type),
                "spec": entry.spec,
                "gpu_index": gpu_index,
                "estimated_vram_mb": estimated,
                "detected_gpu_index": detected.get("gpu_index") if detected else None,
                "detected_vram_mb": detected.get("used_memory_mb") if detected else None,
                "enabled": status.get("enabled", True),
                "available": status.get("available"),
                "error": status.get("error"),
            }
        )
    return rows


async def _task_overview(db: AsyncSession | None) -> dict[str, Any]:
    """统计正在运行/排队中的文档处理任务，并给出 GPU 闸门是否拦截解析。"""
    overview: dict[str, Any] = {
        "running": 0,
        "queued": 0,
        "parse_gpu_gate_blocked": False,
        "recent": [],
    }
    if db is None:
        return overview
    try:
        tasks = KnowledgeBaseRepository(db)
        running = await tasks.count_tasks_by_status_exact("running")
        queued = await tasks.count_tasks_by_status(["queued", "pending"])
        recent_rows = await tasks.recent_tasks(8)
        overview["running"] = int(running or 0)
        overview["queued"] = int(queued or 0)
        overview["parse_gpu_gate_blocked"] = gpu_gate_blocked("parse")
        overview["recent"] = [
            {
                "document_id": row.document_id,
                "step": row.step,
                "status": row.status,
                "started_at": row.started_at.isoformat() if row.started_at else None,
                "error_message": row.error_message,
            }
            for row in recent_rows
        ]
    except Exception:
        logger.warning("查询任务概况失败", exc_info=True)
    return overview


async def server_status(db: AsyncSession | None = None) -> dict[str, Any]:
    """聚合服务器状态：GPU 显存、模型卡位、任务概况。"""
    return {
        "gpus": gpu_status(),
        "models": await list_model_allocations(db),
        "task_overview": await _task_overview(db),
    }
