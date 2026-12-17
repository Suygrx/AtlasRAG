"""图谱实体与关系抽取 LLM 客户端。"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

from httpx import AsyncClient, HTTPError, HTTPStatusError, TimeoutException
from json_repair import repair_json

from app.core.config import get_settings
from app.core.llm_thinking import thinking_payload
from app.core.observability import observe
from app.knowledge.graph import normalize_extraction
from app.prompts import (
    GRAPH_EXTRACTION_BACKGROUND,
    GRAPH_EXTRACTION_SCHEMA,
    GRAPH_EXTRACTION_SYSTEM,
    GRAPH_EXTRACTION_USER,
)
from app.prompts.registry import PROMPT_REGISTRY

_IMG_TAG_RE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")


def clean_extraction_content(content: str) -> str:
    """Strip HTML tags (img/table) from chunk text before LLM extraction,
    so image placeholders and table-cell numbers are not misread as entities."""
    text = str(content or "")
    text = _IMG_TAG_RE.sub("[img]", text)
    text = _HTML_TAG_RE.sub("", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    return text.strip()



MAX_ATTEMPTS = 3
RETRY_DELAYS_SECONDS = (2.0, 10.0)


RATE_LIMIT_FALLBACK_WAIT_SECONDS = 30.0
RATE_LIMIT_MAX_WAIT_SECONDS = 120.0




DEFAULT_EXTRACT_TIMEOUT_BASE_SECONDS = 90.0
DEFAULT_EXTRACT_TIMEOUT_MAX_SECONDS = 600.0


_ERROR_KIND_LABELS = {
    "timeout": "超时",
    "rate_limited": "限流",
    "bad_request": "请求被拒绝",
    "parse_error": "响应解析失败",
    "network": "网络错误",
    "http": "HTTP错误",
}



DEFAULT_GRAPH_TRIPLE_CONFIDENCE_THRESHOLD = 0.4



_INVALID_RELATION_TOKENS = {
    "没有",
    "无",
    "不是",
    "并非",
    "非",
    "没有关系",
    "无关",
    "不包括",
    "不包含",
    "未包括",
    "未包含",
}


class GraphExtractionError(RuntimeError):
    """图谱抽取模型返回不可修复的契约。"""


def _retry_after_seconds(headers: Any) -> float | None:
    """解析 Retry-After 响应头（仅支持秒数格式，HTTP 日期格式返回 None）。"""
    raw = headers.get("Retry-After") if headers is not None else None
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _default_timeout_seconds(content: str) -> float:
    """按实际送入模型的内容长度线性估算超时：90s 起步，满 12k 字符放宽到 300s。"""
    fraction = min(len(content), 12000) / 12000
    return DEFAULT_EXTRACT_TIMEOUT_BASE_SECONDS + (
        DEFAULT_EXTRACT_TIMEOUT_MAX_SECONDS - DEFAULT_EXTRACT_TIMEOUT_BASE_SECONDS
    ) * fraction


def parse_graph_json(content: str) -> dict[str, Any]:
    """优先严格 JSON，失败后使用受控 json_repair。"""
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        try:
            payload = json.loads(repair_json(content, return_objects=False))
        except Exception as exc:
            raise GraphExtractionError("图谱抽取结果不是可修复 JSON") from exc
    if not isinstance(payload, dict):
        raise GraphExtractionError("图谱抽取结果必须是 JSON 对象")
    return payload





DEFAULT_GRAPH_EXTRACTION_SCHEMA = """实体类型：person 人物、organization 机构、concept 概念、event 事件、document 文档。关系使用原文支持的动词。"""


def _build_system_prompt(schema: str) -> str:
    """组装抽取系统提示词；schema 为空时回退系统内置的通用 Schema。"""
    effective_schema = schema.strip() or DEFAULT_GRAPH_EXTRACTION_SCHEMA
    schema_section = PROMPT_REGISTRY.render(
        GRAPH_EXTRACTION_SCHEMA.name, schema=effective_schema
    )
    return PROMPT_REGISTRY.render(
        GRAPH_EXTRACTION_SYSTEM.name,
        schema_section=schema_section,
    )


def _casefold(value: Any) -> str:
    return str(value or "").strip().casefold()


def _contains_any_term(content: str, terms: set[str]) -> bool:
    return any(term in content for term in terms)


def _is_invalid_relation(relation: str) -> bool:
    normalized = str(relation or "").strip().casefold()
    return normalized in _INVALID_RELATION_TOKENS or normalized.startswith(
        ("没有", "不是", "并非", "非", "不", "无", "未")
    )


def filter_unsupported_triples(
    content: str,
    entities: list[dict[str, Any]],
    triples: list[dict[str, Any]],
    *,
    confidence_threshold: float | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """过滤证据无法回指到输入原文的三元组。

    LLM 可能对证据进行改写，或引用标题/摘要/参考文献中的背景信息。图谱中的关系
    必须能由同一个 chunk 中的连续原文直接支撑，否则不能入库。

    confidence_threshold 非空时，同时丢弃置信度低于门槛的三元组（如 0~1 的
    自评置信度），避免低质量三元组进入图谱检索与模型推理。
    """
    source_content = clean_extraction_content(content)
    terms_by_entity: dict[str, set[str]] = {}
    for entity in entities:
        entity_terms = [entity.get("name"), *(entity.get("aliases") or [])]
        terms = {
            term
            for term in (_casefold(value) for value in entity_terms)
            if term
        }
        terms_by_entity[entity["entity_id"]] = terms

    supported: list[dict[str, Any]] = []
    for triple in triples:
        evidence = str(triple.get("evidence") or "").strip()
        evidence_folded = _casefold(evidence)
        source_terms = terms_by_entity.get(triple["source_entity_id"], set())
        target_terms = terms_by_entity.get(triple["target_entity_id"], set())
        if _is_invalid_relation(triple.get("relation_type")):
            logging.getLogger(__name__).warning(
                "丢弃否定/连接词关系: %s -> %s -> %s",
                triple.get("source_entity_id"),
                triple.get("relation_type"),
                triple.get("target_entity_id"),
            )
            continue
        if (
            not evidence
            or evidence not in source_content
            or not any(term in evidence_folded for term in source_terms)
            or not any(term in evidence_folded for term in target_terms)
        ):
            logging.getLogger(__name__).warning(
                "丢弃证据不支持的三元组: %s -> %s -> %s",
                triple.get("source_entity_id"),
                triple.get("relation_type"),
                triple.get("target_entity_id"),
            )
            continue
        if (
            confidence_threshold is not None
            and float(triple.get("confidence") or 0.0) < confidence_threshold
        ):
            logging.getLogger(__name__).warning(
                "丢弃低置信度三元组: %s -> %s -> %s confidence=%s threshold=%s",
                triple.get("source_entity_id"),
                triple.get("relation_type"),
                triple.get("target_entity_id"),
                triple.get("confidence"),
                confidence_threshold,
            )
            continue
        supported.append(triple)

    used_entity_ids = {triple["source_entity_id"] for triple in supported} | {
        triple["target_entity_id"] for triple in supported
    }
    content_folded = _casefold(source_content)
    supported_entities = [
        entity
        for entity in entities
        if entity["entity_id"] in used_entity_ids
        or _contains_any_term(
            content_folded,
            terms_by_entity.get(entity["entity_id"], set()),
        )
    ]
    return supported_entities, supported


def drop_isolated_entities(
    entities: list[dict[str, Any]],
    triples: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """抽取后置校验：舍弃未参与任何三元组的孤立实体。

    孤立实体无法证明任何事实，入库后只会污染图谱总览、统计和检索种子
    （chunk.ent_ids），因此在返回持久化前直接丢弃。跨 chunk 复用不受影响：
    实体只要在任意 chunk 的三元组中出现，就会在该 chunk 的抽取结果里保留。
    """
    used_entity_ids = {triple["source_entity_id"] for triple in triples} | {
        triple["target_entity_id"] for triple in triples
    }
    return [entity for entity in entities if entity["entity_id"] in used_entity_ids]


class GraphExtractionClient:
    """调用 OpenAI 兼容接口抽取实体、关系和证据。"""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        schema: str | None = None,
        model_params: dict[str, Any] | None = None,
        timeout: float | None = None,
    ):
        settings = get_settings()
        self.base_url = (base_url or settings.llm_base_url).rstrip("/")
        self.model = model or settings.llm_model
        self.api_key = api_key or settings.llm_api_key
        self.schema = (schema or "").strip()
        self.model_params = model_params or {}
        self.timeout = float(timeout) if timeout else None

    @observe(name="llm.graph_extract")
    async def extract(
        self,
        content: str,
        kb_id: str,
        *,
        background: str | None = None,
        confidence_threshold: float | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """返回归一化后的实体与三元组，内置三次请求尝试与退避。

        background 为上下文检索策略生成的文档背景说明，仅用于帮助模型理解
        分块在全文中的位置与语义；证据校验仍强制回指原文 content，背景不能
        成为证据来源。confidence_threshold 低于门槛的三元组直接丢弃。
        """
        cleaned_content = clean_extraction_content(content)
        user_parts: list[str] = []
        if background and str(background).strip():
            user_parts.append(
                PROMPT_REGISTRY.render(
                    GRAPH_EXTRACTION_BACKGROUND.name,
                    background=str(background).strip(),
                )
            )
        user_parts.append(
            PROMPT_REGISTRY.render(
                GRAPH_EXTRACTION_USER.name,
                background_section="",
                content=cleaned_content[:12000],
            )
        )
        request: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": _build_system_prompt(self.schema)},
                {"role": "user", "content": "\n\n".join(user_parts)},
            ],
        }

        request.update(self.model_params)
        thinking = thinking_payload(self.base_url)
        if thinking:
            request.update(thinking)
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        last_error: Exception | None = None
        last_kind = "http"


        use_response_format = True

        timeout_seconds = self.timeout or _default_timeout_seconds(cleaned_content)

        client_kwargs: dict[str, Any] = {"timeout": timeout_seconds}
        if not str(self.base_url).startswith("https://"):
            client_kwargs["verify"] = False
        async with AsyncClient(**client_kwargs) as client:
            for attempt in range(MAX_ATTEMPTS):
                request_body = (
                    request
                    if use_response_format
                    else {key: value for key, value in request.items() if key != "response_format"}
                )
                try:
                    response = await client.post(
                        f"{self.base_url}/chat/completions",
                        json=request_body,
                        headers=headers,
                    )
                    response.raise_for_status()
                    payload = response.json()
                    raw = parse_graph_json(payload["choices"][0]["message"]["content"])
                    entities, triples = normalize_extraction(raw, kb_id=kb_id)
                    before = len(triples)
                    entities, triples = filter_unsupported_triples(
                        cleaned_content,
                        entities,
                        triples,
                        confidence_threshold=confidence_threshold,
                    )
                    if before - len(triples) > 0:
                        logging.getLogger(__name__).warning(
                            "图谱抽取丢弃三元组 %d 条（置信度过低/证据不支持）",
                            before - len(triples),
                        )

                    entities_before = len(entities)
                    entities = drop_isolated_entities(entities, triples)
                    if entities_before - len(entities) > 0:
                        logging.getLogger(__name__).warning(
                            "图谱抽取舍弃孤立实体 %d 个（未参与任何三元组）",
                            entities_before - len(entities),
                        )
                    return entities, triples
                except TimeoutException as exc:
                    last_error, last_kind = exc, "timeout"
                    if attempt < MAX_ATTEMPTS - 1:
                        await asyncio.sleep(RETRY_DELAYS_SECONDS[attempt])
                except HTTPStatusError as exc:
                    last_error = exc
                    status_code = exc.response.status_code
                    if status_code == 429:
                        last_kind = "rate_limited"
                        if attempt < MAX_ATTEMPTS - 1:

                            wait = (
                                _retry_after_seconds(exc.response.headers)
                                or RATE_LIMIT_FALLBACK_WAIT_SECONDS
                            )
                            await asyncio.sleep(min(wait, RATE_LIMIT_MAX_WAIT_SECONDS))
                    elif status_code == 400 and use_response_format and attempt < MAX_ATTEMPTS - 1:

                        last_kind = "bad_request"
                        use_response_format = False
                    else:
                        last_kind = "bad_request" if status_code == 400 else "http"
                        if attempt < MAX_ATTEMPTS - 1:
                            await asyncio.sleep(RETRY_DELAYS_SECONDS[attempt])
                except (HTTPError, KeyError, TypeError, ValueError, GraphExtractionError) as exc:
                    last_error = exc
                    last_kind = (
                        "parse_error"
                        if isinstance(exc, (KeyError, TypeError, ValueError, GraphExtractionError))
                        else "network"
                    )
                    if attempt < MAX_ATTEMPTS - 1:
                        await asyncio.sleep(RETRY_DELAYS_SECONDS[attempt])
        raise GraphExtractionError(
            f"图谱抽取 {MAX_ATTEMPTS} 次尝试后仍失败（{_ERROR_KIND_LABELS.get(last_kind, '未知错误')}）: {last_error}"
        ) from last_error
