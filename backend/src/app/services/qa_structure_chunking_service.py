"""QA 结构分块编排：规则优先，LLM 仅兜底识别边界。"""

from __future__ import annotations

import logging
import re
from typing import Any

from app.knowledge.chunking import (
    MarkdownChunk,
    QAStructureBoundary,
    QAStructureParseError,
    QAStructureParseResult,
    build_llm_qa_structure_result,
    chunk_qa_structure,
    parse_qa_structure,
)
from app.prompts import QA_STRUCTURE_BOUNDARIES
from app.prompts.registry import PROMPT_REGISTRY
from app.services.llm_client import LLMAnnotationClient

_LLM_INPUT_CHAR_LIMIT = 80_000
_LLM_LINE_PREVIEW_CHARS = 1_000
_MIN_LLM_CONFIDENCE = 0.6

logger = logging.getLogger(__name__)


class QAStructureChunkingError(RuntimeError):
    """QA 结构分块失败。"""


class QAStructureChunkingService:
    """生成 QA 子块和完整 QA 父上下文。"""

    def __init__(self, *, client: LLMAnnotationClient | None = None, model: str | None = None):

        self.client = client
        self.model = model

    def _annotation_client(self) -> LLMAnnotationClient:
        if self.client is None:
            self.client = LLMAnnotationClient(model=self.model)
        return self.client

    async def chunk(self, markdown: str) -> tuple[list[MarkdownChunk], dict[str, Any]]:
        try:
            result = parse_qa_structure(markdown)
            chunks = chunk_qa_structure(markdown, result)
        except QAStructureParseError as exc:
            logger.info("QA 规则分块不足，转入 LLM 边界识别: %s", exc)
            result = await self._parse_with_llm(markdown)
            chunks = chunk_qa_structure(markdown, result)

        provenance: dict[str, Any] = {
            "parser": result.parser,
            "question_count": len(result.boundaries),
            "confidence": result.confidence,
            "boundary_hash": result.boundary_hash,
        }
        if result.model is not None:
            provenance["model"] = result.model
        if result.prompt_version is not None:
            provenance["prompt_version"] = result.prompt_version
        return chunks, provenance

    async def _parse_with_llm(self, markdown: str) -> QAStructureParseResult:
        lines = markdown.splitlines()
        payload_lines = _llm_lines(lines)
        if not payload_lines:
            raise QAStructureChunkingError("QA 文档没有可识别的正文行")
        prompt = PROMPT_REGISTRY.render(QA_STRUCTURE_BOUNDARIES.name)
        last_error: Exception | None = None
        for attempt in range(2):
            try:
                client = self._annotation_client()
                raw = await client._raw_complete(prompt, {"lines": payload_lines})
                return _normalize_llm_boundaries(
                    raw,
                    lines=lines,
                    model=client.model,
                    prompt_version=QA_STRUCTURE_BOUNDARIES.version,
                )
            except (KeyError, TypeError, ValueError, QAStructureParseError) as exc:
                last_error = exc
                logger.warning(
                    "QA LLM 边界契约失败 attempt=%s model=%s error=%s",
                    attempt + 1,
                    client.model,
                    exc,
                )
        raise QAStructureChunkingError(f"LLM 未返回可用的 QA 边界: {last_error}") from last_error


def _llm_lines(lines: list[str]) -> list[dict[str, Any]]:
    payload: list[dict[str, Any]] = []
    used = 0
    for number, text in enumerate(lines, start=1):
        preview = re.sub(r"\s+", " ", text).strip()[:_LLM_LINE_PREVIEW_CHARS]
        if not preview:
            continue
        used += len(preview) + 18
        if used > _LLM_INPUT_CHAR_LIMIT:
            raise QAStructureChunkingError("QA 文档超过 LLM 边界识别输入安全阈值")
        payload.append({"line": number, "text": preview})
    return payload


def _normalize_llm_boundaries(
    raw: dict[str, Any],
    *,
    lines: list[str],
    model: str,
    prompt_version: int,
) -> QAStructureParseResult:
    if str(raw.get("coverage", "")).lower() != "complete":
        raise QAStructureParseError("LLM 声明边界覆盖不完整")
    values = raw.get("pairs", raw.get("boundaries"))
    if not isinstance(values, list) or len(values) < 2:
        raise QAStructureParseError("LLM 未返回至少 2 个问答边界")

    boundaries: list[QAStructureBoundary] = []
    confidences: list[float] = []
    for item in values:
        if not isinstance(item, dict):
            continue
        boundary = _boundary_from_payload(item, line_count=len(lines))
        if boundary is None:
            continue
        if not _boundary_has_content(boundary, lines):
            continue
        boundaries.append(boundary)
        confidence = _confidence(item.get("confidence"))
        if confidence is None:
            raise QAStructureParseError("LLM QA 边界 confidence 无效")
        confidences.append(confidence)
    confidence = sum(confidences) / len(confidences) if confidences else 0.0
    if confidence < _MIN_LLM_CONFIDENCE:
        raise QAStructureParseError("LLM QA 边界置信度不足")
    return build_llm_qa_structure_result(
        "\n".join(lines),
        boundaries,
        model=model,
        prompt_version=prompt_version,
        confidence=confidence,
    )


def _boundary_from_payload(item: dict[str, Any], *, line_count: int) -> QAStructureBoundary | None:
    keys = (
        "question_start_line",
        "question_end_line",
        "answer_start_line",
        "answer_end_line",
    )
    values: list[int] = []
    for key in keys:
        value = item.get(key)
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        if not 1 <= value <= line_count:
            return None
        values.append(value)
    return QAStructureBoundary(*values)


def _boundary_has_content(boundary: QAStructureBoundary, lines: list[str]) -> bool:
    question = "\n".join(lines[boundary.question_start_line - 1 : boundary.question_end_line]).strip()
    answer = "\n".join(lines[boundary.answer_start_line - 1 : boundary.answer_end_line]).strip()
    return bool(question and answer)


def _confidence(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        confidence = float(value)
    elif isinstance(value, str):
        try:
            confidence = float(value)
        except ValueError:
            return None
    else:
        return None
    return confidence if 0 <= confidence <= 1 else None
