"""上下文检索分块策略的 LLM 背景说明生成服务。"""

from __future__ import annotations

import logging
import re
from typing import Any

from app.knowledge.chunking import MarkdownChunk
from app.prompts import CONTEXT_ENRICHMENT_BATCH, CONTEXT_ENRICHMENT_SUMMARY
from app.prompts.registry import PROMPT_REGISTRY
from app.services.llm_client import LLMAnnotationClient

_HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*$")
_CONTEXT_CALL_BATCH = 3
_FULL_DOCUMENT_CHAR_LIMIT = 6_000
_LONG_DOCUMENT_OVERVIEW_CHAR_LIMIT = 6_000
_DOCUMENT_SUMMARY_MAX_CHARS = 1_600
_TARGET_CHUNK_PREVIEW_CHAR_LIMIT = 3_200

logger = logging.getLogger(__name__)


class ContextEnrichmentError(RuntimeError):
    """LLM 未按契约返回 chunk 上下文。"""


class ChunkContextEnrichmentService:
    """为已切分 chunk 生成只用于检索的文档级背景说明。

    `chunk.content` 保持原文不变；返回的 context 会在索引投影阶段前置拼接。
    """

    def __init__(self, *, client: LLMAnnotationClient | None = None, model: str | None = None):
        self.client = client or LLMAnnotationClient(model=model)

    async def generate(
        self,
        *,
        document_title: str,
        markdown: str,
        chunks: list[MarkdownChunk],
        max_context_chars: int,
        hard_context_chars: int,
    ) -> dict[int, str]:
        """返回 chunk_index 到背景说明的映射，缺失任一非空 chunk 均视为失败。"""
        if not chunks:
            return {}
        if not (80 <= max_context_chars <= hard_context_chars <= 4096):
            raise ContextEnrichmentError("上下文检索参数无效")

        contexts: dict[int, str] = {}
        document_context = _document_context(markdown, chunks)
        document_summary = await self._generate_document_summary(
            document_title=document_title,
            document_context=document_context,
        )
        for offset in range(0, len(chunks), _CONTEXT_CALL_BATCH):
            batch = chunks[offset : offset + _CONTEXT_CALL_BATCH]
            indexed_batch = list(enumerate(batch, start=offset))
            contexts.update(
                await self._generate_context_batch(
                    document_title=document_title,
                    document_summary=document_summary,
                    total_chunk_count=len(chunks),
                    indexed_chunks=indexed_batch,
                    max_context_chars=max_context_chars,
                    hard_context_chars=hard_context_chars,
                )
            )
        return contexts

    async def _generate_document_summary(
        self,
        *,
        document_title: str,
        document_context: dict[str, Any],
    ) -> str:
        """先生成受控全文摘要，避免全文与一批 chunk 同时挤占模型上下文。"""
        prompt = PROMPT_REGISTRY.render(CONTEXT_ENRICHMENT_SUMMARY.name)
        payload = {"document_title": document_title, "document_context": document_context}
        for attempt in range(2):
            raw = await self.client._raw_complete(prompt, payload)
            summary = _extract_document_summary(raw)
            if summary:
                return summary
            logger.warning(
                "上下文检索全文摘要契约失败 attempt=%s model=%s keys=%s",
                attempt + 1,
                self.client.model,
                sorted(map(str, raw)),
            )
        raise ContextEnrichmentError("LLM 未返回可用的 document_summary 摘要")

    async def _generate_context_batch(
        self,
        *,
        document_title: str,
        document_summary: str,
        total_chunk_count: int,
        indexed_chunks: list[tuple[int, MarkdownChunk]],
        max_context_chars: int,
        hard_context_chars: int,
    ) -> dict[int, str]:
        prompt = PROMPT_REGISTRY.render(CONTEXT_ENRICHMENT_BATCH.name)
        payload = {
            "document_title": document_title,
            "document_summary": document_summary,
            "total_chunk_count": total_chunk_count,
            "target_chunks": [
                {
                    "chunk_index": index,
                    "title_path": chunk.title_path,
                    "content": _chunk_preview(chunk.content, _TARGET_CHUNK_PREVIEW_CHAR_LIMIT),
                }
                for index, chunk in indexed_chunks
            ],
        }
        raw = await self.client._raw_complete(prompt, payload)
        expected_indexes = {index for index, _ in indexed_chunks}
        try:
            return _normalize_contexts(
                raw,
                expected_indexes=expected_indexes,
                max_context_chars=max_context_chars,
                hard_context_chars=hard_context_chars,
            )
        except ContextEnrichmentError:
            logger.warning(
                "上下文检索批次契约失败 chunk_indexes=%s keys=%s",
                sorted(expected_indexes),
                sorted(map(str, raw)),
            )
            if len(indexed_chunks) > 1:
                midpoint = (len(indexed_chunks) + 1) // 2
                first = await self._generate_context_batch(
                    document_title=document_title,
                    document_summary=document_summary,
                    total_chunk_count=total_chunk_count,
                    indexed_chunks=indexed_chunks[:midpoint],
                    max_context_chars=max_context_chars,
                    hard_context_chars=hard_context_chars,
                )
                second = await self._generate_context_batch(
                    document_title=document_title,
                    document_summary=document_summary,
                    total_chunk_count=total_chunk_count,
                    indexed_chunks=indexed_chunks[midpoint:],
                    max_context_chars=max_context_chars,
                    hard_context_chars=hard_context_chars,
                )
                return first | second
            raise


def _document_context(markdown: str, chunks: list[MarkdownChunk]) -> dict[str, Any]:
    """构造全局文档视角；小文传全文，长文传标题大纲和分块摘要。"""
    clean_markdown = re.sub(r"\n{3,}", "\n\n", markdown).strip()
    if len(clean_markdown) <= _FULL_DOCUMENT_CHAR_LIMIT:
        return {"kind": "full_document", "text": clean_markdown}

    headings: list[dict[str, Any]] = []
    used = 0
    for index, line in enumerate(clean_markdown.splitlines()):
        match = _HEADING_RE.match(line)
        if match is None:
            continue
        item = {"line": index + 1, "title": match.group(1).strip()}
        item_length = len(str(item)) + 8
        if used + item_length > _LONG_DOCUMENT_OVERVIEW_CHAR_LIMIT // 2:
            break
        headings.append(item)
        used += item_length
    chunk_summaries: list[dict[str, Any]] = []
    used = len(headings) * 24
    for index, chunk in enumerate(chunks):
        title = " / ".join(chunk.title_path)
        preview = re.sub(r"\s+", " ", chunk.content).strip()[:240]
        item_length = len(title) + len(preview) + 32
        if used + item_length > _LONG_DOCUMENT_OVERVIEW_CHAR_LIMIT:
            break
        chunk_summaries.append({"chunk_index": index, "title_path": chunk.title_path, "preview": preview})
        used += item_length
    return {
        "kind": "long_document_outline",
        "headings": headings,
        "chunk_sequence": chunk_summaries,
        "note": "原文超过单次模型输入安全阈值，已提供全文标题大纲与顺序分块摘要。",
    }


def _normalize_contexts(
    raw: dict[str, Any],
    *,
    expected_indexes: set[int],
    max_context_chars: int,
    hard_context_chars: int,
) -> dict[int, str]:
    values = raw.get("contexts", raw.get("context"))
    if isinstance(values, dict):
        values = [
            {"chunk_index": key, "context": value}
            for key, value in values.items()
        ]
    if not isinstance(values, list):
        raise ContextEnrichmentError("LLM 未返回 contexts 数组")
    contexts: dict[int, str] = {}
    for item in values:
        if not isinstance(item, dict):
            continue
        index = item.get("chunk_index", item.get("index"))
        context = item.get("context", item.get("background", item.get("retrieval_context")))
        if isinstance(index, str) and index.isdigit():
            index = int(index)
        context = str(context or "").strip()
        if isinstance(index, bool) or not isinstance(index, int):
            continue
        if index not in expected_indexes or not context:
            continue
        context = re.sub(r"\s+", " ", context).removeprefix("背景说明：").strip()
        contexts[index] = _truncate_context(context, max_context_chars, hard_context_chars)
    if set(contexts) != expected_indexes:
        missing = sorted(expected_indexes - set(contexts))
        raise ContextEnrichmentError(f"LLM 缺少 chunk 上下文: {missing[:10]}")
    return contexts


def _extract_document_summary(raw: dict[str, Any]) -> str | None:
    value = raw.get("document_summary", raw.get("summary"))
    summary = str(value or "").strip()
    if not summary:
        return None
    summary = re.sub(r"\s+", " ", summary)
    return summary[:_DOCUMENT_SUMMARY_MAX_CHARS]


def _chunk_preview(content: str, limit: int) -> str:
    if len(content) <= limit:
        return content
    head_length = int(limit * 0.75)
    tail_length = limit - head_length - 1
    return f"{content[:head_length]}\n……\n{content[-tail_length:]}"


def _truncate_context(context: str, max_context_chars: int, hard_context_chars: int) -> str:
    if len(context) <= max_context_chars:
        return context
    truncated = context[:hard_context_chars]
    for separator in ("。", "；", ";", "，"):
        position = truncated.rfind(separator)
        if position >= max_context_chars * 0.5:
            return truncated[: position + 1]
    return truncated
