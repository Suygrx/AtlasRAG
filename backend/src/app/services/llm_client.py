"""OpenAI 兼容元数据标注客户端。"""

from __future__ import annotations

import json
import re
from typing import Any

from httpx import AsyncClient, HTTPError

from app.core.config import get_settings
from app.core.llm_thinking import thinking_payload
from app.core.observability import observe
from app.knowledge.metadata import (
    CHUNK_LLM_FIELDS,
    DOCUMENT_LLM_FIELDS,
    normalize_llm_annotations,
)
from app.prompts import (
    LLM_ANNOTATE_CHUNK,
    LLM_ANNOTATE_DOCUMENT,
    LLM_MINDMAP_GENERATE,
    LLM_MINDMAP_MERGE,
    LLM_SAMPLE_QUESTIONS,
)
from app.prompts.registry import PROMPT_REGISTRY

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


class LLMAnnotationError(RuntimeError):
    """LLM 返回不符合元数据标注契约。"""


def parse_llm_json(content: str) -> dict[str, Any]:
    """解析并校验严格 JSON 对象，禁止静默修复成任意文本。"""
    cleaned = _FENCE_RE.sub("", content.strip())
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise LLMAnnotationError("LLM 未返回合法 JSON 对象") from exc
    if not isinstance(payload, dict):
        raise LLMAnnotationError("LLM 标注结果必须是 JSON 对象")
    return payload


class LLMAnnotationClient:
    """调用已配置的 OpenAI 兼容模型，并内置两次重试。"""

    def __init__(self, *, api_key: str | None = None, base_url: str | None = None, model: str | None = None):
        settings = get_settings()
        self.api_key = api_key or settings.llm_api_key
        self.base_url = (base_url or settings.llm_base_url).rstrip("/")
        self.model = model or settings.llm_model

    @observe(name="llm.chat")
    async def _complete(self, system_prompt: str, user_payload: dict[str, Any], fields: set[str]) -> dict[str, Any]:
        request = {
            "model": self.model,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
        }
        thinking = thinking_payload(self.base_url)
        if thinking:
            request.update(thinking)
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        last_error: Exception | None = None
        last_raw: dict[str, Any] | None = None
        for _ in range(3):
            raw: dict[str, Any] | None = None
            try:
                async with AsyncClient(timeout=60, verify=False) as client:
                    response = await client.post(f"{self.base_url}/chat/completions", json=request, headers=headers)
                    response.raise_for_status()
                    payload = response.json()
                content = payload["choices"][0]["message"]["content"]
                raw = parse_llm_json(content)
                raw.setdefault("model", self.model)
                return normalize_llm_annotations(raw, fields=fields)
            except (
                HTTPError,
                KeyError,
                TypeError,
                json.JSONDecodeError,
                LLMAnnotationError,
                ValueError,
            ) as exc:
                last_error = exc
                if isinstance(raw, dict):
                    last_raw = raw
        if last_raw is not None:
            return normalize_llm_annotations(last_raw, fields=fields, skip_invalid=True)
        raise LLMAnnotationError(f"LLM 标注两次重试后仍失败: {last_error}") from last_error

    async def generate_sample_questions(self, files: list[dict[str, Any]], count: int = 5) -> list[str]:
        raw = await self._raw_complete(
            PROMPT_REGISTRY.render(LLM_SAMPLE_QUESTIONS.name),
            {"count": count, "files": files[:20]},
        )
        questions = raw.get("questions")
        if not isinstance(questions, list):
            raise LLMAnnotationError("示例问题生成结果必须是 questions 数组")
        return [str(item).strip() for item in questions if str(item).strip()][:count]

    async def generate_mindmap(self, files: list[dict[str, Any]]) -> dict[str, Any]:
        raw = await self._raw_complete(
            PROMPT_REGISTRY.render(LLM_MINDMAP_GENERATE.name),
            {"files": files[:20]},
        )
        if not isinstance(raw, dict) or not raw.get("name"):
            raise LLMAnnotationError("知识导图生成结果缺少根节点")
        return raw

    async def merge_mindmap(
        self,
        current_tree: dict[str, Any],
        added_files: list[dict[str, Any]],
    ) -> dict[str, Any]:
        raw = await self._raw_complete(
            PROMPT_REGISTRY.render(LLM_MINDMAP_MERGE.name),
            {"current_tree": current_tree, "added_files": added_files},
        )
        if not isinstance(raw, dict) or not raw.get("name"):
            raise LLMAnnotationError("知识导图增量合并结果缺少根节点")
        return raw

    async def _raw_complete(self, system_prompt: str, user_payload: dict[str, Any]) -> dict[str, Any]:
        request = {
            "model": self.model,
            "temperature": 0.3,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
        }
        thinking = thinking_payload(self.base_url)
        if thinking:
            request.update(thinking)
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        last_error: Exception | None = None
        for _ in range(3):
            try:
                async with AsyncClient(timeout=60, verify=False) as client:
                    response = await client.post(f"{self.base_url}/chat/completions", json=request, headers=headers)
                    response.raise_for_status()
                    payload = response.json()
                return parse_llm_json(payload["choices"][0]["message"]["content"])
            except (HTTPError, KeyError, TypeError, json.JSONDecodeError, LLMAnnotationError, ValueError) as exc:
                last_error = exc
        raise LLMAnnotationError(f"LLM 生成三次尝试后仍失败: {last_error}") from last_error
    async def annotate_document(self, context: dict[str, Any]) -> dict[str, Any]:
        prompt = PROMPT_REGISTRY.render(LLM_ANNOTATE_DOCUMENT.name)
        return await self._complete(prompt, context, DOCUMENT_LLM_FIELDS)

    async def annotate_chunk(self, content: str) -> dict[str, Any]:
        prompt = PROMPT_REGISTRY.render(LLM_ANNOTATE_CHUNK.name)
        return await self._complete(prompt, {"content": content[:12000]}, CHUNK_LLM_FIELDS)
