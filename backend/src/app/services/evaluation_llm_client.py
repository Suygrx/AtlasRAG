"""评估链路的答案生成 LLM 客户端。

出题（ragas TestsetGenerator）与判分（ragas answer_correctness）已交给 ragas
框架，这里只保留基于检索上下文的答案生成。
"""

from __future__ import annotations

import json
from typing import Any

from httpx import AsyncClient, HTTPError

from app.core.config import get_settings
from app.core.llm_thinking import thinking_payload
from app.core.observability import observe
from app.prompts import EVALUATION_ANSWER
from app.prompts.registry import PROMPT_REGISTRY
from app.services.llm_client import LLMAnnotationError, parse_llm_json


class EvaluationLLMError(RuntimeError):
    """评估 LLM 返回不符合契约的结果。"""



_ANSWER_KEY_ALIASES = ("answer", "answers", "回答", "答案")


def _pick_field(payload: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        value = payload.get(key)
        if value is not None and value != "":
            return value
    return None


class EvaluationLLMClient:
    """调用已配置的 OpenAI 兼容模型完成评估链路的 LLM 步骤。"""

    def __init__(self, *, base_url: str | None = None, model: str | None = None, api_key: str | None = None):
        settings = get_settings()


        self.base_url = (base_url or settings.evaluation_llm_base_url).rstrip("/")
        self.model = model or settings.evaluation_llm_model
        self.api_key = api_key or settings.llm_api_key

    async def generate_answer(self, query: str, context: str) -> str:
        raw = await self._chat(
            PROMPT_REGISTRY.render(EVALUATION_ANSWER.name),
            json.dumps({"query": query, "context": context[:12000]}, ensure_ascii=False),
            required_keys=_ANSWER_KEY_ALIASES,
        )
        answer = _pick_field(raw, _ANSWER_KEY_ALIASES)
        return str(answer).strip() or "信息不足，无法回答"

    @observe(name="llm.eval_chat")
    async def _chat(
        self,
        system_prompt: str,
        user_content: str,
        *,
        required_keys: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        request = {
            "model": self.model,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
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
                parsed = parse_llm_json(payload["choices"][0]["message"]["content"])
                if required_keys and _pick_field(parsed, required_keys) is None:


                    raise EvaluationLLMError(
                        f"LLM 返回 JSON 缺少必需字段 {'/'.join(required_keys)}，"
                        f"实际字段: {sorted(parsed.keys())}"
                    )
                return parsed
            except (HTTPError, KeyError, TypeError, ValueError, LLMAnnotationError, EvaluationLLMError) as exc:
                last_error = exc
        raise EvaluationLLMError(f"评估 LLM 三次尝试后仍失败: {last_error}") from last_error
