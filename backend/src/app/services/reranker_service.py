"""OpenAI 兼容 reranker 服务客户端。"""

from __future__ import annotations

from typing import Any

from httpx import AsyncClient, HTTPError

from app.core.config import get_settings
from app.core.observability import observe


class RerankerError(RuntimeError):
    """reranker 服务不可用或返回契约不合法。"""


class RerankerService:
    """调用 bge-reranker-v2-m3 的 /rerank 接口。"""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
    ):
        settings = get_settings()
        self.base_url = (base_url or settings.reranker_base_url).rstrip("/")
        self.model = model or settings.reranker_model
        self.api_key = settings.resolved_reranker_api_key if api_key is None else api_key


        raw_timeout = settings.reranker_timeout_seconds if timeout is None else timeout
        self.timeout = float(raw_timeout) if float(raw_timeout) > 0 else float(settings.reranker_timeout_seconds)

    @observe(name="llm.rerank")
    async def rerank(self, query: str, documents: list[str], *, top_n: int = 5) -> list[float | None]:
        """返回按原文顺序排列的 rerank 分数，缺失项为 None。"""
        if not documents:
            return []
        request: dict[str, Any] = {
            "model": self.model,
            "query": query,
            "documents": documents,
            "top_n": max(1, min(top_n, len(documents))),
        }
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        try:
            async with AsyncClient(timeout=self.timeout, verify=False) as client:
                response = await client.post(f"{self.base_url}/rerank", json=request, headers=headers)
                response.raise_for_status()
                payload = response.json()
            rows = payload.get("results")
            if not isinstance(rows, list):
                raise RerankerError("reranker 服务返回 results 必须是数组")
            scores: list[float | None] = [None] * len(documents)
            for row in rows:
                if not isinstance(row, dict) or not isinstance(row.get("index"), int):
                    raise RerankerError("reranker 服务返回索引无效")
                index = row["index"]
                score = row.get("score")
                if not isinstance(score, (int, float)) or not 0 <= index < len(documents):
                    raise RerankerError("reranker 服务返回分数无效")
                scores[index] = float(score)
            return scores
        except HTTPError as exc:
            raise RerankerError(f"reranker 服务请求失败: {exc}") from exc
