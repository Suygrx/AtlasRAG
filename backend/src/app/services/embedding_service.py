"""OpenAI 兼容 bge-m3 向量化服务。"""

from __future__ import annotations

import asyncio
from typing import Any

from httpx import AsyncClient, HTTPError

from app.core.config import get_settings
from app.core.observability import observe


class EmbeddingError(RuntimeError):
    """向量化服务返回不可用或不符合契约。"""





EMBED_BATCH_SIZE = 32


class EmbeddingService:
    """批量生成 chunk 向量；维度以服务返回为准。"""

    def __init__(self, *, base_url: str | None = None, model: str | None = None, api_key: str | None = None):
        settings = get_settings()
        self.base_url = (base_url or settings.embedding_base_url).rstrip("/")
        self.model = model or settings.embedding_model
        self.api_key = settings.resolved_embedding_api_key if api_key is None else api_key

    @observe(name="llm.embed")
    async def embed_documents(
        self,
        texts: list[str],
        *,
        timeout: float = 120,
        batch_size: int = EMBED_BATCH_SIZE,
    ) -> list[list[float]]:
        """返回与输入顺序一致的向量列表。

        为避免网关对单次请求的输入条数/体积限制（413 Payload Too Large），
        这里把输入拆分为多个批次再调用向量服务，并将结果按原顺序拼接。
        """
        if not texts:
            return []
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        vectors: list[list[float]] = []
        async with AsyncClient(timeout=timeout, verify=False) as client:
            for offset in range(0, len(texts), batch_size):
                batch = texts[offset : offset + batch_size]
                vectors.extend(await self._embed_batch(client, headers, batch))
        return vectors

    async def _embed_batch(
        self,
        client: AsyncClient,
        headers: dict[str, str],
        texts: list[str],
    ) -> list[list[float]]:
        """发送单个批次；遇到 413 时折半拆包重试。"""
        request: dict[str, Any] = {"model": self.model, "input": texts}
        try:
            response = await client.post(f"{self.base_url}/embeddings", json=request, headers=headers)
            if response.status_code == 413 and len(texts) > 1:
                mid = len(texts) // 2
                left = await self._embed_batch(client, headers, texts[:mid])
                right = await self._embed_batch(client, headers, texts[mid:])
                return left + right
            response.raise_for_status()
            payload = response.json()
        except HTTPError as exc:
            raise EmbeddingError(f"embedding 服务请求失败: {exc}") from exc
        return self._parse_vectors(payload, len(texts))

    @staticmethod
    def _parse_vectors(payload: dict[str, Any], expected: int) -> list[list[float]]:
        rows = payload.get("data")
        if not isinstance(rows, list) or len(rows) != expected:
            raise EmbeddingError("embedding 服务返回数量与输入不一致")
        vectors: list[list[float]] = []
        for row in rows:
            vector = row.get("embedding") if isinstance(row, dict) else None
            if not isinstance(vector, list) or not vector or not all(
                isinstance(value, (int, float)) for value in vector
            ):
                raise EmbeddingError("embedding 服务返回向量无效")
            vectors.append([float(value) for value in vector])
        if len({len(vector) for vector in vectors}) != 1:
            raise EmbeddingError("embedding 服务返回向量维度不一致")
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        """生成单条查询向量。"""
        return (await self.embed_documents([text]))[0]

    async def check_health(self) -> dict[str, Any]:
        """探测嵌入服务是否可用，供前端展示模型健康状态。"""
        try:
            vectors = await self.embed_documents(["health"], timeout=8)
            return {"available": True, "dimension": len(vectors[0]) if vectors else None, "error": None}
        except EmbeddingError as exc:
            return {"available": False, "dimension": None, "error": str(exc)}

    async def ensure_collection_size(self, collection_name: str, qdrant) -> int:
        """兼容部署侧维度配置，缺省为 bge-m3 的 1024。"""
        try:
            info = await asyncio.to_thread(qdrant.get_collection, collection_name)
            params = info.config.params.vectors
            size = int(params.size if hasattr(params, "size") else params["size"])
        except Exception:
            return 1024
        return size
