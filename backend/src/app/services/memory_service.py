"""跨会话长期记忆服务：LLM 抽取、PG 归并、Qdrant 向量化存取。

设计要点（沿用第一阶段质量门控思路）：
- 抽取出的记忆必须带 confidence/importance，低于阈值不写入；
- 写入与检索全部按 user_id 过滤，保证用户隔离；
- 工作记忆（tool_trace / quality_gates）不回流为长期记忆，只记稳定的用户偏好/事实。
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.agent.llm import MODULE_MEMORY, get_langchain_llm
from app.db.postgres import async_session
from app.db.qdrant import get_qdrant
from app.prompts.registry import PROMPT_REGISTRY
from app.prompts.services import MEMORY_EXTRACT
from app.repositories.memory import MemoryRepository
from app.services.embedding_service import EmbeddingService
from app.services.memory_core import MEMORY_POISON_PATTERNS, join_conversation

logger = logging.getLogger(__name__)


MEMORY_COLLECTION = "memory_embeddings"

MEMORY_VECTOR_SIZE = 1024

MEMORY_TOP_K = 5

MIN_CONFIDENCE = 0.6
MIN_IMPORTANCE = 0.3

MEMORY_RETRIEVE_CANDIDATES = 3

MEMORY_DECAY_HALF_LIFE_DAYS = 30.0

MEMORY_TTL_DAYS = 180.0

MEMORY_DEDUP_THRESHOLD = 0.92

MEMORY_PURGE_MIN_IMPORTANCE = 0.2







_MEMORY_POISON_PATTERNS: tuple[re.Pattern[str], ...] = MEMORY_POISON_PATTERNS

MEMORY_MAX_PREFERENCE_CHARS = 200
MEMORY_MAX_ENTITY_CHARS = 60


def _is_poisoned_memory(entity: str, preference: str) -> bool:
    """判定记忆条目是否含指令式投毒载荷；确定性代码层过滤。"""
    text = f"{entity}：{preference}"
    if len(preference) > MEMORY_MAX_PREFERENCE_CHARS or len(entity) > MEMORY_MAX_ENTITY_CHARS:
        return True
    return any(pattern.search(text) for pattern in _MEMORY_POISON_PATTERNS)


def _parse_json_array(raw: str) -> list[dict[str, Any]]:
    """稳健解析 LLM 输出的 JSON 数组，兼容 ```json 代码块。"""
    text = str(raw).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:

        start, end = text.find("["), text.rfind("]")
        if start == -1 or end == -1 or end <= start:
            return []
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return []
    if not isinstance(parsed, list):
        return []
    items: list[dict[str, Any]] = []
    for row in parsed:
        if not isinstance(row, dict):
            continue
        entity = str(row.get("entity") or "").strip()
        preference = str(row.get("preference") or "").strip()
        if not entity or not preference:
            continue
        items.append(
            {
                "entity": entity,
                "preference": preference,
                "memory_type": str(row.get("memory_type") or "semantic").strip(),
                "importance": _clamp_float(row.get("importance"), 0.5),
                "confidence": _clamp_float(row.get("confidence"), 0.7),
            }
        )
    return items


def _clamp_float(value: Any, default: float) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default


class MemoryService:
    def __init__(
        self,
        qdrant: QdrantClient | None = None,
        embedding_service: EmbeddingService | None = None,
    ):
        self.qdrant = qdrant or get_qdrant()
        self.embedding_service = embedding_service or EmbeddingService()

    async def ensure_memory_collection(self) -> None:
        """幂等创建长期记忆向量集合；维度以实际嵌入服务返回为准。"""
        if await asyncio.to_thread(self.qdrant.collection_exists, MEMORY_COLLECTION):
            return
        size = MEMORY_VECTOR_SIZE
        try:
            probe = await self.embedding_service.embed_query("维度探测")
            if probe:
                size = len(probe)
        except Exception as exc:
            logger.warning("记忆向量维度探测失败，使用缺省 %s: %s", MEMORY_VECTOR_SIZE, exc)
        await asyncio.to_thread(
            self.qdrant.create_collection,
            collection_name=MEMORY_COLLECTION,
            vectors_config=VectorParams(size=size, distance=Distance.COSINE),
        )

    async def _extract(self, turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """LLM 抽取对话中的稳定用户偏好/事实，返回归一化后的条目。"""
        if not turns:
            return []
        conversation = join_conversation(turns)
        try:
            llm = get_langchain_llm(temperature=0.0, module=MODULE_MEMORY)
            response = await llm.ainvoke(
                PROMPT_REGISTRY.render(MEMORY_EXTRACT.name, conversation=conversation)
            )
        except Exception as exc:
            logger.warning("长期记忆抽取失败: %s", exc)
            return []
        return _parse_json_array(response.content)

    async def _embed_text(self, text: str) -> list[float] | None:
        """安全嵌入：失败返回 None，不阻塞单条记忆的落库。"""
        try:
            return await self.embedding_service.embed_query(text)
        except Exception as exc:
            logger.warning("记忆向量化失败 text=%.20s...: %s", text, exc)
            return None

    async def _find_near_duplicate(
        self,
        user_id: str,
        vector: list[float],
    ) -> dict[str, Any] | None:
        """在既有记忆中找语义近重复：相似度高于阈值则返回命中项，用于合并去重。"""
        try:
            if not await asyncio.to_thread(self.qdrant.collection_exists, MEMORY_COLLECTION):
                return None
            qdrant_filter = Filter(
                must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))]
            )
            response = await asyncio.to_thread(
                self.qdrant.query_points,
                collection_name=MEMORY_COLLECTION,
                query=vector,
                query_filter=qdrant_filter,
                limit=1,
                with_payload=True,
            )
        except Exception as exc:
            logger.warning("记忆去重检索失败 uid=%s: %s", user_id, exc)
            return None
        if not response.points:
            return None
        point = response.points[0]
        score = float(getattr(point, "score", 0.0) or 0.0)
        if score < MEMORY_DEDUP_THRESHOLD:
            return None
        payload = point.payload or {}
        if not payload.get("entity") or not payload.get("preference"):
            return None
        return {
            "memory_id": payload.get("memory_id"),
            "entity": payload.get("entity"),
            "preference": payload.get("preference"),
            "vector_id": payload.get("vector_id"),
            "similarity": score,
        }

    async def _persist(
        self,
        user_id: str,
        session_id: str,
        items: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """PG 归并 + 语义近重复合并；返回待向量化记录清单（每条自带 vector 或 None）。

        - 命中近重复时复用既有 memory/vector_id，只更新偏好与置信/重要度；
        - 未命中则新建记忆并生成新 vector_id；
        - 嵌入失败时仍落库（vector=None），后续由检索侧降级处理。
        """
        records: list[dict[str, Any]] = []
        async with async_session() as db:
            repo = MemoryRepository(db)
            for item in items:
                if item["confidence"] < MIN_CONFIDENCE or item["importance"] < MIN_IMPORTANCE:
                    continue
                if _is_poisoned_memory(item["entity"], item["preference"]):


                    logger.warning(
                        "记忆投毒过滤：拒收疑似指令式条目 entity=%.20s preference=%.30s...",
                        item["entity"],
                        item["preference"],
                    )
                    continue
                text = f"{item['entity']}：{item['preference']}"
                vector = await self._embed_text(text)
                new_vector_id = str(uuid.uuid4())
                entity = item["entity"]
                vector_id = new_vector_id
                if vector is not None:
                    dup = await self._find_near_duplicate(user_id, vector)
                    if dup is not None:
                        entity = str(dup.get("entity") or item["entity"])
                        vector_id = str(dup.get("vector_id") or new_vector_id)
                row = await repo.upsert_memory(
                    user_id=user_id,
                    session_id=session_id,
                    entity=entity,
                    preference=item["preference"],
                    memory_type=item.get("memory_type", "semantic"),
                    importance=item["importance"],
                    confidence=item["confidence"],
                    vector_id=vector_id,
                )

                records.append(
                    {
                        "memory_id": row.memory_id,
                        "entity": row.entity,
                        "preference": row.preference,
                        "vector_id": row.vector_id,
                        "vector": vector,
                    }
                )
            await db.commit()
        return records


    async def _user_prefs(self, user_id: str) -> dict[str, bool]:
        """读取记忆开关；无记录时默认全部开启，读取失败时默认开启（不阻塞主链路）。"""
        defaults: dict[str, bool] = {
            "memory_enabled": True,
            "store_preferences": True,
            "inject_memories": True,
        }
        if not user_id:
            return defaults
        try:
            async with async_session() as db:
                repo = MemoryRepository(db)
                row = await repo.get_user_memory_prefs(user_id)
            if row is not None:
                return {
                    "memory_enabled": bool(row.memory_enabled),
                    "store_preferences": bool(row.store_preferences),
                    "inject_memories": bool(row.inject_memories),
                }
        except Exception as exc:
            logger.warning("读取记忆偏好失败 uid=%s: %s", user_id, exc)
        return defaults

    async def store_memories(
        self,
        user_id: str,
        session_id: str,
        turns: list[dict[str, Any]],
    ) -> int:
        """抽取并落库用户长期记忆，返回新增/更新的条数（不写入的条数不计）。"""
        if not user_id:
            return 0
        prefs = await self._user_prefs(user_id)
        if not prefs.get("memory_enabled") or not prefs.get("store_preferences"):
            return 0
        try:
            await self.ensure_memory_collection()
        except Exception as exc:
            logger.warning("长期记忆集合不可用 uid=%s: %s", user_id, exc)
            return 0

        items = await self._extract(turns)
        if not items:
            return 0
        records = await self._persist(user_id, session_id, items)
        if not records:
            return 0



        points = [
            PointStruct(
                id=r["vector_id"],
                vector=r["vector"],
                payload={
                    "user_id": user_id,
                    "memory_id": r["memory_id"],
                    "entity": r["entity"],
                    "preference": r["preference"],
                    "vector_id": r["vector_id"],
                },
            )
            for r in records
            if r.get("vector") is not None
        ]
        if points:
            try:
                await asyncio.to_thread(
                    self.qdrant.upsert,
                    collection_name=MEMORY_COLLECTION,
                    points=points,
                    wait=True,
                )
            except Exception as exc:

                logger.warning("长期记忆向量写入失败 uid=%s: %s", user_id, exc)
        return len(records)

    async def retrieve_memories(
        self,
        user_id: str,
        query: str,
        top_k: int = MEMORY_TOP_K,
    ) -> list[str]:
        """按查询向量召回该用户记忆，并按「相似度 x 时间衰减 x 重要度」加权重排。

        策略：
        - 先取 top_k*N 候选（N=MEMORY_RETRIEVE_CANDIDATES）；
        - 结合 PG 侧 last_active_at（衰减）与 importance（重要度）计算有效分数；
        - 命中记忆后记录访问，刷新 last_active_at 并累加 access_count（激活强化/遗忘衰减）。
        """
        if not user_id or not query:
            return []
        prefs = await self._user_prefs(user_id)
        if not prefs.get("memory_enabled") or not prefs.get("inject_memories"):
            return []
        try:
            await self.ensure_memory_collection()
            vector = await self.embedding_service.embed_query(query)
            qdrant_filter = Filter(
                must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))]
            )
            response = await asyncio.to_thread(
                self.qdrant.query_points,
                collection_name=MEMORY_COLLECTION,
                query=vector,
                query_filter=qdrant_filter,
                limit=top_k * MEMORY_RETRIEVE_CANDIDATES,
                with_payload=True,
            )
        except Exception as exc:
            logger.warning("长期记忆检索失败 uid=%s: %s", user_id, exc)
            return []

        candidates: list[dict[str, Any]] = []
        for point in response.points:
            payload = point.payload or {}
            entity = str(payload.get("entity") or "").strip()
            preference = str(payload.get("preference") or "").strip()
            memory_id = str(payload.get("memory_id") or "").strip()
            if entity and preference and memory_id:
                candidates.append(
                    {
                        "memory_id": memory_id,
                        "entity": entity,
                        "preference": preference,
                        "similarity": float(getattr(point, "score", 0.0) or 0.0),
                    }
                )
        if not candidates:
            return []


        row_map: dict[str, Any] = {}
        async with async_session() as db:
            repo = MemoryRepository(db)
            rows = await repo.get_memories_by_ids(user_id, [c["memory_id"] for c in candidates])
            row_map = {r.memory_id: r for r in rows}

        now = datetime.now(timezone.utc)
        scored: list[dict[str, Any]] = []
        for cand in candidates:
            row = row_map.get(cand["memory_id"])
            if row is None:
                continue
            last_active = row.last_active_at
            if last_active is not None:

                if last_active.tzinfo is None:
                    last_active = last_active.replace(tzinfo=timezone.utc)
                days_ago = max(0.0, (now - last_active).total_seconds() / 86400.0)
            else:
                days_ago = 0.0
            recency = 0.5 ** (days_ago / MEMORY_DECAY_HALF_LIFE_DAYS)
            importance_bonus = 0.5 + 0.5 * float(row.importance or 0.5)
            cand["effective_score"] = cand["similarity"] * recency * importance_bonus
            scored.append(cand)

        scored.sort(key=lambda c: c["effective_score"], reverse=True)
        top = scored[:top_k]


        if top:
            entities = [c["entity"] for c in top]
            async with async_session() as db:
                repo = MemoryRepository(db)
                await repo.touch_memories(user_id, entities)
                await db.commit()

        return [f"{c['entity']}：{c['preference']}" for c in top]

    async def delete_memory(self, user_id: str, entity: str) -> None:
        """删除一条记忆：PG 行 + Qdrant 向量点。"""
        async with async_session() as db:
            repo = MemoryRepository(db)
            row = await repo.delete_memory(user_id, entity)
            await db.commit()
        if row is not None and row.vector_id:
            await self._delete_points([row.vector_id])

    async def delete_by_user(self, user_id: str) -> None:
        """删除某用户全部记忆：PG 行 + Qdrant 向量点。"""
        async with async_session() as db:
            repo = MemoryRepository(db)
            rows = await repo.delete_memories_by_user(user_id)
            await db.commit()
        vector_ids = [r.vector_id for r in rows if r.vector_id]
        await self._delete_points(vector_ids)

    async def _delete_points(self, vector_ids: list[str]) -> None:
        if not vector_ids:
            return
        try:
            if await asyncio.to_thread(self.qdrant.collection_exists, MEMORY_COLLECTION):
                for vector_id in vector_ids:
                    qfilter = Filter(
                        must=[FieldCondition(key="vector_id", match=MatchValue(value=vector_id))]
                    )
                    await asyncio.to_thread(
                        self.qdrant.delete,
                        collection_name=MEMORY_COLLECTION,
                        points_selector=qfilter,
                    )
        except Exception as exc:
            logger.warning("长期记忆向量清理失败: %s", exc)

    async def purge_stale_memories(
        self,
        user_id: str | None = None,
        ttl_days: float = MEMORY_TTL_DAYS,
    ) -> int:
        """回收过期/长期未激活记忆：显式过期 或 低重要度且超过 TTL 未活跃。

        - 显式过期的（expires_at < now）无条件清理；
        - 低重要度（importance < MEMORY_PURGE_MIN_IMPORTANCE）且超过 TTL 未活跃的清理；
        - PG 行与 Qdrant 向量一并删除；传 user_id 时只回收该用户（权限隔离）。
        """
        cutoff = datetime.now(timezone.utc) - timedelta(days=ttl_days)
        async with async_session() as db:
            repo = MemoryRepository(db)
            rows = await repo.list_stale_memories(user_id=user_id, cutoff=cutoff)
        return await self._purge_rows(rows, ttl_days)

    async def _purge_rows(
        self,
        candidates: list[Any],
        ttl_days: float = MEMORY_TTL_DAYS,
    ) -> int:
        """按清理规则过滤候选并删除，返回删除条数。"""
        now = datetime.now(timezone.utc)
        stale: list[Any] = []
        for row in candidates:
            last_active = row.last_active_at
            if last_active is not None and last_active.tzinfo is None:
                last_active = last_active.replace(tzinfo=timezone.utc)
            expired = row.expires_at is not None and row.expires_at < now
            dormant = (
                last_active is not None
                and (now - last_active).total_seconds() > ttl_days * 86400.0
                and float(row.importance or 0.0) < MEMORY_PURGE_MIN_IMPORTANCE
            )
            if expired or dormant:
                stale.append(row)
        if not stale:
            return 0
        async with async_session() as db:
            repo = MemoryRepository(db)
            rows = await repo.delete_memories_by_memory_ids(
                [r.memory_id for r in stale]
            )
            await db.commit()
        vector_ids = [r.vector_id for r in rows if r.vector_id]
        await self._delete_points(vector_ids)
        return len(rows)

    async def list_memories(self, user_id: str, limit: int = 50) -> list[dict[str, Any]]:
        """返回用户记忆的 PG 权威记录（含向量 id 与元数据）。"""
        async with async_session() as db:
            repo = MemoryRepository(db)
            rows = await repo.list_memories_by_user(user_id, limit)
        return [
            {
                "memory_id": r.memory_id,
                "entity": r.entity,
                "preference": r.preference,
                "memory_type": r.memory_type,
                "importance": r.importance,
                "confidence": r.confidence,
                "last_active_at": str(r.last_active_at) if r.last_active_at else None,
                "access_count": r.access_count,
                "expires_at": str(r.expires_at) if r.expires_at else None,
            }
            for r in rows
        ]


    async def update_user_preferences(
        self,
        user_id: str,
        memory_enabled: bool | None = None,
        store_preferences: bool | None = None,
        inject_memories: bool | None = None,
    ) -> dict[str, bool]:
        """更新用户记忆偏好并返回最新的完整开关状态。"""
        async with async_session() as db:
            repo = MemoryRepository(db)
            row = await repo.upsert_user_memory_prefs(
                user_id,
                memory_enabled=memory_enabled,
                store_preferences=store_preferences,
                inject_memories=inject_memories,
            )
            await db.commit()
        return {
            "memory_enabled": bool(row.memory_enabled),
            "store_preferences": bool(row.store_preferences),
            "inject_memories": bool(row.inject_memories),
        }


    async def get_user_preferences(self, user_id: str) -> dict[str, bool]:
        """读取用户记忆偏好；无记录或读取失败时返回全部开启的缺省值。"""
        return await self._user_prefs(user_id)
    async def get_user_memory_overview(
        self,
        user_id: str,
        limit: int = 50,
    ) -> dict[str, Any]:
        """返回当前用户记忆偏好与记忆列表（供前端设置页展示/审计）。"""
        prefs = await self._user_prefs(user_id)
        memories = await self.list_memories(user_id, limit=limit)
        return {"preferences": prefs, "memories": memories}
