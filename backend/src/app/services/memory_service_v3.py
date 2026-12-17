"""长期记忆 v3 服务：LangGraph `MemoryStore` 底座上的写入链与检索链（方案 B 阶段 3）。

设计文档：`docs/记忆系统-方案B-LangGraph-BaseStore全量迁移方案.md`。

**与 v2 的关系（刻意组合而非继承）**：
- 抽取（LLM）、静态判定（`decide_item`）、用户偏好读取直接**复用 `MemoryServiceV2`**
  ——这些是「记忆体系规则不变」（用户定案）的部分，双份实现必然漂移；
- 差异只在**持久化底座**：PG `memory_entries` 表 → `MemoryStore`（官方 Store 表 +
  Qdrant），以及检索链的候选获取方式（Store 契约替代裸 Qdrant 查询）。

**namespace 约定（D3）**：`("memories", <user_id>, <memory_type>)`，key=memory_id。
value 负载：content/title/importance/confidence/recurrence/occurred_at/
first_seen/last_seen/source/retire_reason。

fail-open 口径与 v2 等价：嵌入失败落 value、检索降级，任何写入失败不阻塞聊天。
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from app.core.config import get_settings
from app.services.memory_core import (
    allocate_quota,
    apply_procedural_gate,
    days_between,
    effective_score,
    route_memory_types,
    scoring_reference_time,
)
from app.services.memory_service_v2 import (
    MEMORY_TYPES,
    MEMORY_V2_DEDUP_THRESHOLD,
    MemoryServiceV2,
)

logger = logging.getLogger(__name__)


_CANDIDATE_MULTIPLIER = 3


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: Any) -> str | None:
    try:
        return value.isoformat()
    except AttributeError:
        return None


class MemoryServiceV3:
    """v3 记忆服务：抽取/判定复用 v2，持久化走 `MemoryStore(BaseStore)`。"""

    def __init__(
        self,
        store: Any | None = None,
        v2: MemoryServiceV2 | None = None,
    ):
        self.store = store
        self.v2 = v2 or MemoryServiceV2()

    def _get_store(self) -> Any:
        if self.store is None:
            from app.services.memory_store import MemoryStore

            self.store = MemoryStore()
        return self.store



    def _procedural_min_recurrence(self) -> int:
        return self.v2._procedural_min_recurrence()

    def _type_quotas(self) -> dict[str, int]:
        return self.v2._type_quotas()

    def _half_life_table(self) -> dict[str, float]:
        return self.v2._half_life_table()

    @staticmethod
    def format_record(record: dict[str, Any]) -> str:
        """注入格式化：与 v2 同一口径（复用其静态实现，避免格式漂移）。"""
        return MemoryServiceV2.format_record(record)



    async def store_memories(
        self,
        user_id: str,
        session_id: str,
        turns: list[dict[str, Any]],
        anchor: datetime | None = None,
    ) -> int:
        """抽取并落 Store，返回写入（新建 + 归并）条数。fail-open：失败返回 0。"""
        if not user_id:
            return 0
        prefs = await self.v2._user_prefs(user_id)
        if not prefs.get("memory_enabled") or not prefs.get("store_preferences"):
            return 0
        items = await self.v2._extract(turns)
        if not items:
            logger.info(
                "v3 记忆抽取 0 条候选 uid=%s session=%s turns=%d", user_id, session_id, len(turns)
            )
            return 0
        anchor = anchor or _now()
        stored = 0
        for item in items:
            try:
                if await self._store_one(user_id, session_id, item, anchor):
                    stored += 1
            except Exception as exc:
                logger.warning("v3 记忆写入失败 uid=%s title=%.20s: %s", user_id, item.get("title"), exc)
        return stored

    async def _store_one(
        self,
        user_id: str,
        session_id: str,
        item: dict[str, Any],
        anchor: datetime,
    ) -> bool:
        """单条：静态判定 → 近邻归并判定 → 新建/归并 → Store 落库。"""
        decided, reason = self.v2.decide_item(item, anchor)
        if decided is None:
            logger.info("v3 记忆拒收 reason=%s title=%.20s", reason, item.get("title"))
            return False
        store = self._get_store()



        near = None
        if decided["content"].strip():
            hits = await store.asearch(
                ("memories", user_id), query=decided["content"], limit=1
            )
            if hits and float(hits[0].score or 0.0) >= MEMORY_V2_DEDUP_THRESHOLD:
                near = hits[0]

        if near is not None:
            return await self._merge_one(store, user_id, session_id, near, decided)
        return await self._create_one(store, user_id, session_id, decided)

    async def _create_one(
        self,
        store: Any,
        user_id: str,
        session_id: str,
        decided: dict[str, Any],
    ) -> bool:
        now = _now()
        recurrence = 2 if decided["seen_before"] else 1
        memory_type = apply_procedural_gate(
            decided["memory_type"], recurrence, self._procedural_min_recurrence()
        )
        memory_id = str(uuid.uuid4())
        await store.aput(
            ("memories", user_id, memory_type),
            memory_id,
            {
                "title": decided["title"],
                "content": decided["content"],
                "details": decided["details"],
                "occurred_at": _iso(decided["occurred_at"]),
                "importance": decided["importance"],
                "confidence": decided["confidence"],
                "recurrence": recurrence,
                "first_seen": _iso(now),
                "last_seen": _iso(now),
                "source": f"extract_v3:{session_id or 'na'}",
                "retire_reason": None,
            },
        )
        return True

    async def _merge_one(
        self,
        store: Any,
        user_id: str,
        session_id: str,
        near: Any,
        decided: dict[str, Any],
    ) -> bool:
        """归并进既有条目：复现次数 +1、内容/时间更新、程序记忆防降级（与 v2 同规则）。"""
        existing = await store.aget(tuple(near.namespace), near.key)
        if existing is None:
            return await self._create_one(store, user_id, session_id, decided)
        value = dict(existing.value or {})
        merged_recurrence = int(value.get("recurrence") or 1) + 1
        proposed = decided["memory_type"]

        if value.get("memory_type") == "procedural" and proposed != "semantic":
            proposed = "procedural"
        memory_type = apply_procedural_gate(
            proposed, merged_recurrence, self._procedural_min_recurrence()
        )
        now = _now()
        value.update(
            {
                "title": decided["title"],
                "content": decided["content"],
                "details": decided["details"],
                "occurred_at": _iso(decided["occurred_at"]) or value.get("occurred_at"),
                "importance": decided["importance"],
                "confidence": decided["confidence"],
                "recurrence": merged_recurrence,
                "last_seen": _iso(now),
                "source": f"extract_v3:{session_id or 'na'}",
            }
        )

        old_type = str(existing.namespace[-1]) if len(existing.namespace) >= 3 else ""
        if old_type != memory_type:
            await store.adelete(tuple(existing.namespace), existing.key)
        await store.aput(("memories", user_id, memory_type), existing.key, value)
        return True



    async def retrieve_memories(self, user_id: str, query: str, top_k: int | None = None) -> list[str]:
        records = await self.retrieve_memory_records(user_id, query, top_k=top_k)
        return [self.format_record(r) for r in records]

    async def retrieve_memory_records(
        self,
        user_id: str,
        query: str,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """召回 → 打分 → 激活三段式（与 v2 同构；候选获取改走 Store 契约）。"""
        if not user_id or not query:
            return []
        prefs = await self.v2._user_prefs(user_id)
        if not prefs.get("memory_enabled") or not prefs.get("inject_memories"):
            return []
        total = int(
            top_k
            if top_k is not None
            else getattr(get_settings(), "memory_v2_top_k", 5) or 5
        )
        if total <= 0:
            return []
        store = self._get_store()

        quotas = self._type_quotas()
        routing_enabled = bool(getattr(get_settings(), "memory_v2_routing_enabled", False))
        routed = route_memory_types(query, routing_enabled)
        hits = await self._query_by_types(store, user_id, query, routed, quotas)


        narrowed = set(routed) != set(MEMORY_TYPES)
        cue_gap = narrowed and any(not hits.get(t) for t in routed if t != "semantic")
        if (not any(hits.values())) or cue_gap:
            if narrowed:
                logger.info("v3 类型路由零召回，回落全类型 uid=%s", user_id)
                routed = MEMORY_TYPES
                hits = await self._query_by_types(store, user_id, query, routed, quotas)

        available = {t: len(hits.get(t) or []) for t in routed}
        allocation = allocate_quota(routed, available, total, quotas)
        if not allocation:
            return []

        selected: list[dict[str, Any]] = []
        touch_plan: list[tuple[tuple[str, ...], str]] = []
        for mtype, quota in allocation.items():
            namespace = ("memories", user_id, mtype)
            for cand in (hits.get(mtype) or [])[:quota]:
                cand = dict(cand)
                cand["memory_type"] = mtype
                cand["namespace"] = namespace
                selected.append(cand)
                touch_plan.append((namespace, cand["memory_id"]))
        if not selected:
            return []

        now = _now()
        half_life = self._half_life_table()
        records: list[dict[str, Any]] = []
        for cand in selected:
            value = cand["value"] or {}
            if value.get("retire_reason"):
                continue
            importance = float(value.get("importance") or 0.5)
            occurred_at = _parse_iso(value.get("occurred_at"))
            last_seen = _parse_iso(value.get("last_seen"))
            reference = scoring_reference_time(occurred_at, last_seen)
            days_ago = days_between(reference, now)
            memory_type = cand["memory_type"]
            score = effective_score(cand["similarity"], days_ago, memory_type, importance, half_life)
            records.append(
                {
                    "memory_id": cand["memory_id"],
                    "memory_type": memory_type,
                    "title": str(value.get("title") or ""),
                    "content": str(value.get("content") or ""),
                    "importance": importance,
                    "similarity": float(cand["similarity"]),
                    "days_ago": days_ago,
                    "effective_score": score,
                    "occurred_at": occurred_at,
                }
            )
        records.sort(key=lambda r: r["effective_score"], reverse=True)
        records = records[:total]

        if records:
            await self._touch(store, user_id, touch_plan)
        return records

    async def _query_by_types(
        self,
        store: Any,
        user_id: str,
        query: str,
        types: tuple[str, ...] | list[str],
        quotas: dict[str, int],
    ) -> dict[str, list[dict[str, Any]]]:
        """按类型前缀逐个语义检索，每类取配额×倍数候选（单类型失败记空，不抛错）。"""
        result: dict[str, list[dict[str, Any]]] = {}
        for mtype in types:
            limit = max(1, int(quotas.get(mtype, 1) or 1)) * _CANDIDATE_MULTIPLIER
            result[mtype] = await self._query_one_type(store, user_id, query, mtype, limit)
        return result

    async def _query_one_type(
        self, store: Any, user_id: str, query: str, memory_type: str, limit: int
    ) -> list[dict[str, Any]]:
        """单类型检索：namespace 第三段即类型（D3），Store 内部已做 PG 回查。"""
        try:
            items = await store.asearch(("memories", user_id, memory_type), query=query, limit=limit)
        except Exception as exc:
            logger.warning("v3 记忆类型检索失败 uid=%s type=%s: %s", user_id, memory_type, exc)
            return []
        out: list[dict[str, Any]] = []
        for item in items:
            if item.score is None:
                continue
            out.append(
                {
                    "memory_id": item.key,
                    "similarity": float(item.score),
                    "value": dict(item.value or {}),
                }
            )
        return out

    async def _touch(
        self, store: Any, user_id: str, touch_plan: list[tuple[tuple[str, ...], str]]
    ) -> None:
        """激活回写 last_seen（串行读改写；失败只告警）。"""
        now_iso = _iso(_now())
        for namespace, memory_id in touch_plan:
            try:
                item = await store.aget(namespace, memory_id)
                if item is None:
                    continue
                value = dict(item.value or {})
                value["last_seen"] = now_iso
                value["access_count"] = int(value.get("access_count") or 0) + 1
                await store.aput(namespace, memory_id, value)
            except Exception as exc:
                logger.warning("v3 记忆 touch 失败 uid=%s mid=%s: %s", user_id, memory_id, exc)



    async def list_entries(self, user_id: str, limit: int = 50) -> list[dict[str, Any]]:
        """设置页记忆列表：遍历用户全部类型 namespace，过滤已退休条目。"""
        if not user_id:
            return []
        store = self._get_store()
        try:
            namespaces = await store.alist_namespaces(prefix=("memories", user_id))
        except Exception as exc:
            logger.warning("v3 记忆列表读取失败 uid=%s: %s", user_id, exc)
            return []
        out: list[dict[str, Any]] = []
        for ns in namespaces:
            try:
                items = await store.asearch(ns, limit=limit)
            except Exception as exc:
                logger.warning("v3 记忆列表读取失败 ns=%s: %s", ns, exc)
                continue
            for item in items:
                value = dict(item.value or {})
                if value.get("retire_reason"):
                    continue
                out.append(self._entry_to_view(item.key, ns[-1] if len(ns) >= 3 else "semantic", value))
        out.sort(key=lambda v: v["last_active_at"] or "", reverse=True)
        return out[:limit]

    @staticmethod
    def _entry_to_view(memory_id: str, memory_type: str, value: dict[str, Any]) -> dict[str, Any]:
        """条目 → 设置页展示结构（字段名与 v2 `_entry_to_view` 对齐，前端零改动）。"""
        from app.services.memory_service_v2 import type_label

        normalized = memory_type if memory_type in ("semantic", "episodic", "procedural") else "semantic"
        return {
            "memory_id": memory_id,
            "memory_type": normalized,
            "type_label": type_label(normalized),
            "title": str(value.get("title") or ""),
            "content": str(value.get("content") or ""),
            "details": value.get("details") or {},
            "importance": float(value.get("importance") or 0.5),
            "confidence": float(value.get("confidence") or 0.7),
            "recurrence_count": int(value.get("recurrence") or 1),
            "access_count": int(value.get("access_count") or 0),
            "occurred_at": value.get("occurred_at"),
            "last_active_at": value.get("last_seen"),
            "expires_at": None,
        }

    async def get_user_memory_overview(self, user_id: str, limit: int = 50) -> dict[str, Any]:
        """记忆偏好 + 记忆列表；`memory_schema="v3"` 供前端显式判别数据源。"""
        prefs = await self.v2._user_prefs(user_id)
        memories = await self.list_entries(user_id, limit=limit)
        return {
            "preferences": prefs,
            "memories": memories,
            "memory_schema": "v3",
        }

    async def delete_memory(self, user_id: str, memory_id: str) -> bool:
        """删除一条记忆：定位 namespace（类型可能在归并中迁移过）后物理删除（含向量清理）。"""
        if not user_id or not memory_id:
            return False
        store = self._get_store()
        try:
            namespaces = await store.alist_namespaces(prefix=("memories", user_id))
        except Exception as exc:
            logger.warning("v3 记忆删除失败（列举 ns）uid=%s: %s", user_id, exc)
            return False
        for ns in namespaces:
            item = await store.aget(ns, memory_id)
            if item is not None:
                await store.adelete(ns, memory_id)
                return True
        return False

    async def delete_by_user(self, user_id: str) -> int:
        """清空某用户全部记忆，返回删除条数（Store 的 delete 会连带清向量）。"""
        if not user_id:
            return 0
        store = self._get_store()
        try:
            namespaces = await store.alist_namespaces(prefix=("memories", user_id))
        except Exception as exc:
            logger.warning("v3 记忆清空失败（列举 ns）uid=%s: %s", user_id, exc)
            return 0
        deleted = 0
        for ns in namespaces:
            try:
                items = await store.asearch(ns, limit=10000)
            except Exception as exc:
                logger.warning("v3 记忆清空失败 ns=%s: %s", ns, exc)
                continue
            for item in items:
                await store.adelete(ns, item.key)
                deleted += 1
        return deleted

    async def review_memories(self, user_id: str, dry_run: bool | None = None) -> dict[str, Any]:
        """v3 健康审查：本期不实现（v3 无 expires_at/stale 状态机，休眠回收由
        `chat_thread`/记忆生命周期任务按 last_seen 处理）。显式返回 skipped 不静默。"""
        return {"skipped": "v3_no_review"}


def _parse_iso(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


__all__ = ["MemoryServiceV3"]
