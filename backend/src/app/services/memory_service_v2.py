"""长期记忆 v2 服务：类型化抽取 → 归一化 / 时间锚定 / 准入门槛 → 去重 → PG + Qdrant 落库。

设计文档：`docs/memory-v2-rebuild-plan-20261006.md`（阶段 2：写入链路 + 向量集合）。

与旧 `MemoryService` 的关系：**并行存在**，本模块只服务 `memory_v2_mode != off` 的链路。
两处刻意的边界：

1. **继承来的东西不重写**：用户记忆开关（`user_memory_preferences`）的形状本来就正确，
   本模块直接复用 `MemoryRepository` 的偏好读取；旧仓储里与三元组相关的部分与本模块无关，
   待旧链路停用后一并删除。
2. **写入与检索分开落地**：写入链路（阶段 2）与检索链路（阶段 3）在同一模块里各成一段，
   是为了让每段都能独立验证——写入的正确性不该被检索的复杂度掩盖，反之亦然。

判定逻辑全部落在 `services/memory_core.py` 的纯函数里，本模块只负责编排与 IO：
这样「为什么这条被拒 / 被降级 / 被合并」都有唯一可追的地方。
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid

from datetime import datetime, timedelta, timezone
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from app.agent.llm import MODULE_MEMORY, get_langchain_llm
from app.core.config import get_settings
from app.db.postgres import async_session
from app.db.qdrant import get_qdrant
from app.prompts.registry import PROMPT_REGISTRY
from app.prompts.services import MEMORY_EXTRACT_V2, MEMORY_HEALTH_REVIEW
from app.repositories.memory import MemoryRepository
from app.repositories.memory_entries import MemoryEntryRepository
from app.services.embedding_service import EmbeddingService
from app.services.memory_core import (
    MEMORY_TYPES,
    allocate_quota,
    apply_procedural_gate,
    classify_by_rules,
    days_between,
    effective_score,
    is_known_memory_type,
    is_oversized,
    is_poisoned_text,
    join_conversation,
    normalize_memory_type,
    parse_extract_payload,
    parse_health_payload,
    parse_type_triplet,
    resolve_event_time,
    route_memory_types,
    scoring_reference_time,
)

logger = logging.getLogger(__name__)


MEMORY_V2_VECTOR_SIZE = 1024


MIN_CONFIDENCE = 0.6
MIN_IMPORTANCE = 0.3

MEMORY_V2_DEDUP_THRESHOLD = 0.92

MEMORY_V2_TTL_DAYS = 180.0




_PAYLOAD_INDEX_FIELDS: tuple[str, ...] = ("user_id", "memory_type")


MEMORY_V2_RETRIEVE_CANDIDATES = 3

MEMORY_V2_TOP_K = 5

MEMORY_V2_HALF_LIFE_DEFAULTS: tuple[float, float, float] = (180.0, 30.0, 90.0)

MEMORY_V2_QUOTA_DEFAULTS: tuple[float, float, float] = (3.0, 1.0, 1.0)


TYPE_LABELS: dict[str, str] = {"semantic": "事实", "episodic": "经历", "procedural": "流程"}



MEMORY_V2_CONFLICT_THRESHOLD = 0.86

MEMORY_V2_PURGE_MIN_IMPORTANCE = 0.2

MEMORY_V2_HEALTH_SCAN_LIMIT = 200


def type_label(memory_type: Any) -> str:
    """类型 → 中文标签；非法值按语义记忆处理（与「非法类型等价于 semantic」一致）。"""
    return TYPE_LABELS.get(normalize_memory_type(memory_type), TYPE_LABELS["semantic"])


def _iso(value: Any) -> str | None:
    """把可能为 SQL 表达式 / None 的时间字段安全转成 ISO 串。"""
    if value is None:
        return None
    try:
        return value.isoformat()
    except AttributeError:
        return None


class MemoryServiceV2:
    def __init__(
        self,
        qdrant: QdrantClient | None = None,
        embedding_service: EmbeddingService | None = None,
    ):
        self.qdrant = qdrant or get_qdrant()
        self.embedding_service = embedding_service or EmbeddingService()



    @property
    def collection_name(self) -> str:
        name = getattr(get_settings(), "memory_v2_collection", "memory_embeddings_v2")
        return str(name or "memory_embeddings_v2")

    def _procedural_min_recurrence(self) -> int:
        value = getattr(get_settings(), "memory_v2_procedural_min_recurrence", 2)
        try:
            return max(1, int(value))
        except (TypeError, ValueError):
            return 2



    async def ensure_collection(self) -> None:
        """幂等准备 v2 向量集合与 payload 索引。

        索引单独成一个步骤而不是「建集合时顺手建」：集合可能早于本代码存在
        （或由旧版本创建），那种情况下也必须把缺失的索引补上。
        """
        name = self.collection_name
        if not await asyncio.to_thread(self.qdrant.collection_exists, name):
            size = MEMORY_V2_VECTOR_SIZE
            try:
                probe = await self.embedding_service.embed_query("维度探测")
                if probe:
                    size = len(probe)
            except Exception as exc:
                logger.warning("v2 记忆向量维度探测失败，使用缺省 %s: %s", MEMORY_V2_VECTOR_SIZE, exc)
            await asyncio.to_thread(
                self.qdrant.create_collection,
                collection_name=name,
                vectors_config=VectorParams(size=size, distance=Distance.COSINE),
            )
        await self.ensure_payload_indexes()

    async def ensure_payload_indexes(self) -> None:
        """幂等创建 payload 索引；已存在时静默通过，其他失败只告警不抛出。"""
        for field in _PAYLOAD_INDEX_FIELDS:
            try:
                await asyncio.to_thread(
                    self.qdrant.create_payload_index,
                    collection_name=self.collection_name,
                    field_name=field,
                    field_schema=PayloadSchemaType.KEYWORD,
                )
            except Exception as exc:
                message = str(exc).lower()
                if "already exists" in message or "exists" in message:
                    continue


                logger.warning("v2 记忆 payload 索引创建失败 field=%s: %s", field, exc)



    async def store_memories(
        self,
        user_id: str,
        session_id: str,
        turns: list[dict[str, Any]],
        anchor: datetime | None = None,
    ) -> int:
        """抽取并落库类型化记忆，返回写入（新建 + 归并）条数。

        `anchor` 是**会话时间锚点**（相对时间换算的基准）；不传则取当前时间。
        抽取/嵌入/向量写入任一环节失败都不阻塞聊天主链路（fail-open），
        但每一次降级都必须留日志——静默失败会让「记忆为什么没生效」无从追起。
        """
        if not user_id:
            return 0
        prefs = await self._user_prefs(user_id)
        if not prefs.get("memory_enabled") or not prefs.get("store_preferences"):
            return 0
        try:
            await self.ensure_collection()
        except Exception as exc:
            logger.warning("v2 记忆集合不可用 uid=%s: %s", user_id, exc)
            return 0

        items = await self._extract(turns)
        if not items:


            logger.info(
                "v2 记忆抽取 0 条候选 uid=%s session=%s turns=%d（对话无可记条目或 LLM 输出不可解析）",
                user_id, session_id, len(turns),
            )
            return 0
        records = await self._persist(user_id, session_id, items, anchor or datetime.now(timezone.utc))
        if not records:
            return 0
        await self._upsert_vectors(user_id, records)
        return len(records)

    async def _user_prefs(self, user_id: str) -> dict[str, bool]:
        """读取用户记忆开关；无记录默认全开，读取失败默认全开（不阻塞主链路）。

        用户偏好表是**继承**对象（形状本来就对），故直接复用旧仓储的读取方法。
        """
        defaults = {"memory_enabled": True, "store_preferences": True, "inject_memories": True}
        if not user_id:
            return defaults
        try:
            async with async_session() as db:
                row = await MemoryRepository(db).get_user_memory_prefs(user_id)
            if row is not None:
                return {
                    "memory_enabled": bool(row.memory_enabled),
                    "store_preferences": bool(row.store_preferences),
                    "inject_memories": bool(row.inject_memories),
                }
        except Exception as exc:
            logger.warning("v2 读取记忆偏好失败 uid=%s: %s", user_id, exc)
        return defaults

    async def _extract(self, turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """LLM 抽取类型化记忆条目；失败返回空列表（不抛出）。"""
        if not turns:
            return []
        conversation = join_conversation(turns)
        try:
            llm = get_langchain_llm(temperature=0.0, module=MODULE_MEMORY)
            response = await llm.ainvoke(
                PROMPT_REGISTRY.render(MEMORY_EXTRACT_V2.name, conversation=conversation)
            )
        except Exception as exc:
            logger.warning("v2 长期记忆抽取失败: %s", exc)
            return []
        raw = str(getattr(response, "content", "") or "")
        items = parse_extract_payload(raw)
        if not items and raw.strip():

            logger.info("v2 记忆抽取输出不可解析为条目 raw_len=%d head=%.200r", len(raw), raw[:200])
        return items

    def decide_item(
        self,
        item: dict[str, Any],
        anchor: datetime,
    ) -> tuple[dict[str, Any] | None, str]:
        """单条候选的静态判定（不查库、不调模型），返回 `(合格条目, 拒绝原因)`。

        判定顺序固定，便于回归与审计：
        1. 双门控（confidence / importance）；
        2. 长度闸（超长条目多为注入载荷或转录噪声）；
        3. 防毒闸（title + content + details 全字段扫描）；
        4. 类型判定：LLM 给了合法值就用它，否则**用规则兜底**（而不是硬塞 semantic）——
           规则版是为「LLM 输出缺失/抖动」准备的，直接回落 semantic 会把情节/程序记忆
           静默压成事实记忆；
        5. 时间锚定：仅情节记忆解析 `event_time_text`，锚点缺失/无法消解时为 None。
        """
        confidence = float(item.get("confidence", 0.7))
        importance = float(item.get("importance", 0.5))
        if confidence < MIN_CONFIDENCE or importance < MIN_IMPORTANCE:
            return None, "low_quality"

        title = str(item.get("title") or "").strip()
        content = str(item.get("content") or "").strip()
        if not title or not content:
            return None, "empty"
        if is_oversized(title, content):
            return None, "oversized"

        details = item.get("details") or {}
        if not isinstance(details, dict):
            details = {}
        scanned = f"{title}：{content}"
        if is_poisoned_text(scanned) or is_poisoned_text(json.dumps(details, ensure_ascii=False)):
            logger.warning("v2 记忆投毒过滤：拒收疑似指令式条目 title=%.20s", title)
            return None, "poisoned"

        raw_type = item.get("memory_type")
        if is_known_memory_type(raw_type):
            memory_type = normalize_memory_type(raw_type)
        else:
            memory_type = classify_by_rules(scanned)

            logger.warning("v2 记忆类型缺失/非法，按规则兜底 raw=%r → %s", raw_type, memory_type)

        occurred_at = None
        if memory_type == "episodic":
            occurred_at = resolve_event_time(item.get("event_time_text"), anchor)

        return (
            {
                "memory_type": memory_type,
                "title": title,
                "content": content,
                "details": details,
                "occurred_at": occurred_at,
                "importance": importance,
                "confidence": confidence,
                "seen_before": bool(item.get("seen_before")),
            },
            "",
        )

    async def _persist(
        self,
        user_id: str,
        session_id: str,
        items: list[dict[str, Any]],
        anchor: datetime,
    ) -> list[dict[str, Any]]:
        """判定 → 去重 → 落库，返回待向量化记录清单（每条自带 vector 或 None）。

        去重**不按类型过滤**（只按 user_id）：这是程序记忆升级路径成立的前提——
        「同一做法第二次出现」必须能命中第一次留下的那条情节记忆，
        才能把它归并、累加复现次数并升格为程序记忆。
        """
        min_recurrence = self._procedural_min_recurrence()
        records: list[dict[str, Any]] = []
        async with async_session() as db:
            repo = MemoryEntryRepository(db)
            for item in items:
                decided, reason = self.decide_item(item, anchor)
                if decided is None:


                    logger.info("v2 记忆拒收 reason=%s title=%.20s", reason, item.get("title"))
                    continue

                vector = await self._embed_text(decided["content"])
                existing = None
                if vector is not None:
                    existing_id = await self._find_near_duplicate(user_id, vector)
                    if existing_id:
                        existing = await repo.get_entry(user_id, existing_id)

                if existing is not None:
                    row = await self._merge_into(
                        repo, user_id, session_id, existing, decided, min_recurrence, vector
                    )
                else:


                    new_vector_id = str(uuid.uuid4()) if vector is not None else None
                    row = await repo.create_entry(
                        user_id=user_id,
                        session_id=session_id,
                        memory_type=apply_procedural_gate(
                            decided["memory_type"],
                            2 if decided["seen_before"] else 1,
                            min_recurrence,
                        ),
                        title=decided["title"],
                        content=decided["content"],
                        details=decided["details"],
                        occurred_at=decided["occurred_at"],
                        importance=decided["importance"],
                        confidence=decided["confidence"],
                        recurrence_count=2 if decided["seen_before"] else 1,
                        vector_id=new_vector_id,
                        expires_at=datetime.now(timezone.utc) + timedelta(days=MEMORY_V2_TTL_DAYS),
                    )
                records.append(
                    {
                        "memory_id": row.memory_id,
                        "memory_type": row.memory_type,
                        "title": row.title,
                        "occurred_at": row.occurred_at,
                        "vector_id": row.vector_id,
                        "vector": vector,
                    }
                )
            await db.commit()
        return records

    async def _merge_into(
        self,
        repo: MemoryEntryRepository,
        user_id: str,
        session_id: str,
        existing: Any,
        decided: dict[str, Any],
        min_recurrence: int,
        vector: list[float] | None,
    ) -> Any:
        """把新候选归并进既有条目，并处理程序记忆的升格/防降级。

        归并后内容变了，旧向量就过期了——因此复用同一 `vector_id` 覆盖旧向量
        （调用方随后会用记录里的新 vector upsert 同一 point）。若既有条目此前
        嵌入失败（没有 vector_id），这里补发一个新 ID，避免它永远检索不到。
        """
        merged_recurrence = int(existing.recurrence_count or 1) + 1
        proposed = decided["memory_type"]


        if existing.memory_type == "procedural" and proposed != "semantic":
            proposed = "procedural"
        memory_type = apply_procedural_gate(proposed, merged_recurrence, min_recurrence)

        fresh_vector_id = str(uuid.uuid4()) if (vector is not None and not existing.vector_id) else None
        row = await repo.update_entry(
            existing,
            content=decided["content"],
            title=decided["title"],
            details=decided["details"],
            occurred_at=decided["occurred_at"],
            importance=decided["importance"],
            confidence=decided["confidence"],
            memory_type=memory_type,
            session_id=session_id,
            vector_id=fresh_vector_id,
        )
        await repo.increment_recurrence(user_id, existing.memory_id)
        return row

    async def _embed_text(self, text: str) -> list[float] | None:
        """安全嵌入：失败返回 None（PG 侧仍落库，检索侧后续可补向量）。"""
        try:
            return await self.embedding_service.embed_query(text)
        except Exception as exc:
            logger.warning("v2 记忆向量化失败 text=%.20s...: %s", text, exc)
            return None

    async def _find_near_duplicate(self, user_id: str, vector: list[float]) -> str | None:
        """在既有记忆里找语义近重复，返回命中条目的 `memory_id`（没命中返回 None）。

        只返回 ID 而不是整条数据：PG 才是事实源，Qdrant 只是索引——
        命中后回查 PG 拿到权威行，避免用索引里的旧 payload 做判定。
        """
        try:
            if not await asyncio.to_thread(self.qdrant.collection_exists, self.collection_name):
                return None
            response = await asyncio.to_thread(
                self.qdrant.query_points,
                collection_name=self.collection_name,
                query=vector,
                query_filter=Filter(
                    must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))]
                ),
                limit=1,
                with_payload=True,
            )
        except Exception as exc:
            logger.warning("v2 记忆去重检索失败 uid=%s: %s", user_id, exc)
            return None
        if not response.points:
            return None
        point = response.points[0]
        score = float(getattr(point, "score", 0.0) or 0.0)
        if score < MEMORY_V2_DEDUP_THRESHOLD:
            return None
        memory_id = str((point.payload or {}).get("memory_id") or "").strip()
        return memory_id or None

    async def _upsert_vectors(self, user_id: str, records: list[dict[str, Any]]) -> None:
        """把带向量的记录写入 Qdrant（payload 带类型，供类型路由过滤）。

        失败只告警：PG 侧记忆已落库，向量缺失只影响召回质量，不应让写入整体失败。
        """
        points = [
            PointStruct(
                id=r["vector_id"],
                vector=r["vector"],
                payload={
                    "user_id": user_id,
                    "memory_id": r["memory_id"],
                    "memory_type": r["memory_type"],
                    "title": r["title"],
                    "occurred_at": r["occurred_at"].isoformat() if r["occurred_at"] else None,
                    "vector_id": r["vector_id"],
                },
            )
            for r in records
            if r.get("vector") is not None and r.get("vector_id")
        ]
        if not points:
            return
        try:
            await asyncio.to_thread(
                self.qdrant.upsert,
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )
        except Exception as exc:
            logger.warning("v2 记忆向量写入失败 uid=%s points=%d: %s", user_id, len(points), exc)



    def _half_life_table(self) -> dict[str, float]:
        """类型 → 半衰期（天）；配置串非法时整体回落缺省值。"""
        return parse_type_triplet(
            getattr(get_settings(), "memory_v2_half_life_days", "180,30,90"),
            default=MEMORY_V2_HALF_LIFE_DEFAULTS,
            cast=float,
        )

    def _type_quotas(self) -> dict[str, int]:
        """类型 → 本次检索的名额上限；配置串非法时整体回落缺省值。"""
        table = parse_type_triplet(
            getattr(get_settings(), "memory_v2_type_quota", "3,1,1"),
            default=MEMORY_V2_QUOTA_DEFAULTS,
            cast=int,
        )



        return {t: max(1, int(v)) for t, v in table.items()}

    async def retrieve_memories(
        self,
        user_id: str,
        query: str,
        top_k: int | None = None,
    ) -> list[str]:
        """召回该用户的类型化长期记忆，返回可直接注入 prompt 的文本行。

        与旧链路同构的三段式：**召回 → 打分 → 激活**。差别只在召回段——
        旧链路一次混合检索，本链路按类型分别检索并按类型配额收敛，
        打分段的衰减半衰期改为按类型取值（语义 180 / 情节 30 / 程序 90 天）。
        """
        records = await self.retrieve_memory_records(user_id, query, top_k=top_k)
        return [self.format_record(record) for record in records]

    async def retrieve_memory_records(
        self,
        user_id: str,
        query: str,
        top_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """检索的结构化版本（含分数与衰减依据），供 shadow 对照与观测使用。

        `retrieve_memories` 只是它的一层格式化；把结构化结果独立出来，
        是为了让阶段 5 的新旧对照能取到「无召回率 / 类型精度」所需的原始字段，
        而不是去反解析注入文本。
        """
        if not user_id or not query:
            return []
        prefs = await self._user_prefs(user_id)
        if not prefs.get("memory_enabled") or not prefs.get("inject_memories"):
            return []

        total = int(top_k if top_k is not None else getattr(get_settings(), "memory_v2_top_k", MEMORY_V2_TOP_K) or MEMORY_V2_TOP_K)
        if total <= 0:
            return []

        try:
            await self.ensure_collection()
            vector = await self.embedding_service.embed_query(query)
        except Exception as exc:
            logger.warning("v2 记忆检索准备失败 uid=%s: %s", user_id, exc)
            return []
        if not vector:
            return []

        routing_enabled = bool(getattr(get_settings(), "memory_v2_routing_enabled", False))
        quotas = self._type_quotas()
        routed = route_memory_types(query, routing_enabled)

        hits = await self._query_by_types(user_id, vector, routed, quotas)
        types_queried = routed



        narrowed = set(routed) != set(MEMORY_TYPES)
        cue_gap = narrowed and any(not hits.get(t) for t in routed if t != "semantic")
        if (not any(hits.values())) or cue_gap:
            if narrowed:
                logger.info(
                    "v2 类型路由零召回，回落全类型 uid=%s routed=%s cue_gap=%s",
                    user_id, routed, cue_gap,
                )
                types_queried = MEMORY_TYPES
                hits = await self._query_by_types(user_id, vector, types_queried, quotas)

        available = {t: len(hits.get(t) or []) for t in types_queried}
        allocation = allocate_quota(types_queried, available, total, quotas)
        if not allocation:
            return []



        selected: list[dict[str, Any]] = []
        for mtype, quota in allocation.items():
            selected.extend((hits.get(mtype) or [])[:quota])
        if not selected:
            return []

        now = datetime.now(timezone.utc)
        half_life = self._half_life_table()
        rows = await self._load_rows(user_id, [c["memory_id"] for c in selected])
        if not rows:
            return []

        records: list[dict[str, Any]] = []
        for cand in selected:
            row = rows.get(cand["memory_id"])
            if row is None or not self._row_retrievable(row, now):
                continue
            reference = scoring_reference_time(row.occurred_at, row.last_active_at)
            days_ago = days_between(reference, now)


            memory_type = normalize_memory_type(row.memory_type)
            score = effective_score(cand["similarity"], days_ago, memory_type, row.importance, half_life)
            records.append(
                {
                    "memory_id": row.memory_id,
                    "memory_type": memory_type,
                    "title": row.title,
                    "content": row.content,
                    "importance": float(row.importance or 0.5),
                    "similarity": float(cand["similarity"]),
                    "days_ago": days_ago,
                    "effective_score": score,
                    "occurred_at": row.occurred_at,
                }
            )
        records.sort(key=lambda r: r["effective_score"], reverse=True)
        records = records[:total]

        if records:
            await self._touch(user_id, [r["memory_id"] for r in records])
        return records

    async def _query_by_types(
        self,
        user_id: str,
        vector: list[float],
        types: tuple[str, ...] | list[str],
        quotas: dict[str, int],
    ) -> dict[str, list[dict[str, Any]]]:
        """按类型逐个检索，每类取 `配额 × 候选倍数` 条作为候选池。

        返回 `{类型: [{memory_id, similarity}, ...]}`；某类检索失败记为空列表
        而不是抛错——单类型不可用不应让整个检索链路失败（fail-open）。
        """
        result: dict[str, list[dict[str, Any]]] = {}
        for mtype in types:
            limit = max(1, int(quotas.get(mtype, 1) or 1)) * MEMORY_V2_RETRIEVE_CANDIDATES
            result[mtype] = await self._query_one_type(user_id, vector, mtype, limit)
        return result

    async def _query_one_type(
        self,
        user_id: str,
        vector: list[float],
        memory_type: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        """单类型向量检索：`user_id` + `memory_type` 双 payload 过滤。"""
        try:
            response = await asyncio.to_thread(
                self.qdrant.query_points,
                collection_name=self.collection_name,
                query=vector,
                query_filter=Filter(
                    must=[
                        FieldCondition(key="user_id", match=MatchValue(value=user_id)),
                        FieldCondition(key="memory_type", match=MatchValue(value=memory_type)),
                    ]
                ),
                limit=limit,
                with_payload=True,
            )
        except Exception as exc:
            logger.warning("v2 记忆类型检索失败 uid=%s type=%s: %s", user_id, memory_type, exc)
            return []
        out: list[dict[str, Any]] = []
        for point in response.points:
            memory_id = str((point.payload or {}).get("memory_id") or "").strip()
            if not memory_id:
                continue
            out.append(
                {"memory_id": memory_id, "similarity": float(getattr(point, "score", 0.0) or 0.0)}
            )
        return out

    async def _load_rows(self, user_id: str, memory_ids: list[str]) -> dict[str, Any]:
        """按 memory_id 批量回查 PG 权威行（Qdrant 只是索引，不参与判定）。"""
        unique_ids = list(dict.fromkeys(mid for mid in memory_ids if mid))
        if not unique_ids:
            return {}
        try:
            async with async_session() as db:
                rows = await MemoryEntryRepository(db).get_entries_by_ids(user_id, unique_ids)
        except Exception as exc:
            logger.warning("v2 记忆元数据回查失败 uid=%s n=%d: %s", user_id, len(unique_ids), exc)
            return {}
        return {row.memory_id: row for row in rows}

    @staticmethod
    def _row_retrievable(row: Any, now: datetime) -> bool:
        """PG 侧的可注入判定：失效（stale/superseded）与显式过期条目一律不注入。

        Qdrant payload 不带 status（建索引成本与一致性开销都不划算），
        因此这一步必须在回查 PG 后做——这也正是「索引只召回、PG 才裁决」的落点。
        """
        if str(getattr(row, "status", "active") or "active") != "active":
            return False
        expires = getattr(row, "expires_at", None)
        if expires is None:
            return True
        if expires.tzinfo is None and now.tzinfo is not None:
            expires = expires.replace(tzinfo=now.tzinfo)
        return expires > now

    async def _touch(self, user_id: str, memory_ids: list[str]) -> None:
        """记录检索命中：`access_count + 1` 并刷新 `last_active_at`（衰减依据）。"""
        if not memory_ids:
            return
        try:
            async with async_session() as db:
                await MemoryEntryRepository(db).touch_entries(user_id, memory_ids)
                await db.commit()
        except Exception as exc:
            logger.warning("v2 记忆激活记录失败 uid=%s n=%d: %s", user_id, len(memory_ids), exc)

    @staticmethod
    def format_record(record: dict[str, Any]) -> str:
        """把结构化记忆渲染成注入行：`【事实】标题：内容`。

        带类型标签是 v2 相对旧链路的可见变化：旧链路 `实体：偏好` 的单行情报里
        无法区分「一条事实」与「一个流程」，模型在合成时会把程序记忆当成普通背景。
        """
        label = type_label(record.get("memory_type"))
        title = str(record.get("title") or "").strip()
        content = str(record.get("content") or "").strip()
        if title and content:
            return f"【{label}】{title}：{content}"
        return f"【{label}】{content or title}"



    @staticmethod
    def _entry_to_view(row: Any) -> dict[str, Any]:
        """记忆行 → 设置页展示结构（带类型标签，前端直接渲染徽标）。

        字段命名沿用前端既有的 `memory_type` + 新增 `title`/`content`：
        旧链路用 `entity`/`preference`，两者在设置页并存由前端兼容。
        """
        return {
            "memory_id": row.memory_id,
            "memory_type": normalize_memory_type(row.memory_type),
            "type_label": type_label(row.memory_type),
            "title": row.title,
            "content": row.content,
            "details": row.details or {},
            "importance": float(row.importance or 0.5),
            "confidence": float(row.confidence or 0.7),
            "recurrence_count": int(row.recurrence_count or 1),
            "access_count": int(row.access_count or 0),
            "occurred_at": _iso(row.occurred_at),
            "last_active_at": _iso(row.last_active_at),
            "expires_at": _iso(row.expires_at),
        }

    async def list_entries(self, user_id: str, limit: int = 50) -> list[dict[str, Any]]:
        """设置页记忆列表：只列生效条目（失效条目不上列表，避免用户误删审计痕迹）。"""
        if not user_id:
            return []
        try:
            async with async_session() as db:
                rows = await MemoryEntryRepository(db).list_entries_by_user(
                    user_id, status="active", limit=limit
                )
        except Exception as exc:
            logger.warning("v2 记忆列表读取失败 uid=%s: %s", user_id, exc)
            return []
        return [self._entry_to_view(row) for row in rows]

    async def get_user_memory_overview(self, user_id: str, limit: int = 50) -> dict[str, Any]:
        """记忆偏好 + 记忆列表（供设置页展示/审计）。

        `memory_schema="v2"` 是给前端的显式契约：设置页据此决定按 `memory_id`
        还是按 `entity` 删除，避免前端靠 id 形态（`mem_` 前缀）猜数据源。
        """
        prefs = await self._user_prefs(user_id)
        memories = await self.list_entries(user_id, limit=limit)
        return {
            "preferences": prefs,
            "memories": memories,
            "memory_schema": "v2",
        }

    async def delete_memory(self, user_id: str, memory_id: str) -> bool:
        """删除一条记忆：PG 行 + 对应向量点（用户明示遗忘，走物理删除）。"""
        if not user_id or not memory_id:
            return False
        async with async_session() as db:
            repo = MemoryEntryRepository(db)
            row = await repo.delete_entry(user_id, memory_id)
            await db.commit()
        if row is not None:
            await self._delete_points([row.vector_id])
        return row is not None

    async def delete_by_user(self, user_id: str) -> int:
        """清空某用户全部记忆（含失效条目），返回删除条数。

        方法名刻意沿用旧链路同名契约：设置页的「清空全部记忆」入口不按模式分支，
        API 层可以直接替换服务实例而不改调用形状。
        """
        if not user_id:
            return 0
        async with async_session() as db:
            repo = MemoryEntryRepository(db)
            rows = await repo.delete_entries_by_user(user_id)
            await db.commit()
        await self._delete_points([r.vector_id for r in rows])
        return len(rows)

    async def _delete_points(self, vector_ids: list[Any]) -> None:
        """按 point id 清理向量。

        v2 用 `vector_id` 直接作为 Qdrant point id（写入时 `id=r["vector_id"]`），
        因此这里可以直接传 id 列表，不需要像旧链路那样构造 payload 过滤条件。
        """
        ids = [str(v) for v in vector_ids if v]
        if not ids:
            return
        try:
            if await asyncio.to_thread(self.qdrant.collection_exists, self.collection_name):
                await asyncio.to_thread(
                    self.qdrant.delete,
                    collection_name=self.collection_name,
                    points_selector=ids,
                    wait=True,
                )
        except Exception as exc:
            logger.warning("v2 记忆向量清理失败 n=%d: %s", len(ids), exc)



    @staticmethod
    def _reference_of(row: Any) -> datetime:
        """条目「新旧」的唯一基准：事件时间优先，其次最近活跃时间；都没有＝最旧。"""
        reference = scoring_reference_time(
            getattr(row, "occurred_at", None), getattr(row, "last_active_at", None)
        )
        if reference is None:
            return datetime.min.replace(tzinfo=timezone.utc)
        if reference.tzinfo is None:
            return reference.replace(tzinfo=timezone.utc)
        return reference

    @staticmethod
    def _newest(rows: list[Any]) -> Any:
        """时间戳最新的一条——**这是代码强制裁决时唯一保留的那条**。"""
        return max(rows, key=MemoryServiceV2._reference_of)

    @staticmethod
    def _expired_at(row: Any, now: datetime) -> bool:
        expires = getattr(row, "expires_at", None)
        if expires is None:
            return False
        if expires.tzinfo is None and now.tzinfo is not None:
            expires = expires.replace(tzinfo=now.tzinfo)
        return expires <= now

    @staticmethod
    def _dormant_at(row: Any, cutoff: datetime, min_importance: float) -> bool:
        """休眠回收：低重要度 **且** 超过 TTL 未活跃（两条同时满足才回收）。"""
        if float(getattr(row, "importance", 0.0) or 0.0) >= min_importance:
            return False
        last_active = getattr(row, "last_active_at", None)
        if last_active is None:
            return False
        if last_active.tzinfo is None and cutoff.tzinfo is not None:
            last_active = last_active.replace(tzinfo=cutoff.tzinfo)
        return last_active < cutoff

    async def _conflict_groups(self, user_id: str, rows: list[Any]) -> list[list[Any]]:
        """把同类型内语义高度接近的条目聚成冲突组（并查集）。

        做法：条目正文 → 本地嵌入 → 在**同类型**内查最近邻，相似度 ≥ 冲突门槛即连边。
        刻意不按 `title` 文本匹配分组——同一主题的两种表述往往用词完全不同，
        正是需要向量才能发现的情形。
        """
        if len(rows) < 2:
            return []
        texts = [f"{row.title}：{row.content}" for row in rows]
        try:
            vectors = await self.embedding_service.embed_documents(texts)
        except Exception as exc:
            logger.warning("v2 健康审查嵌入失败 uid=%s: %s", user_id, exc)
            return []
        if len(vectors) != len(rows):
            logger.warning("v2 健康审查嵌入数量不匹配 uid=%s %d≠%d", user_id, len(vectors), len(rows))
            return []

        parent = list(range(len(rows)))

        def find(index: int) -> int:
            root = index
            while parent[root] != root:
                root = parent[root]
            while parent[index] != root:
                parent[index], index = root, parent[index]
            return root

        def union(left: int, right: int) -> None:
            root_left, root_right = find(left), find(right)
            if root_left != root_right:
                parent[max(root_left, root_right)] = min(root_left, root_right)

        index_of = {row.memory_id: i for i, row in enumerate(rows)}
        missing_vector = 0
        for i, row in enumerate(rows):
            neighbours = await self._query_one_type(
                user_id, vectors[i], normalize_memory_type(row.memory_type), limit=3
            )
            if not neighbours:
                missing_vector += 1
                continue
            for neighbour in neighbours:
                if neighbour["similarity"] < MEMORY_V2_CONFLICT_THRESHOLD:
                    continue
                other = index_of.get(neighbour["memory_id"])
                if other is not None and other != i:
                    union(i, other)
        if missing_vector:


            logger.info("v2 健康审查：%d 条无向量索引，本轮不参与冲突配对 uid=%s", missing_vector, user_id)

        grouped: dict[int, list[Any]] = {}
        for i, row in enumerate(rows):
            grouped.setdefault(find(i), []).append(row)
        return [members for members in grouped.values() if len(members) > 1]

    async def _nominate_stale(self, groups: list[list[Any]]) -> list[dict[str, Any]]:
        """LLM 只做**提名**：哪条建议退休。失败返回空列表（本轮不做冲突处理）。"""
        payload = [
            {
                "group": index,
                "items": [
                    {
                        "memory_id": row.memory_id,
                        "memory_type": normalize_memory_type(row.memory_type),
                        "title": row.title,
                        "content": row.content,
                        "occurred_at": _iso(row.occurred_at),
                        "last_active_at": _iso(row.last_active_at),
                        "recurrence_count": int(row.recurrence_count or 1),
                        "importance": float(row.importance or 0.5),
                    }
                    for row in group
                ],
            }
            for index, group in enumerate(groups)
        ]
        try:
            llm = get_langchain_llm(temperature=0.0, module=MODULE_MEMORY)
            response = await llm.ainvoke(
                PROMPT_REGISTRY.render(
                    MEMORY_HEALTH_REVIEW.name,
                    groups=json.dumps(payload, ensure_ascii=False, indent=2),
                )
            )
        except Exception as exc:
            logger.warning("v2 健康审查提名失败（本轮跳过冲突处理）: %s", exc)
            return []
        return parse_health_payload(getattr(response, "content", ""))

    async def review_memories(
        self,
        user_id: str,
        dry_run: bool = True,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """健康审查：过期/休眠回收（纯代码） + 冲突归并（LLM 提名、代码按时间戳裁决）。

        `dry_run=True`（默认）只产出报告、不写库。「让记忆失效」是不可逆的治理动作，
        必须先能人工核验判定对不对，再允许它落库——这也是阶段 4 标「dry-run 优先」的原因。

        裁决纪律（与 HITL 故障恢复同款：不让模型自评、结论由代码强制）：
        LLM 可以提名任何条目退休，但**代码只允许退休时间戳较旧的那条**；
        LLM 若提名退休较新者 → 记 `overridden` 并强制保留，绝不按 LLM 的意思删新数据。
        """
        report: dict[str, Any] = {
            "dry_run": bool(dry_run),
            "user_id": user_id,
            "scanned": 0,
            "expired": [],
            "dormant": [],
            "conflict_groups": [],
            "nominations": [],
            "overridden": [],
            "planned_stale": [],
            "stale_applied": 0,
            "degraded": [],
        }
        if not user_id:
            return report

        scan_limit = int(limit if limit is not None else MEMORY_V2_HEALTH_SCAN_LIMIT)
        try:
            async with async_session() as db:
                rows = await MemoryEntryRepository(db).list_active_entries(user_id, limit=scan_limit)
        except Exception as exc:
            logger.warning("v2 健康审查读取失败 uid=%s: %s", user_id, exc)
            report["degraded"].append("load_failed")
            return report

        report["scanned"] = len(rows)
        if not rows:
            return report

        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(days=MEMORY_V2_TTL_DAYS)
        expired = [row for row in rows if self._expired_at(row, now)]
        expired_ids = {row.memory_id for row in expired}


        dormant = [
            row
            for row in rows
            if row.memory_id not in expired_ids
            and self._dormant_at(row, cutoff, MEMORY_V2_PURGE_MIN_IMPORTANCE)
        ]
        dormant_ids = {row.memory_id for row in dormant}
        report["expired"] = [self._entry_to_view(row) for row in expired]
        report["dormant"] = [self._entry_to_view(row) for row in dormant]


        planned: dict[str, dict[str, Any]] = {}
        for row in expired:
            planned[row.memory_id] = {"reason": "expired", "superseded_by": None}
        for row in dormant:
            planned[row.memory_id] = {"reason": "dormant", "superseded_by": None}

        alive = [
            row for row in rows
            if row.memory_id not in expired_ids and row.memory_id not in dormant_ids
        ]
        groups = await self._conflict_groups(user_id, alive)
        report["conflict_groups"] = [
            {"memory_ids": [row.memory_id for row in group],
             "members": [self._entry_to_view(row) for row in group]}
            for group in groups
        ]
        if groups:
            nominations = await self._nominate_stale(groups)
            report["nominations"] = nominations
        else:
            nominations = []

        nominated_stale = {
            n["memory_id"] for n in nominations if n.get("verdict") == "stale"
        }
        for group in groups:
            group_ids = {row.memory_id for row in group}
            if not (nominated_stale & group_ids):
                continue
            survivor = self._newest(group)
            for row in group:
                if row.memory_id not in nominated_stale:
                    continue
                if row.memory_id == survivor.memory_id:

                    report["overridden"].append(
                        {"memory_id": row.memory_id, "kept_as": survivor.memory_id}
                    )
                    logger.warning(
                        "v2 健康审查反转 LLM 提名：拟退休较新记忆 mem=%s，按时间戳保留 uid=%s",
                        row.memory_id, user_id,
                    )
                    continue
                planned[row.memory_id] = {
                    "reason": "conflict",
                    "superseded_by": survivor.memory_id,
                }

        report["planned_stale"] = [
            {"memory_id": memory_id, **detail} for memory_id, detail in planned.items()
        ]
        if dry_run or not planned:
            return report

        try:
            async with async_session() as db:
                repo = MemoryEntryRepository(db)

                await repo.lock_user(user_id)
                applied = 0
                for memory_id, detail in planned.items():
                    applied += await repo.mark_stale(
                        user_id, memory_id=memory_id, superseded_by=detail["superseded_by"]
                    )
                await db.commit()
            report["stale_applied"] = applied
            logger.info(
                "v2 健康审查完成 uid=%s 扫描=%d 计划失效=%d 实际失效=%d 反转=%d",
                user_id, len(rows), len(planned), applied, len(report["overridden"]),
            )
        except Exception as exc:
            logger.warning("v2 健康审查落库失败 uid=%s: %s", user_id, exc)
            report["degraded"].append("apply_failed")
        return report


__all__ = ["MemoryServiceV2"]
