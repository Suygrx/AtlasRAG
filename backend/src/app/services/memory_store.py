"""长期记忆 v3 存储：LangGraph `BaseStore` 官方契约 + Qdrant 向量（方案 B 阶段 1）。

设计文档：`docs/记忆系统-方案B-LangGraph-BaseStore全量迁移方案.md`（§附录 A 有 Phase 0 实测结论）。

职责边界（刻意收窄）：
1. 本模块**只做存储**——`BaseStore` 契约的 PG(QB) + Qdrant(向量) 双写。
   归并/半衰期/准入等业务规则全部留在 `memory_core.py` 策略层，由上层
   写入链（Celery 任务）在调用 `aput` 前后编排；本模块不知道「记忆类型」
   以外的任何业务语义。
2. **fail-open 语义与 v2 等价**：嵌入失败 ⇒ PG 落行 + `vector_id=None` +
   WARNING 日志，`search` 带 query 时跳过无向量条目、不带 query 时照常返回；
   向量写失败同理。检索侧任何故障也降级为「仅 PG 过滤」（不 500）。
3. **namespace 约定**：`("memories", <user_id>, <memory_type>)`。本实现按
   该约定把 ns[1]/ns[2] 映射到 Qdrant payload 过滤字段（`user_id`/`memory_type`），
   这是本 Store 与「记忆」域的唯一定制点，已写进设计文档 D3。

Phase 0 实测（附录 A）：`BaseStore` 抽象方法仅 `batch`/`abatch`，其余全部
委托这两个方法处理类型化 Op；同一 batch 内 Op 无顺序保证 ⇒ 本实现按顺序
串行处理（对调用方而言顺序反而更可预期），写读链必须由调用方串行 await。
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Any

from langgraph.store.base import (
    BaseStore,
    GetOp,
    Item,
    ListNamespacesOp,
    PutOp,
    SearchItem,
    SearchOp,
)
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
from sqlalchemy import text as sql_text

from app.core.config import get_settings
from app.db.postgres import async_session
from app.db.qdrant import get_qdrant
from app.services.embedding_service import EmbeddingService

logger = logging.getLogger(__name__)


_NS_SEP = "\x1f"


_MEMORY_V3_VECTOR_SIZE = 1024


_PAYLOAD_INDEX_FIELDS: tuple[str, ...] = ("user_id", "memory_type")



_UPSERT_SQL = sql_text(
    """
    INSERT INTO memory_store (namespace, namespace_key, key, value, vector_id, created_at, updated_at)
    VALUES (:namespace, :namespace_key, :key, CAST(:value AS jsonb), :vector_id, now(), now())
    ON CONFLICT (namespace_key, key) DO UPDATE
    SET value = EXCLUDED.value,
        vector_id = EXCLUDED.vector_id,
        updated_at = now()
    RETURNING created_at, updated_at
    """
)

_GET_SQL = sql_text(
    "SELECT namespace, key, value, vector_id, created_at, updated_at "
    "FROM memory_store WHERE namespace_key = :ns_key AND key = :key"
)

_DELETE_SQL = sql_text("DELETE FROM memory_store WHERE namespace_key = :ns_key AND key = :key")

_SEARCH_SQL_TMPL = (
    "SELECT namespace, key, value, vector_id, created_at, updated_at "
    "FROM memory_store WHERE namespace_key LIKE :prefix ESCAPE '\\'{extra}"
)

_FILTER_SQL_TEMPLATE = " AND value->>:fkey = :fval_{i}"

_BY_VECTOR_IDS_SQL = sql_text(
    "SELECT namespace, key, value, vector_id, created_at, updated_at "
    "FROM memory_store WHERE vector_id = ANY(:vector_ids)"
)

_LIST_NS_SQL = sql_text("SELECT DISTINCT namespace FROM memory_store")

_UPDATE_VECTOR_ID_SQL = sql_text(
    "UPDATE memory_store SET vector_id = :vector_id, updated_at = now() "
    "WHERE namespace_key = :ns_key AND key = :key"
)


def _namespace_key(namespace: tuple[str, ...]) -> str:
    return _NS_SEP.join(namespace)


def _like_prefix(namespace_prefix: tuple[str, ...]) -> str:
    """namespace 前缀 → LIKE 模式（转义 % _ 和分隔符本身）。"""
    joined = _NS_SEP.join(namespace_prefix)
    escaped = joined.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return escaped + "%"


class MemoryStore(BaseStore):
    """长期记忆 v3 的 `BaseStore` 实现（PG 权威 + Qdrant 索引）。"""

    def __init__(
        self,
        qdrant: QdrantClient | None = None,
        embedding_service: EmbeddingService | None = None,
    ):
        self.qdrant = qdrant or get_qdrant()
        self.embedding_service = embedding_service or EmbeddingService()



    @property
    def collection_name(self) -> str:
        name = getattr(get_settings(), "memory_v3_collection", "memory_store_v3")
        return str(name or "memory_store_v3")



    def batch(self, ops: Iterable) -> list:
        """同步入口：仅支持无事件循环的上下文（应用全 async，正常不会走到）。"""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.abatch(ops))
        raise RuntimeError(
            "MemoryStore.batch() 不能在事件循环内调用；请改用 abatch()/aput()/asearch()"
        )

    async def abatch(self, ops: Iterable) -> list:
        """异步主入口：串行处理（Phase 0 结论——写读链需要顺序保证）。"""
        return [await self._apply(op) for op in ops]



    async def _apply(self, op: Any) -> Any:
        if isinstance(op, PutOp):
            return await self._apply_put(op)
        if isinstance(op, GetOp):
            return await self._apply_get(op)
        if isinstance(op, SearchOp):
            return await self._apply_search(op)
        if isinstance(op, ListNamespacesOp):
            return await self._apply_list_namespaces(op)
        raise TypeError(f"MemoryStore 不支持的 Op: {type(op).__name__}")



    async def _apply_put(self, op: PutOp) -> None:
        if op.value is None:
            await self._delete(op.namespace, op.key)
            return
        if not op.namespace or not all(isinstance(p, str) for p in op.namespace):
            raise ValueError(f"namespace 必须为非空字符串元组: {op.namespace!r}")
        ns_key = _namespace_key(op.namespace)
        async with async_session() as session:
            result = await session.execute(
                _UPSERT_SQL,
                {
                    "namespace": list(op.namespace),
                    "namespace_key": ns_key,
                    "key": op.key,
                    "value": _dump_json(op.value),
                    "vector_id": None,
                },
            )
            await session.commit()
            row = result.mappings().first()
        vector_id = await self._index_vector(op, ns_key, op.key)
        if vector_id and row is not None:
            async with async_session() as session:
                await session.execute(
                    _UPDATE_VECTOR_ID_SQL, {"vector_id": vector_id, "ns_key": ns_key, "key": op.key}
                )
                await session.commit()

    async def _delete(self, namespace: tuple[str, ...], key: str) -> None:
        ns_key = _namespace_key(namespace)
        async with async_session() as session:
            result = await session.execute(_GET_SQL, {"ns_key": ns_key, "key": key})
            row = result.mappings().first()
            if row is None:
                return
            await session.execute(_DELETE_SQL, {"ns_key": ns_key, "key": key})
            await session.commit()
        await self._delete_points([row.get("vector_id")])

    async def _index_vector(self, op: PutOp, ns_key: str, key: str) -> str | None:
        """嵌入并写 Qdrant；返回 vector_id（失败返回 None——fail-open）。"""
        if op.index is False:
            return None
        if isinstance(op.index, list) and "content" not in op.index:
            return None
        content = str((op.value or {}).get("content") or "").strip()
        if not content:
            return None
        vector = await self._embed_text(content)
        if vector is None:
            return None
        vector_id = str(uuid.uuid4())
        namespace = tuple(op.namespace)
        payload = {
            "user_id": namespace[1] if len(namespace) > 1 else "",
            "memory_type": namespace[2] if len(namespace) > 2 else "",
            "memory_id": key,
            "namespace_key": ns_key,
        }
        try:
            await self.ensure_collection()
            await asyncio.to_thread(
                self.qdrant.upsert,
                collection_name=self.collection_name,
                points=[PointStruct(id=vector_id, vector=vector, payload=payload)],
                wait=True,
            )
        except Exception as exc:
            logger.warning("v3 记忆向量写入失败 ns=%s key=%s: %s", ns_key, key, exc)
            return None
        return vector_id

    async def _embed_text(self, content: str) -> list[float] | None:
        try:
            return await self.embedding_service.embed_query(content)
        except Exception as exc:
            logger.warning("v3 记忆向量化失败 text=%.20s...: %s", content, exc)
            return None

    async def ensure_collection(self) -> None:
        """幂等准备 v3 向量集合与 payload 索引（与 v2 同款两段式）。"""
        name = self.collection_name
        if not await asyncio.to_thread(self.qdrant.collection_exists, name):
            size = _MEMORY_V3_VECTOR_SIZE
            try:
                probe = await self.embedding_service.embed_query("维度探测")
                if probe:
                    size = len(probe)
            except Exception as exc:
                logger.warning("v3 记忆向量维度探测失败，使用缺省 %s: %s", _MEMORY_V3_VECTOR_SIZE, exc)
            await asyncio.to_thread(
                self.qdrant.create_collection,
                collection_name=name,
                vectors_config=VectorParams(size=size, distance=Distance.COSINE),
            )
        for field in _PAYLOAD_INDEX_FIELDS:
            try:
                await asyncio.to_thread(
                    self.qdrant.create_payload_index,
                    collection_name=name,
                    field_name=field,
                    field_schema=PayloadSchemaType.KEYWORD,
                )
            except Exception as exc:
                if "exists" in str(exc).lower():
                    continue
                logger.warning("v3 记忆 payload 索引创建失败 field=%s: %s", field, exc)

    async def _delete_points(self, vector_ids: list[Any]) -> None:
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
            logger.warning("v3 记忆向量清理失败 n=%d: %s", len(ids), exc)



    async def _apply_get(self, op: GetOp) -> Item | None:
        row = await self._get_row(_namespace_key(op.namespace), op.key)
        if row is None:
            return None
        return _row_to_item(row)

    async def _get_row(self, ns_key: str, key: str) -> dict[str, Any] | None:
        async with async_session() as session:
            result = await session.execute(_GET_SQL, {"ns_key": ns_key, "key": key})
            row = result.mappings().first()
        return dict(row) if row else None



    async def _apply_search(self, op: SearchOp) -> list[SearchItem]:
        if op.query:
            return await self._semantic_search(op)
        return await self._filtered_search(op)

    async def _filtered_search(self, op: SearchOp) -> list[SearchItem]:
        """无 query：PG 前缀 + filter 等值过滤，按 updated_at 降序（稳定序）。"""
        sql, params = _build_filter_sql(op)
        sql = sql_text(sql + " ORDER BY updated_at DESC LIMIT :limit OFFSET :offset")
        params.update({"limit": op.limit, "offset": op.offset})
        async with async_session() as session:
            result = await session.execute(sql, params)
            rows = result.mappings().all()
        return [_row_to_search_item(row, score=None) for row in rows]

    async def _semantic_search(self, op: SearchOp) -> list[SearchItem]:
        """带 query：Qdrant 语义检索 → 回查 PG（权威行）→ 组装带分结果。

        降级路径（fail-open，全部 WARNING 留痕）：
        - 嵌入失败 / Qdrant 不可达 ⇒ 退化为「仅 PG 过滤」按 updated_at 降序；
        - 命中向量但 PG 行已删（孤儿）⇒ 跳过该点；
        - PG 行存在但 vector_id 为空（历史 fail-open 产物）⇒ 不参与语义命中。
        """
        namespace_prefix = tuple(op.namespace_prefix)
        query_vector: list[float] | None = None
        try:
            query_vector = await self.embedding_service.embed_query(op.query or "")
        except Exception as exc:
            logger.warning("v3 记忆检索嵌入失败，降级为仅 PG 过滤: %s", exc)
        hits: list[tuple[str, float]] = []
        if query_vector is not None:
            try:
                hits = await self._query_qdrant(namespace_prefix, query_vector, op.limit + op.offset)
            except Exception as exc:
                logger.warning("v3 记忆 Qdrant 检索失败，降级为仅 PG 过滤: %s", exc)
        if not hits:
            return await self._filtered_search(op)
        vector_ids = [vid for vid, _ in hits]
        score_by_vector = dict(hits)
        async with async_session() as session:
            result = await session.execute(_BY_VECTOR_IDS_SQL, {"vector_ids": vector_ids})
            rows = [dict(r) for r in result.mappings().all()]
        by_vector = {r["vector_id"]: r for r in rows if r.get("vector_id")}
        items = [
            _row_to_search_item(by_vector[vid], score=score_by_vector[vid])
            for vid in vector_ids
            if vid in by_vector
        ]
        return items[op.offset : op.offset + op.limit]

    async def _query_qdrant(
        self, namespace_prefix: tuple[str, ...], query_vector: list[float], limit: int
    ) -> list[tuple[str, float]]:
        """namespace 前缀 → Qdrant payload 过滤（D3 约定：ns[1]=user_id, ns[2]=memory_type）。"""
        must: list[FieldCondition] = []
        if len(namespace_prefix) > 1 and namespace_prefix[1]:
            must.append(FieldCondition(key="user_id", match=MatchValue(value=namespace_prefix[1])))
        if len(namespace_prefix) > 2 and namespace_prefix[2]:
            must.append(
                FieldCondition(key="memory_type", match=MatchValue(value=namespace_prefix[2]))
            )
        response = await asyncio.to_thread(
            self.qdrant.query_points,
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=Filter(must=must) if must else None,
            limit=limit,
            with_payload=True,
        )
        out: list[tuple[str, float]] = []
        for point in response.points:
            out.append((str(point.id), float(getattr(point, "score", 0.0) or 0.0)))
        return out



    async def _apply_list_namespaces(self, op: ListNamespacesOp) -> list[tuple[str, ...]]:
        async with async_session() as session:
            result = await session.execute(_LIST_NS_SQL)
            namespaces = [tuple(r.namespace) for r in result.all()]
        for cond in op.match_conditions or ():
            path = tuple(cond.path)
            if cond.match_type == "prefix":
                namespaces = [ns for ns in namespaces if ns[: len(path)] == path]
            elif cond.match_type == "suffix":
                namespaces = [ns for ns in namespaces if ns[-len(path) :] == path]
        if op.max_depth:
            namespaces = list({ns[: op.max_depth] for ns in namespaces})
        out = sorted(namespaces)
        return out[op.offset : op.offset + op.limit]





def _dump_json(value: dict[str, Any]) -> str:
    import json

    return json.dumps(value, ensure_ascii=False, default=str)


def _row_to_item(row: dict[str, Any]) -> Item:
    return Item(
        value=dict(row["value"]),
        key=row["key"],
        namespace=tuple(row["namespace"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_search_item(row: dict[str, Any], score: float | None) -> SearchItem:
    return SearchItem(
        namespace=tuple(row["namespace"]),
        key=row["key"],
        value=dict(row["value"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        score=score,
    )


def _build_filter_sql(op: SearchOp) -> tuple[str, dict[str, Any]]:
    """SearchOp.filter → value->>key 等值条件（官方语义：顶层字段相等匹配）。"""
    extra = ""
    params: dict[str, Any] = {"prefix": _like_prefix(tuple(op.namespace_prefix))}
    for i, (fkey, fval) in enumerate((op.filter or {}).items()):
        extra += f" AND value->>:fkey_{i} = CAST(:fval_{i} AS text)"
        params[f"fkey_{i}"] = fkey
        params[f"fval_{i}"] = _filter_value_to_text(fval)
    return _SEARCH_SQL_TMPL.format(extra=extra), params


def _filter_value_to_text(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


__all__ = ["MemoryStore"]
