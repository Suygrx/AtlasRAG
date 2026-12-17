"""知识图谱实体名称的 Elasticsearch 投影：为按名搜索/typeahead 提供毫秒级召回。

设计要点（与 chunk 共享索引 atlasrag_chunks 同思路）：
- 共享索引 atlasrag_graph_entities，kb_id 字段隔离；
- 只投影"名称检索"需要的最小字段（entity_id/kb_id/name/normalized_name/aliases/label），
  审核与权限口径不在 ES 侧冗余——suggest 命中后由 PostgreSQL 权威可见性
  （mention 口径 + review_status=approved）复核，ES 短暂滞后不会造成越权或脏结果，
  因此实体审核状态翻转无需回写 ES；
- 文档 _id = entity_id（全表唯一），天然幂等覆盖；
- 删除知识库时 PG 侧级联删除实体，ES 残留文档因 kb_id 永远不会再进入任何
  查询范围（scope_kb_ids 只含现存库）而不可见，可由 rebuild 清理。
"""

from __future__ import annotations

import logging
from typing import Any

from elasticsearch import AsyncElasticsearch
from sqlalchemy.ext.asyncio import AsyncSession

from app.repositories.graph import GraphRepository

logger = logging.getLogger(__name__)


GRAPH_ENTITY_NAME_INDEX = "atlasrag_graph_entities"

NAME_INDEX_BATCH_SIZE = 500


def _name_index_mappings() -> dict[str, Any]:
    """实体名称索引的字段映射。

    text 字段使用 standard 分词器（CJK 逐字 unigram + 英文按词）：
    match_phrase 即可实现"按序包含"的中文名 substring 匹配，
    name.keyword 子字段配合 term/prefix 支持精确命中与前缀 typeahead。
    """
    return {
        "dynamic": "strict",
        "properties": {
            "entity_id": {"type": "keyword"},
            "kb_id": {"type": "keyword"},
            "name": {
                "type": "text",
                "analyzer": "standard",
                "fields": {"keyword": {"type": "keyword"}},
            },
            "normalized_name": {"type": "text", "analyzer": "standard"},
            "aliases": {"type": "text", "analyzer": "standard"},
            "label": {"type": "keyword"},
        },
    }


def _entity_name_payload(entity: Any) -> dict[str, Any]:
    """把实体行转成 ES 文档（只保留名称检索所需字段）。"""
    return {
        "entity_id": entity.entity_id,
        "kb_id": entity.kb_id,
        "name": entity.name,
        "normalized_name": entity.normalized_name,
        "aliases": [str(alias) for alias in (entity.aliases or [])],
        "label": entity.label,
    }


class GraphNameIndexService:
    """维护并查询图谱实体名称的 ES 投影。"""

    def __init__(self, *, elasticsearch: AsyncElasticsearch | None = None):
        from app.db.search_engine import get_es

        self.elasticsearch = elasticsearch or get_es()

    async def ensure_index(self) -> None:
        """幂等创建共享索引。"""
        if not await self.elasticsearch.indices.exists(index=GRAPH_ENTITY_NAME_INDEX):
            try:
                await self.elasticsearch.indices.create(
                    index=GRAPH_ENTITY_NAME_INDEX,
                    mappings=_name_index_mappings(),
                    settings={"number_of_shards": 1, "number_of_replicas": 0},
                )
            except Exception:

                if not await self.elasticsearch.indices.exists(index=GRAPH_ENTITY_NAME_INDEX):
                    raise

    async def index_entities(self, entities: list[Any]) -> int:
        """按 entity_id 幂等 upsert 实体名称文档（不区分审核状态，可见性由查询期复核）。"""
        if not entities:
            return 0
        await self.ensure_index()
        operations: list[dict[str, Any]] = []
        for entity in entities:
            operations.append(
                {"index": {"_index": GRAPH_ENTITY_NAME_INDEX, "_id": entity.entity_id}}
            )
            operations.append(_entity_name_payload(entity))
        await self.elasticsearch.bulk(operations=operations, refresh="wait_for")
        return len(entities)

    async def delete_entities(self, entity_ids: list[str]) -> int:
        """按 entity_id 批量删除名称文档（孤立实体清理/重置等）。"""
        if not entity_ids:
            return 0
        if not await self.elasticsearch.indices.exists(index=GRAPH_ENTITY_NAME_INDEX):
            return 0
        operations: list[dict[str, Any]] = []
        for entity_id in entity_ids:
            operations.append({"delete": {"_index": GRAPH_ENTITY_NAME_INDEX, "_id": entity_id}})
        response = await self.elasticsearch.bulk(operations=operations, refresh="wait_for")

        deleted = sum(
            1
            for item in (response.get("items") or [])
            for action in item.values()
            if action.get("result") == "deleted"
        )
        return int(deleted)

    async def delete_knowledge_base(self, kb_id: str) -> int:
        """删除某个知识库的全部名称文档（图谱重置等场景）。"""
        if not await self.elasticsearch.indices.exists(index=GRAPH_ENTITY_NAME_INDEX):
            return 0
        response = await self.elasticsearch.delete_by_query(
            index=GRAPH_ENTITY_NAME_INDEX,
            query={"term": {"kb_id": kb_id}},
            refresh=True,
        )
        return int(response.get("deleted") or 0)

    async def rebuild_knowledge_base(self, session: AsyncSession, kb_id: str, *, batch_size: int = NAME_INDEX_BATCH_SIZE) -> dict[str, int]:
        """全量重建某库的名称投影：先清旧文档，再按 keyset 分批流式写入。"""
        await self.ensure_index()
        deleted = await self.delete_knowledge_base(kb_id)
        indexed = 0
        cursor: str | None = None
        repo = GraphRepository(session)
        while True:
            rows = await repo.list_entity_page(kb_id, cursor, batch_size)
            if not rows:
                break
            await self.index_entities(list(rows))
            indexed += len(rows)
            cursor = rows[-1].entity_id
            if len(rows) < batch_size:
                break
        return {"deleted": deleted, "indexed": indexed}

    async def sync_document(self, session: AsyncSession, document_id: str) -> int:
        """图谱抽取任务完成后，同步本文档涉及实体的名称投影。

        实体可能被多个文档共享（复用行），按 mention 行反查本批涉及的实体全量重写。
        """
        repo = GraphRepository(session)
        entity_ids = await repo.entity_ids_by_document(document_id)
        if not entity_ids:
            return 0
        rows = await repo.list_entities_by_ids(entity_ids)
        return await self.index_entities(list(rows))

    async def search_names(
        self,
        scope_kb_ids: list[str],
        query: str,
        *,
        limit: int,
    ) -> list[dict[str, Any]]:
        """按名称/归一名/别名召回实体（ES 打分排序）。

        打分优先级：精确名 > 名字前缀 > 名字包含 > 归一名包含 > 别名包含 > 类型前缀。
        索引不存在（从未构建过图谱）时返回空列表，调用方可回退 PG 检索。
        """
        normalized = str(query or "").strip()
        if not normalized or not scope_kb_ids:
            return []
        if not await self.elasticsearch.indices.exists(index=GRAPH_ENTITY_NAME_INDEX):
            return []
        response = await self.elasticsearch.search(
            index=GRAPH_ENTITY_NAME_INDEX,
            size=max(1, min(limit, 50)),
            query={
                "bool": {
                    "filter": [{"terms": {"kb_id": scope_kb_ids}}],
                    "minimum_should_match": 1,
                    "should": [
                        {"term": {"name.keyword": {"value": normalized, "boost": 8}}},
                        {"prefix": {"name.keyword": {"value": normalized, "boost": 4}}},
                        {"match_phrase": {"name": {"query": normalized, "boost": 3}}},
                        {"match_phrase": {"normalized_name": {"query": normalized, "boost": 2}}},
                        {"match_phrase": {"aliases": {"query": normalized, "boost": 1.5}}},
                        {"prefix": {"label": {"value": normalized, "boost": 0.5}}},
                    ],
                }
            },
            _source=["entity_id", "name", "normalized_name", "aliases", "label"],
        )
        results: list[dict[str, Any]] = []
        for hit in response.get("hits", {}).get("hits", []):
            source = hit.get("_source") or {}
            if not source.get("entity_id"):
                continue
            results.append(
                {
                    "entity_id": str(source["entity_id"]),
                    "name": str(source.get("name") or ""),
                    "normalized_name": str(source.get("normalized_name") or ""),
                    "aliases": [str(alias) for alias in source.get("aliases") or []],
                    "label": str(source.get("label") or ""),
                    "score": float(hit.get("_score") or 0.0),
                }
            )
        return results
