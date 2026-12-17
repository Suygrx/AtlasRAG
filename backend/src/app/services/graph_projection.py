"""Neo4j 与图谱 Qdrant 的正式图谱投影服务。"""

from __future__ import annotations

import asyncio
import json
import re
import uuid
from collections.abc import Awaitable, Callable, Iterable
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PointStruct,
    VectorParams,
)

from app.services.embedding_service import EmbeddingService

GraphQueryRunner = Callable[..., Awaitable[Any]]
PERMISSION_RANK = {"public": 0, "internal": 1, "research_only": 2, "admin_only": 3}


class GraphProjectionError(RuntimeError):
    """图谱投影写入失败。"""


class GraphProjectionService:
    """仅把人工 approved 的实体与三元组发布到正式外部图谱。"""

    def __init__(
        self,
        *,
        embedding_service: EmbeddingService | None = None,
        qdrant: QdrantClient | None = None,
        neo4j_run: GraphQueryRunner | None = None,
    ):
        from app.db.neo4j import neo4j_driver
        from app.db.qdrant import get_qdrant

        self.embedding_service = embedding_service or EmbeddingService()
        self.qdrant = qdrant or get_qdrant()
        if neo4j_run is None:

            async def default_neo4j_run(query: str, **parameters: Any) -> None:
                async with neo4j_driver.session() as session:
                    result = await session.run(query, parameters)
                    await result.consume()

            self.neo4j_run = default_neo4j_run
        else:
            self.neo4j_run = neo4j_run

    async def publish_document(
        self,
        kb_id: str,
        document_id: str,
        entities: Iterable[Any],
        triples: Iterable[Any],
    ) -> dict[str, int]:
        """整文档幂等发布，先清旧投影再写入 approved 数据。"""
        entity_rows = list(entities)
        triple_rows = [triple for triple in triples if triple.review_status == "approved"]
        await self.delete_document(kb_id, document_id)
        if not triple_rows:
            return {"entities": 0, "triples": 0}
        for triple in triple_rows:
            triple._document_ids = [document_id]
        used_ids = {triple.source_entity_id for triple in triple_rows} | {
            triple.target_entity_id for triple in triple_rows
        }
        approved_entities = [entity for entity in entity_rows if entity.entity_id in used_ids]
        await self.index_entities(kb_id, approved_entities, [document_id])
        await self.index_triples(kb_id, triple_rows, {row.entity_id: row for row in approved_entities})
        return {"entities": len(approved_entities), "triples": len(triple_rows)}

    async def index_entities(
        self,
        kb_id: str,
        entities: Iterable[Any],
        document_ids: list[str],
    ) -> int:
        """向图谱实体 collection 与 Neo4j 写入 approved 实体。"""
        rows = [entity for entity in entities if entity.review_status == "approved"]
        if not rows:
            return 0
        vectors = await self.embedding_service.embed_documents([_entity_text(row) for row in rows])
        collection = _entity_collection(kb_id)
        await self._ensure_collection(collection, len(vectors[0]))
        await self._upsert_graph_points(collection, rows, vectors, "entity", document_ids)
        await self._write_neo4j_entities(_neo4j_namespace(kb_id), rows, document_ids)
        return len(rows)

    async def index_triples(
        self,
        kb_id: str,
        triples: Iterable[Any],
        entities_by_id: dict[str, Any],
    ) -> int:
        """向三元组 collection 写向量，并 MERGE Neo4j 关系。"""
        rows = [triple for triple in triples if triple.review_status == "approved"]
        if not rows:
            return 0
        needed_ids = {triple.source_entity_id for triple in rows} | {triple.target_entity_id for triple in rows}
        entities = [entities_by_id[entity_id] for entity_id in sorted(needed_ids) if entity_id in entities_by_id]
        if len(entities) != len(needed_ids):
            missing = sorted(needed_ids - set(entities_by_id))
            raise GraphProjectionError(f"三元组缺少端点实体: {', '.join(missing)}")
        vectors = await self.embedding_service.embed_documents([triple.content for triple in rows])
        collection = _triple_collection(kb_id)
        await self._ensure_collection(collection, len(vectors[0]))
        document_ids = await _document_ids(rows)
        await self._upsert_graph_points(collection, rows, vectors, "triple", document_ids)
        await self._write_neo4j_entities(_neo4j_namespace(kb_id), entities, document_ids)
        await self._write_neo4j_triples(_neo4j_namespace(kb_id), rows)
        return len(rows)

    async def delete_document(self, kb_id: str, document_id: str) -> None:
        """删除文档在 Neo4j 与两个图谱 collection 的投影。"""
        namespace = _neo4j_namespace(kb_id)
        for collection_name in (_entity_collection(kb_id), _triple_collection(kb_id)):
            if await asyncio.to_thread(self.qdrant.collection_exists, collection_name):
                await asyncio.to_thread(
                    self.qdrant.delete,
                    collection_name=collection_name,
                    points_selector=Filter(
                        must=[FieldCondition(key="document_ids", match=MatchValue(value=document_id))]
                    ),
                )
        await self.neo4j_run(
            f"""
            MATCH (s:`{namespace}`)-[r:RELATED]->(t:`{namespace}`)
            WHERE $document_id IN r.document_ids
            SET r.document_ids = [item IN r.document_ids WHERE item <> $document_id]
            WITH r WHERE size(r.document_ids) = 0 DELETE r
            """,
            document_id=document_id,
        )
        await self.neo4j_run(
            f"""
            MATCH (n:`{namespace}`)
            WHERE $document_id IN coalesce(n.document_ids, [])
            SET n.document_ids = [item IN n.document_ids WHERE item <> $document_id]
            WITH n WHERE size(coalesce(n.document_ids, [])) = 0 AND NOT EXISTS {{ MATCH (n)-[]-() }}
            DELETE n
            """,
            document_id=document_id,
        )

    async def delete_knowledge_base(self, kb_id: str) -> None:
        """删除知识库在 Neo4j 与两个图谱 collection 的全部投影。"""
        namespace = _neo4j_namespace(kb_id)
        for collection_name in (_entity_collection(kb_id), _triple_collection(kb_id)):
            if await asyncio.to_thread(self.qdrant.collection_exists, collection_name):
                await asyncio.to_thread(
                    self.qdrant.delete_collection,
                    collection_name=collection_name,
                )
        await self.neo4j_run(
            f"""
            MATCH (n:`{namespace}`)
            DETACH DELETE n
            """
        )

    async def delete_item(
        self,
        kb_id: str,
        item_type: str,
        item_id: str,
        *,
        document_ids: list[str] | None = None,
    ) -> None:
        """拒绝或撤销审核时删除单个实体/三元组投影。"""
        collection = _entity_collection(kb_id) if item_type == "entity" else _triple_collection(kb_id)
        if await asyncio.to_thread(self.qdrant.collection_exists, collection):
            must = [FieldCondition(key="id", match=MatchValue(value=item_id))]
            if document_ids:
                must.append(FieldCondition(key="document_ids", match=MatchValue(value=document_ids[0])))
            await asyncio.to_thread(
                self.qdrant.delete,
                collection_name=collection,
                points_selector=Filter(must=must),
            )
        namespace = _neo4j_namespace(kb_id)
        if item_type == "triple":
            await self.neo4j_run(
                "MATCH ()-[r:RELATED {triple_id: $item_id}]->() DELETE r",
                item_id=item_id,
            )
        else:
            await self.neo4j_run(
                f"""
                MATCH (n:`{namespace}` {{entity_id: $item_id}})
                OPTIONAL MATCH (n)-[r:RELATED]-()
                WITH n, collect(r) AS relations WHERE size(relations) = 0 DELETE n
                """,
                item_id=item_id,
            )

    async def delete_items(
        self,
        kb_id: str,
        item_type: str,
        item_ids: list[str],
        *,
        batch_size: int = 1000,
    ) -> None:
        """批量删除实体/三元组投影（孤立实体清理等大规模场景）。

        Qdrant 用 MatchAny 过滤、Neo4j 用 IN 列表，各自按 batch_size 分批，
        避免逐条调用的数万次网络往返把请求拖到超时。
        Neo4j 不依赖索引：无索引时 UNWIND + 逐行 MATCH({entity_id}) 会退化为
        每批 N 次标签全扫描（7 万实体 × 70 批 = 数百万次节点访问必然超时），
        IN 列表让每批只做一次扫描；同时幂等创建 entity_id 索引（首次后台构建），
        让本库后续发布 MERGE 与单条删除逐步走索引。
        """
        if not item_ids:
            return
        collection = _entity_collection(kb_id) if item_type == "entity" else _triple_collection(kb_id)
        if await asyncio.to_thread(self.qdrant.collection_exists, collection):
            for start in range(0, len(item_ids), batch_size):
                await asyncio.to_thread(
                    self.qdrant.delete,
                    collection_name=collection,
                    points_selector=Filter(
                        must=[
                            FieldCondition(
                                key="id", match=MatchAny(any=item_ids[start : start + batch_size])
                            )
                        ]
                    ),
                )
        namespace = _neo4j_namespace(kb_id)
        if item_type == "entity":
            await self.neo4j_run(
                f"CREATE INDEX IF NOT EXISTS FOR (n:`{namespace}`) ON (n.entity_id)"
            )
        for start in range(0, len(item_ids), batch_size):
            batch = item_ids[start : start + batch_size]
            if item_type == "triple":
                await self.neo4j_run(
                    "MATCH ()-[r:RELATED]->() WHERE r.triple_id IN $ids DELETE r",
                    ids=batch,
                )
            else:
                await self.neo4j_run(
                    f"""
                    MATCH (n:`{namespace}`)
                    WHERE n.entity_id IN $ids
                    OPTIONAL MATCH (n)-[r:RELATED]-()
                    WITH n, collect(r) AS relations WHERE size(relations) = 0 DELETE n
                    """,
                    ids=batch,
                )

    async def subgraph(
        self,
        kb_id: str,
        *,
        entity_ids: list[str] | None = None,
        keyword: str | None = None,
        depth: int = 1,
        limit: int = 200,
    ) -> dict[str, list[dict[str, Any]]]:
        """从 Neo4j 读取 approved 子图，深度和节点数受调用方约束。"""
        namespace = _neo4j_namespace(kb_id)
        depth = min(max(depth, 1), 3)
        limit = min(max(limit, 1), 10000)
        result = await self.neo4j_run(
            f"""
            MATCH path = (start:`{namespace}`)-[r:RELATED*1..{depth}]-(end:`{namespace}`)
            WHERE (size($entity_ids) = 0 OR start.entity_id IN $entity_ids)
              AND ($keyword = '' OR toLower(start.name) CONTAINS toLower($keyword)
                   OR toLower(end.name) CONTAINS toLower($keyword)
                   OR any(rel IN relationships(path) WHERE toLower(rel.content) CONTAINS toLower($keyword)))
            RETURN DISTINCT start, end, relationships(path) AS relations
            LIMIT $limit
            """,
            entity_ids=entity_ids or [],
            keyword=keyword or "",
            limit=limit,
        )
        rows = getattr(result, "data", result) if result is not None else []
        nodes: dict[str, dict[str, Any]] = {}
        edges: dict[str, dict[str, Any]] = {}
        for row in rows if isinstance(rows, list) else []:
            for node in (row.get("start"), row.get("end")):
                if isinstance(node, dict) and node.get("entity_id"):
                    nodes[str(node["entity_id"])] = node
            for relation in row.get("relations", []):
                if isinstance(relation, dict) and relation.get("triple_id"):
                    edges[str(relation["triple_id"])] = relation
        return {"nodes": list(nodes.values())[:limit], "edges": list(edges.values())[: limit * 2]}

    async def _ensure_collection(self, collection_name: str, dimension: int) -> None:
        exists = await asyncio.to_thread(self.qdrant.collection_exists, collection_name)
        if exists:
            existing = await self.embedding_service.ensure_collection_size(collection_name, self.qdrant)
            if existing != dimension:
                raise GraphProjectionError(f"图谱向量维度不匹配: {collection_name}")
            return
        await asyncio.to_thread(
            self.qdrant.create_collection,
            collection_name=collection_name,
            vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
        )

    async def _upsert_graph_points(
        self,
        collection_name: str,
        rows: list[Any],
        vectors: list[list[float]],
        item_type: str,
        document_ids: list[str],
    ) -> None:
        points = [
            PointStruct(
                id=_point_id(document_id, item.entity_id if item_type == "entity" else item.triple_id),
                vector=vector,
                payload=_graph_payload(item, item_type, [document_id], _item_permission(item)),
            )
            for item, vector in zip(rows, vectors, strict=True)
            for document_id in document_ids
        ]
        if points:
            await asyncio.to_thread(
                self.qdrant.upsert,
                collection_name=collection_name,
                points=points,
                wait=True,
            )

    async def _write_neo4j_entities(
        self,
        namespace: str,
        entities: list[Any],
        document_ids: list[str],
    ) -> None:
        entity_rows = [
            {
                "entity_id": entity.entity_id,
                "name": entity.name,
                "label": entity.label,
                "aliases": entity.aliases or [],
                "attributes": json.dumps(entity.attributes or [], ensure_ascii=False),
                "document_ids": document_ids,
            }
            for entity in entities
        ]
        await self.neo4j_run(
            f"""
            UNWIND $entities AS entity
            UNWIND entity.document_ids AS document_id
            MERGE (n:`{namespace}` {{entity_id: entity.entity_id}})
            SET n.name = entity.name,
                n.label = entity.label,
                n.aliases = entity.aliases,
                n.attributes = entity.attributes,
                n.document_ids = CASE
                    WHEN document_id IN coalesce(n.document_ids, []) THEN n.document_ids
                    ELSE coalesce(n.document_ids, []) + document_id
                END
            """,
            entities=entity_rows,
        )

    async def _write_neo4j_triples(self, namespace: str, triples: list[Any]) -> None:
        triple_rows = [
            {
                "triple_id": triple.triple_id,
                "source_entity_id": triple.source_entity_id,
                "target_entity_id": triple.target_entity_id,
                "relation_type": triple.relation_type,
                "content": triple.content,
                "claim_type": triple.claim_type,
                "document_ids": getattr(triple, "_document_ids", None)
                or [triple.evidence.get("chunk_id", "")] if isinstance(triple.evidence, dict) else [],
            }
            for triple in triples
        ]
        await self.neo4j_run(
            f"""
            UNWIND $triples AS triple
            UNWIND triple.document_ids AS document_id
            MATCH (s:`{namespace}` {{entity_id: triple.source_entity_id}})
            MATCH (t:`{namespace}` {{entity_id: triple.target_entity_id}})
            MERGE (s)-[r:RELATED {{triple_id: triple.triple_id}}]->(t)
            SET r.relation_type = triple.relation_type,
                r.content = triple.content,
                r.claim_type = triple.claim_type,
                r.review_status = 'approved',
                r.document_ids = CASE
                    WHEN document_id IN coalesce(r.document_ids, []) THEN r.document_ids
                    ELSE coalesce(r.document_ids, []) + document_id
                END
            """,
            triples=triple_rows,
        )


def graph_collection_names(kb_id: str) -> tuple[str, str]:
    """返回实体与三元组 collection 名称。"""
    return _entity_collection(kb_id), _triple_collection(kb_id)


def _entity_collection(kb_id: str) -> str:
    return f"kb_{_safe_kb_id(kb_id)}_graph_entities"


def _triple_collection(kb_id: str) -> str:
    return f"kb_{_safe_kb_id(kb_id)}_graph_triples"


def _safe_kb_id(kb_id: str) -> str:
    normalized = str(kb_id or "").strip().lower()
    if not re.fullmatch(r"[a-z0-9_-]+", normalized):
        raise GraphProjectionError("kb_id 只能包含小写字母、数字、下划线和连字符")
    return normalized


def _neo4j_namespace(kb_id: str) -> str:
    return f"KB_{_safe_kb_id(kb_id).upper().replace('-', '_')}"


def _point_id(document_id: str, item_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"atlasrag:graph:{document_id}:{item_id}"))


async def _document_ids(rows: list[Any]) -> list[str]:
    ids = getattr(rows[0], "_document_ids", None) if rows else None
    if ids:
        return list(ids)
    evidence = rows[0].evidence if rows else {}
    chunk_id = evidence.get("chunk_id") if isinstance(evidence, dict) else None
    return [str(chunk_id)] if chunk_id else []


def _entity_text(entity: Any) -> str:
    attributes = entity.attributes or []
    return " ".join(
        [entity.name, *(str(value) for row in attributes if isinstance(row, dict) for value in row.values())]
    )


def _item_permission(item: Any) -> str:
    value = getattr(item, "_permission_level", None) or getattr(item, "permission_level", None)
    if isinstance(value, str) and value in PERMISSION_RANK:
        return value
    evidence = getattr(item, "evidence", None)
    levels = evidence.get("permission_levels", []) if isinstance(evidence, dict) else []
    valid = [level for level in levels if level in PERMISSION_RANK]
    return max(valid, key=lambda level: PERMISSION_RANK[level]) if valid else "admin_only"


def _graph_payload(
    item: Any,
    item_type: str,
    document_ids: list[str],
    permission_level: str,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "item_type": item_type,
        "id": item.entity_id if item_type == "entity" else item.triple_id,
        "kb_id": item.kb_id,
        "document_ids": document_ids,
        "review_status": item.review_status,
        "permission_level": permission_level,
    }
    if item_type == "entity":
        payload.update({"name": item.name, "label": item.label, "aliases": item.aliases or []})
    else:
        payload.update(
            {
                "content": item.content,
                "relation_type": item.relation_type,
                "claim_type": item.claim_type,
                "source_id": item.source_entity_id,
                "target_id": item.target_entity_id,
                "evidence": item.evidence or {},
            }
        )
    return payload
