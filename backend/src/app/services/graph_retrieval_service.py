"""图谱召回与 PersonalRank chunk 打分服务。"""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict, deque
from typing import Any

import igraph as ig
from qdrant_client import QdrantClient
from qdrant_client.http.models import FieldCondition, Filter, MatchAny, MatchValue
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.knowledge import KnowledgeGraphTriple
from app.repositories.graph import GraphRepository
from app.services.embedding_service import EmbeddingService
from app.services.graph_projection import graph_collection_names
from app.services.indexing_service import _chunk_payload

ROLE_PERMISSION_LEVELS = {
    "visitor": {"public"},
    "docent": {"public", "internal"},
    "researcher": {"public", "internal", "research_only"},
    "admin": {"public", "internal", "research_only", "admin_only"},
}
PPR_DAMPING = 0.85
MAX_GRAPH_NODES = 10000






GRAPH_CANDIDATE_FLOOR_MARGIN = 0.20

logger = logging.getLogger(__name__)


class GraphRetrievalError(RuntimeError):
    """图谱召回依赖错误。"""


class GraphRetrievalService:
    """查询图谱向量，构建 2-hop 子图并用 PPR 给关联 chunk 打分。"""

    def __init__(
        self,
        session: AsyncSession,
        *,
        embedding_service: EmbeddingService | None = None,
        qdrant: QdrantClient | None = None,
    ):
        from app.db.qdrant import get_qdrant

        self.session = session
        self.repo = GraphRepository(session)
        self.embedding_service = embedding_service or EmbeddingService()
        self.qdrant = qdrant or get_qdrant()

    async def retrieve(
        self,
        query: str,
        kb_id: str,
        role: str,
        *,
        vector_hits: list[dict[str, Any]],
        graph_top_k: int = 20,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """返回图谱增强 chunk hits 与调试信息。"""
        top_k = min(graph_top_k, 10)
        items = await self.search_items(query, kb_id, role, top_k=top_k)
        seeds = self._seed_entities(vector_hits, items)
        isolated_seed_count = 0
        if seeds:


            connected = await self._connected_entity_ids(set(seeds))
            isolated_seed_count = sum(1 for entity_id in seeds if entity_id not in connected)
            seeds = {
                entity_id: weight
                for entity_id, weight in seeds.items()
                if entity_id in connected
            }
        debug = {
            "graph_entity_hits": sum(item.get("item_type") == "entity" for item in items),
            "graph_triple_hits": sum(item.get("item_type") == "triple" for item in items),
            "seed_entities": len(seeds),
        }
        if isolated_seed_count:
            debug["isolated_seed_entities_dropped"] = isolated_seed_count
        if not seeds:
            return [], debug
        chunks = await self._score_chunks(kb_id, role, seeds)
        debug["graph_chunk_hits"] = len(chunks)
        return chunks, debug

    async def _shared_graph_doc_scope(self, kb_id: str) -> dict[str, list[str]]:
        """目标库共享引用 → {源库: 被引用文档 id 列表}（图谱搜索按文档集合过滤）。"""
        rows = await self.repo.list_shared_import_sources(kb_id)
        scopes: dict[str, list[str]] = {}
        for row in rows:
            src_kb = str(row[0])
            doc_id = str(row[1])
            if (
                src_kb
                and src_kb != kb_id
                and doc_id
                and doc_id not in scopes.setdefault(src_kb, [])
            ):
                scopes[src_kb].append(doc_id)
        return scopes

    async def _search_kb_collections(
        self,
        *,
        vector: list[float],
        kb_id: str,
        role: str,
        top_k: int,
        document_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """在指定知识库的图谱向量集合中检索实体/三元组，可按文档集合过滤。"""
        entity_collection, triple_collection = graph_collection_names(kb_id)
        hits: list[dict[str, Any]] = []
        must = [FieldCondition(key="review_status", match=MatchValue(value="approved"))]
        if document_ids:
            must.append(FieldCondition(key="document_ids", match=MatchAny(any=list(document_ids))))
        for collection, item_type in (
            (entity_collection, "entity"),
            (triple_collection, "triple"),
        ):
            if not await asyncio.to_thread(self.qdrant.collection_exists, collection):
                continue
            response = await asyncio.to_thread(
                self.qdrant.query_points,
                collection_name=collection,
                query=vector,
                query_filter=Filter(
                    must=must,
                    should=[
                        FieldCondition(key="permission_level", match=MatchValue(value=value))
                        for value in sorted(ROLE_PERMISSION_LEVELS[role])
                    ],
                ),
                limit=top_k,
                with_payload=True,
            )
            for point in response.points:
                payload = dict(point.payload or {})
                payload.update({"item_type": item_type, "graph_score": float(point.score)})
                hits.append(payload)
        return hits

    async def search_items(
        self,
        query: str,
        kb_id: str,
        role: str,
        *,
        top_k: int,
    ) -> list[dict[str, Any]]:
        """按当前角色召回已审核实体与三元组；共享引用目标库会展开到源库图谱并按文档过滤。

        孤立实体（未参与任何 approved 三元组）命中会被直接舍弃：它们无法证明
        任何事实，只会污染检索种子与图搜索结果。
        """
        vector = await self.embedding_service.embed_query(query)
        hits = await self._search_kb_collections(vector=vector, kb_id=kb_id, role=role, top_k=top_k)
        shared_scopes = await self._shared_graph_doc_scope(kb_id)
        for src_kb, doc_ids in shared_scopes.items():
            hits.extend(
                await self._search_kb_collections(
                    vector=vector,
                    kb_id=src_kb,
                    role=role,
                    top_k=top_k,
                    document_ids=doc_ids,
                )
            )
        return await self._drop_isolated_entity_items(hits)

    async def _connected_entity_ids(self, entity_ids: set[str]) -> set[str]:
        """返回至少参与一条 approved 三元组的实体 ID（实体 ID 全局唯一，无需按库过滤）。"""
        if not entity_ids:
            return set()
        rows = await self.repo.connected_entity_pairs(entity_ids)
        connected: set[str] = set()
        for source_id, target_id in rows:
            connected.add(str(source_id))
            connected.add(str(target_id))
        return connected

    async def _drop_isolated_entity_items(
        self, hits: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """检索期兜底：舍弃孤立实体命中（向量索引中可能残留历史孤立实体投影）。"""
        entity_ids = {
            str(item.get("id"))
            for item in hits
            if item.get("item_type") == "entity" and item.get("id")
        }
        if not entity_ids:
            return hits
        connected = await self._connected_entity_ids(entity_ids)
        dropped = entity_ids - connected
        if not dropped:
            return hits
        logger.debug(
            "图谱检索舍弃孤立实体命中 %d 个（未参与任何 approved 三元组）: %s",
            len(dropped),
            sorted(dropped),
        )
        return [
            item
            for item in hits
            if item.get("item_type") != "entity" or str(item.get("id")) not in dropped
        ]

    async def search_triple_candidates(
        self,
        query: str,
        kb_id: str,
        role: str,
        *,
        top_k: int,
        document_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """返回可进入统一 rerank 的三元组候选，并回连 approved 原文证据。"""
        items = await self.search_items(query, kb_id, role, top_k=min(top_k, 30))
        triple_items = {
            str(item.get("id")): item
            for item in items
            if item.get("item_type") == "triple" and item.get("id")
        }


        reference_documents = set(document_ids or [])
        allowed_pairs: set[tuple[str, str]] = set()
        for item in triple_items.values():
            item_documents = {str(value) for value in item.get("document_ids") or [] if value}
            if reference_documents:
                item_documents &= reference_documents
            allowed_pairs.update((str(item.get("id")), document_id) for document_id in item_documents)
        allowed_document_ids = {document_id for _, document_id in allowed_pairs}
        if not triple_items:
            return []

        allowed = ROLE_PERMISSION_LEVELS.get(role, ROLE_PERMISSION_LEVELS["visitor"])
        rows = await self.repo.triple_candidates_with_evidence(allowed_pairs, allowed)

        candidate_keys = {
            (triple.source_entity_id, triple.relation_type)
            for triple, _, _, _, _ in rows
        }
        conflicting_targets: dict[tuple[str, str], set[str]] = defaultdict(set)
        if candidate_keys:
            conflict_rows = await self.repo.conflicting_triples(
                candidate_keys, allowed, allowed_document_ids
            )
            for _, source_entity_id, relation_type, target_entity_id, _ in conflict_rows:
                conflicting_targets[(source_entity_id, relation_type)].add(target_entity_id)

        candidates_by_id: dict[str, dict[str, Any]] = {}
        for triple, source, target, evidence, chunk in rows:
            graph_item = triple_items[triple.triple_id]
            confidence = evidence.confidence
            if confidence is None:
                raw_evidence = graph_item.get("evidence")
                confidence = float(raw_evidence.get("confidence") or 0.5) if isinstance(raw_evidence, dict) else 0.5
            payload = _chunk_payload(chunk)
            payload.update(
                {
                    "candidate_type": "graph_triple",
                    "candidate_id": f"graph_triple:{triple.triple_id}",
                    "triple_id": triple.triple_id,
                    "triple_statement": _triple_candidate_text(
                        source.name,
                        triple.relation_type,
                        target.name,
                        triple.content,
                    ),
                    "content": evidence.source_text,
                    "matched_content": evidence.source_text,
                    "score": float(graph_item.get("graph_score") or 0.0),
                    "graph_score": float(graph_item.get("graph_score") or 0.0),
                    "rerank_score": None,
                    "graph_confidence": max(0.0, min(float(confidence), 1.0)),
                    "claim_type": str(triple.claim_type or "claim"),
                    "sources": ["graph"],
                }
            )
            for field in ("context_id", "context_title_path", "context_page_start", "context_page_end"):
                payload.pop(field, None)
            previous = candidates_by_id.get(triple.triple_id)
            if previous is None or float(payload["graph_confidence"]) > float(previous["graph_confidence"]):
                candidates_by_id[triple.triple_id] = payload
        for payload in candidates_by_id.values():
            triple = next(row[0] for row in rows if row[0].triple_id == payload["triple_id"])
            identity = (triple.source_entity_id, triple.relation_type)
            multi_target = (
                len(conflicting_targets.get(identity, set())) > 1
                and _is_functional_relation(triple.relation_type)
            )
            disputed = triple.claim_type == "disputed"






            has_conflict = disputed
            conflicts = {
                conflict_triple_id
                for conflict_triple_id, source_entity_id, relation_type, _, _ in (
                    (row[0], row[1], row[2], row[3], row[4]) for row in conflict_rows
                )
                if (source_entity_id, relation_type) == identity and conflict_triple_id != triple.triple_id
            } if candidate_keys else set()
            payload["graph_has_conflict"] = has_conflict
            payload["graph_multi_target"] = multi_target
            payload["graph_conflict_reason"] = (
                "disputed_claim"
                if disputed
                else None
            )
            payload["conflicting_triple_ids"] = sorted(conflicts)
        results = sorted(candidates_by_id.values(), key=lambda item: -float(item["score"]))



        if results:
            floor = float(results[0]["score"]) - GRAPH_CANDIDATE_FLOOR_MARGIN
            results = [item for item in results if float(item["score"]) >= floor]
        return results

    @staticmethod
    def _seed_entities(
        vector_hits: list[dict[str, Any]],
        graph_hits: list[dict[str, Any]],
    ) -> dict[str, float]:
        seeds: dict[str, float] = defaultdict(float)
        for hit in vector_hits:
            for rank, entity_id in enumerate(hit.get("ent_ids") or [], start=1):
                seeds[str(entity_id)] += 1.0 / rank
        for hit in graph_hits:
            if hit.get("item_type") == "entity":
                seeds[str(hit.get("id"))] += float(hit.get("graph_score") or 0.0)
            else:
                for field in ("source_id", "target_id"):
                    if hit.get(field):
                        seeds[str(hit[field])] += float(hit.get("graph_score") or 0.0) * 0.5
        return dict(seeds)

    async def _score_chunks(
        self,
        kb_id: str,
        role: str,
        seeds: dict[str, float],
    ) -> list[dict[str, Any]]:
        allowed = ROLE_PERMISSION_LEVELS.get(role, ROLE_PERMISSION_LEVELS["visitor"])
        scopes: list[tuple[str, list[str] | None]] = [(kb_id, None)]
        scopes.extend((source_kb, document_ids) for source_kb, document_ids in (await self._shared_graph_doc_scope(kb_id)).items())

        triple_by_id: dict[str, KnowledgeGraphTriple] = {}
        for scope_kb_id, document_ids in scopes:
            scope_triples = await self.repo.visible_scope_triples(scope_kb_id, allowed, document_ids)
            for triple in scope_triples:
                triple_by_id[triple.triple_id] = triple

        triples = list(triple_by_id.values())
        adjacency: dict[str, list[tuple[str, KnowledgeGraphTriple]]] = defaultdict(list)
        for triple in triples:
            adjacency[triple.source_entity_id].append((triple.target_entity_id, triple))
            adjacency[triple.target_entity_id].append((triple.source_entity_id, triple))

        visited = set(seeds)
        queue = deque((entity_id, 0) for entity_id in seeds)
        retained_triples: list[KnowledgeGraphTriple] = []
        while queue and len(visited) < MAX_GRAPH_NODES:
            entity_id, depth = queue.popleft()
            if depth >= 2:
                continue
            for neighbor, triple in adjacency.get(entity_id, []):
                retained_triples.append(triple)
                if neighbor not in visited and len(visited) < MAX_GRAPH_NODES:
                    visited.add(neighbor)
                    queue.append((neighbor, depth + 1))

        mention_rows: dict[str, tuple] = {}
        for scope_kb_id, document_ids in scopes:
            rows = await self.repo.visible_scope_mentions(scope_kb_id, visited, allowed, document_ids)
            for mention, chunk in rows:
                mention_rows[mention.mention_id] = (mention, chunk)

        mentions = list(mention_rows.values())
        if not mentions:


            return []
        retained_triples = list({triple.triple_id: triple for triple in retained_triples}.values())
        vertices = [*visited, *(chunk.chunk_id for _, chunk in mentions)]
        vertex_ids = {vertex: index for index, vertex in enumerate(vertices)}
        graph = ig.Graph(n=len(vertices), directed=True)
        graph.vs["name"] = vertices
        for triple in retained_triples:
            source = vertex_ids.get(triple.source_entity_id)
            target = vertex_ids.get(triple.target_entity_id)
            if source is not None and target is not None:
                confidence = float((triple.evidence or {}).get("confidence") or 0.5)
                graph.add_edge(source, target, weight=max(confidence, 0.1))
                graph.add_edge(target, source, weight=max(confidence, 0.1))
        for mention, _ in mentions:
            entity_index = vertex_ids.get(mention.entity_id)
            chunk_index = vertex_ids.get(mention.chunk_id)
            if entity_index is not None and chunk_index is not None:
                graph.add_edge(entity_index, chunk_index, weight=0.8)
                graph.add_edge(chunk_index, entity_index, weight=0.5)

        reset = [0.0] * len(vertices)
        total_weight = sum(seeds.get(entity_id, 0.0) for entity_id in visited)
        if total_weight <= 0:
            return []
        for entity_id in visited:
            reset[vertex_ids[entity_id]] = seeds.get(entity_id, 0.0) / total_weight
        scores = graph.personalized_pagerank(
            reset=reset,
            damping=PPR_DAMPING,
            weights="weight",
            implementation="prpack",
        )
        chunk_rows = {chunk.chunk_id: chunk for _, chunk in mentions}
        hits = []
        for chunk_id, chunk in chunk_rows.items():
            score = float(scores[vertex_ids[chunk_id]])
            if score <= 0:
                continue
            hits.append({**_chunk_payload(chunk), "score": score, "graph_score": score})
        return sorted(hits, key=lambda row: -float(row["score"]))


def _triple_candidate_text(
    source_name: str,
    relation_type: str,
    target_name: str,
    claim: str,
) -> str:
    """把三元组转换为与查询语义直接相关的 rerank 短句。"""
    statement = str(claim or "").strip()
    if not statement:
        statement = f"{source_name}的{relation_type}是{target_name}。"
    return statement or f"{source_name}的{relation_type}是{target_name}。"


def _is_functional_relation(relation_type: str) -> bool:
    """判断关系是否原则上只允许一个目标；多值关系不视为自动冲突。"""
    relation = str(relation_type or "").strip().lower()
    return relation in {
        "是", "为", "属于", "不属于", "位于", "不位于", "等同于",
        "年代为", "始建年代为", "结束年代为", "文化性质为", "所属",
    }
