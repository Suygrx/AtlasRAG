"""向量、关键词与混合检索服务。"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Iterable
from typing import Any

from elasticsearch import AsyncElasticsearch
from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    Range,
)
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.observability import observe
from app.knowledge.base import KnowledgeBase
from app.models.knowledge import (
    KnowledgeBase as KnowledgeBaseModel,
)
from app.models.knowledge import (
    KnowledgeChunk,
    KnowledgeChunkContext,
    KnowledgeFile,
    KnowledgeFileImport,
)
from app.schemas.search import SearchRequest
from app.services.common_kb_service import COMMON_KB_NAME
from app.services.embedding_service import EmbeddingService
from app.services.graph_retrieval_service import (
    GraphRetrievalError,
    GraphRetrievalService,
)
from app.services.reranker_service import RerankerService

DEFAULT_SEARCH_PARAMS = {
    "mode": "hybrid",
    "final_top_k": 10,
    "recall_top_k": 50,
    "bm25_top_k": 50,
    "similarity_threshold": 0.2,
    "use_reranker": True,
    "fusion_strategy": "cross_encoder",
    "rerank_top_k": 50,
    "use_graph_retrieval": False,
    "graph_top_k": 20,
    "graph_weight": 1.0,
    "rrf_k": 60,
}

logger = logging.getLogger(__name__)
ROLE_PERMISSION_LEVELS = {
    "visitor": {"public"},
    "docent": {"public", "internal"},
    "researcher": {"public", "internal", "research_only"},
    "admin": {"public", "internal", "research_only", "admin_only"},
}
GATE_FIELDS = ("review_status", "rag_enabled", "archived")


GRAPH_TRUST_CORROBORATION_THRESHOLD = 0.5


class RetrievalError(RuntimeError):
    """检索服务输入或外部依赖错误。"""


class KnowledgeBaseNotFound(RetrievalError):
    """检索目标知识库不存在。"""















_RERANK_BONUS_SCALE = 0.4
_RERANK_SUPPORT_SHARE = 0.4
_RERANK_RELIABILITY_SHARE = 0.4
_RERANK_CORROBORATION_SHARE = 0.2
_RERANK_CONFLICT_PENALTY_LOGITS = 0.5
_RERANK_WINDOW_GRAPH_SHARE = 0.6
_GRAPH_DOC_REPLACE_MAX_GAP_LOGITS = 1.5


class RetrievalService:
    """在 Qdrant/ES 召回阶段完成权限过滤，再统一 RRF 与 rerank。"""

    def __init__(
        self,
        session: AsyncSession,
        *,
        embedding_service: EmbeddingService | None = None,
        reranker_service: RerankerService | None = None,
        qdrant: QdrantClient | None = None,
        elasticsearch: AsyncElasticsearch | None = None,
        graph_retrieval: GraphRetrievalService | None = None,
    ):
        from app.db.qdrant import get_qdrant
        from app.db.search_engine import get_es

        self.session = session
        self.embedding_service = embedding_service or EmbeddingService()
        self.reranker_service = reranker_service or RerankerService()
        self.qdrant = qdrant or get_qdrant()
        self.elasticsearch = elasticsearch or get_es()
        self.graph_retrieval = graph_retrieval

    @observe(name="retrieval.search")
    async def search(self, request: SearchRequest, user: dict, *, debug: bool = False) -> dict[str, Any]:
        """执行检索并返回结构化 metadata 与 citations。"""
        role = _user_role(user)
        kb_ids, default_params = await self._resolve_kbs(request.kb_id, user)
        if not kb_ids:
            return _empty_response(request, [], debug=debug, role=role, filters=[])
        params = _effective_params(request, default_params)
        if request.year_from is not None and request.year_to is not None and request.year_from > request.year_to:
            raise RetrievalError("year_from 不能大于 year_to")

        vector_hits: list[dict[str, Any]] = []
        keyword_hits: list[dict[str, Any]] = []
        graph_hits: list[dict[str, Any]] = []
        graph_debug: dict[str, Any] = {}
        if params["mode"] not in {"vector", "keyword", "hybrid"}:
            raise RetrievalError("不支持的检索模式")

        use_graph = bool(params["use_graph_retrieval"])
        shared_units = await self._resolve_shared_units(request.kb_id, kb_ids)
        vector_tasks = (
            [
                self._vector_search(request, kb_ids, role, params)
            ]
            if params["mode"] in {"vector", "hybrid"}
            else []
        )
        keyword_tasks = (
            [self._keyword_search(request, kb_ids, role, params)]
            if params["mode"] in {"keyword", "hybrid"}
            else []
        )


        if params["mode"] in {"vector", "hybrid"}:
            vector_tasks.extend(
                self._vector_search(
                    request,
                    [unit["kb_id"]],
                    role,
                    params,
                    document_ids=unit["document_ids"],
                )
                for unit in shared_units
            )
        if params["mode"] in {"keyword", "hybrid"}:
            keyword_tasks.extend(
                self._keyword_search(
                    request,
                    [unit["kb_id"]],
                    role,
                    params,
                    document_ids=unit["document_ids"],
                )
                for unit in shared_units
            )

        if params["fusion_strategy"] == "cross_encoder":
            graph_tasks = (
                [self._graph_triple_search(request.query, kb_ids, role, use_graph, int(params["graph_top_k"]))]
                if use_graph
                else []
            )
            graph_tasks.extend(
                self._graph_triple_search(
                    request.query,
                    [unit["kb_id"]],
                    role,
                    use_graph,
                    int(params["graph_top_k"]),
                    document_ids=unit["document_ids"],
                )
                for unit in shared_units
            )
            vector_groups, keyword_groups, graph_groups = await asyncio.gather(
                asyncio.gather(*vector_tasks) if vector_tasks else _no_hits(),
                asyncio.gather(*keyword_tasks) if keyword_tasks else _no_hits(),
                asyncio.gather(*graph_tasks) if graph_tasks else _no_hits(),
            )
            vector_hits = [hit for group in vector_groups for hit in group]
            keyword_hits = [hit for group in keyword_groups for hit in group]
            graph_hits = [hit for group in graph_groups for hit in group]
            _annotate_cross_source_corroboration(vector_hits, keyword_hits, graph_hits)
            graph_debug = {
                "graph_triple_hits": len(graph_hits),
                "graph_candidate_type": "triple",
                "cross_validated_graph_hits": sum(
                    float(item.get("corroboration_score") or 0) >= 1.0 for item in graph_hits
                ),
                "same_document_graph_hits": sum(
                    0 < float(item.get("corroboration_score") or 0) < 1.0 for item in graph_hits
                ),
                "graph_only_hits": sum(float(item.get("corroboration_score") or 0) <= 0 for item in graph_hits),
                "conflicting_graph_hits": sum(bool(item.get("graph_has_conflict")) for item in graph_hits),
            }
        else:
            vector_groups, keyword_groups = await asyncio.gather(
                asyncio.gather(*vector_tasks) if vector_tasks else _no_hits(),
                asyncio.gather(*keyword_tasks) if keyword_tasks else _no_hits(),
            )
            vector_hits = [hit for group in vector_groups for hit in group]
            keyword_hits = [hit for group in keyword_groups for hit in group]
            if use_graph:

                try:
                    graph_hits, graph_debug = await self._graph_search(
                        request,
                        kb_ids,
                        role,
                        vector_hits,
                        int(params["graph_top_k"]),
                    )
                except GraphRetrievalError as exc:
                    raise RetrievalError(f"图谱检索失败: {exc}") from exc

        fused = _rrf_fuse(
            vector_hits,
            keyword_hits,
            graph_hits,
            rrf_k=int(params["rrf_k"]),
            graph_weight=float(params["graph_weight"]),
        )
        final_top_k = int(params["final_top_k"])
        if params["fusion_strategy"] == "cross_encoder":
            pool = await self._cross_encoder_rerank(
                request.query,
                fused,
                use_reranker=bool(params["use_reranker"]),
                rerank_top_k=int(params["rerank_top_k"]),
                final_top_k=final_top_k,
            )


            pool = await self._expand_parent_contexts(pool)
            results = _select_final_candidates(pool, final_top_k)
        else:
            pool = await self._apply_rerank(
                request.query,
                fused,
                bool(params["use_reranker"]),
                final_top_k,
            )
            pool = await self._expand_parent_contexts(pool)
            results = pool[:final_top_k]
        response = _empty_response(request, results, debug=debug, role=role, filters=[])
        if debug:
            response["debug"]["vector_hits"] = len(vector_hits)
            response["debug"]["keyword_hits"] = len(keyword_hits)
            response["debug"]["graph_hits"] = len(graph_hits)
            response["debug"]["fusion_strategy"] = params["fusion_strategy"]
            response["debug"]["rerank_top_k"] = int(params["rerank_top_k"])
            response["debug"].update(graph_debug)
            response["debug"]["selected_graph_candidates"] = sum(
                item.get("candidate_type") == "graph_triple" for item in results
            )
            response["debug"]["selected_document_candidates"] = sum(
                item.get("candidate_type") != "graph_triple" for item in results
            )
            response["debug"]["fused_hits"] = len(fused)
            response["debug"]["permission_levels"] = sorted(ROLE_PERMISSION_LEVELS[role])
            response["debug"]["shared_reference_units"] = len(shared_units)
            response["debug"]["shared_referenced_documents"] = sum(len(unit["document_ids"]) for unit in shared_units)
            response["debug"].update(await self._index_reconciliation(kb_ids))
        return response

    async def _index_reconciliation(self, kb_ids: list[str]) -> dict[str, Any]:
        """Debug-only 投影健康检查：对比 PG 活跃 chunk 与 Qdrant/ES 实际数量。

        目的：让 ES 因只读块等故障静默降级后，检索测试面板能直接看到
        投影缺口，而不是把 keyword_hits=0 误读为"没有匹配结果"。
        """
        reconciliation: dict[str, Any] = {"scope": "requested_kb_own_projection"}
        try:
            stmt = (
                select(func.count())
                .select_from(KnowledgeChunk)
                .where(
                    KnowledgeChunk.kb_id.in_(kb_ids),
                    KnowledgeChunk.review_status == "approved",
                    KnowledgeChunk.rag_enabled.is_(True),
                    KnowledgeChunk.archived.is_(False),
                )
            )
            reconciliation["expected_active_chunks"] = int(await self.session.scalar(stmt) or 0)
        except Exception:
            reconciliation["expected_active_chunks"] = None

        qdrant_points = 0
        for kb_id in kb_ids:
            collection = KnowledgeBase.vector_collection_name(kb_id)
            try:
                if await asyncio.to_thread(self.qdrant.collection_exists, collection):
                    info = await asyncio.to_thread(self.qdrant.get_collection, collection)
                    qdrant_points += int(getattr(info, "points_count", 0) or 0)
            except Exception:
                qdrant_points = None
                break
        reconciliation["qdrant_points"] = qdrant_points

        es_docs: int | None = 0
        try:
            index_name = KnowledgeBase.keyword_index_name(kb_ids[0])
            if await self.elasticsearch.indices.exists(index=index_name):
                response = await self.elasticsearch.count(
                    index=index_name,
                    query={"terms": {"kb_id": kb_ids}},
                )
                es_docs = int(response.get("count", 0) or 0)
        except Exception:
            es_docs = None
        reconciliation["es_documents"] = es_docs

        expected = reconciliation["expected_active_chunks"]
        if expected is not None and qdrant_points is not None and es_docs is not None:
            reconciliation["projection_healthy"] = qdrant_points == expected and es_docs == expected
        else:
            reconciliation["projection_healthy"] = None
        return reconciliation

    async def _resolve_kbs(self, kb_id: str | None, user: dict) -> tuple[list[str], dict[str, Any]]:
        result = await self.session.execute(select(KnowledgeBaseModel))
        rows = list(result.scalars().all())
        role = _user_role(user)
        if kb_id is not None:
            rows = [row for row in rows if row.kb_id == kb_id]
            if not rows:
                raise KnowledgeBaseNotFound("知识库不存在")
            kb = rows[0]
            if _is_common_kb_row(kb):

                if role != "admin":
                    raise KnowledgeBaseNotFound("常用知识库不直接对外检索，请在导入它的知识库中进行检索")
            elif not _kb_grants_access(kb, user, role):
                raise KnowledgeBaseNotFound("知识库不存在或当前角色无权访问")
            return [kb.kb_id], dict(kb.query_params or {})
        accessible = [row for row in rows if not _is_common_kb_row(row) and _kb_grants_access(row, user, role)]
        return (
            [row.kb_id for row in accessible],
            dict(accessible[0].query_params or {}) if len(accessible) == 1 else {},
        )

    async def _resolve_shared_units(
        self, kb_id: str | None, kb_ids: list[str]
    ) -> list[dict[str, Any]]:
        """展开共享式引用：指定库时只展开该库，未指定时展开全部可见库。

        共享引用没有数据副本；只在指定 kb_id 时展开会让 Agent 对话链路
        （默认不带 kb_id）的向量/关键词召回完全漏掉导入文献，而图谱召回
        因 search_items 自行展开共享引用仍能命中，最终表现为"全是图谱证据"。
        """
        scope = [kb_id] if kb_id else kb_ids
        merged: dict[str, set[str]] = {}
        for target_kb in scope:
            for unit in await self._load_shared_units(target_kb):
                merged.setdefault(unit["kb_id"], set()).update(unit["document_ids"])
        return [
            {"kb_id": source_kb, "document_ids": sorted(document_ids)}
            for source_kb, document_ids in merged.items()
        ]

    async def _load_shared_units(self, kb_id: str | None) -> list[dict[str, Any]]:
        """目标知识库的共享式引用展开：返回源库及其被引用文档集合。

        仅当该库存在 is_shared_ref 的导入引用时返回；普通库返回空，行为不变。
        """
        if not kb_id:
            return []
        try:
            result = await self.session.execute(
                select(
                    KnowledgeFileImport.source_kb_id,
                    KnowledgeFileImport.source_document_id,
                )
                .join(KnowledgeFile, KnowledgeFile.file_id == KnowledgeFileImport.target_file_id)
                .where(
                    KnowledgeFileImport.target_kb_id == kb_id,
                    KnowledgeFile.is_shared_ref.is_(True),
                    KnowledgeFileImport.source_document_id.isnot(None),
                )
            )
            rows = result.all() if hasattr(result, "all") else []
        except Exception:
            rows = []
        by_kb: dict[str, set[str]] = {}
        for row in rows:
            by_kb.setdefault(str(row[0]), set()).add(str(row[1]))
        return [
            {"kb_id": kb, "document_ids": sorted(doc_ids)}
            for kb, doc_ids in by_kb.items()
            if kb and kb != str(kb_id)
        ]

    async def _vector_search(
        self,
        request: SearchRequest,
        kb_ids: list[str],
        role: str,
        params: dict[str, Any],
        *,
        document_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        try:
            vector = await self.embedding_service.embed_query(request.query)
        except Exception as exc:
            raise RetrievalError(f"向量检索失败: {exc}") from exc
        qdrant_filter = _qdrant_filter(role, request)
        if document_ids:
            qdrant_filter.must.append(
                FieldCondition(key="document_id", match=MatchAny(any=list(document_ids)))
            )
        hits: list[dict[str, Any]] = []
        for kb in kb_ids:
            collection_name = KnowledgeBase.vector_collection_name(kb)
            if not await asyncio.to_thread(self.qdrant.collection_exists, collection_name):
                continue
            try:
                response = await asyncio.to_thread(
                    self.qdrant.query_points,
                    collection_name=collection_name,
                    query=vector,
                    query_filter=qdrant_filter,
                    limit=int(params["recall_top_k"]),
                    with_payload=True,
                    score_threshold=float(params["similarity_threshold"]),
                )
            except Exception as exc:
                raise RetrievalError(f"Qdrant 检索失败: {exc}") from exc
            hits.extend(
                {
                    **dict(point.payload or {}),
                    "score": float(point.score),
                    "vector_score": float(point.score),
                    "keyword_score": None,
                    "rerank_score": None,
                    "sources": ["vector"],
                }
                for point in response.points
            )
        return hits

    async def _graph_triple_search(
        self,
        query: str,
        kb_ids: list[str],
        role: str,
        use_graph: bool,
        graph_top_k: int,
        *,
        document_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        if not use_graph:
            return []
        if self.graph_retrieval is None:
            self.graph_retrieval = GraphRetrievalService(self.session, qdrant=self.qdrant)
        hits: list[dict[str, Any]] = []
        try:
            for kb_id in kb_ids:
                kwargs = {"top_k": graph_top_k}

                if document_ids:
                    kwargs["document_ids"] = document_ids
                hits.extend(await self.graph_retrieval.search_triple_candidates(query, kb_id, role, **kwargs))
        except Exception as exc:
            logger.warning("Graph triple recall degraded to empty: %s", exc)
            return []
        return sorted(hits, key=lambda item: -float(item.get("score") or 0.0))

    async def _graph_search(
        self,
        request: SearchRequest,
        kb_ids: list[str],
        role: str,
        vector_hits: list[dict[str, Any]],
        graph_top_k: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if self.graph_retrieval is None:
            self.graph_retrieval = GraphRetrievalService(self.session, qdrant=self.qdrant)
        if request.kb_id:
            return await self.graph_retrieval.retrieve(
                request.query,
                request.kb_id,
                role,
                vector_hits=vector_hits,
                graph_top_k=graph_top_k,
            )
        hits: list[dict[str, Any]] = []
        debug: dict[str, Any] = {}
        for kb_id in kb_ids:
            rows, row_debug = await self.graph_retrieval.retrieve(
                request.query,
                kb_id,
                role,
                vector_hits=vector_hits,
                graph_top_k=graph_top_k,
            )
            hits.extend(rows)
            for key, value in row_debug.items():
                debug[key] = debug.get(key, 0) + value
        return hits, debug

    async def _keyword_search(
        self,
        request: SearchRequest,
        kb_ids: list[str],
        role: str,
        params: dict[str, Any],
        *,
        document_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        index_name = KnowledgeBase.keyword_index_name(kb_ids[0])
        if not await self.elasticsearch.indices.exists(index=index_name):
            return []
        es_filter = _es_filter(kb_ids, role, request)
        if document_ids:
            es_filter.append({"terms": {"document_id": list(document_ids)}})
        try:
            response = await self.elasticsearch.search(
                index=index_name,
                query={
                    "bool": {
                        "filter": es_filter,
                        "should": [
                            {
                                "multi_match": {
                                    "query": request.query,
                                    "fields": [
                                        "retrieval_content^3",
                                        "content^3",
                                        "title^2",
                                        "keywords",
                                    ],
                                    "type": "best_fields",
                                }
                            },
                            {"term": {"identifiers": request.query.upper()}},
                        ],
                        "minimum_should_match": 1,
                    }
                },
                sort=[{"_score": "desc"}, {"quality_score": "desc"}],
                size=int(params["bm25_top_k"]),
                _source=True,
            )
        except Exception as exc:
            raise RetrievalError(f"Elasticsearch 检索失败: {exc}") from exc
        rows = response.get("hits", {}).get("hits", []) if isinstance(response, dict) else response["hits"]["hits"]
        return [
            {
                **dict(row.get("_source") or {}),
                "score": float(row.get("_score") or 0.0),
                "vector_score": None,
                "keyword_score": float(row.get("_score") or 0.0),
                "rerank_score": None,
                "sources": ["keyword"],
            }
            for row in rows
        ]

    async def _apply_rerank(
        self,
        query: str,
        hits: list[dict[str, Any]],
        use_reranker: bool,
        final_top_k: int,
    ) -> list[dict[str, Any]]:
        """重排并返回候选池（重排窗口在前、RRF 序补捞尾巴在后），不做 final_top_k 截断。

        截断推迟到 _expand_parent_contexts 之后：父子分块按父上下文去重会收缩
        结果条数，届时用池尾候选补捞，尽量凑满 final_top_k。
        """
        if not hits:
            return []
        pool_depth = max(min(8, max(5, final_top_k)), final_top_k * 3)
        if not use_reranker:
            return hits[:pool_depth]
        rerank_size = min(8, max(5, final_top_k))
        candidates = hits[:rerank_size]
        try:
            scores = await self.reranker_service.rerank(
                query,
                [str(item.get("content") or "") for item in candidates],
                top_n=rerank_size,
            )
        except Exception as exc:
            raise RetrievalError(f"rerank 失败: {exc}") from exc
        for item, score in zip(candidates, scores, strict=True):
            if score is not None:
                item["rerank_score"] = score
                item["sources"] = list(dict.fromkeys([*item.get("sources", []), "rerank"]))
        candidates.sort(key=lambda item: (item.get("rerank_score") is None, -(item.get("rerank_score") or 0.0)))
        return [*candidates, *hits[rerank_size:pool_depth]]

    async def _cross_encoder_rerank(
        self,
        query: str,
        hits: list[dict[str, Any]],
        *,
        use_reranker: bool,
        rerank_top_k: int,
        final_top_k: int,
    ) -> list[dict[str, Any]]:
        """三路候选统一重排；reranker 异常时保留 RRF 排名作为降级。

        返回完整候选池（重排窗口 + RRF 序补捞尾巴），final_top_k 选择推迟到
        _expand_parent_contexts 之后：父子分块按父上下文去重会收缩结果条数，
        届时用池尾候选补捞，尽量凑满 final_top_k。
        """
        if not hits:
            return []
        window = max(rerank_top_k, final_top_k)
        pool_depth = max(window, final_top_k * 3)
        if not use_reranker:
            return hits[:pool_depth]



        graph_cap = max(final_top_k, int(window * _RERANK_WINDOW_GRAPH_SHARE))
        candidates: list[dict[str, Any]] = []
        deferred: list[dict[str, Any]] = []
        graph_in_window = 0
        for item in hits:
            if len(candidates) >= window:
                deferred.append(item)
                continue
            if item.get("candidate_type") == "graph_triple":
                if graph_in_window >= graph_cap:
                    deferred.append(item)
                    continue
                graph_in_window += 1
            candidates.append(item)
        try:
            scores = await self.reranker_service.rerank(
                query,
                [_candidate_rerank_text(item) for item in candidates],
                top_n=len(candidates),
            )
        except Exception as exc:
            logger.warning("Cross-encoder global rerank failed, falling back to RRF: %s", exc)
            return hits[:pool_depth]

        for item, score in zip(candidates, scores, strict=False):
            if score is None:
                continue





            logit = float(score)
            item["rerank_score"] = logit
            support = _source_support(item)
            reliability = _candidate_reliability(item)
            corroboration = _corroboration_score(item)
            has_conflict = bool(
                item.get("candidate_type") == "graph_triple" and item.get("graph_has_conflict")
            )
            bonus = _RERANK_BONUS_SCALE * (
                _RERANK_SUPPORT_SHARE * support
                + _RERANK_RELIABILITY_SHARE * reliability
                + _RERANK_CORROBORATION_SHARE * corroboration
            )
            score = logit + bonus
            if has_conflict:
                score -= _RERANK_CONFLICT_PENALTY_LOGITS
            item["rank_components"] = {
                "relevance": _logit_to_relevance(logit),
                "logit": logit,
                "bonus": bonus,
                "source_support": support,
                "reliability": reliability,
                "corroboration": corroboration,
                "conflict_penalty": _RERANK_CONFLICT_PENALTY_LOGITS if has_conflict else 0.0,
            }
            item["score"] = score
            item["sources"] = list(dict.fromkeys([*item.get("sources", []), "rerank"]))
        candidates.sort(key=lambda item: -float(item.get("score") or 0.0))




        return [*candidates, *deferred[: max(pool_depth - window, 0)]]

    async def _expand_parent_contexts(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """父子分块命中子块后回查父上下文，并按父上下文去重。"""
        document_candidates = [item for item in results if item.get("candidate_type") != "graph_triple"]
        context_ids = sorted({str(item.get("context_id")) for item in document_candidates if item.get("context_id")})
        if not context_ids:
            return results

        chunk_ids = [str(item.get("chunk_id")) for item in document_candidates if item.get("chunk_id")]
        rows = (
            await self.session.execute(
                select(KnowledgeChunkContext, KnowledgeChunk)
                .join(KnowledgeChunk, KnowledgeChunk.context_id == KnowledgeChunkContext.context_id)
                .where(
                    KnowledgeChunkContext.context_id.in_(context_ids),
                    KnowledgeChunk.chunk_id.in_(chunk_ids),
                    KnowledgeChunk.review_status == "approved",
                    KnowledgeChunk.rag_enabled.is_(True),
                    KnowledgeChunk.archived.is_(False),
                )
            )
        ).all()
        contexts_by_chunk = {chunk.chunk_id: context for context, chunk in rows}

        expanded: list[dict[str, Any]] = []
        by_context: dict[str, dict[str, Any]] = {}
        for item in results:
            if item.get("candidate_type") == "graph_triple":
                expanded.append(item)
                continue
            context = contexts_by_chunk.get(str(item.get("chunk_id")))
            if context is None:
                expanded.append(item)
                continue
            item["matched_content"] = str(item.get("content") or "")
            item["content"] = context.content
            item["context_id"] = context.context_id
            item["context_title_path"] = list(context.title_path or [])
            item["context_page_start"] = context.page_start
            item["context_page_end"] = context.page_end
            item["context_char_start"] = context.char_start
            item["context_char_end"] = context.char_end
            context_id = str(context.context_id)
            existing = by_context.get(context_id)
            if existing is None:
                item["matched_chunk_ids"] = [str(item.get("chunk_id"))]
                by_context[context_id] = item
                expanded.append(item)
                continue

            existing["matched_chunk_ids"] = list(
                dict.fromkeys([*existing.get("matched_chunk_ids", []), str(item.get("chunk_id"))])
            )
            existing["sources"] = list(dict.fromkeys([*existing.get("sources", []), *item.get("sources", [])]))
            for field in ("score", "vector_score", "keyword_score", "rerank_score", "graph_score"):
                if item.get(field) is not None:
                    current = existing.get(field)
                    existing[field] = item[field] if current is None else max(float(current), float(item[field]))
        return expanded


def _qdrant_filter(role: str, request: SearchRequest) -> Filter:
    must = [
        FieldCondition(key="review_status", match=MatchValue(value="approved")),
        FieldCondition(key="rag_enabled", match=MatchValue(value=True)),
        FieldCondition(key="archived", match=MatchValue(value=False)),
    ]
    should: list[FieldCondition] = [
        FieldCondition(key="permission_level", match=MatchValue(value=value))
        for value in sorted(ROLE_PERMISSION_LEVELS[role])
    ]
    if request.material_type and request.material_type != "all":
        must.append(FieldCondition(key="material_type", match=MatchValue(value=request.material_type)))
    if request.authority_level:
        must.append(FieldCondition(key="authority_level", match=MatchValue(value=request.authority_level)))
    year_conditions: dict[str, Any] = {}
    if request.year_from is not None:
        year_conditions["gte"] = request.year_from
    if request.year_to is not None:
        year_conditions["lte"] = request.year_to
    if year_conditions:
        must.append(FieldCondition(key="year", range=Range(**year_conditions)))
    return Filter(must=must, should=should)


def _es_filter(kb_ids: list[str], role: str, request: SearchRequest) -> list[dict[str, Any]]:
    filters: list[dict[str, Any]] = [
        {"term": {"review_status": "approved"}},
        {"term": {"rag_enabled": True}},
        {"term": {"archived": False}},
    ]
    if role != "admin":
        filters.append({"terms": {"permission_level": sorted(ROLE_PERMISSION_LEVELS[role])}})
    filters.append({"terms": {"kb_id": kb_ids}})
    if request.material_type and request.material_type != "all":
        filters.append({"term": {"material_type": request.material_type}})
    if request.authority_level:
        filters.append({"term": {"authority_level": request.authority_level}})
    year_filter: dict[str, Any] = {}
    if request.year_from is not None:
        year_filter["gte"] = request.year_from
    if request.year_to is not None:
        year_filter["lte"] = request.year_to
    if year_filter:
        filters.append({"range": {"year": year_filter}})
    return filters


def _rrf_fuse(
    vector_hits: list[dict[str, Any]],
    keyword_hits: list[dict[str, Any]],
    graph_hits: list[dict[str, Any]] | None = None,
    *,
    rrf_k: int = 60,
    graph_weight: float = 1.0,
) -> list[dict[str, Any]]:
    scores: dict[str, float] = {}
    items: dict[str, dict[str, Any]] = {}
    graph_hits = graph_hits or []
    sources = (
        ("vector", vector_hits, 1.0),
        ("keyword", keyword_hits, 1.0),
        ("graph", graph_hits, graph_weight),
    )
    for source, hits, source_weight in sources:
        for rank, hit in enumerate(sorted(hits, key=lambda item: -item["score"]), start=1):
            candidate_key = _candidate_key(hit)
            scores[candidate_key] = scores.get(candidate_key, 0.0) + source_weight / (rrf_k + rank)
            if candidate_key not in items:
                items[candidate_key] = hit
            else:
                merged = items[candidate_key]
                for field in ("vector_score", "keyword_score", "graph_score"):
                    if hit.get(field) is not None:
                        merged[field] = hit[field]
                merged["sources"] = list(dict.fromkeys([*merged.get("sources", []), source]))
    for candidate_key, score in scores.items():
        items[candidate_key]["score"] = score
    return sorted(items.values(), key=lambda item: -item["score"])


def _candidate_key(item: dict[str, Any]) -> str:
    return str(item.get("candidate_id") or item.get("chunk_id") or item.get("triple_id") or item)


async def _no_hits() -> list[dict[str, Any]]:
    return []


def _candidate_rerank_text(item: dict[str, Any], max_chars: int = 180) -> str:
    if item.get("candidate_type") == "graph_triple":





        text = str(
            item.get("content")
            or item.get("matched_content")
            or item.get("triple_statement")
            or ""
        )
    else:
        title_path = item.get("title_path") or []
        prefix = " / ".join(str(value) for value in title_path) if isinstance(title_path, list) else ""
        text = " ".join(part for part in (str(item.get("title") or ""), prefix, str(item.get("content") or "")) if part)
    return text[:max_chars]


def _annotate_cross_source_corroboration(
    vector_hits: list[dict[str, Any]],
    keyword_hits: list[dict[str, Any]],
    graph_hits: list[dict[str, Any]],
) -> None:
    """标注图谱三元组与普通文献召回是否指向同一证据位置。"""
    vector_chunks = {str(item.get("chunk_id")) for item in vector_hits if item.get("chunk_id")}
    vector_docs = {str(item.get("document_id")) for item in vector_hits if item.get("document_id")}
    keyword_chunks = {str(item.get("chunk_id")) for item in keyword_hits if item.get("chunk_id")}
    keyword_docs = {str(item.get("document_id")) for item in keyword_hits if item.get("document_id")}
    graph_chunks = {str(item.get("chunk_id")) for item in graph_hits if item.get("chunk_id")}
    graph_docs = {str(item.get("document_id")) for item in graph_hits if item.get("document_id")}

    for item in [*vector_hits, *keyword_hits, *graph_hits]:
        chunk_id = str(item.get("chunk_id") or "")
        document_id = str(item.get("document_id") or "")
        if item.get("candidate_type") == "graph_triple":
            exact_sources = [
                name
                for name, chunks in (("vector", vector_chunks), ("keyword", keyword_chunks))
                if chunk_id and chunk_id in chunks
            ]
            same_document_sources = [
                name
                for name, docs in (("vector", vector_docs), ("keyword", keyword_docs))
                if document_id and document_id in docs
            ]
        else:
            exact_sources = ["graph"] if chunk_id and chunk_id in graph_chunks else []
            same_document_sources = ["graph"] if document_id and document_id in graph_docs else []

        if exact_sources:
            score, basis = 1.0, "exact_chunk"
        elif same_document_sources:
            score, basis = 0.65, "same_document"
        else:
            score, basis = 0.0, "single_source"
        item["corroboration_score"] = score
        item["corroborated_by"] = list(dict.fromkeys([*exact_sources, *same_document_sources]))
        item["corroboration_basis"] = basis
        if item.get("candidate_type") == "graph_triple":



            if score < GRAPH_TRUST_CORROBORATION_THRESHOLD:
                item["trust_level"] = "unverified"
                if str(item.get("claim_type") or "claim") == "fact":
                    item["claim_type"] = "claim"
                    item["claim_type_downgraded"] = True
            else:
                item["trust_level"] = "corroborated"


def _source_support(item: dict[str, Any]) -> float:
    recall_sources = {"vector", "keyword", "graph"}.intersection(item.get("sources") or [])
    return min(1.0, max(0.0, (len(recall_sources) - 1) / 2))


def _candidate_reliability(item: dict[str, Any]) -> float:
    graph_confidence = item.get("graph_confidence")
    if isinstance(graph_confidence, (int, float)):
        return max(0.0, min(float(graph_confidence), 1.0))
    quality = item.get("quality_score")
    if isinstance(quality, (int, float)):
        value = float(quality)
        return value if 0 <= value <= 1 else value / 100 if 0 <= value <= 100 else 0.5
    return 0.5


def _corroboration_score(item: dict[str, Any]) -> float:
    value = item.get("corroboration_score")
    return max(0.0, min(float(value), 1.0)) if isinstance(value, (int, float)) else 0.0


def _logit_to_relevance(value: float) -> float:
    bounded = max(-50.0, min(50.0, value))
    return 1.0 / (1.0 + math.exp(-bounded))


def _select_final_candidates(candidates: list[dict[str, Any]], final_top_k: int) -> list[dict[str, Any]]:
    """在有文献候选时避免图谱候选垄断最终上下文（graph_limit 配额 + 文档补偿）。

    2026-09-28 线上实证（diag-graph-channel）：旧版在主选轮直接跳过冲突图谱
    三元组（last-resort 才回补），叠加函数关系多目标的 68% 冲突误伤率，使
    logit 8.22 的全池最优证据落选、图谱通道实质死亡（38 召回 → 1 入选）。
    现改为**降权不除名**：冲突三元组参与主选轮，靠精排层已计入 score 的
    -0.5 logit 惩罚排序；`graph_conflict_reason` 照常透传，答案层对
    graph_has_conflict=true 仍表述"存在争议"（提示词规则不变）。
    """
    ordered = sorted(candidates, key=lambda item: -float(item.get("score") or 0.0))
    graph_limit = max(1, (final_top_k * 3 + 4) // 5)
    document_target = max(0, final_top_k - graph_limit)
    selected: list[dict[str, Any]] = []
    selected_keys: set[str] = set()
    graph_count = 0
    document_count = 0

    def is_graph(item: dict[str, Any]) -> bool:
        return item.get("candidate_type") == "graph_triple"

    for item in ordered:
        if len(selected) >= final_top_k:
            break
        if is_graph(item) and graph_count >= graph_limit:
            continue
        selected.append(item)
        selected_keys.add(_candidate_key(item))
        graph_count += int(is_graph(item))
        document_count += int(not is_graph(item))




    remaining_documents = [item for item in ordered if not is_graph(item) and _candidate_key(item) not in selected_keys]
    while document_count < document_target and remaining_documents:
        selected_graphs = [item for item in selected if is_graph(item)]
        if not selected_graphs:
            break
        replacement = remaining_documents.pop(0)
        victim = min(selected_graphs, key=lambda item: float(item.get("score") or 0.0))
        score_gap = float(victim.get("score") or 0.0) - float(replacement.get("score") or 0.0)




        if document_count > 0 and score_gap > _GRAPH_DOC_REPLACE_MAX_GAP_LOGITS:
            break
        selected.remove(victim)
        selected_keys.remove(_candidate_key(victim))
        selected.append(replacement)
        selected_keys.add(_candidate_key(replacement))
        graph_count -= 1
        document_count += 1




    return sorted(selected, key=lambda item: -float(item.get("score") or 0.0))[:final_top_k]


def _effective_params(request: SearchRequest, defaults: dict[str, Any]) -> dict[str, Any]:
    params = {**DEFAULT_SEARCH_PARAMS, **{key: value for key, value in defaults.items() if key in DEFAULT_SEARCH_PARAMS}}
    if "mode" not in defaults and defaults.get("search_mode"):
        params["mode"] = defaults["search_mode"]
    overrides = request.model_dump(
        mode="json",
        exclude_unset=True,
        exclude={
            "query",
            "kb_id",
            "material_type",
            "authority_level",
            "year_from",
            "year_to",
        },
    )
    return {**params, **{key: value for key, value in overrides.items() if key in params}}


def _user_role(user: dict) -> str:
    roles = set(user.get("roles") or [])
    if user.get("role") in ROLE_PERMISSION_LEVELS:
        roles.add(user["role"])
    if roles & {"knowledge_admin", "system_admin", "admin"}:
        return "admin"
    if "researcher" in roles:
        return "researcher"
    if "docent" in roles:
        return "docent"
    return "visitor"


def _is_common_kb_row(kb: Any) -> bool:
    """判断是否为系统级常用知识库（is_system 标记或名称匹配）。"""
    return bool(getattr(kb, "is_system", False)) or str(getattr(kb, "name", "") or "") == COMMON_KB_NAME


def _user_identities(user: dict) -> set[str]:
    """提取用户 payload 中的全部身份标识，用于 share_config 的 users 级匹配。"""
    identities: set[str] = set()
    for key in ("sub", "user_id", "uid", "username"):
        value = user.get(key)
        if value:
            identities.add(str(value))
    return identities


def _kb_grants_access(kb: Any, user: dict, role: str) -> bool:
    """按知识库 share_config 判定当前用户是否可直接检索。

    - 管理员始终可见（管理端检索测试等场景）；
    - access_level=global 或未配置：全员可检索（兼容历史库）；
    - access_level=roles：角色命中共享人群列表；
    - access_level=users：用户身份命中指定用户列表；
    - access_level=admin（后端默认值）：仅管理员。
    """
    if role == "admin":
        return True
    config = getattr(kb, "share_config", None)
    if not isinstance(config, dict):
        return True
    level = str(config.get("access_level") or "")
    if level == "roles":
        return role in {str(item) for item in (config.get("roles") or [])}
    if level == "users":
        return bool(_user_identities(user) & {str(item) for item in (config.get("user_ids") or [])})
    if level == "admin":
        return False
    return True


async def list_accessible_knowledge_bases(session: AsyncSession, user: dict) -> list[Any]:
    """返回当前用户可直接检索的知识库行：排除系统常用知识库，并按 share_config 过滤。

    常用知识库仅作为其他知识库的导入源，其内容经共享引用投影到目标库后可被检索。
    Agent 可见范围（AgentContext.visible_kb_ids）与检索过滤共用本函数，保持口径一致。
    """
    result = await session.execute(select(KnowledgeBaseModel))
    rows = list(result.scalars().all())
    role = _user_role(user)
    return [row for row in rows if not _is_common_kb_row(row) and _kb_grants_access(row, user, role)]


def _empty_response(
    request: SearchRequest,
    results: Iterable[dict[str, Any]],
    *,
    debug: bool,
    role: str,
    filters: list[Any],
) -> dict[str, Any]:
    rows = list(results)
    return {
        "query": request.query,
        "mode": request.mode,
        "kb_ids": [request.kb_id] if request.kb_id else [],
        "total": len(rows),
        "results": [_result_out(item) for item in rows],
        "citations": [_citation(item) for item in rows],
        "debug": {"role": role, "filters": filters} if debug else {},
    }


def _result_out(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "chunk_id": str(item.get("chunk_id", "")),
        "document_id": str(item.get("document_id", "")),
        "kb_id": str(item.get("kb_id", "")),
        "content": str(item.get("content", "")),
        "score": float(item.get("score") or 0.0),
        "vector_score": _optional_float(item.get("vector_score")),
        "keyword_score": _optional_float(item.get("keyword_score")),
        "rerank_score": _optional_float(item.get("rerank_score")),
        "graph_score": _optional_float(item.get("graph_score")),
        "candidate_type": str(item.get("candidate_type") or "document_chunk"),
        "triple_id": str(item.get("triple_id")) if item.get("triple_id") else None,
        "triple_statement": str(item.get("triple_statement")) if item.get("triple_statement") else None,
        "graph_confidence": _optional_float(item.get("graph_confidence")),
        "claim_type": str(item.get("claim_type") or "") or None,
        "sources": list(item.get("sources") or []),
        "corroboration_score": _optional_float(item.get("corroboration_score")),
        "corroborated_by": list(item.get("corroborated_by") or []),
        "corroboration_basis": str(item.get("corroboration_basis") or "") or None,
        "graph_has_conflict": bool(item.get("graph_has_conflict")),
        "graph_conflict_reason": str(item.get("graph_conflict_reason") or "") or None,
        "conflicting_triple_ids": list(item.get("conflicting_triple_ids") or []),
        "rank_components": dict(item.get("rank_components") or {}),
        "matched_content": str(item.get("matched_content") or "") or None,
        "matched_chunk_ids": list(item.get("matched_chunk_ids") or []),
        "metadata": _metadata(item),
    }


def _metadata(item: dict[str, Any]) -> dict[str, Any]:
    fields = (
        "document_id",
        "kb_id",
        "title",
        "title_path",
        "page_start",
        "page_end",
        "source_file",
        "doc_type",
        "material_type",
        "authority_level",
        "permission_level",
        "year",
        "keywords",
        "chunk_type",
        "review_status",
        "rag_enabled",
        "archived",
        "quality_score",
        "identifiers",
        "ent_ids",
        "context_id",
        "context_title_path",
        "context_page_start",
        "context_page_end",
        "context_char_start",
        "context_char_end",
    )
    return {field: item.get(field) for field in fields}


def _citation(item: dict[str, Any]) -> dict[str, Any]:
    title_path = item.get("title_path") or []
    section = " / ".join(str(value) for value in title_path) if isinstance(title_path, list) else str(title_path)
    graph_triple = item.get("candidate_type") == "graph_triple"
    graph_evidence = str(item.get("matched_content") or item.get("content") or "")
    return {
        "chunk_id": item.get("chunk_id"),
        "content": graph_evidence if graph_triple else item.get("content"),
        "matched_content": item.get("matched_content"),
        "source": item.get("source_file"),
        "title": item.get("title"),
        "section": section or item.get("title"),
        "page_start": item.get("page_start"),
        "page_end": item.get("page_end"),
        "score": item.get("score"),
        "rerank_score": item.get("rerank_score"),
        "graph_score": item.get("graph_score"),
        "candidate_type": item.get("candidate_type") or "document_chunk",
        "triple_id": item.get("triple_id"),
        "triple_statement": item.get("triple_statement"),
        "graph_confidence": item.get("graph_confidence"),
        "claim_type": item.get("claim_type"),
        "trust_level": item.get("trust_level"),
        "corroboration_score": item.get("corroboration_score"),
        "corroborated_by": item.get("corroborated_by"),
        "corroboration_basis": item.get("corroboration_basis"),
        "graph_has_conflict": bool(item.get("graph_has_conflict")),
        "graph_conflict_reason": item.get("graph_conflict_reason"),
        "conflicting_triple_ids": item.get("conflicting_triple_ids"),
    }


def _optional_float(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) else None
