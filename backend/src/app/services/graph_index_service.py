"""图谱向量索引租约与失败重试服务。"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.knowledge import KnowledgeGraphEntity, KnowledgeGraphTriple
from app.repositories.graph import GraphRepository
from app.services.graph_projection import GraphProjectionService

LOCK_MINUTES = 10
MAX_ATTEMPTS = 5


class GraphVectorIndexService:
    """消费 pending/failed 图谱项，写入 Neo4j 与图谱 Qdrant。"""

    def __init__(
        self,
        session: AsyncSession,
        *,
        projection: GraphProjectionService | None = None,
        lock_minutes: int = LOCK_MINUTES,
    ):
        self.session = session
        self.repo = GraphRepository(session)
        self.projection = projection or GraphProjectionService()
        self.lock_minutes = lock_minutes

    async def run(
        self,
        *,
        kb_id: str | None = None,
        document_id: str | None = None,
        rebuild: bool = False,
    ) -> dict[str, int]:
        if rebuild:
            await self.rebuild(kb_id)
        entities = await self._claim(KnowledgeGraphEntity, kb_id, document_id)
        triples = await self._claim(KnowledgeGraphTriple, kb_id, document_id)
        indexed_entities = indexed_triples = failed = 0
        for row in entities:
            try:
                await self._index_entity(row)
                self._finish(row)
                indexed_entities += 1
            except Exception as exc:
                self._fail(row, exc)
                failed += 1
        for row in triples:
            try:
                await self._index_triple(row)
                self._finish(row)
                indexed_triples += 1
            except Exception as exc:
                self._fail(row, exc)
                failed += 1
        await self.session.flush()
        return {
            "entities": indexed_entities,
            "triples": indexed_triples,
            "failed": failed,
        }

    async def rebuild(self, kb_id: str | None) -> None:
        now = datetime.now(UTC)
        imported_entity_ids = await self.repo.imported_graph_item_ids(KnowledgeGraphEntity, kb_id)
        imported_triple_ids = await self.repo.imported_graph_item_ids(KnowledgeGraphTriple, kb_id)
        for model in (KnowledgeGraphEntity, KnowledgeGraphTriple):
            rows = await self.repo.list_graph_items(model, kb_id)
            for row in rows:
                imported_ids = imported_entity_ids if model is KnowledgeGraphEntity else imported_triple_ids
                item_id = row.entity_id if model is KnowledgeGraphEntity else row.triple_id
                if item_id in imported_ids:
                    continue
                if row.review_status == "approved":
                    row.vector_status = "pending"
                    row.vector_attempt_count = 0
                    row.vector_last_error = None
                    row.vector_next_retry_at = now
                    row.vector_locked_until = None
                    row.vector_lock_token = None
                else:
                    row.vector_status = "failed"
                    row.vector_last_error = "审核未通过，不进入正式图谱投影"
                    row.vector_next_retry_at = None
                    row.vector_locked_until = None
                    row.vector_lock_token = None
        documents = await self.repo.list_kb_documents(kb_id)
        for document in documents:
            if getattr(document, "is_imported", False):
                continue
            await self.projection.delete_document(document.kb_id, document.document_id)
        await self.session.flush()

    async def _claim(
        self,
        model: type[KnowledgeGraphEntity | KnowledgeGraphTriple],
        kb_id: str | None,
        document_id: str | None,
    ) -> list[KnowledgeGraphEntity | KnowledgeGraphTriple]:
        return await self.repo.claim_vector_pending(
            model, kb_id, document_id, lock_minutes=self.lock_minutes
        )

    async def _index_entity(self, row: KnowledgeGraphEntity) -> None:
        rows = await self.repo.entity_mentions_with_chunks(row.entity_id)
        document_ids = list(dict.fromkeys(mention.document_id for mention, _ in rows))
        permission_levels = {chunk.permission_level for _, chunk in rows if chunk.permission_level}
        row._permission_level = _most_restrictive(permission_levels)
        await self.projection.index_entities(row.kb_id, [row], document_ids)

    async def _index_triple(self, row: KnowledgeGraphTriple) -> None:
        mentions = await self.repo.list_triple_mentions(row.triple_id)
        evidence_rows = await self.repo.evidence_with_chunks(row.triple_id)
        document_ids = list(dict.fromkeys(mention.document_id for mention in mentions))
        permission_levels = {chunk.permission_level for _, chunk in evidence_rows if chunk.permission_level}
        row._document_ids = document_ids
        row._permission_level = _most_restrictive(permission_levels)
        row.evidence = {
            **(row.evidence or {}),
            "document_ids": document_ids,
            "permission_levels": sorted(permission_levels),
        }
        source = await self.repo.get_entity_by_id(row.source_entity_id)
        target = await self.repo.get_entity_by_id(row.target_entity_id)
        source._permission_level = row._permission_level
        target._permission_level = row._permission_level
        await self.projection.index_triples(
            row.kb_id,
            [row],
            {source.entity_id: source, target.entity_id: target},
        )

    @staticmethod
    def _finish(row: KnowledgeGraphEntity | KnowledgeGraphTriple) -> None:
        row.vector_status = "indexed"
        row.vector_last_error = None
        row.vector_next_retry_at = None
        row.vector_locked_until = None
        row.vector_lock_token = None

    @staticmethod
    def _fail(row: KnowledgeGraphEntity | KnowledgeGraphTriple, exc: Exception) -> None:
        row.vector_status = "failed"
        row.vector_last_error = str(exc)[:2000]
        row.vector_locked_until = None
        row.vector_lock_token = None
        if row.vector_attempt_count < MAX_ATTEMPTS:
            delay = min(2**max(row.vector_attempt_count - 1, 0), 60)
            row.vector_next_retry_at = datetime.now(UTC) + timedelta(minutes=delay)
        else:
            row.vector_next_retry_at = None


def _most_restrictive(levels: set[str]) -> str:
    ranks = {"public": 0, "internal": 1, "research_only": 2, "admin_only": 3}
    return max(levels, key=lambda level: ranks.get(level, 3)) if levels else "admin_only"
