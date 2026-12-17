"""图谱抽取结果的幂等持久化 Repository。

自 services/graph_persistence.py 整体迁入：该类只做 SQL 构造/执行 + flush +
ORM 行变更，无 commit/rollback（事务边界由调用方管理），符合仓储层约定。
原 `GraphPersistenceService` 名称在 services 层保留兼容别名。
"""

from __future__ import annotations

import hashlib
from typing import Any

from sqlalchemy import delete, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.knowledge.graph import stable_graph_id
from app.models.knowledge import (
    Document,
    KnowledgeChunk,
    KnowledgeGraphEntity,
    KnowledgeGraphEntityMention,
    KnowledgeGraphEvidence,
    KnowledgeGraphTriple,
    KnowledgeGraphTripleMention,
)


class GraphPersistenceRepository:
    """把抽取结果合并到实体、三元组、mention 与 evidence 表。"""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def apply_extraction(
        self,
        document: Document,
        chunk: KnowledgeChunk,
        entities: list[dict[str, Any]],
        triples: list[dict[str, Any]],
        *,
        auto_approve: bool = False,
    ) -> dict[str, int]:
        """幂等写入单个 chunk 的图谱抽取结果。

        auto_approve=True 时（对齐 Yuxi：无人工审核），实体/三元组直接以 approved
        写入并进入向量待索引队列；否则保持 pending 走人工审核。
        """
        if chunk.document_id != document.document_id or chunk.kb_id != document.kb_id:
            raise ValueError("chunk 不属于指定文档")
        review_status = "approved" if auto_approve else "pending"
        existing_entities = await self._entities_by_identity(document.kb_id)
        created_entities = reused_entities = 0
        entity_rows: dict[str, KnowledgeGraphEntity] = {}


        entity_to_row: dict[str, KnowledgeGraphEntity] = {}
        for entity in entities:
            row = existing_entities.get((entity["normalized_name"], entity["label"]))
            if row is None:
                row = KnowledgeGraphEntity(
                    entity_id=entity["entity_id"],
                    kb_id=document.kb_id,
                    name=entity["name"],
                    normalized_name=entity["normalized_name"],
                    label=entity["label"],
                    review_status=review_status,
                    vector_status="pending",
                )
                self.session.add(row)
                created_entities += 1
            else:
                reused_entities += 1
                if auto_approve:
                    row.review_status = "approved"
                    row.vector_status = "pending"
            entity_rows[row.entity_id] = row
            entity_to_row[entity["entity_id"]] = row

        for entity in entities:
            row = entity_to_row[entity["entity_id"]]
            row.aliases = list(dict.fromkeys([*(row.aliases or []), entity["name"], *entity.get("aliases", [])]))
            row.attributes = _merge_attributes(row.attributes or [], entity.get("attributes", []))

        def _map_entity_id(entity_id: str) -> str:
            """把抽取结果中的生成实体 ID 映射到实际（可能复用）的实体行 ID。"""
            return entity_to_row[entity_id].entity_id

        existing_triples = await self._triples_by_identity(document.kb_id)
        created_triples = reused_triples = evidence_count = 0
        triple_entries: list[tuple[KnowledgeGraphTriple, dict[str, Any]]] = []
        for triple in triples:
            source_entity_id = _map_entity_id(triple["source_entity_id"])
            target_entity_id = _map_entity_id(triple["target_entity_id"])
            identity = (source_entity_id, triple["relation_type"], target_entity_id)
            row = existing_triples.get(identity)
            if row is None:
                row = KnowledgeGraphTriple(
                    triple_id=stable_graph_id("tri", document.kb_id, *identity),
                    kb_id=document.kb_id,
                    source_entity_id=source_entity_id,
                    target_entity_id=target_entity_id,
                    relation_type=triple["relation_type"],
                    content=triple["content"],
                    claim_type=triple["claim_type"],
                    evidence={
                        "chunk_id": chunk.chunk_id,
                        "confidence": triple["confidence"],
                        "evidence": triple["evidence"] or chunk.content,
                    },
                    review_status=review_status,
                    vector_status="pending",
                )
                self.session.add(row)
                created_triples += 1
            else:
                reused_triples += 1
                if auto_approve:
                    row.review_status = "approved"
                    row.vector_status = "pending"
            existing_triples[identity] = row
            triple_entries.append((row, triple))



        await self.session.flush()

        for row, triple in triple_entries:
            self.session.add(
                KnowledgeGraphTripleMention(
                    mention_id=stable_graph_id("gm", document.kb_id, row.triple_id, chunk.chunk_id),
                    triple_id=row.triple_id,
                    kb_id=document.kb_id,
                    document_id=document.document_id,
                    file_id=document.file_id,
                    chunk_id=chunk.chunk_id,
                    text=triple["evidence"] or chunk.content,
                    extractor_type="llm",
                )
            )
            source_text = triple["evidence"] or chunk.content
            source_hash = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
            self.session.add(
                KnowledgeGraphEvidence(
                    evidence_id=stable_graph_id("ev", document.kb_id, row.triple_id, chunk.chunk_id, source_hash),
                    triple_id=row.triple_id,
                    document_id=document.document_id,
                    chunk_id=chunk.chunk_id,
                    source_file=chunk.source_file,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    source_text=source_text,
                    source_text_hash=source_hash,
                    evidence_type="direct",
                    confidence=triple["confidence"],
                    review_status=review_status,
                )
            )
            evidence_count += 1

        for entity in entities:
            actual_entity_id = _map_entity_id(entity["entity_id"])
            self.session.add(
                KnowledgeGraphEntityMention(
                    mention_id=stable_graph_id("em", document.kb_id, actual_entity_id, chunk.chunk_id),
                    entity_id=actual_entity_id,
                    kb_id=document.kb_id,
                    document_id=document.document_id,
                    file_id=document.file_id,
                    chunk_id=chunk.chunk_id,
                )
            )
        chunk.ent_ids = list({_map_entity_id(entity["entity_id"]) for entity in entities})
        chunk.graph_structure_indexed = True
        result = chunk.extraction_result if isinstance(chunk.extraction_result, dict) else {}
        attempts = int(result.get("attempt_count", 0) or 0) + 1
        chunk.extraction_result = {
            "status": "extracted",
            "attempt_count": attempts,
            "entity_count": len(entities),
            "triple_count": len(triples),
            "last_error": None,
        }
        await self.session.flush()
        return {
            "entities": len(entities),
            "triples": len(triples),
            "created_entities": created_entities,
            "reused_entities": reused_entities,
            "created_triples": created_triples,
            "reused_triples": reused_triples,
            "evidence": evidence_count,
        }

    async def reset_document(self, document: Document) -> dict[str, int]:
        """重跑前清除该文档的图谱关联，保留其他文档仍在使用的实体和三元组。"""

        mention_result = await self.session.execute(
            select(KnowledgeGraphTriple.triple_id).join(
                KnowledgeGraphTripleMention,
                KnowledgeGraphTripleMention.triple_id == KnowledgeGraphTriple.triple_id,
            ).where(KnowledgeGraphTripleMention.document_id == document.document_id)
        )
        triple_ids = {row[0] for row in mention_result.all()}
        evidence_ids = (
            await self.session.execute(
                select(KnowledgeGraphEvidence.triple_id)
                .where(KnowledgeGraphEvidence.document_id == document.document_id)
                .distinct()
            )
        ).scalars().all()
        triple_ids.update(evidence_ids)


        await self.session.execute(
            delete(KnowledgeGraphEvidence).where(KnowledgeGraphEvidence.document_id == document.document_id)
        )
        await self.session.execute(
            delete(KnowledgeGraphTripleMention).where(KnowledgeGraphTripleMention.document_id == document.document_id)
        )
        await self.session.execute(
            delete(KnowledgeGraphEntityMention).where(
                KnowledgeGraphEntityMention.document_id == document.document_id
            )
        )


        deleted_triples = 0
        for triple_id in triple_ids:
            remaining = await self.session.execute(
                select(KnowledgeGraphEvidence.evidence_id).where(KnowledgeGraphEvidence.triple_id == triple_id).limit(1)
            )
            if remaining.first() is None:
                await self.session.execute(
                    delete(KnowledgeGraphTriple).where(KnowledgeGraphTriple.triple_id == triple_id)
                )
                deleted_triples += 1


        deleted_triples += await self._delete_orphan_triples(document.kb_id)
        deleted_entities = await self._delete_orphan_entities(document.kb_id)

        result = await self.session.execute(select(KnowledgeChunk).where(KnowledgeChunk.document_id == document.document_id))
        chunks = list(result.scalars().all())
        for chunk in chunks:
            chunk.ent_ids = []
            chunk.graph_structure_indexed = False
            chunk.graph_indexed = False
            chunk.extraction_result = {"status": "pending", "attempt_count": 0}
        await self.session.flush()
        return {"chunks": len(chunks), "entities": deleted_entities, "triples": deleted_triples}

    async def reset_knowledge_base(self, kb_id: str, *, preserve_imported: bool = False) -> dict[str, int]:
        """清空一个知识库的自有图谱权威数据，并让 chunk 回到可重建状态。

        preserve_imported=True 时保留常用知识库导入的图谱投影；这些投影只能由
        源库状态同步或“移除引用”删除，不能被目标库的图谱重置修改。
        """
        entity_count = (
            await self.session.execute(
                select(func.count())
                .select_from(KnowledgeGraphEntity)
                .where(KnowledgeGraphEntity.kb_id == kb_id)
            )
        ).scalar_one()
        triple_count = (
            await self.session.execute(
                select(func.count())
                .select_from(KnowledgeGraphTriple)
                .where(KnowledgeGraphTriple.kb_id == kb_id)
            )
        ).scalar_one()
        document_ids = select(Document.document_id).where(Document.kb_id == kb_id)
        triple_ids = select(KnowledgeGraphTriple.triple_id).where(
            KnowledgeGraphTriple.kb_id == kb_id
        )

        if preserve_imported:
            imported_entity_ids = set(
                (
                    await self.session.execute(
                        select(KnowledgeGraphEntity.entity_id)
                        .join(
                            KnowledgeGraphEntityMention,
                            KnowledgeGraphEntityMention.entity_id == KnowledgeGraphEntity.entity_id,
                        )
                        .join(Document, Document.document_id == KnowledgeGraphEntityMention.document_id)
                        .where(Document.kb_id == kb_id, Document.is_imported.is_(True))
                    )
                ).scalars()
            )
            imported_triple_ids = set(
                (
                    await self.session.execute(
                        select(KnowledgeGraphTriple.triple_id)
                        .join(
                            KnowledgeGraphTripleMention,
                            KnowledgeGraphTripleMention.triple_id == KnowledgeGraphTriple.triple_id,
                        )
                        .join(Document, Document.document_id == KnowledgeGraphTripleMention.document_id)
                        .where(Document.kb_id == kb_id, Document.is_imported.is_(True))
                    )
                ).scalars()
            )
            own_document_ids = set(
                (
                    await self.session.execute(
                        select(Document.document_id).where(
                            Document.kb_id == kb_id,
                            Document.is_imported.is_(False),
                        )
                    )
                ).scalars()
            )

            all_triple_ids = set(
                (
                    await self.session.execute(
                        select(KnowledgeGraphTriple.triple_id).where(KnowledgeGraphTriple.kb_id == kb_id)
                    )
                ).scalars()
            )
            all_entity_ids = set(
                (
                    await self.session.execute(
                        select(KnowledgeGraphEntity.entity_id).where(KnowledgeGraphEntity.kb_id == kb_id)
                    )
                ).scalars()
            )
            delete_triple_ids = list(all_triple_ids - imported_triple_ids)
            delete_entity_ids = list(all_entity_ids - imported_entity_ids)

            if delete_triple_ids:
                await self.session.execute(
                    delete(KnowledgeGraphEvidence).where(
                        or_(
                            KnowledgeGraphEvidence.triple_id.in_(delete_triple_ids),
                            KnowledgeGraphEvidence.document_id.in_(own_document_ids),
                        )
                    )
                )
            else:
                await self.session.execute(
                    delete(KnowledgeGraphEvidence).where(KnowledgeGraphEvidence.document_id.in_(own_document_ids))
                )
            if own_document_ids:
                await self.session.execute(
                    delete(KnowledgeGraphTripleMention).where(
                        KnowledgeGraphTripleMention.document_id.in_(own_document_ids)
                    )
                )
                await self.session.execute(
                    delete(KnowledgeGraphEntityMention).where(
                        KnowledgeGraphEntityMention.document_id.in_(own_document_ids)
                    )
                )
            if delete_triple_ids:
                await self.session.execute(
                    delete(KnowledgeGraphTriple).where(KnowledgeGraphTriple.triple_id.in_(delete_triple_ids))
                )
            if delete_entity_ids:
                await self.session.execute(
                    delete(KnowledgeGraphEntity).where(KnowledgeGraphEntity.entity_id.in_(delete_entity_ids))
                )
            chunks = (
                (
                    await self.session.execute(
                        select(KnowledgeChunk)
                        .where(KnowledgeChunk.kb_id == kb_id, KnowledgeChunk.document_id.in_(own_document_ids))
                        .order_by(KnowledgeChunk.document_id, KnowledgeChunk.chunk_index)
                    )
                )
                .scalars()
                .all()
            )
            for chunk in chunks:
                chunk.ent_ids = []
                chunk.graph_structure_indexed = False
                chunk.graph_indexed = False
                chunk.extraction_result = {"status": "pending", "attempt_count": 0}
            await self.session.flush()
            return {
                "chunks": len(chunks),
                "entities": len(delete_entity_ids),
                "triples": len(delete_triple_ids),
                "preserved_imported_entities": len(imported_entity_ids),
                "preserved_imported_triples": len(imported_triple_ids),
            }


        await self.session.execute(
            delete(KnowledgeGraphEvidence).where(
                or_(
                    KnowledgeGraphEvidence.triple_id.in_(triple_ids),
                    KnowledgeGraphEvidence.document_id.in_(document_ids),
                )
            )
        )
        await self.session.execute(
            delete(KnowledgeGraphTripleMention).where(
                or_(
                    KnowledgeGraphTripleMention.kb_id == kb_id,
                    KnowledgeGraphTripleMention.document_id.in_(document_ids),
                )
            )
        )
        await self.session.execute(
            delete(KnowledgeGraphEntityMention).where(
                or_(
                    KnowledgeGraphEntityMention.kb_id == kb_id,
                    KnowledgeGraphEntityMention.document_id.in_(document_ids),
                )
            )
        )
        await self.session.execute(
            delete(KnowledgeGraphTriple).where(KnowledgeGraphTriple.kb_id == kb_id)
        )
        await self.session.execute(
            delete(KnowledgeGraphEntity).where(KnowledgeGraphEntity.kb_id == kb_id)
        )

        chunks = (
            (
                await self.session.execute(
                    select(KnowledgeChunk)
                    .where(KnowledgeChunk.kb_id == kb_id)
                    .order_by(KnowledgeChunk.document_id, KnowledgeChunk.chunk_index)
                )
            )
            .scalars()
            .all()
        )
        for chunk in chunks:
            chunk.ent_ids = []
            chunk.graph_structure_indexed = False
            chunk.graph_indexed = False
            chunk.extraction_result = {"status": "pending", "attempt_count": 0}
        await self.session.flush()
        return {
            "chunks": len(chunks),
            "entities": int(entity_count),
            "triples": int(triple_count),
            "preserved_imported_entities": 0,
            "preserved_imported_triples": 0,
        }


    async def _entities_by_identity(self, kb_id: str) -> dict[tuple[str, str], KnowledgeGraphEntity]:
        result = await self.session.execute(select(KnowledgeGraphEntity).where(KnowledgeGraphEntity.kb_id == kb_id))
        return {(row.normalized_name, row.label): row for row in result.scalars().all()}

    async def _triples_by_identity(self, kb_id: str) -> dict[tuple[str, str, str], KnowledgeGraphTriple]:
        result = await self.session.execute(select(KnowledgeGraphTriple).where(KnowledgeGraphTriple.kb_id == kb_id))
        return {
            (row.source_entity_id, row.relation_type, row.target_entity_id): row
            for row in result.scalars().all()
        }

    async def delete_orphan_graph_items(self, kb_id: str) -> dict[str, int]:
        """删除不再被任何 mention/证据引用的图谱三元组与实体（文档删除后的孤儿清理）。"""
        deleted_triples = 0
        triple_rows = (
            await self.session.execute(
                select(KnowledgeGraphTriple).where(KnowledgeGraphTriple.kb_id == kb_id)
            )
        ).scalars().all()
        for triple in triple_rows:
            evidence = await self.session.execute(
                select(KnowledgeGraphEvidence.evidence_id)
                .where(KnowledgeGraphEvidence.triple_id == triple.triple_id)
                .limit(1)
            )
            mention = await self.session.execute(
                select(KnowledgeGraphTripleMention.mention_id)
                .where(KnowledgeGraphTripleMention.triple_id == triple.triple_id)
                .limit(1)
            )
            if evidence.first() is None and mention.first() is None:
                await self.session.delete(triple)
                deleted_triples += 1

        await self.session.flush()

        deleted_entities = 0
        entity_rows = (
            await self.session.execute(
                select(KnowledgeGraphEntity).where(KnowledgeGraphEntity.kb_id == kb_id)
            )
        ).scalars().all()
        for entity in entity_rows:
            mention = await self.session.execute(
                select(KnowledgeGraphEntityMention.mention_id)
                .where(KnowledgeGraphEntityMention.entity_id == entity.entity_id)
                .limit(1)
            )
            triple = await self.session.execute(
                select(KnowledgeGraphTriple.triple_id)
                .where(
                    (KnowledgeGraphTriple.source_entity_id == entity.entity_id)
                    | (KnowledgeGraphTriple.target_entity_id == entity.entity_id)
                )
                .limit(1)
            )
            if mention.first() is None and triple.first() is None:
                await self.session.delete(entity)
                deleted_entities += 1
        await self.session.flush()
        return {"triples": deleted_triples, "entities": deleted_entities}

    async def _delete_orphan_triples(self, kb_id: str) -> int:
        """删除不再被任何 mention/证据引用的三元组。"""
        deleted = 0
        triple_rows = (
            await self.session.execute(
                select(KnowledgeGraphTriple).where(KnowledgeGraphTriple.kb_id == kb_id)
            )
        ).scalars().all()
        for triple in triple_rows:
            evidence = await self.session.execute(
                select(KnowledgeGraphEvidence.evidence_id)
                .where(KnowledgeGraphEvidence.triple_id == triple.triple_id)
                .limit(1)
            )
            mention = await self.session.execute(
                select(KnowledgeGraphTripleMention.mention_id)
                .where(KnowledgeGraphTripleMention.triple_id == triple.triple_id)
                .limit(1)
            )
            if evidence.first() is None and mention.first() is None:
                await self.session.delete(triple)
                deleted += 1
        await self.session.flush()
        return deleted

    async def _delete_orphan_entities(self, kb_id: str) -> int:
        """删除不再被任何 mention/三元组引用的实体。"""
        result = await self.session.execute(select(KnowledgeGraphEntity))
        deleted = 0
        for entity in result.scalars().all():
            if entity.kb_id != kb_id:
                continue
            mention = await self.session.execute(
                select(KnowledgeGraphEntityMention.mention_id)
                .where(KnowledgeGraphEntityMention.entity_id == entity.entity_id)
                .limit(1)
            )
            triple = await self.session.execute(
                select(KnowledgeGraphTriple.triple_id)
                .where(
                    (KnowledgeGraphTriple.source_entity_id == entity.entity_id)
                    | (KnowledgeGraphTriple.target_entity_id == entity.entity_id)
                )
                .limit(1)
            )
            if mention.first() is None and triple.first() is None:
                await self.session.delete(entity)
                deleted += 1
        await self.session.flush()
        return deleted


def _merge_attributes(current: list, incoming: list) -> list:
    """按属性键合并，保留多来源而不是覆盖旧证据。"""
    merged: dict[str, list] = {}
    for rows in (current, incoming):
        for row in rows:
            if not isinstance(row, dict):
                continue
            for key, value in row.items():
                merged.setdefault(str(key), []).append(value)
    return [{key: values[0] if len(values) == 1 else values} for key, values in merged.items()]
