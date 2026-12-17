"""知识图谱查询 Repository。

封装图谱域的持久化查询：
- 「角色可见图谱知识库」判定（公共图谱接口用）：
  - 直接可见：库内存在已审核三元组 + 已审核证据（文档/分块），且分块权限在角色可见范围；
  - 共享引用可见：目标库自身无图谱数据，但其共享引用指向的源库文档产生了当前角色可见的已审核图谱。
- 图谱向量索引租约（claim）与导入项判定（graph_index_service 用）。
- 实体名称投影的数据读取（graph_name_index 用）。
"""

from __future__ import annotations

import secrets
from datetime import UTC, datetime, timedelta

from sqlalchemy import exists, or_, select, tuple_, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from app.models.knowledge import (
    Document,
    KnowledgeBase,
    KnowledgeChunk,
    KnowledgeFile,
    KnowledgeFileImport,
    KnowledgeGraphEntity,
    KnowledgeGraphEntityMention,
    KnowledgeGraphEvidence,
    KnowledgeGraphTriple,
    KnowledgeGraphTripleMention,
    VisualizationGraphConfig,
)


class GraphRepository:
    """封装知识图谱域查询与向量索引租约；事务边界（commit/rollback）由调用方管理。"""

    def __init__(self, session: AsyncSession):
        self.session = session

    @staticmethod
    def visible_graph_kb_ids(allowed: set[str]):
        """返回当前角色可见图谱数据的知识库 kb_id 子查询。"""
        return (
            select(KnowledgeGraphTriple.kb_id)
            .join(KnowledgeGraphEvidence, KnowledgeGraphEvidence.triple_id == KnowledgeGraphTriple.triple_id)
            .join(Document, Document.document_id == KnowledgeGraphEvidence.document_id)
            .join(KnowledgeChunk, KnowledgeChunk.chunk_id == KnowledgeGraphEvidence.chunk_id)
            .where(
                KnowledgeGraphTriple.review_status == "approved",
                Document.review_status == "approved",
                KnowledgeChunk.review_status == "approved",
                KnowledgeChunk.kg_enabled.is_(True),
                KnowledgeChunk.archived.is_(False),
                KnowledgeChunk.permission_level.in_(allowed),
            )
            .distinct()
        )

    @staticmethod
    def visible_shared_graph_kb_ids(allowed: set[str]):
        """返回含"共享引用且源库图谱可见"的目标知识库 kb_id 子查询。"""
        return (
            select(KnowledgeFileImport.target_kb_id)
            .join(KnowledgeFile, KnowledgeFile.file_id == KnowledgeFileImport.target_file_id)
            .where(
                KnowledgeFile.is_shared_ref.is_(True),
                KnowledgeFileImport.source_document_id.in_(
                    select(Document.document_id)
                    .join(KnowledgeGraphEvidence, KnowledgeGraphEvidence.document_id == Document.document_id)
                    .join(KnowledgeGraphTriple, KnowledgeGraphTriple.triple_id == KnowledgeGraphEvidence.triple_id)
                    .join(KnowledgeChunk, KnowledgeChunk.chunk_id == KnowledgeGraphEvidence.chunk_id)
                    .where(
                        KnowledgeGraphTriple.review_status == "approved",
                        Document.review_status == "approved",
                        KnowledgeChunk.review_status == "approved",
                        KnowledgeChunk.kg_enabled.is_(True),
                        KnowledgeChunk.archived.is_(False),
                        KnowledgeChunk.permission_level.in_(allowed),
                    )
                ),
            )
            .distinct()
        )

    async def list_databases(self, allowed: set[str]) -> list:
        """返回当前角色可浏览的图谱知识库（kb_id, name）。"""
        result = await self.session.execute(
            select(KnowledgeBase.kb_id, KnowledgeBase.name)
            .where(
                or_(
                    KnowledgeBase.kb_id.in_(self.visible_graph_kb_ids(allowed)),
                    KnowledgeBase.kb_id.in_(self.visible_shared_graph_kb_ids(allowed)),
                )
            )
            .order_by(KnowledgeBase.is_system.desc(), KnowledgeBase.name)
        )
        return list(result.all())

    async def list_configured_databases(self, role: str, allowed: set[str]) -> list:
        """返回当前角色配置的图谱知识库（kb_id, name），按配置顺序展示。"""
        result = await self.session.execute(
            select(KnowledgeBase.kb_id, KnowledgeBase.name)
            .join(VisualizationGraphConfig, VisualizationGraphConfig.kb_id == KnowledgeBase.kb_id)
            .where(
                VisualizationGraphConfig.role == role,
                VisualizationGraphConfig.enabled.is_(True),
                or_(
                    KnowledgeBase.kb_id.in_(self.visible_graph_kb_ids(allowed)),
                    KnowledgeBase.kb_id.in_(self.visible_shared_graph_kb_ids(allowed)),
                ),
            )
            .order_by(KnowledgeBase.is_system.desc(), VisualizationGraphConfig.sort_order.asc())
        )
        return list(result.all())





    async def claim_vector_pending(
        self,
        model: type[KnowledgeGraphEntity | KnowledgeGraphTriple],
        kb_id: str | None,
        document_id: str | None,
        *,
        lock_minutes: int,
    ) -> list:
        """把可投递的 pending/failed 图谱项置为 processing 并加锁，返回被本次锁定的行。

        逐字迁移自 GraphVectorIndexService._claim（含锁令牌生成与过滤条件），
        查询语义保持等价。
        """
        now = datetime.now(UTC)
        token = secrets.token_hex(16)
        conditions = [
            model.review_status == "approved",
            model.vector_status.in_(("pending", "failed")),
            (model.vector_next_retry_at.is_(None)) | (model.vector_next_retry_at <= now),
            (model.vector_locked_until.is_(None)) | (model.vector_locked_until <= now),
        ]
        if kb_id is not None:
            conditions.append(model.kb_id == kb_id)
        if document_id is not None and model is KnowledgeGraphEntity:
            conditions.append(
                model.entity_id.in_(
                    select(KnowledgeGraphEntityMention.entity_id).where(
                        KnowledgeGraphEntityMention.document_id == document_id
                    )
                )
            )
        elif document_id is not None:
            conditions.append(
                model.triple_id.in_(
                    select(KnowledgeGraphTripleMention.triple_id).where(
                        KnowledgeGraphTripleMention.document_id == document_id
                    )
                )
            )
        if model is KnowledgeGraphEntity:
            conditions.append(
                ~exists(1).where(
                    KnowledgeGraphEntityMention.entity_id == KnowledgeGraphEntity.entity_id,
                    Document.document_id == KnowledgeGraphEntityMention.document_id,
                    Document.is_imported.is_(True),
                )
            )
        else:
            conditions.append(
                ~exists(1).where(
                    KnowledgeGraphTripleMention.triple_id == KnowledgeGraphTriple.triple_id,
                    Document.document_id == KnowledgeGraphTripleMention.document_id,
                    Document.is_imported.is_(True),
                )
            )
        await self.session.execute(
            update(model)
            .where(*conditions)
            .values(
                vector_status="processing",
                vector_locked_until=now + timedelta(minutes=lock_minutes),
                vector_lock_token=token,
                vector_attempt_count=model.vector_attempt_count + 1,
            )
            .execution_options(synchronize_session="fetch")
        )
        rows = (
            await self.session.execute(select(model).where(model.vector_lock_token == token))
        ).scalars().all()
        return list(rows)

    async def imported_graph_item_ids(
        self,
        model: type[KnowledgeGraphEntity | KnowledgeGraphTriple],
        kb_id: str | None,
    ) -> set[str]:
        """返回经导入文档 mention 关联的图谱项 ID 集合（重建时需跳过的导入投影）。"""
        if model is KnowledgeGraphEntity:
            statement = (
                select(KnowledgeGraphEntity.entity_id)
                .join(
                    KnowledgeGraphEntityMention,
                    KnowledgeGraphEntityMention.entity_id == KnowledgeGraphEntity.entity_id,
                )
                .join(Document, Document.document_id == KnowledgeGraphEntityMention.document_id)
                .where(Document.is_imported.is_(True))
            )
        else:
            statement = (
                select(KnowledgeGraphTriple.triple_id)
                .join(
                    KnowledgeGraphTripleMention,
                    KnowledgeGraphTripleMention.triple_id == KnowledgeGraphTriple.triple_id,
                )
                .join(Document, Document.document_id == KnowledgeGraphTripleMention.document_id)
                .where(Document.is_imported.is_(True))
            )
        if kb_id is not None:
            statement = statement.where(model.kb_id == kb_id)
        return set((await self.session.execute(statement)).scalars())

    async def list_graph_items(
        self,
        model: type[KnowledgeGraphEntity | KnowledgeGraphTriple],
        kb_id: str | None,
    ) -> list:
        """按库列出全部图谱项（实体或三元组），供重建遍历。"""
        stmt = select(model)
        if kb_id is not None:
            stmt = stmt.where(model.kb_id == kb_id)
        return list((await self.session.execute(stmt)).scalars().all())

    async def list_kb_documents(self, kb_id: str | None) -> list[Document]:
        """按库列出文档（导入文档由调用方按业务规则跳过）。"""
        stmt = select(Document)
        if kb_id is not None:
            stmt = stmt.where(Document.kb_id == kb_id)
        return list((await self.session.execute(stmt)).scalars().all())

    async def entity_mentions_with_chunks(self, entity_id: str) -> list:
        """返回实体的全部 mention 行及关联 chunk（(mention, chunk) 二元组列表）。"""
        return list(
            (
                await self.session.execute(
                    select(KnowledgeGraphEntityMention, KnowledgeChunk)
                    .join(KnowledgeChunk, KnowledgeChunk.chunk_id == KnowledgeGraphEntityMention.chunk_id)
                    .where(KnowledgeGraphEntityMention.entity_id == entity_id)
                )
            ).all()
        )

    async def list_triple_mentions(self, triple_id: str) -> list[KnowledgeGraphTripleMention]:
        """返回三元组的全部 mention 行。"""
        return list(
            (
                await self.session.execute(
                    select(KnowledgeGraphTripleMention).where(
                        KnowledgeGraphTripleMention.triple_id == triple_id
                    )
                )
            ).scalars().all()
        )

    async def evidence_with_chunks(self, triple_id: str) -> list:
        """返回三元组的全部证据行及关联 chunk（(evidence, chunk) 二元组列表）。"""
        return list(
            (
                await self.session.execute(
                    select(KnowledgeGraphEvidence, KnowledgeChunk)
                    .join(KnowledgeChunk, KnowledgeChunk.chunk_id == KnowledgeGraphEvidence.chunk_id)
                    .where(KnowledgeGraphEvidence.triple_id == triple_id)
                )
            ).all()
        )

    async def get_entity_by_id(self, entity_id: str) -> KnowledgeGraphEntity:
        """按 ID 取实体行；不存在时与原实现一致抛 NoResultFound。"""
        return (
            await self.session.execute(
                select(KnowledgeGraphEntity).where(KnowledgeGraphEntity.entity_id == entity_id)
            )
        ).scalar_one()





    async def list_entity_page(
        self,
        kb_id: str,
        after_entity_id: str | None,
        limit: int,
    ) -> list[KnowledgeGraphEntity]:
        """按 entity_id keyset 分页读取某库实体（名称投影全量重建用）。"""
        stmt = select(KnowledgeGraphEntity).where(KnowledgeGraphEntity.kb_id == kb_id)
        if after_entity_id is not None:
            stmt = stmt.where(KnowledgeGraphEntity.entity_id > after_entity_id)
        stmt = stmt.order_by(KnowledgeGraphEntity.entity_id).limit(limit)
        return list((await self.session.execute(stmt)).scalars().all())

    async def entity_ids_by_document(self, document_id: str) -> list[str]:
        """返回文档 mention 关联的全部实体 ID。"""
        return list(
            (
                await self.session.execute(
                    select(KnowledgeGraphEntityMention.entity_id).where(
                        KnowledgeGraphEntityMention.document_id == document_id
                    )
                )
            ).scalars().all()
        )

    async def list_entities_by_ids(self, entity_ids: list[str]) -> list[KnowledgeGraphEntity]:
        """按 ID 集合批量读取实体行。"""
        return list(
            (
                await self.session.execute(
                    select(KnowledgeGraphEntity).where(
                        KnowledgeGraphEntity.entity_id.in_(sorted(set(entity_ids)))
                    )
                )
            ).scalars().all()
        )





    async def list_shared_import_sources(self, kb_id: str) -> list:
        """返回目标库共享引用指向的 (源库 kb_id, 源文档 document_id) 行。

        逐字迁移自 GraphRetrievalService._shared_graph_doc_scope 的查询部分
        （含 hasattr 守卫与异常吞并：共享引用查询失败不影响普通库检索）。
        """
        try:
            result = await self.session.execute(
                select(KnowledgeFileImport.source_kb_id, KnowledgeFileImport.source_document_id)
                .join(KnowledgeFile, KnowledgeFile.file_id == KnowledgeFileImport.target_file_id)
                .where(
                    KnowledgeFileImport.target_kb_id == kb_id,
                    KnowledgeFile.is_shared_ref.is_(True),
                    KnowledgeFileImport.source_document_id.isnot(None),
                )
            )
            return list(result.all()) if hasattr(result, "all") else []
        except Exception:
            return []

    async def connected_entity_pairs(self, entity_ids: set[str]) -> list:
        """返回与给定实体（任一端）关联的 approved 三元组 (源实体ID, 目标实体ID) 行。"""
        return list(
            (
                await self.session.execute(
                    select(
                        KnowledgeGraphTriple.source_entity_id,
                        KnowledgeGraphTriple.target_entity_id,
                    ).where(
                        KnowledgeGraphTriple.review_status == "approved",
                        or_(
                            KnowledgeGraphTriple.source_entity_id.in_(entity_ids),
                            KnowledgeGraphTriple.target_entity_id.in_(entity_ids),
                        ),
                    )
                )
            ).all()
        )

    async def triple_candidates_with_evidence(
        self,
        allowed_pairs: set[tuple[str, str]],
        allowed: set[str],
    ) -> list:
        """按 (triple_id, document_id) 白名单回连 approved 三元组 + 实体 + 证据 + chunk。

        逐字迁移自 GraphRetrievalService.search_triple_candidates 的主查询
        （按证据置信度降序、null 置最后）。
        """
        source_entity = aliased(KnowledgeGraphEntity)
        target_entity = aliased(KnowledgeGraphEntity)
        return list(
            (
                await self.session.execute(
                    select(KnowledgeGraphTriple, source_entity, target_entity, KnowledgeGraphEvidence, KnowledgeChunk)
                    .join(source_entity, source_entity.entity_id == KnowledgeGraphTriple.source_entity_id)
                    .join(target_entity, target_entity.entity_id == KnowledgeGraphTriple.target_entity_id)
                    .join(KnowledgeGraphEvidence, KnowledgeGraphEvidence.triple_id == KnowledgeGraphTriple.triple_id)
                    .join(KnowledgeChunk, KnowledgeChunk.chunk_id == KnowledgeGraphEvidence.chunk_id)
                    .where(
                        tuple_(KnowledgeGraphTriple.triple_id, KnowledgeGraphEvidence.document_id).in_(allowed_pairs),
                        KnowledgeGraphTriple.review_status == "approved",
                        source_entity.review_status == "approved",
                        target_entity.review_status == "approved",
                        KnowledgeGraphEvidence.review_status == "approved",
                        KnowledgeChunk.review_status == "approved",
                        KnowledgeChunk.rag_enabled.is_(True),
                        KnowledgeChunk.archived.is_(False),
                        KnowledgeChunk.permission_level.in_(allowed),
                    )
                    .order_by(KnowledgeGraphEvidence.confidence.desc().nullslast())
                )
            ).all()
        )

    async def conflicting_triples(
        self,
        candidate_keys: set[tuple[str, str]],
        allowed: set[str],
        allowed_document_ids: set[str],
    ) -> list:
        """查询与候选 (源实体, 关系) 相同的其余 approved 三元组（功能关系冲突判定用）。"""
        source_entity = aliased(KnowledgeGraphEntity)
        target_entity = aliased(KnowledgeGraphEntity)
        return list(
            (
                await self.session.execute(
                    select(
                        KnowledgeGraphTriple.triple_id,
                        KnowledgeGraphTriple.source_entity_id,
                        KnowledgeGraphTriple.relation_type,
                        KnowledgeGraphTriple.target_entity_id,
                        KnowledgeGraphTriple.claim_type,
                    )
                    .join(KnowledgeGraphEvidence, KnowledgeGraphEvidence.triple_id == KnowledgeGraphTriple.triple_id)
                    .join(KnowledgeChunk, KnowledgeChunk.chunk_id == KnowledgeGraphEvidence.chunk_id)
                    .join(source_entity, source_entity.entity_id == KnowledgeGraphTriple.source_entity_id)
                    .join(target_entity, target_entity.entity_id == KnowledgeGraphTriple.target_entity_id)
                    .where(
                        KnowledgeGraphTriple.review_status == "approved",
                        source_entity.review_status == "approved",
                        target_entity.review_status == "approved",
                        KnowledgeGraphEvidence.review_status == "approved",
                        KnowledgeChunk.review_status == "approved",
                        KnowledgeChunk.rag_enabled.is_(True),
                        KnowledgeChunk.archived.is_(False),
                        KnowledgeChunk.permission_level.in_(allowed),
                        KnowledgeGraphEvidence.document_id.in_(allowed_document_ids),
                        tuple_(
                            KnowledgeGraphTriple.source_entity_id,
                            KnowledgeGraphTriple.relation_type,
                        ).in_(candidate_keys),
                    )
                )
            ).all()
        )

    async def visible_scope_triples(
        self,
        scope_kb_id: str,
        allowed: set[str],
        document_ids: list[str] | None,
    ) -> list[KnowledgeGraphTriple]:
        """返回一个检索 scope（自有库或共享引用源库）内角色可见的 approved 三元组。"""
        triple_conditions = [
            KnowledgeGraphTriple.kb_id == scope_kb_id,
            KnowledgeGraphTriple.review_status == "approved",
            KnowledgeGraphTriple.source_entity_id.in_(
                select(KnowledgeGraphEntity.entity_id).where(
                    KnowledgeGraphEntity.kb_id == scope_kb_id,
                    KnowledgeGraphEntity.review_status == "approved",
                )
            ),
            KnowledgeGraphTriple.target_entity_id.in_(
                select(KnowledgeGraphEntity.entity_id).where(
                    KnowledgeGraphEntity.kb_id == scope_kb_id,
                    KnowledgeGraphEntity.review_status == "approved",
                )
            ),
            Document.review_status == "approved",
            KnowledgeChunk.review_status == "approved",
            KnowledgeChunk.rag_enabled.is_(True),
            KnowledgeChunk.kg_enabled.is_(True),
            KnowledgeChunk.archived.is_(False),
            KnowledgeChunk.permission_level.in_(allowed),
        ]
        if document_ids is not None:
            triple_conditions.append(KnowledgeGraphEvidence.document_id.in_(document_ids))
        return list(
            (
                await self.session.execute(
                    select(KnowledgeGraphTriple)
                    .join(KnowledgeGraphEvidence, KnowledgeGraphEvidence.triple_id == KnowledgeGraphTriple.triple_id)
                    .join(Document, Document.document_id == KnowledgeGraphEvidence.document_id)
                    .join(KnowledgeChunk, KnowledgeChunk.chunk_id == KnowledgeGraphEvidence.chunk_id)
                    .where(*triple_conditions)
                    .distinct()
                )
            ).scalars().all()
        )

    async def visible_scope_mentions(
        self,
        scope_kb_id: str,
        entity_ids: set[str],
        allowed: set[str],
        document_ids: list[str] | None,
    ) -> list:
        """返回一个检索 scope 内指定实体的可见 (mention, chunk) 行。"""
        mention_conditions = [
            KnowledgeGraphEntityMention.kb_id == scope_kb_id,
            KnowledgeGraphEntityMention.entity_id.in_(entity_ids),
            Document.review_status == "approved",
            KnowledgeChunk.review_status == "approved",
            KnowledgeChunk.rag_enabled.is_(True),
            KnowledgeChunk.kg_enabled.is_(True),
            KnowledgeChunk.archived.is_(False),
            KnowledgeChunk.permission_level.in_(allowed),
        ]
        if document_ids is not None:
            mention_conditions.append(KnowledgeGraphEntityMention.document_id.in_(document_ids))
        return list(
            (
                await self.session.execute(
                    select(KnowledgeGraphEntityMention, KnowledgeChunk)
                    .join(KnowledgeChunk, KnowledgeChunk.chunk_id == KnowledgeGraphEntityMention.chunk_id)
                    .join(Document, Document.document_id == KnowledgeGraphEntityMention.document_id)
                    .where(*mention_conditions)
                    .distinct()
                )
            ).all()
        )
