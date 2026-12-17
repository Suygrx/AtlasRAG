"""图谱审核、查询与构建管理服务。"""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from fastapi import HTTPException, status
from sqlalchemy import and_, delete, func, or_, select, Text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from app.models.knowledge import (
    Document,
    DocumentProcessTask,
    KnowledgeBase,
    KnowledgeChunk,
    KnowledgeFile,
    KnowledgeFileImport,
    KnowledgeGraphComponentMember,
    KnowledgeGraphComponentMeta,
    KnowledgeGraphEntity,
    KnowledgeGraphEntityMention,
    KnowledgeGraphEvidence,
    KnowledgeGraphTriple,
    KnowledgeGraphTripleMention,
    new_prefixed_id,
)
from app.repositories.graph_persistence import GraphPersistenceRepository
from app.services.common_kb_service import notify_common_kb_change
from app.services.graph_projection import GraphProjectionService
from app.tasks.celery_app import celery_app

GraphReviewStatus = Literal["pending", "approved", "rejected", "needs_revision"]
ACTIVE_GRAPH_TASK_STEPS = ("graph_extract", "graph_vector_index")

OVERVIEW_LARGE_COMPONENT_ENTRIES = 100
ROLE_PERMISSION_LEVELS = {
    "visitor": {"public"},
    "docent": {"public", "internal"},
    "researcher": {"public", "internal", "research_only"},
    "admin": {"public", "internal", "research_only", "admin_only"},
}

COMPONENT_CACHE_MAX_AGE = timedelta(hours=24)

_COMPONENT_REBUILD_LOCKS: dict[tuple[str, str], asyncio.Lock] = {}

logger = logging.getLogger(__name__)


class GraphService:
    """以 PostgreSQL 为权威源提供图谱查询、审核和构建状态。"""

    def __init__(
        self,
        session: AsyncSession,
        *,
        projection: GraphProjectionService | None = None,
        index_projection: Any | None = None,
        name_index: Any | None = None,
    ):
        self.session = session
        self.projection = projection

        self.index_projection = index_projection

        self.name_index = name_index

    async def list_entities(
        self,
        kb_id: str,
        *,
        role: str = "visitor",
        keyword: str | None = None,
        label: str | None = None,
        review_status: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[dict[str, Any]], int]:
        stmt = select(KnowledgeGraphEntity).where(KnowledgeGraphEntity.kb_id == kb_id)
        count_stmt = select(func.count()).select_from(KnowledgeGraphEntity).where(KnowledgeGraphEntity.kb_id == kb_id)
        if keyword:
            condition = or_(
                KnowledgeGraphEntity.name.ilike(f"%{keyword}%"),
                KnowledgeGraphEntity.normalized_name.ilike(f"%{keyword}%"),
            )
            stmt = stmt.where(condition)
            count_stmt = count_stmt.where(condition)
        if label:
            stmt = stmt.where(KnowledgeGraphEntity.label == label)
            count_stmt = count_stmt.where(KnowledgeGraphEntity.label == label)
        if review_status:
            stmt = stmt.where(KnowledgeGraphEntity.review_status == review_status)
            count_stmt = count_stmt.where(KnowledgeGraphEntity.review_status == review_status)
        total = int((await self.session.execute(count_stmt)).scalar_one())
        rows = (
            (
                await self.session.execute(
                    stmt.order_by(KnowledgeGraphEntity.name, KnowledgeGraphEntity.id)
                    .offset((page - 1) * page_size)
                    .limit(page_size)
                )
            )
            .scalars()
            .all()
        )
        visible = await self._visible_entity_ids(kb_id, role)
        if review_status == "approved":
            return [self.entity_out(row) for row in rows if row.entity_id in visible], total
        return [self.entity_out(row) for row in rows], total

    async def list_triples(
        self,
        kb_id: str,
        *,
        role: str = "visitor",
        keyword: str | None = None,
        relation_type: str | None = None,
        claim_type: str | None = None,
        review_status: str = "approved",
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[dict[str, Any]], int]:
        source = aliased(KnowledgeGraphEntity)
        target = aliased(KnowledgeGraphEntity)
        stmt = (
            select(KnowledgeGraphTriple, source, target)
            .join(source, source.entity_id == KnowledgeGraphTriple.source_entity_id)
            .join(target, target.entity_id == KnowledgeGraphTriple.target_entity_id)
            .where(KnowledgeGraphTriple.kb_id == kb_id)
        )
        if review_status:
            stmt = stmt.where(KnowledgeGraphTriple.review_status == review_status)
        if relation_type:
            stmt = stmt.where(KnowledgeGraphTriple.relation_type == relation_type.upper())
        if claim_type:
            stmt = stmt.where(KnowledgeGraphTriple.claim_type == claim_type)
        if keyword:
            stmt = stmt.where(KnowledgeGraphTriple.content.ilike(f"%{keyword}%"))
        total = int((await self.session.execute(select(func.count()).select_from(stmt.subquery()))).scalar_one())
        rows = (
            await self.session.execute(
                stmt.order_by(KnowledgeGraphTriple.id)
                .offset((page - 1) * page_size)
                .limit(page_size)
            )
        ).all()
        eligible = {triple.triple_id for triple, _, _ in rows if await self._is_triple_visible(triple, role)}
        evidence_by_triple = await self._evidence_by_triple([triple.triple_id for triple, _, _ in rows])
        return [
            self.triple_out(triple, source_row, target_row, evidence_by_triple.get(triple.triple_id, []))
            for triple, source_row, target_row in rows
            if triple.triple_id in eligible
        ], total

    async def entity_detail(self, entity_id: str, *, role: str = "visitor") -> dict[str, Any]:
        entity = await self.get_entity(entity_id)
        await self._require_entity_visible(entity, role)
        evidence = await self._entity_evidence(entity)
        return {**self.entity_out(entity), "evidence": evidence}

    async def entity_neighbors(
        self,
        entity_id: str,
        *,
        role: str = "visitor",
        depth: int = 1,
        limit: int = 100,
        kb_id: str | None = None,
    ) -> dict[str, Any]:
        """展开邻居。kb_id 提供时按该库（含其共享引用范围）取子图，避免带出未导入源库图谱。"""
        entity = await self.get_entity(entity_id)
        await self._require_entity_visible(entity, role)
        scope_kb = kb_id or entity.kb_id
        result = await self.subgraph(scope_kb, role=role, keyword=None, entity_ids=[entity_id], depth=depth, limit=limit)
        return {
            "entity": self.entity_out(entity),
            "nodes": result["nodes"],
            "edges": result["edges"],
        }

    async def relation_detail(self, relation_id: str, *, role: str = "visitor") -> dict[str, Any]:
        triple = await self.get_triple(relation_id)
        if not await self._is_triple_visible(triple, role):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="关系不存在")
        source = await self.get_entity(triple.source_entity_id)
        target = await self.get_entity(triple.target_entity_id)
        evidence = (await self._evidence_by_triple([triple.triple_id])).get(triple.triple_id, [])
        return self.triple_out(triple, source, target, evidence)

    @staticmethod
    def _union_components(edges: Iterable[tuple[str, str]]) -> dict[str, str]:
        """无向连通块划分（并查集 + 路径压缩）：返回边端点实体 → 连通块根 id。

        关系有方向，但连通性按无向处理（A→B 即视为同块）。
        入参为 (source_entity_id, target_entity_id) 边对：缓存重建用轻量列行即可，
        无需 ORM 三元组对象。
        """
        parent: dict[str, str] = {}

        def find(item: str) -> str:
            root = item
            while parent.get(root, root) != root:
                root = parent[root]
            while parent.get(item, item) != item:
                parent[item], item = root, parent[item]
            return root

        for source, target in edges:
            for endpoint in (source, target):
                parent.setdefault(endpoint, endpoint)
            source_root, target_root = find(source), find(target)
            if source_root != target_root:
                parent[target_root] = source_root
        return {entity_id: find(entity_id) for entity_id in parent}

    async def overview(
        self,
        kb_id: str,
        *,
        role: str = "admin",
        limit: int = 2000,
        include_deletable: bool = True,
    ) -> dict[str, Any]:
        """连通块总览：大图谱按连通块下钻导航的入口视图。

        读取物化缓存（knowledge_graph_component_members + meta）：先做指纹校验
        （合格边数 / 可见实体数两个聚合），失配或超龄则懒重建后返回；命中时总览
        退化为索引扫描 + 窗口函数（毫秒级）。

        语义不变：每个连通块取度数最高的实体作为代表节点——度数并列最高的全部展示；
        所有连通块的代表节点必须全部返回，limit 只约束超限大块的额外入口（补充块内
        次高度数实体，便于单一大块导航）。点击入口经 subgraph(component=...) 查看
        该实体所在连通块。孤立实体（可见但无任何关系）不参与展示，计数返回给前端
        供「清理孤立实体」入口使用（公共探索端 include_deletable=False 跳过该统计，
        deletable 属管理端清理概念，仅 admin 分区在重建时计算）。
        """
        await self.get_kb(kb_id)
        meta = await self._ensure_components(kb_id, role)



        window = (
            select(
                KnowledgeGraphComponentMember.component_id.label("component_id"),
                KnowledgeGraphComponentMember.entity_id.label("entity_id"),
                KnowledgeGraphComponentMember.degree.label("degree"),
                func.count()
                .over(partition_by=KnowledgeGraphComponentMember.component_id)
                .label("size"),
                (func.sum(KnowledgeGraphComponentMember.degree).over(
                    partition_by=KnowledgeGraphComponentMember.component_id
                ) / 2).label("edges"),
                func.max(KnowledgeGraphComponentMember.degree).over(
                    partition_by=KnowledgeGraphComponentMember.component_id
                ).label("max_degree"),
                func.row_number()
                .over(
                    partition_by=KnowledgeGraphComponentMember.component_id,
                    order_by=(KnowledgeGraphComponentMember.degree.desc(), KnowledgeGraphComponentMember.entity_id),
                )
                .label("rk"),
            )
            .where(
                KnowledgeGraphComponentMember.kb_id == kb_id,
                KnowledgeGraphComponentMember.role == role,
            )
            .subquery()
        )
        rows = (
            await self.session.execute(
                select(window).where(
                    or_(
                        window.c.degree == window.c.max_degree,
                        and_(window.c.size > limit, window.c.rk <= OVERVIEW_LARGE_COMPONENT_ENTRIES),
                    )
                )
            )
        ).all()
        representatives: list[tuple[Any, Any, Any]] = []
        extras: list[tuple[Any, Any, Any]] = []
        for row in rows:
            (representatives if row.degree == row.max_degree else extras).append(row)

        def sort_key(item: Any) -> tuple[int, str]:
            return (-int(item.size), str(item.entity_id))


        truncated = len(representatives) + len(extras) > limit
        if truncated:
            extras = sorted(extras, key=sort_key)[: max(limit - len(representatives), 0)]
        selected = sorted(representatives + extras, key=sort_key)

        entity_rows: dict[str, KnowledgeGraphEntity] = {}
        selected_ids = [row.entity_id for row in selected]
        for start in range(0, len(selected_ids), 1000):
            batch = selected_ids[start : start + 1000]
            found = (
                (
                    await self.session.execute(
                        select(KnowledgeGraphEntity).where(KnowledgeGraphEntity.entity_id.in_(batch))
                    )
                )
                .scalars()
                .all()
            )
            entity_rows.update({row.entity_id: row for row in found})
        nodes: list[dict[str, Any]] = []
        for row in selected:
            entity = entity_rows.get(row.entity_id)
            if entity is None:
                continue
            node = self.entity_out(entity)
            node["degree"] = int(row.degree)
            node["component_size"] = int(row.size)
            node["component_edges"] = int(row.edges)
            nodes.append(node)
        totals: dict[str, Any] = {
            "entities": meta.visible_count,
            "triples": meta.edge_count,
            "components": meta.components_count,
            "isolated": meta.isolated_count,
        }
        if include_deletable:
            totals["isolated_deletable"] = meta.isolated_deletable_count if role == "admin" else 0
        return {"nodes": nodes, "totals": totals, "truncated": truncated}

    async def rebuild_components(self, kb_id: str, *, roles: list[str] | None = None) -> None:
        """重建连通块物化缓存（全量重算，幂等）。

        在图谱构建完成 / 批量审核后由后台任务调用做预热；读取路径 (_ensure_components)
        指纹失配时也会懒触发。不做增量合并/分裂维护：删除会造成块分裂，增量逻辑
        极易出错，而全量重算在轻量列上仅秒级且永远正确。
        """
        await self.get_kb(kb_id)
        for role in roles or list(ROLE_PERMISSION_LEVELS):
            await self._rebuild_components_for_role(kb_id, role)

    async def _rebuild_components_for_role(self, kb_id: str, role: str) -> KnowledgeGraphComponentMeta:
        scope_kb_ids, source_doc_ids = await self._shared_graph_scope(kb_id)
        edge_rows = (
            await self.session.execute(
                self._eligible_triples_stmt(kb_id, role, scope_kb_ids, source_doc_ids)
            )
        ).all()
        edges = [(row.src, row.dst) for row in edge_rows]
        roots = self._union_components(edges)
        degree: dict[str, int] = defaultdict(int)
        for source, target in edges:
            degree[source] += 1
            degree[target] += 1

        component_members: dict[str, list[str]] = defaultdict(list)
        for entity_id, root in roots.items():
            component_members[root].append(entity_id)
        component_of: dict[str, str] = {}
        for member_ids in component_members.values():
            component_id = min(member_ids)
            for entity_id in member_ids:
                component_of[entity_id] = component_id
        visible_ids = await self._visible_entity_ids(kb_id, role)
        isolated_ids = sorted(visible_ids - roots.keys())
        deletable_count = 0
        if role == "admin":

            entity_kb_ids = await self._entity_kb_id_map(isolated_ids)
            deletable = await self._isolated_deletable_entity_ids(kb_id, isolated_ids, entity_kb_ids)
            deletable_count = len(deletable)

        await self.session.execute(
            delete(KnowledgeGraphComponentMember).where(
                KnowledgeGraphComponentMember.kb_id == kb_id,
                KnowledgeGraphComponentMember.role == role,
            )
        )
        await self.session.execute(
            delete(KnowledgeGraphComponentMeta).where(
                KnowledgeGraphComponentMeta.kb_id == kb_id,
                KnowledgeGraphComponentMeta.role == role,
            )
        )
        member_rows = [
            KnowledgeGraphComponentMember(
                kb_id=kb_id,
                role=role,
                component_id=component_of[entity_id],
                entity_id=entity_id,
                degree=degree[entity_id],
            )
            for entity_id in sorted(roots)
        ]

        for start in range(0, len(member_rows), 1000):
            self.session.add_all(member_rows[start : start + 1000])
            await self.session.flush()
        meta = KnowledgeGraphComponentMeta(
            kb_id=kb_id,
            role=role,
            edge_count=len(edges),
            visible_count=len(visible_ids),
            components_count=len(component_members),
            isolated_count=len(isolated_ids),
            isolated_deletable_count=deletable_count,
            built_at=datetime.now(UTC),
        )
        self.session.add(meta)
        await self.session.flush()
        return meta

    async def _ensure_components(self, kb_id: str, role: str) -> KnowledgeGraphComponentMeta:
        """读取缓存的入口：指纹校验（合格边数 + 可见实体数）+ 最大年龄，失配懒重建。

        任何结构变更（审核/删除/权限/归档/导入范围变化）都会改变两个指纹之一，
        失配即重建——不依赖失效钩子，杜绝缓存不一致。指纹校验是两次聚合查询
        （索引扫描，毫秒~百毫秒），远低于全量重算。
        """
        scope_kb_ids, source_doc_ids = await self._shared_graph_scope(kb_id)
        edge_count = int(
            (
                await self.session.execute(
                    select(func.count()).select_from(
                        self._eligible_triples_stmt(kb_id, role, scope_kb_ids, source_doc_ids).subquery()
                    )
                )
            ).scalar_one()
        )
        visible_count = await self._visible_entity_count(kb_id, role)
        meta = (
            (
                await self.session.execute(
                    select(KnowledgeGraphComponentMeta).where(
                        KnowledgeGraphComponentMeta.kb_id == kb_id,
                        KnowledgeGraphComponentMeta.role == role,
                    )
                )
            )
            .scalars()
            .first()
        )
        if (
            meta is not None
            and meta.edge_count == edge_count
            and meta.visible_count == visible_count
            and datetime.now(UTC) - meta.built_at.replace(tzinfo=UTC) < COMPONENT_CACHE_MAX_AGE
        ):
            return meta
        lock_key = (kb_id, role)
        lock = _COMPONENT_REBUILD_LOCKS.setdefault(lock_key, asyncio.Lock())
        async with lock:

            meta = (
                (
                    await self.session.execute(
                        select(KnowledgeGraphComponentMeta).where(
                            KnowledgeGraphComponentMeta.kb_id == kb_id,
                            KnowledgeGraphComponentMeta.role == role,
                        )
                    )
                )
                .scalars()
                .first()
            )
            if (
                meta is not None
                and meta.edge_count == edge_count
                and meta.visible_count == visible_count
                and datetime.now(UTC) - meta.built_at.replace(tzinfo=UTC) < COMPONENT_CACHE_MAX_AGE
            ):
                return meta
            return await self._rebuild_components_for_role(kb_id, role)

    async def _entity_kb_id_map(self, entity_ids: list[str]) -> dict[str, str]:
        """批量取实体所属 kb_id（分批 IN，供可删孤立实体过滤跨库实体）。"""
        result: dict[str, str] = {}
        for start in range(0, len(entity_ids), 1000):
            rows = (
                await self.session.execute(
                    select(KnowledgeGraphEntity.entity_id, KnowledgeGraphEntity.kb_id).where(
                        KnowledgeGraphEntity.entity_id.in_(entity_ids[start : start + 1000])
                    )
                )
            ).all()
            result.update({row[0]: row[1] for row in rows})
        return result

    async def _is_common_kb(self, kb_id: str) -> bool:
        """判断是否系统常用知识库（孤立实体清理的文件通知仅对常用库有意义）。"""
        from app.services.common_kb_service import CommonKbError, CommonKnowledgeBaseService

        try:
            common = await CommonKnowledgeBaseService(self.session).get_common_kb()
        except CommonKbError:
            return False
        return common.kb_id == kb_id

    async def _isolated_deletable_entity_ids(
        self,
        kb_id: str,
        isolated_ids: list[str],
        entity_kb_ids: dict[str, str],
    ) -> list[str]:
        """从孤立实体中筛选可物理删除的：本库自有 + 无任何状态的三元组引用 + 非导入投影。

        - 跨库实体（共享引用源库）不能删，否则会改动源库数据；
        - 被 pending 三元组引用的实体不能删，审核通过后即入图，删除会产生悬空引用；
        - 常用知识库导入投影只读：mention 挂在 is_imported 文档上的实体跳过。
        entity_kb_ids：实体 → 所属 kb_id 映射（分批查询可得，无需全量 ORM 实体）。
        """
        candidates = [
            entity_id
            for entity_id in isolated_ids
            if entity_kb_ids.get(entity_id) == kb_id
        ]
        if not candidates:
            return []


        chunk_size = 1000
        referenced: set[str] = set()
        for column in (KnowledgeGraphTriple.source_entity_id, KnowledgeGraphTriple.target_entity_id):
            for start in range(0, len(candidates), chunk_size):
                rows = await self.session.execute(
                    select(column).where(column.in_(candidates[start : start + chunk_size]))
                )
                referenced.update(row[0] for row in rows)
        imported: set[str] = set()
        for start in range(0, len(candidates), chunk_size):
            imported_rows = await self.session.execute(
                select(KnowledgeGraphEntityMention.entity_id)
                .join(Document, Document.document_id == KnowledgeGraphEntityMention.document_id)
                .where(
                    KnowledgeGraphEntityMention.entity_id.in_(candidates[start : start + chunk_size]),
                    Document.is_imported.is_(True),
                )
            )
            imported.update(row[0] for row in imported_rows)
        return [entity_id for entity_id in candidates if entity_id not in referenced and entity_id not in imported]

    async def delete_isolated_entities(self, kb_id: str) -> dict[str, int]:
        """物理删除本库可见但无任何关系的孤立实体。

        同时清理实体 mention、chunk.ent_ids 悬空引用与向量投影；共享引用源库
        实体、被 pending 三元组引用的实体、常用库导入投影一律跳过。
        """
        await self.get_kb(kb_id)

        scope_kb_ids, source_doc_ids = await self._shared_graph_scope(kb_id)
        edge_rows = (
            await self.session.execute(
                self._eligible_triples_stmt(kb_id, "admin", scope_kb_ids, source_doc_ids)
            )
        ).all()
        roots = self._union_components((row.src, row.dst) for row in edge_rows)
        visible_ids = await self._visible_entity_ids(kb_id, "admin")
        isolated_ids = [entity_id for entity_id in visible_ids if entity_id not in roots]
        entity_kb_ids = await self._entity_kb_id_map(isolated_ids)
        deletable = await self._isolated_deletable_entity_ids(kb_id, isolated_ids, entity_kb_ids)
        if not deletable:
            return {"deleted_entities": 0, "cleaned_mentions": 0, "skipped": len(isolated_ids)}





        batch_size = 1000
        deleted = len(deletable)
        cleaned_mentions = 0
        affected_file_ids: set[str] = set()
        affected_chunk_ids: set[str] = set()
        deletable_set = set(deletable)


        for start in range(0, len(deletable), batch_size):
            batch = deletable[start : start + batch_size]
            mention_rows = (
                await self.session.execute(
                    select(
                        KnowledgeGraphEntityMention.file_id,
                        KnowledgeGraphEntityMention.chunk_id,
                    )
                    .where(KnowledgeGraphEntityMention.entity_id.in_(batch))
                    .distinct()
                )
            ).all()
            for file_id, chunk_id in mention_rows:
                if file_id:
                    affected_file_ids.add(file_id)
                if chunk_id:
                    affected_chunk_ids.add(chunk_id)


        for start in range(0, len(deletable), batch_size):
            result = await self.session.execute(
                delete(KnowledgeGraphEntityMention).where(
                    KnowledgeGraphEntityMention.entity_id.in_(
                        deletable[start : start + batch_size]
                    )
                )
            )
            cleaned_mentions += result.rowcount or 0


        if self.projection is not None:
            await self.projection.delete_items(kb_id, "entity", deletable)


        if self.name_index is not None:
            try:
                await self.name_index.delete_entities(deletable)
            except Exception as exc:
                logger.warning("孤立实体清理：名称索引同步失败（不影响删除结果）: %s", exc)


        for start in range(0, len(deletable), batch_size):
            await self.session.execute(
                delete(KnowledgeGraphEntity).where(
                    KnowledgeGraphEntity.entity_id.in_(
                        deletable[start : start + batch_size]
                    )
                )
            )




        sync_semaphore = asyncio.Semaphore(20)

        async def _sync_chunk(chunk: Any) -> None:
            async with sync_semaphore:
                await self.index_projection.sync_chunk_metadata(
                    chunk.kb_id, chunk, {"ent_ids": chunk.ent_ids}
                )

        sync_tasks: list[Any] = []
        for start in range(0, len(affected_chunk_ids), batch_size):
            chunk_ids = sorted(affected_chunk_ids)[start : start + batch_size]
            chunk_rows = (
                (
                    await self.session.execute(
                        select(KnowledgeChunk).where(KnowledgeChunk.chunk_id.in_(chunk_ids))
                    )
                )
                .scalars()
                .all()
            )
            for chunk in chunk_rows:
                ent_ids = list(getattr(chunk, "ent_ids", None) or [])
                if any(entity_id in deletable_set for entity_id in ent_ids):
                    chunk.ent_ids = [entity_id for entity_id in ent_ids if entity_id not in deletable_set]



                    if (
                        self.index_projection is not None
                        and chunk.review_status == "approved"
                        and chunk.rag_enabled is True
                        and chunk.archived is False
                    ):
                        sync_tasks.append(_sync_chunk(chunk))
        if sync_tasks:



            sync_results = await asyncio.gather(*sync_tasks, return_exceptions=True)
            for sync_result in sync_results:
                if isinstance(sync_result, BaseException):
                    logger.warning(
                        "孤立实体清理：chunk ent_ids 投影同步失败（不影响删除结果）: %s",
                        sync_result,
                    )



        if affected_file_ids and await self._is_common_kb(kb_id):
            for file_id in affected_file_ids:
                await notify_common_kb_change(kb_id, file_id, "graph_build", session=self.session)
        return {
            "deleted_entities": deleted,
            "cleaned_mentions": cleaned_mentions,
            "skipped": len(isolated_ids) - deleted,
        }

    async def subgraph(
        self,
        kb_id: str,
        *,
        role: str = "visitor",
        keyword: str | None = None,
        entity_ids: list[str] | None = None,
        depth: int = 1,
        limit: int = 200,
        component_entity_id: str | None = None,
    ) -> dict[str, Any]:

        if component_entity_id:
            return await self._component_subgraph(kb_id, component_entity_id, role=role, limit=limit)
        normalized_keyword = (keyword or "").strip().lower()
        matching = set(entity_ids or [])
        max_depth = min(max(depth, 1), 3)
        max_nodes = min(max(limit, 1), 10000)







        if (
            not normalized_keyword
            and not matching
            and await self._visible_entity_count(kb_id, role) > max_nodes
        ):
            return {"nodes": [], "edges": [], "truncated": True}
        triples, entities_by_id = await self._eligible_graph(kb_id, role)
        if normalized_keyword:
            for entity in entities_by_id.values():
                text = " ".join([entity.name, *(entity.aliases or [])]).lower()
                if normalized_keyword in text:
                    matching.add(entity.entity_id)
        elif not matching:



            matching.update(await self._visible_entity_ids(kb_id, role))

        frontier = set(matching)
        visited_nodes = set(frontier)
        selected_edges: list[KnowledgeGraphTriple] = []


        max_edges = min(max(limit * 10, 2000), 20000)
        for _ in range(max_depth):
            next_frontier: set[str] = set()
            for triple in triples:
                if len(selected_edges) >= max_edges:
                    break
                if triple.source_entity_id in frontier or triple.target_entity_id in frontier:
                    selected_edges.append(triple)
                    for endpoint in (triple.source_entity_id, triple.target_entity_id):
                        if endpoint not in visited_nodes:
                            visited_nodes.add(endpoint)
                            next_frontier.add(endpoint)
            frontier = next_frontier
            if len(visited_nodes) >= max_nodes:
                break

        source = aliased(KnowledgeGraphEntity)
        target = aliased(KnowledgeGraphEntity)
        rows = (
            await self.session.execute(
                select(KnowledgeGraphTriple, source, target)
                .join(source, source.entity_id == KnowledgeGraphTriple.source_entity_id)
                .join(target, target.entity_id == KnowledgeGraphTriple.target_entity_id)
                .where(KnowledgeGraphTriple.triple_id.in_([row.triple_id for row in selected_edges]))
            )
        ).all()


        edges = [
            self.triple_out_slim(triple, source_row.name, target_row.name)
            for triple, source_row, target_row in rows
        ]
        node_ids = {edge["source_entity_id"] for edge in edges} | {edge["target_entity_id"] for edge in edges} | matching
        nodes = [self.entity_out(entities_by_id[node_id]) for node_id in sorted(node_ids) if node_id in entities_by_id]
        truncated = len(nodes) > max_nodes
        nodes = nodes[:max_nodes]

        kept_ids = {node["entity_id"] for node in nodes}
        edges = [edge for edge in edges if edge["source_entity_id"] in kept_ids and edge["target_entity_id"] in kept_ids]
        return {"nodes": nodes, "edges": edges, "truncated": truncated}

    def _require_name_index(self) -> Any:
        """懒加载实体名称 ES 投影服务（仅 suggest 路径需要）。"""
        if self.name_index is None:
            from app.services.graph_name_index import GraphNameIndexService

            self.name_index = GraphNameIndexService()
        return self.name_index

    async def suggest_entities(
        self,
        kb_id: str,
        query: str,
        *,
        role: str = "visitor",
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """按名/别名实时召回可见实体（typeahead）。

        快路径：ES 名称投影（毫秒级，无 embedding 调用）——旧路径按语义向量检索
        （embed_query + Qdrant）对"按名搜索"既慢又不精确。
        慢路径兜底：ES 不可用/索引未建时回退 PG ILIKE，保证功能可用。
        两条路径都经 PostgreSQL 权威可见性（mention 口径 + approved）复核，
        ES 滞后数据不会泄漏给当前角色。
        """
        normalized = str(query or "").strip()
        if not normalized:
            return []
        limit = max(1, min(limit, 20))
        scope_kb_ids, source_doc_ids = await self._shared_graph_scope(kb_id)
        candidates: list[dict[str, Any]] = []
        try:
            candidates = await self._require_name_index().search_names(
                scope_kb_ids, normalized, limit=limit * 5
            )
        except Exception as exc:
            logger.warning("实体名称 ES 检索失败，回退 PG LIKE: %s", exc)
        if not candidates:


            pattern = f"%{normalized}%"
            rows = (
                await self.session.execute(
                    select(KnowledgeGraphEntity)
                    .where(
                        KnowledgeGraphEntity.kb_id.in_(scope_kb_ids),
                        KnowledgeGraphEntity.review_status == "approved",
                        or_(
                            KnowledgeGraphEntity.name.ilike(pattern),
                            KnowledgeGraphEntity.normalized_name.ilike(pattern),
                            func.cast(KnowledgeGraphEntity.aliases, Text).ilike(pattern),
                        ),
                    )
                    .order_by(KnowledgeGraphEntity.name)
                    .limit(limit * 5)
                )
            ).scalars().all()
            candidates = [
                {
                    "entity_id": row.entity_id,
                    "name": row.name,
                    "normalized_name": row.normalized_name,
                    "aliases": [str(alias) for alias in row.aliases or []],
                    "label": row.label,
                }
                for row in rows
            ]
            if not rows:
                return []
        candidate_ids = [item["entity_id"] for item in candidates if item.get("entity_id")]
        if not candidate_ids:
            return []


        visible_subq = self._visible_entity_ids_stmt(kb_id, role, scope_kb_ids, source_doc_ids)
        rows = (
            await self.session.execute(
                select(KnowledgeGraphEntity.entity_id, KnowledgeGraphEntity.name, KnowledgeGraphEntity.label, KnowledgeGraphEntity.aliases)
                .where(
                    KnowledgeGraphEntity.entity_id.in_(candidate_ids),
                    KnowledgeGraphEntity.review_status == "approved",
                    KnowledgeGraphEntity.entity_id.in_(visible_subq),
                )
            )
        ).all()
        rows_by_id = {row[0]: row for row in rows}
        results: list[dict[str, Any]] = []
        for candidate in candidates:
            row = rows_by_id.get(candidate["entity_id"])
            if row is None:
                continue
            results.append(
                {
                    "entity_id": row[0],
                    "name": row[1],
                    "label": row[2],
                    "aliases": [str(alias) for alias in row[3] or []],
                }
            )
            if len(results) >= limit * 2:
                break
        if not results:
            return []



        result_ids = [item["entity_id"] for item in results]
        edge_sq = self._eligible_triples_stmt(kb_id, role, scope_kb_ids, source_doc_ids).subquery()
        src_sq = select(edge_sq.c.src.label("eid")).where(edge_sq.c.src.in_(result_ids))
        dst_sq = select(edge_sq.c.dst.label("eid")).where(edge_sq.c.dst.in_(result_ids))
        degree_sq = src_sq.union_all(dst_sq).subquery()
        degree_rows = (
            await self.session.execute(select(degree_sq.c.eid, func.count()).group_by(degree_sq.c.eid))
        ).all()
        degree_by_id = {str(row[0]): int(row[1]) for row in degree_rows}
        results.sort(key=lambda item: -degree_by_id.get(item["entity_id"], 0))
        for item in results:
            item["degree"] = degree_by_id.get(item["entity_id"], 0)
        return results[:limit]

    async def full_graph_page(
        self,
        kb_id: str,
        *,
        role: str = "visitor",
        nodes_after: str | None = None,
        edges_after: str | None = None,
        node_limit: int = 2000,
        edge_limit: int = 4000,
    ) -> dict[str, Any]:
        """全量图谱分页（cosmos.gl GPU 渲染的数据源）。

        节点流与边流独立 keyset 分页（节点按 entity_id、边按 (source_entity_id, triple_id)），
        客户端循环拉取直至两个游标都耗尽。单响应体积受 node_limit/edge_limit 双重约束，
        避免旧全量接口一次性返回数十 MB 经隧道超时。

        节点全集 = mention 可见实体 ∪ 合格三元组端点（导入数据实体可能没有 mention 行，
        但作为已审核三元组端点参与展示，与 subgraph 全量模式口径一致）。
        """
        scope_kb_ids, source_doc_ids = await self._shared_graph_scope(kb_id)
        node_limit = max(1, min(node_limit, 5000))
        edge_limit = max(1, min(edge_limit, 10000))

        visible_sq = self._visible_entity_ids_stmt(kb_id, role, scope_kb_ids, source_doc_ids).subquery()
        eligible_sq = self._eligible_triples_stmt(kb_id, role, scope_kb_ids, source_doc_ids).subquery()
        endpoints_sq = (
            select(eligible_sq.c.src.label("entity_id"))
            .union(select(eligible_sq.c.dst.label("entity_id")))
            .subquery()
        )
        universe_sq = (
            select(visible_sq.c.entity_id.label("entity_id"))
            .union(select(endpoints_sq.c.entity_id.label("entity_id")))
            .subquery()
        )
        node_stmt = (
            select(
                KnowledgeGraphEntity.entity_id,
                KnowledgeGraphEntity.kb_id,
                KnowledgeGraphEntity.name,
                KnowledgeGraphEntity.label,
                KnowledgeGraphEntity.aliases,
            )
            .join(universe_sq, universe_sq.c.entity_id == KnowledgeGraphEntity.entity_id)
            .where(KnowledgeGraphEntity.entity_id > (nodes_after or ""))
            .order_by(KnowledgeGraphEntity.entity_id)
            .limit(node_limit)
        )
        node_rows = (await self.session.execute(node_stmt)).all()
        nodes = [
            {
                "entity_id": row[0],
                "kb_id": row[1],
                "name": row[2],
                "label": row[3],
                "aliases": [str(alias) for alias in row[4] or []],
            }
            for row in node_rows
        ]

        source = aliased(KnowledgeGraphEntity)
        target = aliased(KnowledgeGraphEntity)
        edge_stmt = (
            select(KnowledgeGraphTriple, source.name, target.name)
            .join(eligible_sq, eligible_sq.c.tid == KnowledgeGraphTriple.triple_id)
            .join(source, source.entity_id == KnowledgeGraphTriple.source_entity_id)
            .join(target, target.entity_id == KnowledgeGraphTriple.target_entity_id)
        )
        if edges_after:
            try:
                last_source, _, last_triple = str(edges_after).partition("|")
            except Exception:
                last_source, last_triple = "", ""
            if last_source and last_triple:
                edge_stmt = edge_stmt.where(
                    or_(
                        KnowledgeGraphTriple.source_entity_id > last_source,
                        and_(
                            KnowledgeGraphTriple.source_entity_id == last_source,
                            KnowledgeGraphTriple.triple_id > last_triple,
                        ),
                    )
                )
        edge_stmt = edge_stmt.order_by(
            KnowledgeGraphTriple.source_entity_id, KnowledgeGraphTriple.triple_id
        ).limit(edge_limit)
        edge_rows = (await self.session.execute(edge_stmt)).all()
        edges = [
            self.triple_out_slim(triple, source_name, target_name)
            for triple, source_name, target_name in edge_rows
        ]




        next_nodes_after = nodes[-1]["entity_id"] if nodes else (nodes_after or None)
        next_edges_after = (
            f"{edge_rows[-1][0].source_entity_id}|{edge_rows[-1][0].triple_id}"
            if edge_rows
            else (edges_after or None)
        )
        return {
            "nodes": nodes,
            "edges": edges,
            "next_nodes_after": next_nodes_after,
            "next_edges_after": next_edges_after,
            "nodes_done": len(nodes) < node_limit,
            "edges_done": len(edge_rows) < edge_limit,
        }

    async def _component_subgraph(
        self,
        kb_id: str,
        seed_entity_id: str,
        *,
        role: str,
        limit: int,
    ) -> dict[str, Any]:
        """返回种子实体所在连通块的子图：块内节点数不超过上限时完整返回，
        超上限时展示块内度数最高的上限个实体（种子强制保留），避免万级单块
        响应过大（实测 10000 节点 / 15000 边约 6MB，经内网穿透隧道传输会超时 500）。

        连通块用递归 CTE 在数据库侧从种子单源扩展（eligible 边双向展开 + UNION 去重，
        递归项仅引用递归表一次以兼容 SQLite），只把该块数据拉回应用层，
        避免全量加载带来的秒级耗时与内存开销。
        """
        scope_kb_ids, source_doc_ids = await self._shared_graph_scope(kb_id)
        eligible = self._eligible_triples_stmt(kb_id, role, scope_kb_ids, source_doc_ids).cte("eligible_edges")
        bidir = (
            select(eligible.c.src.label("one"), eligible.c.dst.label("other"))
            .union_all(select(eligible.c.dst.label("one"), eligible.c.src.label("other")))
            .cte("bidir_edges")
        )

        comp = (
            select(KnowledgeGraphEntity.entity_id.label("id"))
            .where(
                KnowledgeGraphEntity.entity_id == seed_entity_id,
                KnowledgeGraphEntity.kb_id.in_(scope_kb_ids),
                KnowledgeGraphEntity.review_status == "approved",
            )
            .cte("component", recursive=True)
        )
        comp = comp.union(select(bidir.c.other.label("id")).join(comp, bidir.c.one == comp.c.id))
        member_ids = {row[0] for row in (await self.session.execute(select(comp.c.id))).all()}
        if not member_ids:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="实体不存在或不可见")
        if len(member_ids) == 1:



            if not await self._has_visible_mention(seed_entity_id, kb_id, role, scope_kb_ids, source_doc_ids):
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="实体不存在或不可见")
            seed_rows = (
                (
                    await self.session.execute(
                        select(KnowledgeGraphEntity).where(KnowledgeGraphEntity.entity_id == seed_entity_id)
                    )
                )
                .scalars()
                .all()
            )
            if not seed_rows:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="实体不存在或不可见")
            return {
                "nodes": [self.entity_out(seed_rows[0])],
                "edges": [],
                "truncated": False,
                "component_size": 1,
            }
        max_nodes = min(max(limit, 1), 10000)
        truncated = len(member_ids) > max_nodes
        degree: dict[str, int] = {}
        if truncated:






            degree_rows = (
                await self.session.execute(
                    select(bidir.c.one, func.count()).join(comp, comp.c.id == bidir.c.one).group_by(bidir.c.one)
                )
            ).all()
            degree = {row[0]: int(row[1]) for row in degree_rows}
            ranked = sorted(member_ids, key=lambda eid: (-degree.get(eid, 0), eid))
            node_ids = set(ranked[:max_nodes])
            node_ids.add(seed_entity_id)
        else:
            node_ids = member_ids

        entity_rows = (
            (
                await self.session.execute(
                    select(KnowledgeGraphEntity).where(
                        KnowledgeGraphEntity.entity_id.in_(sorted(node_ids)),
                        KnowledgeGraphEntity.kb_id.in_(scope_kb_ids),
                    )
                )
            )
            .scalars()
            .all()
        )
        entities_by_id = {row.entity_id: row for row in entity_rows}
        nodes: list[dict[str, Any]] = []
        for entity_id in sorted(node_ids):
            entity = entities_by_id.get(entity_id)
            if entity is None:
                continue
            node = self.entity_out(entity)
            if truncated:
                node["degree"] = degree.get(entity_id, 0)
            nodes.append(node)
        kept_ids = {node["entity_id"] for node in nodes}

        edge_stmt = (
            select(KnowledgeGraphTriple)
            .join(eligible, eligible.c.tid == KnowledgeGraphTriple.triple_id)
            .where(eligible.c.src.in_(sorted(kept_ids)), eligible.c.dst.in_(sorted(kept_ids)))
        )
        if truncated:


            max_edges = min(max(limit * 10, 2000), 20000)
            edge_stmt = edge_stmt.order_by(KnowledgeGraphTriple.triple_id).limit(max_edges)
        component_triples = (await self.session.execute(edge_stmt)).scalars().all()
        edges = [
            self.triple_out_slim(
                triple,
                entities_by_id[triple.source_entity_id].name,
                entities_by_id[triple.target_entity_id].name,
            )
            for triple in component_triples
            if triple.source_entity_id in entities_by_id and triple.target_entity_id in entities_by_id
        ]
        return {
            "nodes": nodes,
            "edges": edges,
            "truncated": truncated,
            "component_size": len(member_ids),
        }

    async def _has_visible_mention(
        self,
        entity_id: str,
        kb_id: str,
        role: str,
        scope_kb_ids: list[str],
        source_doc_ids: list[str],
    ) -> bool:
        """单实体 mention 可见性检查（与 _visible_entity_ids 同口径，仅查存在性）。"""
        allowed = ROLE_PERMISSION_LEVELS.get(role, ROLE_PERMISSION_LEVELS["visitor"])
        mention_cond = KnowledgeGraphEntityMention.kb_id == kb_id
        if source_doc_ids:
            mention_cond = or_(mention_cond, KnowledgeGraphEntityMention.document_id.in_(source_doc_ids))
        row = (
            await self.session.execute(
                select(KnowledgeGraphEntityMention.mention_id)
                .join(Document, Document.document_id == KnowledgeGraphEntityMention.document_id)
                .join(KnowledgeChunk, KnowledgeChunk.chunk_id == KnowledgeGraphEntityMention.chunk_id)
                .where(
                    KnowledgeGraphEntityMention.entity_id == entity_id,
                    mention_cond,
                    KnowledgeGraphEntityMention.entity_id.in_(
                        select(KnowledgeGraphEntity.entity_id).where(
                            KnowledgeGraphEntity.kb_id.in_(scope_kb_ids),
                            KnowledgeGraphEntity.review_status == "approved",
                        )
                    ),
                    Document.review_status == "approved",
                    KnowledgeChunk.review_status == "approved",
                    KnowledgeChunk.kg_enabled.is_(True),
                    KnowledgeChunk.archived.is_(False),
                    KnowledgeChunk.permission_level.in_(allowed),
                )
                .limit(1)
            )
        ).first()
        return row is not None

    async def triple_detail(self, kb_id: str, triple_id: str, *, role: str = "admin") -> dict[str, Any] | None:
        """按需返回单条三元组完整详情（含证据原文与端点实体），供前端点击边时加载。

        与子图的轻量输出互补：可视化载荷瘦身不损失详情面板数据。
        """
        eligible, _ = await self._eligible_graph(kb_id, role)
        triple = next((row for row in eligible if row.triple_id == triple_id), None)
        if triple is None:
            return None
        source = aliased(KnowledgeGraphEntity)
        target = aliased(KnowledgeGraphEntity)
        row = (
            await self.session.execute(
                select(KnowledgeGraphTriple, source, target)
                .join(source, source.entity_id == KnowledgeGraphTriple.source_entity_id)
                .join(target, target.entity_id == KnowledgeGraphTriple.target_entity_id)
                .where(KnowledgeGraphTriple.triple_id == triple_id)
            )
        ).first()
        if row is None:
            return None
        evidence_map = await self._evidence_by_triple([triple_id])
        return self.triple_out(row[0], row[1], row[2], evidence_map.get(triple_id, []))

    async def labels(self, kb_id: str) -> list[dict[str, Any]]:
        rows = (
            await self.session.execute(
                select(KnowledgeGraphEntity.label, func.count())
                .where(KnowledgeGraphEntity.kb_id == kb_id)
                .group_by(KnowledgeGraphEntity.label)
                .order_by(func.count().desc())
            )
        ).all()
        return [{"label": label, "count": int(count)} for label, count in rows]

    async def stats(self, kb_id: str) -> dict[str, Any]:

        scope_kb_ids, source_doc_ids = await self._shared_graph_scope(kb_id)
        has_shared = bool(source_doc_ids) and len(scope_kb_ids) > 1




        vector_statuses = ("pending", "processing", "indexed", "failed")
        entity_counts = (
            (
                await self.session.execute(
                    select(
                        func.count().label("total"),
                        *(
                            func.count()
                            .filter(KnowledgeGraphEntity.vector_status == status_name)
                            .label(f"vector_{status_name}")
                            for status_name in vector_statuses
                        ),
                    ).where(KnowledgeGraphEntity.kb_id == kb_id)
                )
            ).one()
        )
        triple_counts = (
            (
                await self.session.execute(
                    select(
                        func.count().label("total"),
                        func.count()
                        .filter(KnowledgeGraphTriple.review_status == "approved")
                        .label("review_approved"),
                        func.count()
                        .filter(KnowledgeGraphTriple.review_status == "pending")
                        .label("review_pending"),
                        *(
                            func.count()
                            .filter(KnowledgeGraphTriple.vector_status == status_name)
                            .label(f"vector_{status_name}")
                            for status_name in vector_statuses
                        ),
                    ).where(KnowledgeGraphTriple.kb_id == kb_id)
                )
            ).one()
        )
        chunk_counts = (
            (
                await self.session.execute(
                    select(
                        func.count().label("total"),
                        func.count()
                        .filter(KnowledgeChunk.graph_structure_indexed.is_(True))
                        .label("graph_indexed"),
                    ).where(KnowledgeChunk.kb_id == kb_id)
                )
            ).one()
        )
        own_entities = int(entity_counts.total)
        own_triples = int(triple_counts.total)
        all_entities = own_entities
        all_triples = own_triples
        if has_shared:

            all_entities = int(
                (
                    await self.session.execute(
                        select(func.count()).select_from(KnowledgeGraphEntity).where(
                            KnowledgeGraphEntity.kb_id.in_(scope_kb_ids)
                        )
                    )
                ).scalar_one()
            )

            own_ids = select(KnowledgeGraphTriple.triple_id).where(KnowledgeGraphTriple.kb_id == kb_id)
            shared_ids = (
                select(KnowledgeGraphTriple.triple_id)
                .join(
                    KnowledgeGraphEvidence,
                    KnowledgeGraphEvidence.triple_id == KnowledgeGraphTriple.triple_id,
                )
                .where(KnowledgeGraphEvidence.document_id.in_(source_doc_ids))
            )
            all_triples = int(
                (
                    await self.session.execute(
                        select(func.count()).select_from(KnowledgeGraphTriple).where(
                            KnowledgeGraphTriple.triple_id.in_(own_ids.union(shared_ids))
                        )
                    )
                ).scalar_one()
            )
            evidence_count = int(
                (
                    await self.session.execute(
                        select(func.count())
                        .select_from(KnowledgeGraphEvidence)
                        .where(
                            or_(
                                KnowledgeGraphEvidence.triple_id.in_(own_ids),
                                KnowledgeGraphEvidence.document_id.in_(source_doc_ids),
                            )
                        )
                    )
                ).scalar_one()
            )
        else:
            evidence_count = int(
                (
                    await self.session.execute(
                        select(func.count())
                        .select_from(KnowledgeGraphEvidence)
                        .join(
                            KnowledgeGraphTriple,
                            KnowledgeGraphTriple.triple_id == KnowledgeGraphEvidence.triple_id,
                        )
                        .where(KnowledgeGraphTriple.kb_id == kb_id)
                    )
                ).scalar_one()
            )

        return {
            "entities": all_entities,
            "triples": all_triples,
            "imported_entities": max(0, all_entities - own_entities) if has_shared else 0,
            "imported_triples": max(0, all_triples - own_triples) if has_shared else 0,
            "approved_triples": int(triple_counts.review_approved),
            "pending_triples": int(triple_counts.review_pending),
            "evidence": evidence_count,
            "chunks": {
                "total": int(chunk_counts.total),
                "graph_structure_indexed": int(chunk_counts.graph_indexed),
            },
            "vector_status": {
                "entities": {
                    status_name: int(getattr(entity_counts, f"vector_{status_name}"))
                    for status_name in vector_statuses
                },
                "triples": {
                    status_name: int(getattr(triple_counts, f"vector_{status_name}"))
                    for status_name in vector_statuses
                },
            },
        }

    async def review(
        self,
        item_type: str,
        item_id: str,
        review_status: GraphReviewStatus,
        *,
        operator_id: str | None = None,
        comment: str | None = None,
    ) -> dict[str, Any]:
        if item_type == "entity":
            item = await self.get_entity(item_id)
            await self._ensure_graph_item_not_imported("entity", item.entity_id)
            triple_count = 0
        else:
            item = await self.get_triple(item_id)
            await self._ensure_graph_item_not_imported("triple", item.triple_id)
            source = await self.get_entity(item.source_entity_id)
            target = await self.get_entity(item.target_entity_id)
            if source.review_status != "approved" or target.review_status != "approved":
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="三元组端点实体未审核通过")
            triple_count = int(
                (
                    await self.session.execute(
                        select(func.count()).select_from(KnowledgeGraphEvidence).where(
                            KnowledgeGraphEvidence.triple_id == item.triple_id
                        )
                    )
                ).scalar_one()
            )
            if triple_count == 0:
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="三元组缺少 evidence，禁止审核通过")

        previous_status = item.review_status
        item.review_status = review_status
        if review_status == "approved":
            item.vector_status = "pending"
            item.vector_next_retry_at = datetime.now(UTC)
            item.vector_locked_until = None
            item.vector_lock_token = None
        else:
            item.vector_status = "failed"
            item.vector_last_error = "审核未通过，不进入正式图谱投影"
            item.vector_next_retry_at = None
            item.vector_locked_until = None
            item.vector_lock_token = None

        if item_type == "triple":
            evidence_rows = (
                (
                    await self.session.execute(
                        select(KnowledgeGraphEvidence).where(KnowledgeGraphEvidence.triple_id == item.triple_id)
                    )
                )
                .scalars()
                .all()
            )
            for evidence in evidence_rows:
                evidence.review_status = review_status
        else:
            dependent_triples = (
                (
                    await self.session.execute(
                        select(KnowledgeGraphTriple).where(
                            (KnowledgeGraphTriple.source_entity_id == item.entity_id)
                            | (KnowledgeGraphTriple.target_entity_id == item.entity_id)
                        )
                    )
                )
                .scalars()
                .all()
            )
            for triple in dependent_triples:
                triple.review_status = review_status
                triple.vector_status = "failed"
                triple.vector_last_error = "端点实体审核未通过，关系退出正式图谱"
                triple.vector_next_retry_at = None
                triple.vector_locked_until = None
                triple.vector_lock_token = None
                dependent_evidence = (
                    (
                        await self.session.execute(
                            select(KnowledgeGraphEvidence).where(
                                KnowledgeGraphEvidence.triple_id == triple.triple_id
                            )
                        )
                    )
                    .scalars()
                    .all()
                )
                for evidence in dependent_evidence:
                    evidence.review_status = review_status
                if self.projection is not None:
                    await self.projection.delete_item(item.kb_id, "triple", triple.triple_id)

        if review_status != "approved" and self.projection is not None:
            await self.projection.delete_item(item.kb_id, item_type, item_id)
        result = {
            "item_type": item_type,
            "item_id": item_id,
            "kb_id": item.kb_id,
            "previous_status": previous_status,
            "review_status": review_status,
            "evidence_count": triple_count,
        }
        file_ids = (
            (
                await self.session.execute(
                    select(KnowledgeGraphEntityMention.file_id).where(
                        KnowledgeGraphEntityMention.entity_id == item.entity_id
                    )
                    if item_type == "entity"
                    else select(KnowledgeGraphTripleMention.file_id).where(
                        KnowledgeGraphTripleMention.triple_id == item.triple_id
                    )
                )
            )
            .scalars()
            .all()
        )
        for file_id in dict.fromkeys(file_ids):
            if file_id:
                await notify_common_kb_change(item.kb_id, file_id, "graph_build", session=self.session)
        return result

    async def _ensure_graph_item_not_imported(self, item_type: str, item_id: str) -> None:
        """常用知识库投影中的图谱项不能在目标库审核，只能随源库同步。"""
        statement = self._imported_graph_item_statement(item_type, item_id)
        if (await self.session.execute(statement)).first() is not None:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="常用知识库导入的图谱为只读引用，仅允许随源库同步或移除引用",
            )

    def _imported_graph_item_statement(self, item_type: str, item_id: str):
        if item_type == "entity":
            return (
                select(Document.is_imported)
                .join(KnowledgeGraphEntityMention, KnowledgeGraphEntityMention.document_id == Document.document_id)
                .where(KnowledgeGraphEntityMention.entity_id == item_id, Document.is_imported.is_(True))
                .limit(1)
            )
        return (
            select(Document.is_imported)
            .join(KnowledgeGraphTripleMention, KnowledgeGraphTripleMention.document_id == Document.document_id)
            .where(KnowledgeGraphTripleMention.triple_id == item_id, Document.is_imported.is_(True))
            .limit(1)
        )

    async def _is_imported_graph_item(self, item_type: str, item_id: str) -> bool:
        return (await self.session.execute(self._imported_graph_item_statement(item_type, item_id))).first() is not None

    async def build_status(self, kb_id: str) -> dict[str, Any]:
        kb = await self.get_kb(kb_id)
        stats = await self.stats(kb_id)

        rows = (
            await self.session.execute(
                select(
                    Document.document_id,
                    Document.title,
                    KnowledgeChunk.graph_structure_indexed,
                    KnowledgeChunk.extraction_result,
                )
                .join(KnowledgeChunk, KnowledgeChunk.document_id == Document.document_id)
                .where(
                    Document.kb_id == kb_id,
                    Document.is_imported.is_(False),
                    Document.review_status == "approved",
                    Document.parse_status.in_(("parsed", "indexed")),
                    KnowledgeChunk.review_status == "approved",
                    KnowledgeChunk.kg_enabled.is_(True),
                    KnowledgeChunk.archived.is_(False),
                )
                .order_by(Document.title, KnowledgeChunk.chunk_index)
            )
        ).all()
        documents: dict[str, dict[str, Any]] = {}
        extraction_failed = 0
        for document_id, title, indexed, extraction_result in rows:
            doc = documents.setdefault(
                document_id,
                {
                    "document_id": document_id,
                    "title": title or document_id,
                    "total_chunks": 0,
                    "structured_chunks": 0,
                    "pending_chunks": 0,
                    "failed_chunks": 0,
                    "progress": 0,
                },
            )
            doc["total_chunks"] += 1
            if indexed:
                doc["structured_chunks"] += 1
            elif (extraction_result or {}).get("status") == "failed":
                doc["failed_chunks"] += 1
                extraction_failed += 1
            else:
                doc["pending_chunks"] += 1

        build_targets: dict[str, int] = {}
        active_build_task_doc_ids: set[str] = set()
        historical_build_task_doc_ids: set[str] = set()
        if documents:
            task_rows = (
                await self.session.execute(
                    select(
                        DocumentProcessTask.document_id,
                        DocumentProcessTask.dispatch_kwargs,
                        DocumentProcessTask.status,
                    )
                    .where(
                        DocumentProcessTask.step == "graph_extract",
                        DocumentProcessTask.document_id.in_(list(documents.keys())),
                    )
                    .order_by(DocumentProcessTask.id.desc())
                )
            ).all()
            for row in task_rows:
                if row.document_id not in build_targets:
                    target = (row.dispatch_kwargs or {}).get("graph_build_total")
                    if target:
                        build_targets[row.document_id] = int(target)
            historical_build_task_doc_ids = {row.document_id for row in task_rows}
            active_build_task_doc_ids = {
                row.document_id
                for row in task_rows
                if row.status in {"queued", "running"}
            }
        active_vector_task = (
            await self.session.execute(
                select(DocumentProcessTask.id)
                .join(Document, Document.document_id == DocumentProcessTask.document_id)
                .where(
                    Document.kb_id == kb_id,
                    DocumentProcessTask.step == "graph_vector_index",
                    DocumentProcessTask.status.in_(("queued", "running")),
                )
                .limit(1)
            )
        ).first() is not None
        doc_list = []
        total_kg = 0
        total_structured = 0
        total_pending = 0
        for doc in documents.values():
            total = doc["total_chunks"]
            done = doc["structured_chunks"]
            target = build_targets.get(doc["document_id"])
            if target:

                remaining = doc["pending_chunks"] + doc["failed_chunks"]
                done_in_build = max(0, target - remaining)
                doc["total_chunks"] = target
                doc["structured_chunks"] = done_in_build
                doc["progress"] = round(done_in_build / target * 100) if target else 0
                total_kg += target
                total_structured += done_in_build
            else:
                total_kg += total
                total_structured += done
                doc["progress"] = round(done / total * 100) if total else 0


            doc["has_build_task"] = doc["document_id"] in active_build_task_doc_ids
            doc["has_historical_build_task"] = doc["document_id"] in historical_build_task_doc_ids
            total_pending += doc["pending_chunks"]
            doc_list.append(doc)
        pending = total_pending
        progress = round(total_structured / total_kg * 100) if total_kg else 0

        v_ent = stats["vector_status"]["entities"]
        v_tri = stats["vector_status"]["triples"]
        v_total = sum(v_ent.values()) + sum(v_tri.values())
        v_indexed = v_ent.get("indexed", 0) + v_tri.get("indexed", 0)
        v_failed = v_ent.get("failed", 0) + v_tri.get("failed", 0)
        vector_progress = {
            "total": v_total,
            "indexed": v_indexed,
            "pending": v_total - v_indexed,
            "failed": v_failed,
            "progress": round(v_indexed / v_total * 100) if v_total else 0,
        }
        return {
            "kb_id": kb_id,
            **stats,
            "eligible_chunks": pending,
            "pending_chunks": pending,
            "extraction_failed": extraction_failed,
            "progress": progress,
            "vector_progress": vector_progress,
            "active_vector_task": active_vector_task,
            "documents": doc_list,
        }

    async def failed_chunks(self, kb_id: str, *, page: int = 1, page_size: int = 20) -> tuple[list[dict[str, Any]], int]:
        rows = (
            (
                await self.session.execute(
                    select(KnowledgeChunk)
                    .join(Document, Document.document_id == KnowledgeChunk.document_id)
                    .where(KnowledgeChunk.kb_id == kb_id)
                    .where(Document.is_imported.is_(False))
                    .order_by(KnowledgeChunk.document_id, KnowledgeChunk.chunk_index)
                )
            )
            .scalars()
            .all()
        )
        failed = [row for row in rows if (row.extraction_result or {}).get("status") == "failed"]
        return [
            {
                "chunk_id": row.chunk_id,
                "document_id": row.document_id,
                "chunk_index": row.chunk_index,
                "attempt_count": int((row.extraction_result or {}).get("attempt_count", 0) or 0),
                "last_error": (row.extraction_result or {}).get("last_error"),
                "extraction_result": row.extraction_result or {},
            }
            for row in failed[(page - 1) * page_size : page * page_size]
        ], len(failed)

    async def reset(self, kb_id: str) -> dict[str, int]:
        await self.get_kb(kb_id)
        cancelled_tasks = await self._cancel_active_graph_tasks(kb_id)
        document_count = (
            await self.session.execute(
                select(func.count())
                .select_from(Document)
                .where(Document.kb_id == kb_id)
            )
        ).scalar_one()
        if self.projection is not None:
            has_imported_document = (
                await self.session.execute(
                    select(Document.document_id).where(
                        Document.kb_id == kb_id,
                        Document.is_imported.is_(True),
                    )
                )
            ).first() is not None
            if has_imported_document:
                own_documents = (
                    (
                        await self.session.execute(
                            select(Document).where(Document.kb_id == kb_id, Document.is_imported.is_(False))
                        )
                    )
                    .scalars()
                    .all()
                )
                for document in own_documents:
                    await self.projection.delete_document(document.kb_id, document.document_id)
            else:
                await self.projection.delete_knowledge_base(kb_id)
        persistence = GraphPersistenceRepository(self.session)
        result = await persistence.reset_knowledge_base(kb_id, preserve_imported=True)


        if self.name_index is not None:
            try:
                await self.name_index.delete_knowledge_base(kb_id)
            except Exception as exc:
                logger.warning("图谱重置：名称索引清理失败（不影响重置结果）: %s", exc)
        return {
            "documents": int(document_count),
            "cancelled_tasks": cancelled_tasks,
            **result,
        }

    async def _cancel_active_graph_tasks(self, kb_id: str) -> int:
        """取消图谱抽取/向量任务，避免重置后旧任务把数据重新写回。"""
        tasks = (
            (
                await self.session.execute(
                    select(DocumentProcessTask)
                    .join(
                        Document,
                        Document.document_id == DocumentProcessTask.document_id,
                    )
                    .where(
                        Document.kb_id == kb_id,
                        DocumentProcessTask.step.in_(ACTIVE_GRAPH_TASK_STEPS),
                        DocumentProcessTask.status.in_(("queued", "running")),
                    )
                    .order_by(DocumentProcessTask.id)
                )
            )
            .scalars()
            .all()
        )
        for task in tasks:
            if task.celery_task_id:
                try:
                    celery_app.control.revoke(
                        task.celery_task_id,
                        terminate=task.status == "running",
                    )
                except Exception:
                    pass
            task.status = "failed"
            task.error_message = "知识图谱已重置，任务已取消"
            task.finished_at = datetime.now(UTC)
            if task.started_at is None:
                task.started_at = task.finished_at
        if tasks:

            await self.session.commit()
        return len(tasks)

    async def reconcile(self, kb_id: str) -> dict[str, int]:
        now = datetime.now(UTC)
        entity_rows = (
            (await self.session.execute(select(KnowledgeGraphEntity).where(KnowledgeGraphEntity.kb_id == kb_id)))
            .scalars()
            .all()
        )
        triple_rows = (
            (await self.session.execute(select(KnowledgeGraphTriple).where(KnowledgeGraphTriple.kb_id == kb_id)))
            .scalars()
            .all()
        )
        requeued = removed = 0
        for row in (*entity_rows, *triple_rows):
            item_type = "entity" if isinstance(row, KnowledgeGraphEntity) else "triple"
            item_id = row.entity_id if item_type == "entity" else row.triple_id
            if await self._is_imported_graph_item(item_type, item_id):
                continue
            if row.review_status == "approved" and row.vector_status in {"pending", "failed", "processing"}:
                if row.vector_status == "processing" and (row.vector_locked_until or now) > now:
                    continue
                row.vector_status = "pending"
                row.vector_next_retry_at = now
                row.vector_locked_until = None
                row.vector_lock_token = None
                requeued += 1
            elif row.review_status != "approved" and row.vector_status != "failed":
                row.vector_status = "failed"
                row.vector_next_retry_at = None
                removed += 1
        return {"requeued": requeued, "removed": removed}

    async def queue_vector_index(
        self,
        kb_id: str,
        *,
        rebuild: bool = False,
        created_by: str | None = None,
    ) -> dict[str, Any]:
        """投递图谱向量索引：先落库 queued 任务行（任务管理可见），再投递 Celery。"""
        from app.tasks.graph import graph_vector_index

        await self.get_kb(kb_id)
        has_own_document = (
            await self.session.execute(
                select(Document.document_id)
                .where(Document.kb_id == kb_id, Document.is_imported.is_(False))
                .limit(1)
            )
        ).first() is not None
        if not has_own_document:
            return {
                "kb_id": kb_id,
                "status": "empty",
                "message": "知识库没有自有图谱数据；常用知识库引用图谱只能随源库同步",
            }

        anchor = (
            await self.session.execute(
                select(Document.document_id)
                .where(Document.kb_id == kb_id, Document.is_imported.is_(False))
                .order_by(Document.document_id)
                .limit(1)
            )
        ).scalar_one_or_none()
        if anchor is None:
            return {"kb_id": kb_id, "status": "empty", "message": "知识库没有文档，无需向量索引"}
        signature = graph_vector_index.s(kb_id=kb_id, rebuild=rebuild)
        frozen = signature.freeze()
        celery_task_id = getattr(frozen, "id", None) or frozen
        running = int(
            (
                await self.session.execute(
                    select(func.count()).select_from(DocumentProcessTask).where(DocumentProcessTask.status == "running")
                )
            ).scalar_one()
        )
        max_order = (
            await self.session.execute(select(func.max(DocumentProcessTask.sort_order)))
        ).scalar_one()
        process_task = DocumentProcessTask(
            task_id=new_prefixed_id("task"),
            document_id=anchor,
            step="graph_vector_index",
            status="queued",
            celery_task_id=celery_task_id,
            created_by=created_by,
            sort_order=1 + int(max_order or 0),
            dispatch_kwargs={"kb_id": kb_id, "rebuild": rebuild},
        )
        self.session.add(process_task)
        await self.session.commit()

        if running == 0 and celery_task_id:
            try:
                graph_vector_index.apply_async(kwargs={"kb_id": kb_id, "rebuild": rebuild}, task_id=celery_task_id)
            except Exception:

                pass
        return {"kb_id": kb_id, "status": "queued", "celery_task_id": celery_task_id, "rebuild": rebuild}

    async def get_kb(self, kb_id: str) -> KnowledgeBase:
        kb = (
            await self.session.execute(select(KnowledgeBase).where(KnowledgeBase.kb_id == kb_id))
        ).scalar_one_or_none()
        if kb is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="知识库不存在")
        return kb

    async def get_entity(self, entity_id: str) -> KnowledgeGraphEntity:
        row = (
            await self.session.execute(select(KnowledgeGraphEntity).where(KnowledgeGraphEntity.entity_id == entity_id))
        ).scalar_one_or_none()
        if row is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="实体不存在")
        return row

    async def get_triple(self, triple_id: str) -> KnowledgeGraphTriple:
        row = (
            await self.session.execute(select(KnowledgeGraphTriple).where(KnowledgeGraphTriple.triple_id == triple_id))
        ).scalar_one_or_none()
        if row is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="关系不存在")
        return row

    async def _shared_graph_scope(self, kb_id: str) -> tuple[list[str], list[str]]:
        """图谱共享范围：目标库 = 自身数据 + 共享引用（源库被引用文档）。

        返回 (scope_kb_ids, source_document_ids)；无共享引用时退化为 ([kb_id], [])。
        """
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
        kb_set = {kb_id}
        doc_set: set[str] = set()
        for row in rows:
            kb_set.add(str(row[0]))
            if row[1]:
                doc_set.add(str(row[1]))
        return sorted(kb_set), sorted(doc_set)

    def _eligible_triples_stmt(
        self,
        kb_id: str,
        role: str,
        scope_kb_ids: list[str],
        source_doc_ids: list[str],
    ):
        """合格三元组轻量列查询（tid/src/dst）：角色可见 + 已审核 + kg_enabled 分块。

        供 _eligible_graph（join 回整行）与连通块递归 CTE（单源可达扩展）复用，
        可见性口径只在此处维护一份。
        """
        allowed = ROLE_PERMISSION_LEVELS.get(role, ROLE_PERMISSION_LEVELS["visitor"])
        entity_subq = select(KnowledgeGraphEntity.entity_id).where(
            KnowledgeGraphEntity.kb_id.in_(scope_kb_ids),
            KnowledgeGraphEntity.review_status == "approved",
        )
        triple_kb_cond = KnowledgeGraphTriple.kb_id == kb_id
        if source_doc_ids:
            triple_kb_cond = or_(
                triple_kb_cond,
                KnowledgeGraphEvidence.document_id.in_(source_doc_ids),
            )
        return (
            select(
                KnowledgeGraphTriple.triple_id.label("tid"),
                KnowledgeGraphTriple.source_entity_id.label("src"),
                KnowledgeGraphTriple.target_entity_id.label("dst"),
            )
            .join(KnowledgeGraphEvidence, KnowledgeGraphEvidence.triple_id == KnowledgeGraphTriple.triple_id)
            .join(Document, Document.document_id == KnowledgeGraphEvidence.document_id)
            .join(KnowledgeChunk, KnowledgeChunk.chunk_id == KnowledgeGraphEvidence.chunk_id)
            .where(
                triple_kb_cond,
                KnowledgeGraphTriple.review_status == "approved",
                KnowledgeGraphTriple.source_entity_id.in_(entity_subq),
                KnowledgeGraphTriple.target_entity_id.in_(entity_subq),
                Document.review_status == "approved",
                KnowledgeChunk.review_status == "approved",
                KnowledgeChunk.kg_enabled.is_(True),
                KnowledgeChunk.archived.is_(False),
                KnowledgeChunk.permission_level.in_(allowed),
            )
            .distinct()
        )

    async def _eligible_graph(
        self,
        kb_id: str,
        role: str,
    ) -> tuple[list[KnowledgeGraphTriple], dict[str, KnowledgeGraphEntity]]:
        """返回当前角色可见的图谱三元组与端点实体（含共享引用源库文档）。"""
        scope_kb_ids, source_doc_ids = await self._shared_graph_scope(kb_id)
        edge_subq = self._eligible_triples_stmt(kb_id, role, scope_kb_ids, source_doc_ids).subquery()
        rows = (
            await self.session.execute(
                select(KnowledgeGraphTriple).join(edge_subq, edge_subq.c.tid == KnowledgeGraphTriple.triple_id)
            )
        ).scalars().all()
        entity_rows = (
            (
                await self.session.execute(
                    select(KnowledgeGraphEntity).where(KnowledgeGraphEntity.kb_id.in_(scope_kb_ids))
                )
            )
            .scalars()
            .all()
        )
        return list(rows), {row.entity_id: row for row in entity_rows}

    def _visible_entity_ids_stmt(
        self,
        kb_id: str,
        role: str,
        scope_kb_ids: list[str],
        source_doc_ids: list[str],
    ):
        """角色可见实体（mention 口径，含共享引用源库文档）的查询语句。

        可见性口径只在此处维护：_visible_entity_ids（取集合）、
        _visible_entity_count（物化缓存指纹）复用同一语句。
        """
        allowed = ROLE_PERMISSION_LEVELS.get(role, ROLE_PERMISSION_LEVELS["visitor"])
        mention_cond = KnowledgeGraphEntityMention.kb_id == kb_id
        if source_doc_ids:
            mention_cond = or_(mention_cond, KnowledgeGraphEntityMention.document_id.in_(source_doc_ids))
        return (
            select(KnowledgeGraphEntityMention.entity_id)
            .join(Document, Document.document_id == KnowledgeGraphEntityMention.document_id)
            .join(KnowledgeChunk, KnowledgeChunk.chunk_id == KnowledgeGraphEntityMention.chunk_id)
            .where(
                mention_cond,
                KnowledgeGraphEntityMention.entity_id.in_(
                    select(KnowledgeGraphEntity.entity_id).where(
                        KnowledgeGraphEntity.kb_id.in_(scope_kb_ids),
                        KnowledgeGraphEntity.review_status == "approved",
                    )
                ),
                Document.review_status == "approved",
                KnowledgeChunk.review_status == "approved",
                KnowledgeChunk.kg_enabled.is_(True),
                KnowledgeChunk.archived.is_(False),
                KnowledgeChunk.permission_level.in_(allowed),
            )
            .distinct()
        )

    async def _visible_entity_ids(self, kb_id: str, role: str) -> set[str]:
        """返回角色可见的实体 id 集合（含共享引用源库文档产生的实体）。"""
        scope_kb_ids, source_doc_ids = await self._shared_graph_scope(kb_id)
        rows = (
            await self.session.execute(
                self._visible_entity_ids_stmt(kb_id, role, scope_kb_ids, source_doc_ids)
            )
        ).all()
        return {row[0] for row in rows}

    async def _visible_entity_count(self, kb_id: str, role: str) -> int:
        """角色可见实体数（物化缓存指纹 2）：聚合查询，不传回 id 集合。"""
        scope_kb_ids, source_doc_ids = await self._shared_graph_scope(kb_id)
        return int(
            (
                await self.session.execute(
                    select(func.count()).select_from(
                        self._visible_entity_ids_stmt(kb_id, role, scope_kb_ids, source_doc_ids).subquery()
                    )
                )
            ).scalar_one()
        )

    async def _is_triple_visible(self, triple: KnowledgeGraphTriple, role: str) -> bool:
        if triple.review_status != "approved":
            return True
        allowed = ROLE_PERMISSION_LEVELS.get(role, ROLE_PERMISSION_LEVELS["visitor"])
        result = await self.session.execute(
            select(KnowledgeGraphEvidence.evidence_id)
            .join(
                KnowledgeGraphTriple,
                KnowledgeGraphTriple.triple_id == KnowledgeGraphEvidence.triple_id,
            )
            .join(Document, Document.document_id == KnowledgeGraphEvidence.document_id)
            .join(KnowledgeChunk, KnowledgeChunk.chunk_id == KnowledgeGraphEvidence.chunk_id)
            .where(
                KnowledgeGraphEvidence.triple_id == triple.triple_id,
                KnowledgeGraphTriple.source_entity_id.in_(
                    select(KnowledgeGraphEntity.entity_id).where(
                        KnowledgeGraphEntity.review_status == "approved"
                    )
                ),
                KnowledgeGraphTriple.target_entity_id.in_(
                    select(KnowledgeGraphEntity.entity_id).where(
                        KnowledgeGraphEntity.review_status == "approved"
                    )
                ),
                Document.review_status == "approved",
                KnowledgeChunk.review_status == "approved",
                KnowledgeChunk.kg_enabled.is_(True),
                KnowledgeChunk.archived.is_(False),
                KnowledgeChunk.permission_level.in_(allowed),
            )
            .limit(1)
        )
        return result.first() is not None

    async def _require_entity_visible(self, entity: KnowledgeGraphEntity, role: str) -> None:
        if entity.review_status != "approved" or entity.entity_id not in await self._visible_entity_ids(
            entity.kb_id, role
        ):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="实体不存在")

    async def _entity_evidence(self, entity: KnowledgeGraphEntity) -> list[dict[str, Any]]:
        rows = (
            (
                await self.session.execute(
                    select(KnowledgeGraphEntityMention).where(
                        KnowledgeGraphEntityMention.entity_id == entity.entity_id
                    )
                )
            )
            .scalars()
            .all()
        )
        return [
            {
                "document_id": row.document_id,
                "chunk_id": row.chunk_id,
                "file_id": row.file_id,
            }
            for row in rows
        ]

    async def _evidence_by_triple(self, triple_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
        if not triple_ids:
            return {}
        rows = (
            (
                await self.session.execute(
                    select(KnowledgeGraphEvidence).where(KnowledgeGraphEvidence.triple_id.in_(triple_ids))
                )
            )
            .scalars()
            .all()
        )
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            grouped[row.triple_id].append(
                {
                    "evidence_id": row.evidence_id,
                    "document_id": row.document_id,
                    "chunk_id": row.chunk_id,
                    "source_file": row.source_file,
                    "page_start": row.page_start,
                    "page_end": row.page_end,
                    "source_text": row.source_text,
                    "confidence": row.confidence,
                    "review_status": row.review_status,
                }
            )
        return grouped

    @staticmethod
    def entity_out(row: KnowledgeGraphEntity) -> dict[str, Any]:
        return {
            "entity_id": row.entity_id,
            "kb_id": row.kb_id,
            "name": row.name,
            "label": row.label,
            "aliases": row.aliases or [],
            "attributes": row.attributes or [],
            "review_status": row.review_status,
            "vector_status": row.vector_status,
        }

    @staticmethod
    def triple_out(
        row: KnowledgeGraphTriple,
        source: KnowledgeGraphEntity,
        target: KnowledgeGraphEntity,
        evidence: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return {
            "triple_id": row.triple_id,
            "kb_id": row.kb_id,
            "source": GraphService.entity_out(source),
            "target": GraphService.entity_out(target),
            "source_entity_id": row.source_entity_id,
            "target_entity_id": row.target_entity_id,
            "relation_type": row.relation_type,
            "content": row.content,
            "claim_type": row.claim_type,
            "evidence": evidence,
            "review_status": row.review_status,
            "vector_status": row.vector_status,
        }

    @staticmethod
    def triple_out_slim(row: KnowledgeGraphTriple, source_name: str, target_name: str) -> dict[str, Any]:
        """子图可视化用的轻量三元组：不带证据原文与嵌套实体。

        大图谱（万级实体）子图若每条边都携带 content/evidence/完整端点实体，
        响应可达数十 MB，移动端加载即卡死。可视化只需要端点 id 与关系类型；
        证据与原文由前端点击边时经 triple_detail 按需获取。
        """
        return {
            "triple_id": row.triple_id,
            "kb_id": row.kb_id,
            "source_entity_id": row.source_entity_id,
            "target_entity_id": row.target_entity_id,
            "source_name": source_name,
            "target_name": target_name,
            "relation_type": row.relation_type,
            "claim_type": row.claim_type,
            "review_status": row.review_status,
            "vector_status": row.vector_status,
        }
