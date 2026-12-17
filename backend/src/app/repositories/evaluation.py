"""评估数据集、运行与题项 Repository。

承接 EvaluationService 的全部 SQL（逐字迁移，查询语义等价）；
commit/rollback 事务边界由调用方（服务层）管理。
"""

from __future__ import annotations

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.knowledge import (
    EvaluationDataset,
    EvaluationDatasetItem,
    EvaluationRun,
    EvaluationRunItem,
    KnowledgeChunk,
)


class EvaluationRepository:
    """封装评估域数据访问。"""

    def __init__(self, session: AsyncSession):
        self.session = session





    async def add(self, row) -> None:
        """新增单行并 flush。"""
        self.session.add(row)
        await self.session.flush()

    async def add_all(self, rows) -> None:
        """批量新增行（不 flush，调用方按事务节奏自行 flush）。"""
        self.session.add_all(rows)

    async def delete_row(self, row) -> None:
        """按 ORM 行删除。"""
        await self.session.delete(row)





    async def get_dataset_by_id(self, dataset_id: str) -> EvaluationDataset | None:
        """按 dataset_id 查询评估数据集。"""
        return (
            await self.session.execute(select(EvaluationDataset).where(EvaluationDataset.dataset_id == dataset_id))
        ).scalar_one_or_none()

    async def list_datasets(
        self,
        kb_id: str | None,
        *,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list, int]:
        """分页列出评估数据集（创建时间降序），返回 (rows, total)。"""
        stmt = select(EvaluationDataset)
        count_stmt = select(func.count()).select_from(EvaluationDataset)
        if kb_id:
            stmt = stmt.where(EvaluationDataset.kb_id == kb_id)
            count_stmt = count_stmt.where(EvaluationDataset.kb_id == kb_id)
        total = int((await self.session.execute(count_stmt)).scalar_one())
        rows = (
            (
                await self.session.execute(
                    stmt.order_by(EvaluationDataset.created_at.desc())
                    .offset((page - 1) * page_size)
                    .limit(page_size)
                )
            )
            .scalars()
            .all()
        )
        return list(rows), total

    async def delete_dataset_items(self, dataset_id: str) -> None:
        """删除数据集的全部题项。"""
        await self.session.execute(
            delete(EvaluationDatasetItem).where(EvaluationDatasetItem.dataset_id == dataset_id)
        )

    async def max_dataset_item_index(self, dataset_id: str) -> int:
        """返回数据集内当前最大 item_index；空数据集返回 -1（append 模式起算用）。"""
        current_max = (
            await self.session.execute(
                select(func.max(EvaluationDatasetItem.item_index)).where(
                    EvaluationDatasetItem.dataset_id == dataset_id
                )
            )
        ).scalar_one()
        return int(current_max) if current_max is not None else -1

    async def list_items(
        self,
        dataset_id: str,
        *,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list, int]:
        """分页列出数据集题项（题序升序），返回 (rows, total)。"""
        total = int(
            (
                await self.session.execute(
                    select(func.count()).select_from(EvaluationDatasetItem).where(
                        EvaluationDatasetItem.dataset_id == dataset_id
                    )
                )
            ).scalar_one()
        )
        rows = (
            (
                await self.session.execute(
                    select(EvaluationDatasetItem)
                    .where(EvaluationDatasetItem.dataset_id == dataset_id)
                    .order_by(EvaluationDatasetItem.item_index)
                    .offset((page - 1) * page_size)
                    .limit(page_size)
                )
            )
            .scalars()
            .all()
        )
        return list(rows), total

    async def list_dataset_items(self, dataset_id: str) -> list[EvaluationDatasetItem]:
        """按题序列出数据集全部题项（评估运行用）。"""
        return list(
            (
                await self.session.execute(
                    select(EvaluationDatasetItem).where(
                        EvaluationDatasetItem.dataset_id == dataset_id
                    ).order_by(EvaluationDatasetItem.item_index)
                )
            )
            .scalars()
            .all()
        )





    async def get_run_by_id(self, run_id: str) -> EvaluationRun | None:
        """按 run_id 查询评估运行。"""
        return (
            await self.session.execute(select(EvaluationRun).where(EvaluationRun.run_id == run_id))
        ).scalar_one_or_none()

    async def list_runs(
        self,
        kb_id: str | None,
        *,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list, int]:
        """分页列出评估运行（创建时间降序），返回 (rows, total)。"""
        stmt = select(EvaluationRun)
        count_stmt = select(func.count()).select_from(EvaluationRun)
        if kb_id:
            stmt = stmt.where(EvaluationRun.kb_id == kb_id)
            count_stmt = count_stmt.where(EvaluationRun.kb_id == kb_id)
        total = int((await self.session.execute(count_stmt)).scalar_one())
        rows = (
            (
                await self.session.execute(
                    stmt.order_by(EvaluationRun.created_at.desc())
                    .offset((page - 1) * page_size)
                    .limit(page_size)
                )
            )
            .scalars()
            .all()
        )
        return list(rows), total

    async def delete_run_items(self, run_id: str) -> None:
        """删除运行的全部题项。"""
        await self.session.execute(delete(EvaluationRunItem).where(EvaluationRunItem.run_id == run_id))

    async def list_run_items(self, run_id: str) -> list[EvaluationRunItem]:
        """按题序列出运行全部题项（断点续跑用）。"""
        return list(
            (
                await self.session.execute(
                    select(EvaluationRunItem)
                    .where(EvaluationRunItem.run_id == run_id)
                    .order_by(EvaluationRunItem.item_index)
                )
            )
            .scalars()
            .all()
        )

    async def list_run_items_page(
        self,
        run_id: str,
        *,
        page: int = 1,
        page_size: int = 100,
    ) -> list:
        """分页列出运行题项（题序升序）。"""
        rows = (
            (
                await self.session.execute(
                    select(EvaluationRunItem)
                    .where(EvaluationRunItem.run_id == run_id)
                    .order_by(EvaluationRunItem.item_index)
                    .offset((page - 1) * page_size)
                    .limit(page_size)
                )
            )
            .scalars()
            .all()
        )
        return list(rows)

    async def count_run_items(self, run_id: str, *, status: str | None = None) -> int:
        """统计运行题项数，可按状态过滤（如 failed）。"""
        conditions = [EvaluationRunItem.run_id == run_id]
        if status is not None:
            conditions.append(EvaluationRunItem.status == status)
        return int(
            (
                await self.session.execute(
                    select(func.count()).select_from(EvaluationRunItem).where(*conditions)
                )
            ).scalar_one()
        )





    async def existing_chunk_ids(self, kb_id: str, chunk_ids: list[str]) -> list[str]:
        """返回给定 chunk_ids 中真实属于该知识库的部分（gold_chunk_ids 校验用）。"""
        return list(
            (
                await self.session.execute(
                    select(KnowledgeChunk.chunk_id).where(
                        KnowledgeChunk.kb_id == kb_id,
                        KnowledgeChunk.chunk_id.in_(chunk_ids),
                    )
                )
            )
            .scalars()
            .all()
        )
