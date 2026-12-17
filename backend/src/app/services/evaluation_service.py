"""评估数据集、运行、指标与失败样本服务。"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.knowledge import (
    EvaluationDataset,
    EvaluationDatasetItem,
    EvaluationRun,
    EvaluationRunItem,
    KnowledgeBase,
    new_prefixed_id,
)
from app.repositories.evaluation import EvaluationRepository
from app.repositories.knowledge import KnowledgeBaseRepository
from app.schemas.search import SearchRequest
from app.services.evaluation_llm_client import EvaluationLLMClient
from app.services.retrieval_service import RetrievalService


class EvaluationService:
    """以 PostgreSQL 评估表为权威源，对外提供 CRUD 和评估运行。"""

    def __init__(
        self,
        session: AsyncSession,
        *,
        retrieval_service: Any | None = None,
        answer_llm: Any | None = None,
    ):
        self.session = session
        self.repo = EvaluationRepository(session)
        self.kb_repo = KnowledgeBaseRepository(session)
        self.retrieval_service = retrieval_service
        self.answer_llm = answer_llm

    async def list_datasets(self, kb_id: str | None = None, *, page: int = 1, page_size: int = 20):
        rows, total = await self.repo.list_datasets(kb_id, page=page, page_size=page_size)
        return [self.dataset_out(row) for row in rows], total

    async def create_dataset(self, kb_id: str, name: str, description: str | None, created_by: str | None):
        await self.get_kb(kb_id)
        dataset = EvaluationDataset(
            dataset_id=new_prefixed_id("ds"),
            kb_id=kb_id,
            name=name,
            description=description,
            created_by=created_by,
            build_metadata={"source": "manual", "status": "empty"},
        )
        await self.repo.add(dataset)
        return dataset

    async def update_dataset(self, dataset_id: str, *, name: str | None = None, description: str | None = None):
        dataset = await self.get_dataset(dataset_id)
        if name is not None:
            dataset.name = name
        if description is not None:
            dataset.description = description
        return dataset

    async def delete_dataset(self, dataset_id: str) -> None:
        dataset = await self.get_dataset(dataset_id)
        await self.repo.delete_dataset_items(dataset_id)
        await self.repo.delete_row(dataset)

    async def reset_dataset_items(self, dataset_id: str) -> None:
        """清空数据集题项，用于自动生成重跑。"""
        dataset = await self.get_dataset(dataset_id)
        await self.repo.delete_dataset_items(dataset_id)
        dataset.item_count = 0
        dataset.has_gold_chunks = False
        dataset.has_gold_answers = False
    async def import_jsonl(self, dataset_id: str, content: str, *, mode: str = "replace") -> int:
        """导入 JSONL。

        - mode="replace"（默认）：同一数据集重导时替换旧样本（历史行为，逐字保留）；
        - mode="append"：追加导入（badcase 回流通道，docs/badcase-backflow-plan-20261001.md L1），
          item_index 从当前最大值 +1 起算，题数累加，gold 标志取并集。
        """
        if mode not in ("replace", "append"):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"mode 必须是 replace 或 append，收到 {mode}")
        dataset = await self.get_dataset(dataset_id)
        rows = [line for line in content.splitlines() if line.strip()]
        items: list[EvaluationDatasetItem] = []
        has_gold_chunks = False
        has_gold_answers = False
        for index, line in enumerate(rows):
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"第 {index + 1} 行不是合法 JSON") from exc
            query = str(payload.get("query") or "").strip()
            if not query:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"第 {index + 1} 行缺少 query")
            gold_ids = payload.get("gold_chunk_ids") or []
            if not isinstance(gold_ids, list):
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"第 {index + 1} 行 gold_chunk_ids 必须是数组")
            gold_ids = [str(value) for value in gold_ids]
            if gold_ids:
                await self._validate_chunk_ids(dataset.kb_id, gold_ids)
                has_gold_chunks = True
            gold_answer = str(payload.get("gold_answer") or "").strip() or None
            if gold_answer:
                has_gold_answers = True
            items.append(
                EvaluationDatasetItem(
                    item_id=new_prefixed_id("ei"),
                    dataset_id=dataset_id,
                    kb_id=dataset.kb_id,
                    item_index=index,
                    query=query,
                    gold_chunk_ids=gold_ids or None,
                    gold_answer=gold_answer,
                    annotation_source=str(payload.get("annotation_source") or "manual"),
                )
            )
        metadata = {
            "source": "jsonl",
            "imported_count": len(items),
            "status": "ready",
        }
        if mode == "append":
            next_index = await self.repo.max_dataset_item_index(dataset_id) + 1
            for offset, item in enumerate(items):
                item.item_index = next_index + offset
            metadata["appended_count"] = len(items)
            dataset.item_count = (dataset.item_count or 0) + len(items)
            dataset.has_gold_chunks = bool(dataset.has_gold_chunks) or has_gold_chunks
            dataset.has_gold_answers = bool(dataset.has_gold_answers) or has_gold_answers
        else:
            await self.repo.delete_dataset_items(dataset_id)
            dataset.item_count = len(items)
            dataset.has_gold_chunks = has_gold_chunks
            dataset.has_gold_answers = has_gold_answers
        await self.repo.add_all(items)
        dataset.build_metadata = metadata
        return len(items)

    async def list_items(self, dataset_id: str, *, page: int = 1, page_size: int = 20):
        rows, total = await self.repo.list_items(dataset_id, page=page, page_size=page_size)
        return [self.item_out(row) for row in rows], total

    async def create_run(
        self,
        dataset_id: str,
        name: str,
        retrieval_config: dict[str, Any] | None,
        *,
        created_by: str | None = None,
    ):
        dataset = await self.get_dataset(dataset_id)
        kb = await self.get_kb(dataset.kb_id)
        defaults = dict(kb.query_params or {})
        config = {**defaults, **(retrieval_config or {})}
        run = EvaluationRun(
            run_id=new_prefixed_id("run"),
            name=name,
            kb_id=dataset.kb_id,
            dataset_id=dataset_id,
            status="queued",
            retrieval_config=config,
            total_items=dataset.item_count,
            completed_items=0,
            created_by=created_by,
        )
        await self.repo.add(run)
        return run

    async def list_runs(self, kb_id: str | None = None, *, page: int = 1, page_size: int = 20):
        rows, total = await self.repo.list_runs(kb_id, page=page, page_size=page_size)
        return [self.run_out(row) for row in rows], total

    async def get_run(self, run_id: str) -> EvaluationRun:
        run = await self.repo.get_run_by_id(run_id)
        if run is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="评估运行不存在")
        return run

    async def delete_run(self, run_id: str) -> None:
        run = await self.get_run(run_id)
        if run.status in {"queued", "running"} and run.celery_task_id:
            try:
                from app.tasks.celery_app import celery_app
                celery_app.control.revoke(run.celery_task_id, terminate=True)
            except Exception:
                pass
        await self.repo.delete_run_items(run_id)
        await self.repo.delete_row(run)

    async def run_progress(self, run_id: str) -> dict[str, Any]:
        run = await self.get_run(run_id)
        failed = await self.repo.count_run_items(run_id, status="failed")
        return {**self.run_out(run), "failed_items": failed}

    async def run_results(self, run_id: str, *, page: int = 1, page_size: int = 100) -> dict[str, Any]:
        run = await self.get_run(run_id)
        total = await self.repo.count_run_items(run_id)
        rows = await self.repo.list_run_items_page(run_id, page=page, page_size=page_size)
        return {
            "run": self.run_out(run),
            "items": [self.run_item_out(row) for row in rows],
            "page": page,
            "page_size": page_size,
            "total": total,
        }

    async def run_evaluation(self, run_id: str) -> dict[str, Any]:
        """逐题执行检索与答案生成，生产 ragas 评估输入。

        运行本身不算指标：全部质量指标由 ragas 在同一任务内计算
        （tasks.run_evaluation -> RagasEvaluationService），overall_score 由
        ragas answer_correctness 写入。本方法结束时 run 保持 running——
        由任务层在 ragas 完成后才置 completed，保证“运行+ragas”是单一任务。
        重跑时若 run 处于 running 且已有完成题项，则断点续跑跳过已完成的题。
        """
        run = await self.get_run(run_id)
        if run.dataset_id is None:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="该运行未绑定评估数据集")
        dataset_items = await self.repo.list_dataset_items(run.dataset_id)
        if run.status == "running" and run.completed_items > 0:
            run_items = await self.repo.list_run_items(run_id)
        else:
            await self.repo.delete_run_items(run_id)
            run_items = _build_run_items(run, dataset_items)
            await self.repo.add_all(run_items)
            await self.session.flush()

        run.status = "running"
        run.started_at = run.started_at or datetime.now(UTC)
        run.completed_at = None
        run.metrics = None
        run.overall_score = None
        run.completed_items = 0
        await self.session.commit()

        retrieval = self.retrieval_service or RetrievalService(self.session)
        llm = EvaluationLLMClient()
        completed = 0
        for row in run_items:
            if row.status in {"success", "failed"}:
                completed += 1
                run.completed_items = completed
                continue
            try:
                retrieved = await self._retrieve(run, row.query, retrieval)
                context = _context_from_results(retrieved)

                generated_answer = await (self.answer_llm or llm.generate_answer)(row.query, context)
                row.retrieved_chunks = retrieved[:20]
                row.generated_answer = generated_answer

                row.metrics = {}
                row.status = "success"
                row.error_message = None
            except Exception as exc:
                row.status = "failed"
                row.error_message = str(exc)
            completed += 1
            run.completed_items = completed
            await self.session.commit()

        failed = await self.repo.count_run_items(run_id, status="failed")
        run.metrics = {"failed_items": failed}

        run.overall_score = None
        await self.session.commit()
        return {**self.run_out(run), "metrics": run.metrics}

    async def get_dataset(self, dataset_id: str) -> EvaluationDataset:
        dataset = await self.repo.get_dataset_by_id(dataset_id)
        if dataset is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="评估数据集不存在")
        return dataset

    async def get_kb(self, kb_id: str) -> KnowledgeBase:
        kb = await self.kb_repo.get_by_kb_id(kb_id)
        if kb is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="知识库不存在")
        return kb

    async def _validate_chunk_ids(self, kb_id: str, chunk_ids: list[str]) -> None:
        rows = await self.repo.existing_chunk_ids(kb_id, chunk_ids)
        missing = sorted(set(chunk_ids) - set(rows))
        if missing:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"gold_chunk_ids 不属于该知识库: {', '.join(missing[:5])}",
            )

    async def _retrieve(self, run: EvaluationRun, query: str, retrieval: Any) -> list[dict[str, Any]]:


        config = {**(run.retrieval_config or {}), "kb_id": run.kb_id}
        request = _search_request(query, config)
        response = await retrieval.search(request, {"role": "admin"})
        return list(response.get("results") or [])

    @staticmethod
    def dataset_out(row: EvaluationDataset) -> dict[str, Any]:
        return {
            "dataset_id": row.dataset_id,
            "kb_id": row.kb_id,
            "name": row.name,
            "description": row.description,
            "item_count": row.item_count,
            "has_gold_chunks": row.has_gold_chunks,
            "has_gold_answers": row.has_gold_answers,
            "build_metadata": row.build_metadata or {},
            "created_by": row.created_by,
            "created_at": row.created_at,
        }

    @staticmethod
    def item_out(row: EvaluationDatasetItem) -> dict[str, Any]:
        return {
            "item_id": row.item_id,
            "dataset_id": row.dataset_id,
            "kb_id": row.kb_id,
            "item_index": row.item_index,
            "query": row.query,
            "gold_chunk_ids": row.gold_chunk_ids or [],
            "gold_answer": row.gold_answer,
            "annotation_source": row.annotation_source,
        }

    @staticmethod
    def run_out(row: EvaluationRun) -> dict[str, Any]:
        return {
            "run_id": row.run_id,
            "name": row.name,
            "kb_id": row.kb_id,
            "dataset_id": row.dataset_id,
            "status": row.status,
            "retrieval_config": row.retrieval_config or {},
            "metrics": row.metrics or {},
            "overall_score": row.overall_score,
            "total_items": row.total_items,
            "completed_items": row.completed_items,
            "started_at": row.started_at,
            "completed_at": row.completed_at,
            "celery_task_id": row.celery_task_id,
            "error_message": row.error_message,
            "created_by": row.created_by,
            "created_at": row.created_at,
        }

    @staticmethod
    def run_item_out(row: EvaluationRunItem) -> dict[str, Any]:
        return {
            "item_id": row.item_id,
            "run_id": row.run_id,
            "item_index": row.item_index,
            "query": row.query,
            "gold_chunk_ids": row.gold_chunk_ids or [],
            "gold_answer": row.gold_answer,
            "generated_answer": row.generated_answer,
            "retrieved_chunks": row.retrieved_chunks or [],
            "metrics": row.metrics or {},
            "status": row.status,
            "error_message": row.error_message,
        }


def _build_run_items(run: EvaluationRun, items: list[EvaluationDatasetItem]) -> list[EvaluationRunItem]:
    """按数据集题序重建评估运行条目，重跑前调用方负责删除旧行。"""
    return [
        EvaluationRunItem(
            item_id=new_prefixed_id("ri"),
            run_id=run.run_id,
            dataset_item_id=item.item_id,
            item_index=item.item_index,
            query=item.query,
            gold_chunk_ids=item.gold_chunk_ids,
            gold_answer=item.gold_answer,
            status="pending",
        )
        for item in items
    ]

def _search_request(query: str, config: dict[str, Any]) -> SearchRequest:
    return SearchRequest(
        query=query,
        mode=str(config.get("mode") or config.get("search_mode") or "hybrid"),
        kb_id=config.get("kb_id"),
        final_top_k=int(config.get("final_top_k") or 10),
        recall_top_k=int(config.get("recall_top_k") or 50),
        bm25_top_k=int(config.get("bm25_top_k") or 50),
        similarity_threshold=float(config.get("similarity_threshold") or 0.2),
        use_reranker=bool(config.get("use_reranker", True)),
        fusion_strategy=str(config.get("fusion_strategy") or "cross_encoder"),
        rerank_top_k=int(config.get("rerank_top_k") or 50),
        rrf_k=int(config.get("rrf_k") or 60),
        use_graph_retrieval=bool(config.get("use_graph_retrieval", False)),
        graph_top_k=int(config.get("graph_top_k") or 20),
        graph_weight=float(config.get("graph_weight") or 1.0),
    )


def _context_from_results(results: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"[{item.get('chunk_id')}]\n{item.get('content', '')}" for item in results[:5]
    )
