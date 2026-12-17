"""评估数据集生成与评估运行任务（单一任务 = 检索/答案生成 + ragas 指标计算）。

评估任务统一走四状态生命周期：
- queued 排队中：任务已提交并持久化 celery_task_id；
- running 评估中：worker 已开始执行（含 ragas 指标计算阶段）；
- completed 已完成：执行成功并写入指标；
- failed 评估失败：重试耗尽或兜底回收判定失败。

兜底回收（reconcile_stuck_evaluation_tasks）定期扫描长时间停留在 running
的评估任务并标记 failed；queued 行由串行调度循环统一管理与自动重投，
此处只同步「Celery 已终态失败但数据库未同步」的情况。
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select

from app.db.postgres import async_session, engine
from app.models.knowledge import EvaluationDataset, EvaluationRun
from app.services.evaluation_service import EvaluationService
from app.tasks.broker_utils import task_message_queued
from app.tasks.celery_app import celery_app
from app.tasks.runtime import run_async as _run_async



QUEUED_STUCK_TIMEOUT = timedelta(minutes=30)
RUNNING_STUCK_TIMEOUT = timedelta(hours=12)
FAILURE_MARK_ATTEMPTS = 3
FAILURE_MARK_RETRY_DELAYS = (1, 3)


@celery_app.task(name="tasks.generate_benchmark_dataset", bind=True, max_retries=3)
def generate_benchmark_dataset(
    self,
    dataset_id: str,
    *,
    testset_size: int = 10,
    max_chunks: int = 60,
    num_personas: int = 3,
):
    """用 ragas TestsetGenerator 基于知识库 chunk 自动生成评估题。"""
    try:
        return _run_async(
            _generate_benchmark_dataset(
                dataset_id,
                testset_size=testset_size,
                max_chunks=max_chunks,
                num_personas=num_personas,
            )
        )
    except Exception as exc:
        if self.request.retries >= self.max_retries:
            _run_async(_mark_dataset_generate_failed(dataset_id, str(exc)))
            raise
        raise self.retry(exc=exc, countdown=30) from exc


@celery_app.task(name="tasks.run_evaluation", bind=True, max_retries=5)
def run_evaluation(self, run_id: str):
    """单一评估任务：逐题检索/答案生成 + ragas 指标计算在同一任务内完成。

    ragas 阶段失败会触发重试：重试时检索阶段已完成的题会被跳过（断点续跑），
    只重算 ragas；重试耗尽后整个任务标记为 failed。
    """
    try:
        return _run_async(_run_evaluation_with_ragas(run_id))
    except Exception as exc:
        if self.request.retries >= self.max_retries:
            _run_async(_mark_evaluation_run_failed(run_id, str(exc)))
            raise
        raise self.retry(exc=exc, countdown=30) from exc


@celery_app.task(name="tasks.reconcile_stuck_evaluation_tasks", queue="light")
def reconcile_stuck_evaluation_tasks():
    """评估任务兜底：把消息丢失/长时间未完成的评估任务标记为失败。"""
    return _run_async(_reconcile_stuck_evaluation_tasks())


async def _run_evaluation_with_ragas(run_id: str) -> dict[str, Any]:
    from app.services.ragas_evaluation import RagasEvaluationService


    async with async_session() as session:
        result = await EvaluationService(session).run_evaluation(run_id)

    async with async_session() as session:
        await RagasEvaluationService(session).evaluate_run(run_id)
        run = (
            await session.execute(select(EvaluationRun).where(EvaluationRun.run_id == run_id))
        ).scalar_one()
        run.status = "completed"
        run.completed_at = datetime.now(UTC)
        run.error_message = None
        await session.commit()
    return result


async def _generate_benchmark_dataset(
    dataset_id: str,
    *,
    testset_size: int = 10,
    max_chunks: int = 60,
    num_personas: int = 3,
) -> dict[str, Any]:
    """ragas TestsetGenerator 出题：chunk 采样 -> transforms -> 三类出题器 -> 落库。"""
    from app.services.testset_service import TestsetService

    async with async_session() as session:
        return await TestsetService(session).generate(
            dataset_id,
            testset_size=testset_size,
            max_chunks=max_chunks,
            num_personas=num_personas,
        )


async def _run_evaluation(
    run_id: str,
    *,
    retrieval_service: Any | None = None,
    answer_llm: Any | None = None,
) -> dict[str, Any]:
    async with async_session() as session:
        service = EvaluationService(
            session,
            retrieval_service=retrieval_service,
            answer_llm=answer_llm,
        )
        return await service.run_evaluation(run_id)


async def _mark_evaluation_run_failed(run_id: str, error_message: str) -> None:
    """评估运行最终失败：状态置为 failed 并记录错误，便于前端定位与重新运行。"""
    last_error: Exception | None = None
    for attempt in range(FAILURE_MARK_ATTEMPTS):
        try:
            async with async_session() as session:
                run = (
                    await session.execute(select(EvaluationRun).where(EvaluationRun.run_id == run_id))
                ).scalar_one_or_none()
                if run is None or run.status in {"completed", "failed"}:
                    return
                run.status = "failed"
                run.error_message = _short_error(error_message)
                run.completed_at = run.completed_at or datetime.now(UTC)
                await session.commit()
                return
        except Exception as exc:
            last_error = exc
            logging.getLogger(__name__).warning(
                "评估运行失败状态回写失败（第 %s/%s 次）run_id=%s: %s",
                attempt + 1,
                FAILURE_MARK_ATTEMPTS,
                run_id,
                exc,
            )
            if attempt < FAILURE_MARK_ATTEMPTS - 1:
                await engine.dispose()
                await asyncio.sleep(FAILURE_MARK_RETRY_DELAYS[attempt])
    if last_error is not None:
        logging.getLogger(__name__).exception(
            "评估运行失败状态最终未能写回数据库，等待兜底对账处理 run_id=%s",
            run_id,
            exc_info=last_error,
        )


async def _mark_dataset_generate_failed(dataset_id: str, error_message: str) -> None:
    """评估题生成最终失败：build_metadata.status 置为 failed。"""
    async with async_session() as session:
        dataset = (
            await session.execute(select(EvaluationDataset).where(EvaluationDataset.dataset_id == dataset_id))
        ).scalar_one_or_none()
        if dataset is None:
            return
        metadata = dict(dataset.build_metadata or {})
        if metadata.get("status") in {"completed", "failed"}:
            return
        metadata["status"] = "failed"
        metadata["last_error"] = _short_error(error_message)
        dataset.build_metadata = metadata
        await session.commit()


async def _reconcile_stuck_evaluation_tasks() -> dict[str, int]:
    """兜底回收：标记消息丢失或长时间未完成的评估任务为失败。"""
    now = datetime.now(UTC)
    result = {"runs_failed": 0, "generations_failed": 0}

    async with async_session() as session:


        queued_runs = (
            (
                await session.execute(
                    select(EvaluationRun).where(EvaluationRun.status == "queued")
                )
            )
            .scalars()
            .all()
        )
        for run in queued_runs:
            terminal_error = await asyncio.to_thread(_celery_task_terminal_failure, run.celery_task_id)
            if terminal_error is not None:
                run.status = "failed"
                run.error_message = _short_error(
                    f"评估任务已在 Celery 中失败，但数据库状态未同步：{terminal_error}"
                )
                run.completed_at = now
                result["runs_failed"] += 1
                continue



            continue


        running_runs = (
            (
                await session.execute(
                    select(EvaluationRun).where(
                        EvaluationRun.status == "running",
                        EvaluationRun.started_at < now - RUNNING_STUCK_TIMEOUT,
                    )
                )
            )
            .scalars()
            .all()
        )
        for run in running_runs:
            run.status = "failed"
            run.error_message = "评估任务长时间未完成，已由任务兜底策略判定为失败，可重新运行"
            run.completed_at = now
            result["runs_failed"] += 1


        generations = (
            (
                await session.execute(
                    select(EvaluationDataset)
                )
            )
            .scalars()
            .all()
        )
        for dataset in generations:
            metadata = dict(dataset.build_metadata or {})
            status = metadata.get("status")
            if status == "queued":
                terminal_error = await asyncio.to_thread(
                    _celery_task_terminal_failure,
                    metadata.get("celery_task_id"),
                )
                if terminal_error is not None:
                    metadata["status"] = "failed"
                    metadata["last_error"] = _short_error(
                        f"评估题生成任务已在 Celery 中失败，但数据库状态未同步：{terminal_error}"
                    )
                    dataset.build_metadata = metadata
                    result["generations_failed"] += 1
                    continue
                if _as_aware(dataset.created_at) >= now - QUEUED_STUCK_TIMEOUT:
                    continue
                if await _run_broker_check(metadata.get("celery_task_id")):
                    continue
                metadata["status"] = "failed"
                metadata["last_error"] = "评估题生成任务排队超时且 Celery 消息已丢失，请重新生成"
                dataset.build_metadata = metadata
                result["generations_failed"] += 1
            elif status == "running":
                last_update = _as_aware(dataset.updated_at)
                if last_update is not None and last_update >= now - RUNNING_STUCK_TIMEOUT:
                    continue
                metadata["status"] = "failed"
                metadata["last_error"] = "评估题生成任务长时间未完成，已由任务兜底策略判定为失败，请重新生成"
                dataset.build_metadata = metadata
                result["generations_failed"] += 1

        await session.commit()
    return result


def _celery_task_terminal_failure(celery_task_id: str | None) -> str | None:
    """读取 Celery 终态失败结果，用于修复数据库仍停留在 queued 的任务。"""
    if not celery_task_id:
        return None
    try:
        from celery.result import AsyncResult

        from app.tasks.celery_app import celery_app

        result = AsyncResult(celery_task_id, app=celery_app)
        if result.state == "FAILURE":
            return str(result.result or "未知错误")
        if result.state == "REVOKED":
            return "任务已被取消"
        return None
    except Exception as exc:
        logging.getLogger(__name__).warning(
            "读取 Celery 任务结果失败 task_id=%s: %s", celery_task_id, exc
        )
        return None


async def _run_broker_check(celery_task_id: Any) -> bool:
    """在事件循环内执行 broker 消息检查，broker 异常时按“仍在队列”处理避免误判。"""
    try:
        return await asyncio.to_thread(task_message_queued, str(celery_task_id) if celery_task_id else None)
    except Exception:
        return True


def _as_aware(value: datetime | None) -> datetime | None:
    """SQLite 会丢失时区信息，统一按 UTC 补齐后比较。"""
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value


def _short_error(message: str | None, limit: int = 300) -> str | None:
    """截断任务错误信息，避免撑爆响应体。"""
    if not message:
        return message
    message = message.strip()
    if len(message) <= limit:
        return message
    return message[:limit] + "…（已截断）"
