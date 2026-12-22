"""Ragas 框架 RAG 评估。

对已完成 EvaluationRun 的逐题结果（query / generated_answer / retrieved_chunks /
gold_answer）用本地 OpenAI 兼容端点计算 ragas 指标：

- 判分 LLM：settings.evaluation_llm_model（默认本地 Qwen3-32B，OpenAI 兼容 /v1）
- embedding：settings.embedding_model（默认 bge-m3，answer_relevancy 需要）

指标：faithfulness / answer_relevancy / context_precision / context_recall /
answer_correctness（替代自研判分，作为 overall_score 权威来源）。

ragas 仅在调用时惰性导入：未安装时给出明确提示，不影响主服务启动。
"""

from __future__ import annotations

import asyncio
import logging
import math
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.llm_thinking import thinking_payload
from app.models.knowledge import EvaluationRun, EvaluationRunItem

logger = logging.getLogger(__name__)

RAGAS_METRICS = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "answer_correctness",
)

_RAGAS_INSTALL_HINT = (
    '未安装 ragas。请执行: pip install "ragas>=0.4,<0.5"（会一并安装 datasets/openai 依赖）。'
)


def _extract_contexts(retrieved_chunks: list[dict[str, Any]] | None) -> list[str]:
    """从逐题检索结果提取 context 文本。"""
    texts = []
    for chunk in retrieved_chunks or []:
        if isinstance(chunk, dict):
            content = chunk.get("content")
            if isinstance(content, str) and content.strip():
                texts.append(content)
    return texts


def build_ragas_rows(items: list[EvaluationRunItem]) -> list[dict[str, Any]]:
    """把已完成评估的逐题结果转成 ragas 输入行（v1 列名）。"""
    rows = []
    for item in items:
        contexts = _extract_contexts(item.retrieved_chunks)
        if not item.generated_answer or not contexts:
            continue
        rows.append(
            {
                "item_id": item.item_id,
                "question": item.query,
                "answer": item.generated_answer,
                "contexts": contexts,
                "ground_truth": item.gold_answer or "",
            }
        )
    return rows


class _RagasEmbeddingAdapter:
    """把 OpenAIEmbeddings 同时适配成 ragas 0.4.x 的两套 embedding 接口。

    ragas 0.4.x 内部并存两套接口，指标各用一套，缺一套就会静默 NaN：

    - 现代接口 embed_text / embed_texts / aembed_text / aembed_texts：
      `SemanticSimilarity`（answer_correctness 的语义相似度分支）走这条。
      只实现旧接口时它抛 AttributeError，整题 answer_correctness 变 NaN，
      前端显示「未产生」。
    - 旧接口 embed_query / embed_documents：
      `ResponseRelevancy`（answer_relevancy）仍走这条。

    两套都转发到 inner 的批量接口，保证同一次请求口径一致。
    """

    def __init__(self, inner: Any):
        self._inner = inner


    def embed_text(self, text: str) -> list[float]:
        return self._inner.embed_texts([text])[0]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return self._inner.embed_texts(texts)

    async def aembed_text(self, text: str) -> list[float]:
        embeddings = await self._inner.aembed_texts([text])
        return embeddings[0]

    async def aembed_texts(self, texts: list[str]) -> list[list[float]]:
        return await self._inner.aembed_texts(texts)


    def embed_query(self, text: str) -> list[float]:
        return self.embed_text(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_texts(texts)


def _evaluator_llm_and_embeddings() -> tuple[Any, Any]:
    """把本地 OpenAI 兼容端点包装成 ragas 判分 LLM 与 embedding。"""
    settings = get_settings()
    try:
        from openai import AsyncOpenAI
        from ragas.embeddings import OpenAIEmbeddings
        from ragas.llms import llm_factory
    except ImportError as exc:
        raise RuntimeError(_RAGAS_INSTALL_HINT) from exc







    llm = llm_factory(
        settings.evaluation_llm_model,
        client=AsyncOpenAI(
            base_url=settings.evaluation_llm_base_url, api_key=settings.llm_api_key
        ),
        extra_body=thinking_payload(settings.evaluation_llm_base_url),
        max_tokens=2048,
    )
    embeddings = _RagasEmbeddingAdapter(
        OpenAIEmbeddings(
            client=AsyncOpenAI(base_url=settings.embedding_base_url, api_key=settings.resolved_embedding_api_key or "not-needed"),
            model=settings.embedding_model,
        )
    )
    return llm, embeddings


def _to_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number


def _average(values: list[float | None]) -> float | None:
    valid = [value for value in values if value is not None]
    return sum(valid) / len(valid) if valid else None


def _run_ragas(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """同步执行 ragas 评估（在后台线程中调用）。"""
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_correctness,
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except ImportError as exc:
        raise RuntimeError(_RAGAS_INSTALL_HINT) from exc

    llm, embeddings = _evaluator_llm_and_embeddings()
    dataset = Dataset.from_list(rows)
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall, answer_correctness],
        llm=llm,
        embeddings=embeddings,
        show_progress=False,
    )
    df = result.to_pandas()
    items = []
    for index, (_, row) in enumerate(df.iterrows()):
        items.append(
            {
                "item_id": rows[index]["item_id"],
                **{name: _to_float(row.get(name)) for name in RAGAS_METRICS},
            }
        )
    _log_metric_failures(items)
    return {
        "metrics": {name: _average([item[name] for item in items]) for name in RAGAS_METRICS},
        "items": items,
        "item_count": len(items),
    }


def _log_metric_failures(items: list[dict[str, Any]]) -> None:
    """记录 NaN 指标：ragas 遇判分失败只写 NaN，不留痕，这里补一条告警。

    全量为空（选项全 NaN）时升级为 ERROR —— 通常意味着判分端点/模型不可用，
    而不是个别题目数据问题。
    """
    if not items:
        return
    counts = {
        name: sum(1 for item in items if item.get(name) is None) for name in RAGAS_METRICS
    }
    broken = {name: count for name, count in counts.items() if count}
    if not broken:
        return
    detail = ", ".join(f"{name}={count}/{len(items)}" for name, count in broken.items())
    level = logging.ERROR if any(count == len(items) for count in broken.values()) else logging.WARNING
    logger.log(
        level,
        "ragas 指标存在判分失败（NaN，前端显示「未产生」）：%s；"
        "判分端点=%s，判分模型=%s",
        detail,
        get_settings().evaluation_llm_base_url,
        get_settings().evaluation_llm_model,
    )


class RagasEvaluationService:
    """对评估运行计算 ragas 指标并写回 run.metrics（任务内第二阶段或历史补算）。"""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def evaluate_run(self, run_id: str) -> dict[str, Any]:
        run = await self._get_run(run_id)

        if run.status not in {"running", "completed"}:
            raise ValueError("仅支持对检索阶段已完成的评估运行计算 ragas 指标")
        items = (
            (
                await self.session.execute(
                    select(EvaluationRunItem)
                    .where(
                        EvaluationRunItem.run_id == run_id,
                        EvaluationRunItem.status == "success",
                    )
                    .order_by(EvaluationRunItem.item_index)
                )
            )
            .scalars()
            .all()
        )
        rows = build_ragas_rows(items)
        if not rows:
            raise ValueError("该运行没有可用于 ragas 评估的题目（需要 generated_answer 与 retrieved_chunks）")
        result = await asyncio.to_thread(_run_ragas, rows)
        await self._persist(run, items, result)
        return {
            "run_id": run.run_id,
            "metrics": result["metrics"],
            "item_count": result["item_count"],
        }

    async def _get_run(self, run_id: str) -> EvaluationRun:
        run = (
            (
                await self.session.execute(select(EvaluationRun).where(EvaluationRun.run_id == run_id))
            )
            .scalars()
            .first()
        )
        if run is None:
            raise ValueError(f"评估运行不存在: {run_id}")
        return run

    async def _persist(
        self,
        run: EvaluationRun,
        items: list[EvaluationRunItem],
        result: dict[str, Any],
    ) -> None:
        by_item = {item["item_id"]: item for item in result["items"]}
        for row in items:
            ragas_row = by_item.get(row.item_id)
            if not ragas_row:
                continue
            metrics = dict(row.metrics or {})
            metrics["ragas"] = {name: ragas_row[name] for name in RAGAS_METRICS}
            row.metrics = metrics
        run_metrics = dict(run.metrics or {})
        run_metrics["ragas"] = result["metrics"]
        run.metrics = run_metrics

        correctness = result["metrics"].get("answer_correctness")
        if correctness is not None:
            run.overall_score = float(correctness)
        await self.session.commit()
