"""基于 ragas TestsetGenerator 的评估数据集自动出题。

复用 ragas 0.4.x 的完整出题链路替代自研实现：

- transforms：default_transforms_for_prechunked（摘要/主题/NER/嵌入/相似关系构建）
- 出题器：SingleHopSpecific / MultiHopAbstract / MultiHopSpecific 三类，各 1/3 权重
- persona：从知识图谱自动生成出题视角
- gold 标注：synthesizer 只填 reference_contexts（文本），这里用 chunk 原文反查
  chunk_id 写入 gold_chunk_ids，保证召回率指标可用

LLM 走评估链路专用端点（settings.evaluation_llm_base_url / evaluation_llm_model，
默认本地 Qwen3-32B），embedding 走 settings.embedding_model（bge-m3）。
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.llm_thinking import thinking_payload
from app.models.knowledge import (
    EvaluationDataset,
    EvaluationDatasetItem,
    KnowledgeChunk,
    new_prefixed_id,
)

logger = logging.getLogger(__name__)


_ERTIOU_CONTEXT = (
    "请根据当前知识库的文档主题生成问题。"
    "所有生成的 query 与 answer 必须使用简体中文，术语遵循中国专业学界惯例。"
)


_RUN_CONFIG_KWARGS: dict[str, Any] = {
    "timeout": 180,
    "max_retries": 5,
    "max_wait": 30,
    "max_workers": 4,
}


def _install_hint() -> str:
    return '未安装 ragas。请执行: pip install "ragas>=0.4,<0.5"'


def _summarize_error(exc: BaseException, limit: int = 180) -> str:
    """压缩异常为单行摘要，优先保留 OpenAI 风格错误的关键信息（如 402 余额不足）。"""
    text = " ".join(str(exc).split())

    marker = "<exception>"
    if marker in text:
        text = text.split(marker, 1)[1].split("</exception>", 1)[0].strip()
    return (text or exc.__class__.__name__)[:limit]


class TestsetService:
    """拉取知识库 chunk，交给 ragas TestsetGenerator 生成评估题并落库。"""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def generate(
        self,
        dataset_id: str,
        *,
        testset_size: int = 10,
        max_chunks: int = 60,
        num_personas: int = 3,
    ) -> dict[str, Any]:
        dataset = (
            await self.session.execute(
                select(EvaluationDataset).where(EvaluationDataset.dataset_id == dataset_id)
            )
        ).scalar_one_or_none()
        if dataset is None:
            raise ValueError("评估数据集不存在")

        chunks = (
            (
                await self.session.execute(
                    select(KnowledgeChunk)
                    .where(
                        KnowledgeChunk.kb_id == dataset.kb_id,
                        KnowledgeChunk.review_status == "approved",
                        KnowledgeChunk.rag_enabled.is_(True),
                        KnowledgeChunk.archived.is_(False),
                    )
                    .order_by(func.random())
                    .limit(max_chunks)
                )
            )
            .scalars()
            .all()
        )
        if not chunks:
            raise ValueError("没有可生成的 approved/rag_enabled chunk")


        metadata = dict(dataset.build_metadata or {})
        metadata.update(
            {
                "status": "running",
                "testset_size": testset_size,
                "max_chunks": max_chunks,
                "num_personas": num_personas,
                "sampled_chunks": len(chunks),
                "completed_count": 0,
                "error_message": None,
            }
        )
        dataset.build_metadata = metadata
        await self.session.commit()

        content_to_id = {chunk.content: chunk.chunk_id for chunk in chunks}
        try:
            samples = await self._generate_samples(
                [chunk.content for chunk in chunks],
                testset_size=testset_size,
                num_personas=num_personas,
            )
        except Exception as exc:
            metadata = dict(dataset.build_metadata or {})

            metadata.update(
                {
                    "status": "failed",
                    "error_message": f"自动出题失败：{_summarize_error(exc)}",
                }
            )
            dataset.build_metadata = metadata
            await self.session.commit()
            raise

        items: list[EvaluationDatasetItem] = []
        synthesizer_count: dict[str, int] = {}
        for index, sample in enumerate(samples):
            query = str(sample.get("query") or "").strip()
            if not query:
                continue
            gold_chunk_ids = [
                content_to_id[text]
                for text in sample.get("reference_contexts") or []
                if text in content_to_id
            ]
            synthesizer = str(sample.get("question_type") or "unknown")
            synthesizer_count[synthesizer] = synthesizer_count.get(synthesizer, 0) + 1
            items.append(
                EvaluationDatasetItem(
                    item_id=new_prefixed_id("ei"),
                    dataset_id=dataset_id,
                    kb_id=dataset.kb_id,
                    item_index=index,
                    query=query,
                    gold_chunk_ids=gold_chunk_ids or None,
                    gold_answer=str(sample.get("gold_answer") or "").strip() or None,
                    annotation_source="generated",
                )
            )

        for item in items:
            self.session.add(item)
        has_gold_chunks = any(item.gold_chunk_ids for item in items)
        has_gold_answers = any(item.gold_answer for item in items)
        metadata = dict(dataset.build_metadata or {})
        metadata.update(
            {
                "status": "completed",
                "completed_count": len(items),
                "synthesizer_distribution": synthesizer_count,
                "completed_at": datetime.now(UTC).isoformat(),
                "error_message": None,
            }
        )
        dataset.build_metadata = metadata
        dataset.item_count = len(items)
        dataset.has_gold_chunks = has_gold_chunks
        dataset.has_gold_answers = has_gold_answers
        await self.session.commit()
        logger.info(
            "ragas 出题完成 dataset=%s items=%d gold_chunks=%s",
            dataset_id,
            len(items),
            has_gold_chunks,
        )
        return {
            "dataset_id": dataset_id,
            "status": "completed",
            "item_count": len(items),
            "has_gold_chunks": has_gold_chunks,
            "has_gold_answers": has_gold_answers,
        }

    async def _generate_samples(
        self,
        chunk_contents: list[str],
        *,
        testset_size: int,
        num_personas: int,
    ) -> list[dict[str, Any]]:
        """在后台线程同步执行 ragas 出题，返回统一格式的样本列表。"""
        import asyncio

        return await asyncio.to_thread(
            self._generate_samples_sync,
            chunk_contents,
            testset_size=testset_size,
            num_personas=num_personas,
        )

    def _generate_samples_sync(
        self,
        chunk_contents: list[str],
        *,
        testset_size: int,
        num_personas: int,
    ) -> list[dict[str, Any]]:


        try:
            from langchain_core.documents import Document as LCDocument
            from ragas.embeddings import OpenAIEmbeddings
            from ragas.llms import llm_factory
            from ragas.run_config import RunConfig
            from ragas.testset import TestsetGenerator
        except ImportError as exc:
            raise RuntimeError(_install_hint()) from exc

        settings = get_settings()
        try:
            from openai import AsyncOpenAI

            llm_client = AsyncOpenAI(
                base_url=settings.evaluation_llm_base_url,
                api_key=settings.llm_api_key,
            )
            embed_client = AsyncOpenAI(
                base_url=settings.embedding_base_url, api_key=settings.resolved_embedding_api_key or "not-needed"
            )
        except ImportError as exc:
            raise RuntimeError(_install_hint()) from exc

        generator = TestsetGenerator(
            llm=llm_factory(
                settings.evaluation_llm_model,
                client=llm_client,


                extra_body=thinking_payload(settings.evaluation_llm_base_url),
            ),
            embedding_model=OpenAIEmbeddings(client=embed_client, model=settings.embedding_model),
            llm_context=_ERTIOU_CONTEXT,
        )
        documents = [
            LCDocument(page_content=content, metadata={})
            for content in chunk_contents
            if content and content.strip()
        ]
        run_config = RunConfig(**_RUN_CONFIG_KWARGS)
        testset = generator.generate_with_chunks(
            chunks=documents,
            testset_size=testset_size,
            run_config=run_config,
        )
        samples = []
        for testset_sample in testset.samples:
            sample = testset_sample.eval_sample
            samples.append(
                {
                    "query": getattr(sample, "user_input", None),
                    "gold_answer": getattr(sample, "reference", None),
                    "reference_contexts": list(getattr(sample, "reference_contexts", None) or []),
                    "question_type": testset_sample.synthesizer_name,
                }
            )
        return samples
