"""知识库相关异步任务。

任务层只负责可重试的长耗时步骤编排，并把每个步骤状态写回 PostgreSQL。
外部索引和图谱投影是 PostgreSQL 的派生副本，失败时不得覆盖元数据权威源。
"""


import asyncio
import hashlib
import json
import logging
import mimetypes
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit


from sqlalchemy import delete, func, select, update

from app.core.config import get_settings
from app.db.postgres import async_session

from app.knowledge.chunking import (
    chunk_markdown,
    resolve_chunking_config,
    validate_chunks,
)
from app.knowledge.html_tables import normalize_html_tables
from app.knowledge.page_markers import inject_page_markers
from app.knowledge.pipeline import (
    HeadingRecord,
    PageRecord,
    QualityReport,
    TableRecord,
    extract_images,
    extract_tables,
    split_pages,
)
from app.knowledge.pipeline import (
    clean_markdown as clean_markdown_fn,
)
from app.knowledge.pipeline import (
    extract_headings as extract_headings_fn,
)
from app.knowledge.pipeline import (
    fix_headings as fix_headings_fn,
)
from app.knowledge.pipeline import (
    quality_check as quality_check_fn,
)
from app.models.knowledge import (
    Document,
    DocumentPage,
    DocumentProcessTask,
    DocumentTable,
    EvaluationRun,
    HeadingSchema,
    KnowledgeBase,
    KnowledgeChunk,
    KnowledgeChunkContext,
    KnowledgeFile,
    KnowledgeFileImport,
    KnowledgeImage,
    MarkdownOutput,
    new_prefixed_id,
)
from app.repositories.graph_persistence import GraphPersistenceRepository
from app.schemas.ocr import normalize_ocr_backend
from app.services.common_kb_service import (
    CommonKnowledgeBaseService,
    notify_common_kb_change,
)
from app.services.context_enrichment_service import ChunkContextEnrichmentService
from app.services.gpu_monitor import gpu_gate_blocked
from app.services.graph_extraction_client import (
    DEFAULT_GRAPH_TRIPLE_CONFIDENCE_THRESHOLD,
    GraphExtractionClient,
    clean_extraction_content,
)
from app.services.graph_service import GraphService
from app.services.indexing_service import (
    IndexProjectionDegradedError,
    IndexProjectionService,
)
from app.services.mineru_client import MineruClient, TaskCancelledError
from app.services.minio_client import object_storage
from app.services.qa_structure_chunking_service import QAStructureChunkingService
from app.tasks.broker_utils import worker_active_task_ids
from app.tasks.celery_app import celery_app
from app.tasks.runtime import run_async as _run_async


settings = get_settings()
index_projection_service = IndexProjectionService()
logger = logging.getLogger(__name__)





MAX_GRAPH_EXTRACT_BUILD_ATTEMPTS = 3



STEP_PARSE = "parse"
STEP_EXTRACT_HEADINGS = "extract_headings"
STEP_QUALITY_CHECK = "quality_check"
STEP_FIX_HEADINGS = "fix_headings"
STEP_CLEAN_MARKDOWN = "clean_markdown"
STEP_CHUNK_DOCUMENT = "chunk_document"
STEP_ANNOTATE_DOCUMENT_METADATA = "annotate_document_metadata"
STEP_ANNOTATE_CHUNKS = "annotate_chunks"
STEP_INDEX = "index"
STEP_GRAPH_EXTRACT = "graph_extract"
STEP_GRAPH_VECTOR_INDEX = "graph_vector_index"


_LOW_INFORMATION_GRAPH_MARKERS = (
    "注释",
    "参考文献",
    "关键词",
    "摘要",
    "references",
    "bibliography",
    "keywords",
    "abstract",
)



PIPELINE_PREVIOUS_STEPS = {
    STEP_ANNOTATE_DOCUMENT_METADATA: STEP_PARSE,
    STEP_EXTRACT_HEADINGS: STEP_PARSE,
    STEP_ANNOTATE_CHUNKS: STEP_CHUNK_DOCUMENT,
    STEP_QUALITY_CHECK: STEP_EXTRACT_HEADINGS,
    STEP_FIX_HEADINGS: STEP_QUALITY_CHECK,
    STEP_CLEAN_MARKDOWN: STEP_FIX_HEADINGS,

    STEP_CHUNK_DOCUMENT: STEP_PARSE,
}


async def _get_document(session, document_id: str) -> Document:

    result = await session.execute(select(Document).where(Document.document_id == document_id))

    document = result.scalar_one_or_none()
    if document is None:
        raise ValueError(f"文档不存在: {document_id}")
    return document


async def _get_file(session, file_id: str) -> KnowledgeFile | None:

    result = await session.execute(select(KnowledgeFile).where(KnowledgeFile.file_id == file_id))
    return result.scalar_one_or_none()


def _utc(value: datetime | None) -> datetime | None:
    """兼容 SQLite 测试连接返回无时区时间，避免上游时间比较异常。"""

    if value is None or value.tzinfo is not None:
        return value

    return value.replace(tzinfo=UTC)


def _low_information_graph_chunk(chunk: KnowledgeChunk) -> bool:
    """识别不适合图谱关系抽取的低信息 chunk，避免参考文献/关键词变成伪事实。"""

    content = clean_extraction_content(chunk.content or "")

    title_markers = [
        str(part or "").strip().casefold()
        for part in (chunk.title_path or [])
    ]

    content_head = content[:120].casefold()

    return any(
        marker in content_head
        or any(marker in title_marker for title_marker in title_markers)
        for marker in _LOW_INFORMATION_GRAPH_MARKERS
    )







TASK_HEARTBEAT_INTERVAL = timedelta(seconds=60)


_task_heartbeat_last_write: dict[tuple[str, str, str | None], datetime] = {}


async def _touch_process_task_heartbeat(
    document_id: str, step: str, celery_task_id: str | None
) -> None:
    """刷新 running 任务行的心跳时间（节流写库，失败只记日志不影响任务本身）。

    只更新 status=running 且 celery_task_id 匹配的行：本 worker 正在执行的
    任务获得新鲜心跳，超时兜底就不会把合法的长耗时任务误判为失败；
    而真正的僵尸行（进程已死、无人再刷心跳）依旧会被兜底收口。
    """
    now = datetime.now(UTC)
    key = (document_id, step, celery_task_id)
    last = _task_heartbeat_last_write.get(key)
    if last is not None and now - last < TASK_HEARTBEAT_INTERVAL:
        return

    if len(_task_heartbeat_last_write) > 256:
        stale_cutoff = now - timedelta(hours=1)
        for stale_key in [k for k, v in _task_heartbeat_last_write.items() if v < stale_cutoff]:
            _task_heartbeat_last_write.pop(stale_key, None)
    _task_heartbeat_last_write[key] = now
    try:
        async with async_session() as session:
            conditions = [
                DocumentProcessTask.document_id == document_id,
                DocumentProcessTask.step == step,
                DocumentProcessTask.status == "running",
            ]
            if celery_task_id:

                conditions.append(DocumentProcessTask.celery_task_id == celery_task_id)
            await session.execute(
                update(DocumentProcessTask).where(*conditions).values(last_heartbeat_at=now)
            )
            await session.commit()
    except Exception as exc:
        logger.warning(
            "任务心跳刷新失败 document_id=%s step=%s: %s", document_id, step, exc
        )


async def _create_process_task(
    session,
    *,
    document_id: str,
    step: str,
    status: str,
    celery_task_id: str | None = None,
    error_message: str | None = None,
) -> DocumentProcessTask:
    """新建一条处理任务记录。"""

    task = DocumentProcessTask(
        task_id=new_prefixed_id("task"),
        document_id=document_id,
        step=step,
        status=status,
        celery_task_id=celery_task_id,
        error_message=error_message,

        started_at=datetime.now(UTC) if status == "running" else None,

        last_heartbeat_at=datetime.now(UTC) if status == "running" else None,

        finished_at=datetime.now(UTC) if status in {"success", "failed", "skipped"} else None,
    )
    session.add(task)
    await session.flush()
    return task


async def _claim_queued_process_task(
    session,
    *,
    document_id: str,
    step: str,
    celery_task_id: str | None,
) -> DocumentProcessTask:
    """把服务层落库的 queued 任务推进为 running，避免重复任务记录。"""

    result = await session.execute(
        select(DocumentProcessTask)
        .where(
            DocumentProcessTask.document_id == document_id,
            DocumentProcessTask.step == step,
            DocumentProcessTask.status.in_(["queued", "running"]),
            DocumentProcessTask.celery_task_id == celery_task_id,
        )
        .order_by(DocumentProcessTask.id.desc())
        .limit(1)
    )
    task = result.scalar_one_or_none()
    if task is None:

        result = await session.execute(
            select(DocumentProcessTask)
            .where(
                DocumentProcessTask.document_id == document_id,
                DocumentProcessTask.step == step,
                DocumentProcessTask.status == "queued",
            )
            .order_by(DocumentProcessTask.id.desc())
            .limit(1)
        )
        task = result.scalar_one_or_none()
    if task is None:
        return await _create_process_task(
            session,
            document_id=document_id,
            step=step,
            status="running",
            celery_task_id=celery_task_id,
        )

    task.status = "running"
    task.started_at = datetime.now(UTC)
    task.last_heartbeat_at = task.started_at
    if celery_task_id:
        task.celery_task_id = celery_task_id
    await session.flush()
    return task


async def _get_latest_successful_task(session, document_id: str, step: str) -> DocumentProcessTask | None:

    result = await session.execute(
        select(DocumentProcessTask)
        .where(
            DocumentProcessTask.document_id == document_id,
            DocumentProcessTask.step == step,
            DocumentProcessTask.status == "success",
        )

        .order_by(DocumentProcessTask.finished_at.desc().nullslast(), DocumentProcessTask.id.desc())
        .limit(1)
    )
    return result.scalar_one_or_none()


async def _find_active_process_task(session, document_id: str, step: str) -> DocumentProcessTask | None:

    result = await session.execute(
        select(DocumentProcessTask)
        .where(
            DocumentProcessTask.document_id == document_id,
            DocumentProcessTask.step == step,
            DocumentProcessTask.status.in_(["queued", "running"]),
        )
        .order_by(DocumentProcessTask.id.desc())
        .limit(1)
    )
    return result.scalar_one_or_none()


async def _require_pipeline_document(session, document: Document, step: str) -> None:
    """校验文档归档与流水线上游最新成功记录，拒绝乱序或过期结果。"""
    if document.kb_id is None:
        raise ValueError("上传隔离区文档未归档到知识库，不允许执行解析流水线")


    previous_step = PIPELINE_PREVIOUS_STEPS[step]

    previous = await _get_latest_successful_task(session, document.document_id, previous_step)
    if previous is None:
        raise ValueError(f"步骤 {previous_step} 尚未成功完成，不能执行 {step}")

    if previous_step != STEP_PARSE:

        ancestor_step = PIPELINE_PREVIOUS_STEPS[previous_step]
        ancestor_task = await _get_latest_successful_task(session, document.document_id, ancestor_step)

        previous_finished = _utc(previous.finished_at)
        ancestor_finished = _utc(ancestor_task.finished_at if ancestor_task else None)

        if previous_finished is not None and ancestor_finished is not None and previous_finished < ancestor_finished:
            raise ValueError(f"步骤 {previous_step} 的结果早于最新 {ancestor_step} 成功记录，需要重跑")


async def _get_latest_markdown_output(session, document_id: str) -> MarkdownOutput | None:

    result = await session.execute(
        select(MarkdownOutput)
        .where(MarkdownOutput.document_id == document_id)
        .order_by(MarkdownOutput.version.desc())
        .limit(1)
    )
    return result.scalar_one_or_none()


async def _next_markdown_version(session, document_id: str) -> int:

    result = await session.execute(
        select(MarkdownOutput.version)
        .where(MarkdownOutput.document_id == document_id)
        .order_by(MarkdownOutput.version.desc())
        .limit(1)
    )
    latest_version = result.scalar_one_or_none()

    return int(latest_version or 0) + 1


def _object_filename(object_url: str) -> str:
    """从稳定对象地址提取输出文件名，保持解析产物命名可复现。"""

    object_name = unquote(urlsplit(object_url).path).lstrip("/")

    return Path(object_name).name or "markdown.md"


async def _read_markdown_object(object_url: str | None) -> str:
    if not object_url:
        raise ValueError("缺少 Markdown 对象地址")
    content = await object_storage.get_object(object_url)
    return content.decode("utf-8")


async def _put_json_object(document_id: str, filename: str, payload: dict[str, Any]) -> str:

    content = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    return await object_storage.put_parsed_object(
        document_id,
        filename,
        content,
        content_type="application/json",
    )


def _heading_payload(headings: list[HeadingRecord], document_id: str) -> dict[str, Any]:

    return {
        "document_id": document_id,
        "version": 1,
        "headings": [
            {
                "level": heading.level,
                "title": heading.title,
                "normalized_title": heading.normalized_title,
                "page": heading.page,
                "source": heading.source,
                "confidence": heading.confidence,
                "line_number": heading.line_number,
                "matched_md_line": heading.matched_md_line,
                "fix_status": heading.fix_status,
            }
            for heading in headings
        ],
    }


def _quality_payload(report: QualityReport, pages: list[PageRecord], tables: list[TableRecord]) -> dict[str, Any]:

    report.checks["table_count"] = len(tables)
    report.checks["page_count"] = len(pages)
    return {
        "score": report.score,
        "status": report.status,
        "checks": report.checks,
        "page_scores": [
            {
                **page_score,
                "page_number": page.page_number,
                "chinese_ratio": page.chinese_ratio,
                "noise_ratio": page.noise_ratio,
                "has_table": page.has_table,
                "has_image": page.has_image,
            }

            for page_score, page in zip(report.page_scores, pages, strict=True)
        ],
    }


def _page_mapping(pages: list[PageRecord]) -> list[dict[str, Any]]:

    return [
        {
            "source_page_index": page.source_page_index,
            "page_number": page.page_number,
            "page_offset": page.page_offset,
            "text_length": len(page.text),
            "quality_score": page.quality_score,
        }
        for page in pages
    ]


def _table_json(record: TableRecord) -> list[dict[str, Any]]:

    rows = []

    for line in record.markdown_table.splitlines()[2:]:

        values = [cell.strip() for cell in line.strip().strip("|").split("|")]

        rows.append(dict(zip(record.column_names, values, strict=False)))
    return rows


def _table_quality(record: TableRecord) -> int:

    return max(0, min(100, round(100 - record.empty_cell_ratio * 100)))


async def _finish_process_task(session, task: DocumentProcessTask, *, status: str, error_message: str | None = None) -> None:

    task.status = status
    task.error_message = error_message
    task.finished_at = datetime.now(UTC)
    if task.started_at is None:
        task.started_at = task.finished_at
    await session.flush()


async def _finish_active_process_tasks(
    session,
    document_id: str,
    step: str,
    error_message: str | None,
    celery_task_id: str | None = None,
    *,
    status: str = "failed",
) -> int:
    """把同一文档同一步骤仍处于 running/queued 的任务统一收口为终态。

    失败时标记 failed（默认）；成功路径由调用方传 status="success"。残留的
    running/queued 行会让 _find_active_task 一直拦截重新解析/重新入库
    （"正在解析中/入库中，请勿重复提交"），所以成功路径同样需要收口。
    返回被收口的行数，调用方据此决定是否补建一条终态记录。
    """

    result = await session.execute(
        select(DocumentProcessTask)
        .where(
            DocumentProcessTask.document_id == document_id,
            DocumentProcessTask.step == step,
            DocumentProcessTask.status.in_(["running", "queued"]),
        )
    )
    rows = list(result.scalars().all())
    now = datetime.now(UTC)
    for task in rows:
        task.status = status
        task.error_message = error_message
        task.finished_at = now
        if task.started_at is None:
            task.started_at = now
        if celery_task_id and task.celery_task_id is None:
            task.celery_task_id = celery_task_id
    await session.flush()
    return len(rows)


async def _record_failed_step(document_id: str, step: str, error_message: str, celery_task_id: str | None = None) -> None:

    async with async_session() as session:
        await _finish_active_process_tasks(session, document_id, step, error_message, celery_task_id)
        await _create_process_task(
            session,
            document_id=document_id,
            step=step,
            status="failed",
            celery_task_id=celery_task_id,
            error_message=error_message,
        )
        await session.commit()


async def _mark_parse_running(document_id: str, celery_task_id: str | None) -> None:

    async with async_session() as session:
        document = await _get_document(session, document_id)
        knowledge_file = await _get_file(session, document.file_id)
        if document.kb_id is None:
            raise ValueError("上传隔离区文档未归档到知识库，不允许启动解析")
        document.parse_status = "parsing"
        if knowledge_file is not None:
            knowledge_file.status = "parsing"
        await _claim_queued_process_task(
            session,
            document_id=document_id,
            step=STEP_PARSE,
            celery_task_id=celery_task_id,
        )
        await session.commit()


async def _mark_parse_success(
    document_id: str,
    markdown_file: str | None,
    raw_markdown_path: str | None,
    fixed_markdown_path: str | None,
    image_count: int,
    celery_task_id: str | None,
    heading_schema_path: str | None = None,
    backend: str | None = None,
) -> None:

    async with async_session() as session:
        document = await _get_document(session, document_id)
        knowledge_file = await _get_file(session, document.file_id)
        document.parse_status = "parsed"
        document.parse_engine = "mineru"



        document.ocr_engine = backend or document.ocr_engine
        document.raw_markdown_path = raw_markdown_path
        document.fixed_markdown_path = fixed_markdown_path
        document.heading_schema_path = heading_schema_path
        document.contains_image = image_count > 0
        document.image_count = image_count
        if knowledge_file is not None:
            knowledge_file.status = "parsed"
            if markdown_file:
                knowledge_file.markdown_file = markdown_file

        output = MarkdownOutput(
            output_id=new_prefixed_id("md"),
            document_id=document_id,
            version=await _next_markdown_version(session, document_id),
            raw_markdown_path=raw_markdown_path,
            fixed_markdown_path=fixed_markdown_path,
            heading_schema_path=heading_schema_path,
            page_mapping=[],
        )
        session.add(output)


        finished = await _finish_active_process_tasks(
            session,
            document_id,
            STEP_PARSE,
            None,
            celery_task_id,
            status="success",
        )
        if not finished:
            await _create_process_task(
                session,
                document_id=document_id,
                step=STEP_PARSE,
                status="success",
                celery_task_id=celery_task_id,
            )
        await session.commit()

        await notify_common_kb_change(document.kb_id, document.file_id, "parse", session=session)


async def _mark_parse_failed(
    document_id: str,
    error_message: str,
    celery_task_id: str | None,
    *,
    requeue: bool = True,
) -> None:
    """记录解析失败；默认把任务放回等待队列末尾（排队中），最多重试
    settings.parse_max_retries 次，超过后返回解析失败终态。requeue=False
    用于任务被取消（管理员删除等）场景，不自动重排。
    """
    async with async_session() as session:
        await _finish_active_process_tasks(session, document_id, STEP_PARSE, error_message, celery_task_id)


        attempt = (
            await session.execute(
                select(DocumentProcessTask)
                .where(
                    DocumentProcessTask.document_id == document_id,
                    DocumentProcessTask.step == STEP_PARSE,
                    DocumentProcessTask.status == "failed",
                    DocumentProcessTask.celery_task_id == celery_task_id,
                    DocumentProcessTask.dispatch_kwargs.isnot(None),
                )
                .order_by(DocumentProcessTask.id.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        result = await session.execute(select(Document).where(Document.document_id == document_id))
        document = result.scalar_one_or_none()
        if document is None:
            await _create_process_task(
                session,
                document_id=document_id,
                step=STEP_PARSE,
                status="failed",
                celery_task_id=celery_task_id,
                error_message=f"文档不存在，任务终止: {error_message}",
            )
            await session.commit()
            return
        knowledge_file = await _get_file(session, document.file_id)
        document.parse_status = "failed"
        if knowledge_file is not None:
            knowledge_file.status = "error_parsing"
            knowledge_file.error_message = error_message
        await _create_process_task(
            session,
            document_id=document_id,
            step=STEP_PARSE,
            status="failed",
            celery_task_id=celery_task_id,
            error_message=error_message,
        )
        if requeue:
            kwargs = dict(attempt.dispatch_kwargs or {}) if attempt is not None else {}
            await _requeue_failed_parse(
                session,
                document,
                knowledge_file,
                kwargs=kwargs,
                created_by=attempt.created_by if attempt is not None else None,
                )
        await session.commit()
        await notify_common_kb_change(document.kb_id, document.file_id, "parse", session=session)


async def _requeue_failed_parse(
    session,
    document: Document,
    knowledge_file: KnowledgeFile | None,
    *,
    kwargs: dict,
    created_by: str | None,
) -> bool:
    """解析失败后把任务放回等待队列末尾（排队中），最多重试 parse_max_retries 次。

    返回 True 表示已重新排队；超过重试上限、或缺少重新投递参数时返回 False，
    文档保持解析失败终态。
    """

    attempts = int(
        (
            await session.execute(
                select(func.count(func.distinct(DocumentProcessTask.celery_task_id)))
                .where(
                    DocumentProcessTask.document_id == document.document_id,
                    DocumentProcessTask.step == STEP_PARSE,
                    DocumentProcessTask.status == "failed",
                    DocumentProcessTask.celery_task_id.isnot(None),
                )
            )
        ).scalar_one()
    )
    if attempts > settings.parse_max_retries:
        return False
    if not kwargs or not kwargs.get("file_path"):
        return False



    signature = parse_document.s(**kwargs).freeze()
    signature_id = getattr(signature, "id", None) or str(signature)

    next_order = (
        int(
            (
                await session.execute(
                    select(func.max(DocumentProcessTask.sort_order)).where(
                        DocumentProcessTask.status.in_(["queued", "running"])
                    )
                )
            ).scalar_one()
            or 0
        )
        + 1
    )
    session.add(
        DocumentProcessTask(
            task_id=new_prefixed_id("task"),
            document_id=document.document_id,
            step=STEP_PARSE,
            status="queued",
            celery_task_id=signature_id,
            created_by=created_by,
            sort_order=next_order,
            dispatch_kwargs=dict(kwargs),
        )
    )
    document.parse_status = "queued"
    if knowledge_file is not None:
        knowledge_file.status = "queued"
        knowledge_file.error_message = None
    return True


async def _record_pipeline_failure(document_id: str, step: str, error_message: str, celery_task_id: str | None) -> None:
    """记录流水线失败，并让文档保持不可进入分块/索引的失败状态。"""
    async with async_session() as session:
        await _finish_active_process_tasks(session, document_id, step, error_message, celery_task_id)
        document = await _get_document(session, document_id)
        knowledge_file = await _get_file(session, document.file_id)
        document.parse_status = "failed"
        if knowledge_file is not None:
            knowledge_file.status = "error_parsing"
            knowledge_file.error_message = error_message
        await _create_process_task(
            session,
            document_id=document_id,
            step=step,
            status="failed",
            celery_task_id=celery_task_id,
            error_message=error_message,
        )
        await session.commit()
        await notify_common_kb_change(document.kb_id, document.file_id, "index", session=session)


async def _record_chunk_failure(document_id: str, error_message: str, celery_task_id: str | None) -> None:
    """记录入库内部分块失败；解析结果保持 parsed，便于重新入库。"""
    async with async_session() as session:
        await _finish_active_process_tasks(session, document_id, STEP_CHUNK_DOCUMENT, error_message, celery_task_id)
        document = await _get_document(session, document_id)
        knowledge_file = await _get_file(session, document.file_id)
        if knowledge_file is not None:
            knowledge_file.status = "manual_review"
            knowledge_file.error_message = error_message
        await _create_process_task(
            session,
            document_id=document_id,
            step=STEP_CHUNK_DOCUMENT,
            status="failed",
            celery_task_id=celery_task_id,
            error_message=error_message,
        )
        await session.commit()
        await notify_common_kb_change(document.kb_id, document.file_id, "index", session=session)


async def _record_ingest_failure(document_id: str, error_message: str, celery_task_id: str | None) -> None:
    """记录入库失败，保留已完成的解析结果便于重试。

    入库任务内部分块（chunk_document）与入库共享同一个 Celery 任务；分块校验或
    发布失败时，必须把该文档的 index 与 chunk_document 步骤的 running/queued
    行一起收口为 failed，否则会残留"执行中"任务阻塞重新入库。
    """
    async with async_session() as session:
        await _finish_active_process_tasks(session, document_id, STEP_INDEX, error_message, celery_task_id)

        await _finish_active_process_tasks(
            session, document_id, STEP_CHUNK_DOCUMENT, error_message, celery_task_id
        )
        document = await _get_document(session, document_id)
        knowledge_file = await _get_file(session, document.file_id)
        active_parse = await _find_active_process_task(session, document_id, STEP_PARSE)
        if document.parse_status == "indexed":
            document.parse_status = "parsed"
        if knowledge_file is not None:

            if document.parse_status not in {"queued", "parsing"} and active_parse is None:
                knowledge_file.status = "error_indexing"
            knowledge_file.error_message = error_message
        await _create_process_task(
            session,
            document_id=document_id,
            step=STEP_INDEX,
            status="failed",
            celery_task_id=celery_task_id,
            error_message=error_message,
        )
        await session.commit()


STUCK_PARSE_TIMEOUT = timedelta(minutes=30)
STUCK_INDEX_TIMEOUT = timedelta(minutes=30)
STUCK_UPLOAD_TIMEOUT = timedelta(minutes=30)
STUCK_TASK_TIMEOUT = timedelta(hours=1)
ORPHAN_UPLOAD_TIMEOUT = timedelta(hours=1)


async def _reconcile_stuck_documents_from_storage() -> dict[str, int]:
    """任务调度兜底：把长时间未完成的解析/入库/上传任务标记为失败。
    当 Celery worker 崩溃、任务丢失或上游服务长时间无响应时，文档可能一直停留在
    parsing/indexing 状态。该策略定期扫描超时未更新的进行中任务，将状态落为失败，
    避免前端无限显示"解析中/入库中/上传中"。"""
    now = datetime.now(UTC)
    parse_cutoff = now - STUCK_PARSE_TIMEOUT
    index_cutoff = now - STUCK_INDEX_TIMEOUT
    upload_cutoff = now - STUCK_UPLOAD_TIMEOUT
    result = {"parse_failed": 0, "index_failed": 0, "upload_failed": 0}





    active_ids = worker_active_task_ids()

    def _is_stale(value: datetime | None, cutoff: datetime) -> bool:
        if value is None:
            return True

        if value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        return value < cutoff

    def _heartbeat_alive(row: DocumentProcessTask) -> bool:
        """心跳口径：last_heartbeat_at 在 STUCK_TASK_TIMEOUT 内视为仍在执行。"""
        return not _is_stale(row.last_heartbeat_at, now - STUCK_TASK_TIMEOUT)

    def _row_confirmed_alive(row: DocumentProcessTask) -> bool:
        """对账口径：worker 明确应答且该任务 ID 在执行集合中（比心跳更硬的证据）。"""
        return bool(
            active_ids is not None
            and row.celery_task_id
            and str(row.celery_task_id) in active_ids
        )

    async def _latest_running_row(document_id: str, step: str) -> DocumentProcessTask | None:
        """取该文档该步骤最新的 running 任务行（判活与僵死回收都要用它）。"""
        row_result = await session.execute(
            select(DocumentProcessTask)
            .where(
                DocumentProcessTask.document_id == document_id,
                DocumentProcessTask.step == step,
                DocumentProcessTask.status == "running",
            )
            .order_by(DocumentProcessTask.id.desc())
            .limit(1)
        )
        return row_result.scalar_one_or_none()

    async with async_session() as session:
        stuck_parse = (
            await session.execute(
                select(Document)
                .join(KnowledgeFile, KnowledgeFile.file_id == Document.file_id)
                .where(Document.parse_status == "parsing")
            )
        ).scalars().all()
        for document in stuck_parse:
            knowledge_file = await _get_file(session, document.file_id)
            if not _is_stale(knowledge_file.updated_at if knowledge_file else None, parse_cutoff):
                continue



            running_row = await _latest_running_row(document.document_id, STEP_PARSE)
            if running_row is not None and (_row_confirmed_alive(running_row) or _heartbeat_alive(running_row)):
                continue
            document.parse_status = "failed"
            if knowledge_file is not None:
                knowledge_file.status = "error_parsing"
                knowledge_file.error_message = "解析任务长时间未完成，已由任务兜底策略判定为解析失败，可重新解析"
            await _finish_active_process_tasks(
                session,
                document.document_id,
                STEP_PARSE,
                "解析任务超时，兜底判定为解析失败",
            )
            await _create_process_task(
                session,
                document_id=document.document_id,
                step=STEP_PARSE,
                status="failed",
                error_message="解析任务超时，兜底判定为解析失败",
            )
            result["parse_failed"] += 1



            zombie_requeued = (
                running_row is not None
                and active_ids is not None
                and running_row.celery_task_id
                and str(running_row.celery_task_id) not in active_ids
                and not await _task_message_queued(running_row.celery_task_id)
                and await _requeue_failed_parse(
                    session,
                    document,
                    knowledge_file,
                    kwargs=dict(running_row.dispatch_kwargs or {}),
                    created_by=running_row.created_by,
                )
            )
            if zombie_requeued:
                result["zombie_parse_requeued"] = result.get("zombie_parse_requeued", 0) + 1
                logger.warning(
                    "僵死解析任务已自动重排 document_id=%s celery_task_id=%s",
                    document.document_id,
                    running_row.celery_task_id,
                )

        stuck_index = (
            await session.execute(
                select(Document)
                .join(KnowledgeFile, KnowledgeFile.file_id == Document.file_id)
                .where(KnowledgeFile.status == "indexing")
            )
        ).scalars().all()
        for document in stuck_index:
            knowledge_file = await _get_file(session, document.file_id)
            if not _is_stale(knowledge_file.updated_at if knowledge_file else None, index_cutoff):
                continue

            running_row = await _latest_running_row(document.document_id, STEP_INDEX)
            if running_row is not None and (_row_confirmed_alive(running_row) or _heartbeat_alive(running_row)):
                continue
            if knowledge_file is not None:
                knowledge_file.status = "error_indexing"
                knowledge_file.error_message = "入库任务长时间未完成，已由任务兜底策略判定为入库失败，可重新入库"
            if document.parse_status not in {"parsed", "indexed"}:
                document.parse_status = "parsed"
            await _finish_active_process_tasks(
                session,
                document.document_id,
                STEP_INDEX,
                "入库任务超时，兜底判定为入库失败",
            )
            await _create_process_task(
                session,
                document_id=document.document_id,
                step=STEP_INDEX,
                status="failed",
                error_message="入库任务超时，兜底判定为入库失败",
            )
            result["index_failed"] += 1

        stuck_upload = (
            await session.execute(
                select(Document)
                .join(KnowledgeFile, KnowledgeFile.file_id == Document.file_id)
                .where(KnowledgeFile.status == "uploading")
            )
        ).scalars().all()
        for document in stuck_upload:
            knowledge_file = await _get_file(session, document.file_id)
            if not _is_stale(knowledge_file.updated_at if knowledge_file else None, upload_cutoff):
                continue
            if knowledge_file is not None:
                knowledge_file.status = "error_uploading"
                knowledge_file.error_message = "上传任务长时间未完成，已由任务兜底策略判定为上传失败"
            result["upload_failed"] += 1














        stale_task_cutoff = now - STUCK_TASK_TIMEOUT
        stale_tasks_failed = 0
        stale_task_rows = (
            await session.execute(
                select(DocumentProcessTask).where(
                    DocumentProcessTask.status == "running"
                )
            )
        ).scalars().all()
        for process_task in stale_task_rows:
            last_activity = (
                process_task.last_heartbeat_at
                or process_task.started_at
                or process_task.created_at
            )
            if not _is_stale(last_activity, stale_task_cutoff):
                continue
            if _row_confirmed_alive(process_task):
                continue
            process_task.status = "failed"
            process_task.error_message = "任务长时间未更新，已由任务兜底策略判定为失败，可重试"
            process_task.finished_at = now
            if process_task.started_at is None:
                process_task.started_at = now

            if process_task.step == STEP_PARSE:
                doc = (
                    await session.execute(
                        select(Document).where(Document.document_id == process_task.document_id)
                    )
                ).scalar_one_or_none()
                if doc is not None and doc.parse_status in {"queued", "parsing"}:
                    doc.parse_status = "failed"
                    kf = await _get_file(session, doc.file_id)
                    if kf is not None and kf.status in {"queued", "parsing"}:
                        kf.status = "error_parsing"
                        kf.error_message = "解析任务长时间未更新，已由任务兜底策略判定为解析失败，可重新解析"
            elif process_task.step == STEP_INDEX:
                doc = (
                    await session.execute(
                        select(Document).where(Document.document_id == process_task.document_id)
                    )
                ).scalar_one_or_none()
                if doc is not None and doc.parse_status not in {"parsed", "indexed"}:
                    doc.parse_status = "parsed"
                kf = await _get_file(session, doc.file_id) if doc is not None else None
                if kf is not None and kf.status in {"queued", "indexing"}:
                    kf.status = "error_indexing"
                    kf.error_message = "入库任务长时间未更新，已由任务兜底策略判定为入库失败，可重新入库"


            zombie_doc = None
            if (
                process_task.step == STEP_PARSE
                and active_ids is not None
                and process_task.celery_task_id
                and str(process_task.celery_task_id) not in active_ids
                and not await _task_message_queued(process_task.celery_task_id)
            ):
                zombie_doc = (
                    await session.execute(
                        select(Document).where(Document.document_id == process_task.document_id)
                    )
                ).scalar_one_or_none()
            zombie_requeued = (
                zombie_doc is not None
                and await _requeue_failed_parse(
                    session,
                    zombie_doc,
                    await _get_file(session, zombie_doc.file_id),
                    kwargs=dict(process_task.dispatch_kwargs or {}),
                    created_by=process_task.created_by,
                )
            )
            if zombie_requeued:
                result["zombie_parse_requeued"] = result.get("zombie_parse_requeued", 0) + 1
                logger.warning(
                    "僵死解析任务已自动重排 document_id=%s celery_task_id=%s",
                    process_task.document_id,
                    process_task.celery_task_id,
                )
            stale_tasks_failed += 1
        if stale_tasks_failed:
            result["stale_tasks_failed"] = stale_tasks_failed

        await session.commit()
    return result


async def _cleanup_orphan_upload_objects_from_storage() -> dict[str, int]:
    """兜底清理数据库无引用且超过保留窗口的上传对象。

    上传请求在写完 MinIO 后、数据库提交前可能因进程退出或连接断开而终止。
    该任务只处理 knowledge_uploads/ 前缀，并保留 1 小时缓冲，避免误删仍在
    进行中的上传；解析产物和用户可见资源不受影响。
    """
    async with async_session() as session:
        rows = (
            await session.execute(select(KnowledgeFile.path, KnowledgeFile.minio_url))
        ).all()

    referenced_objects: set[str] = set()
    referenced_local_files: set[Path] = set()
    local_upload_root = (Path(__file__).resolve().parents[2] / "data" / "knowledge_uploads").resolve()
    for path_value, minio_url in rows:
        for candidate in (path_value, minio_url):
            if not candidate:
                continue
            if candidate.startswith("minio://"):
                try:
                    _, object_name = object_storage.parse_object_url(candidate)
                except Exception:
                    continue
            elif candidate.startswith("knowledge_uploads/"):
                object_name = candidate
            else:
                try:
                    local_path = Path(candidate).resolve()
                except OSError:
                    continue
                if local_path.is_relative_to(local_upload_root):
                    referenced_local_files.add(local_path)
                continue
            referenced_objects.add(object_name)

    cutoff = datetime.now(UTC) - ORPHAN_UPLOAD_TIMEOUT
    deleted = 0
    failed = 0
    local_deleted = 0
    try:
        summaries = await object_storage.list_object_summaries("knowledge_uploads/")
    except Exception:
        return {"orphan_objects": 0, "deleted_objects": 0, "delete_failed_objects": 0, "listed_objects": 0}

    for object_name, last_modified in summaries:
        if object_name in referenced_objects or (_utc(last_modified) or datetime.now(UTC)) >= cutoff:
            continue
        try:
            await object_storage.delete_object(object_storage.object_url(object_name))
            deleted += 1
        except Exception:
            failed += 1
    cutoff_timestamp = cutoff.timestamp()
    if local_upload_root.exists():
        for local_path in local_upload_root.rglob("*"):
            try:
                resolved = local_path.resolve()
                if (
                    not resolved.is_file()
                    or resolved in referenced_local_files
                    or resolved.stat().st_mtime >= cutoff_timestamp
                ):
                    continue
                resolved.unlink()
                local_deleted += 1
            except OSError:
                continue
    return {
        "orphan_objects": len(summaries) - len(referenced_objects & {name for name, _ in summaries}),
        "deleted_objects": deleted,
        "delete_failed_objects": failed,
        "listed_objects": len(summaries),
        "deleted_local_objects": local_deleted,
    }


async def _get_process_task(session, task_id: str) -> DocumentProcessTask:
    result = await session.execute(select(DocumentProcessTask).where(DocumentProcessTask.task_id == task_id))
    task = result.scalar_one_or_none()
    if task is None:
        raise ValueError(f"处理任务不存在: {task_id}")
    return task


async def _start_pipeline_step(document_id: str, step: str, celery_task_id: str | None) -> str:
    async with async_session() as session:
        document = await _get_document(session, document_id)
        await _require_pipeline_document(session, document, step)
        task = await _create_process_task(
            session,
            document_id=document_id,
            step=step,
            status="running",
            celery_task_id=celery_task_id,
        )
        await session.commit()
        return task.task_id


async def _extract_headings_from_storage(document_id: str, celery_task_id: str | None) -> dict[str, Any]:
    """从 raw Markdown 生成标题结构，并幂等重建 heading_schemas。"""
    process_task_id = await _start_pipeline_step(document_id, STEP_EXTRACT_HEADINGS, celery_task_id)
    async with async_session() as session:
        document = await _get_document(session, document_id)
        markdown = await _read_markdown_object(document.raw_markdown_path)

    headings = extract_headings_fn(markdown)
    heading_path = await _put_json_object(
        document_id,
        "heading/schema.json",
        _heading_payload(headings, document_id),
    )

    async with async_session() as session:
        document = await _get_document(session, document_id)
        await session.execute(delete(HeadingSchema).where(HeadingSchema.document_id == document_id))
        for heading in headings:
            session.add(
                HeadingSchema(
                    heading_id=new_prefixed_id("heading"),
                    document_id=document_id,
                    level=heading.level,
                    title=heading.title,
                    normalized_title=heading.normalized_title,
                    page=heading.page,
                    source=heading.source,
                    confidence=heading.confidence,
                    line_number=heading.line_number,
                    matched_md_line=heading.matched_md_line,
                    fix_status=heading.fix_status,
                )
            )
        document.heading_schema_path = heading_path
        document.page_count = len(split_pages(markdown))
        output = await _get_latest_markdown_output(session, document_id)
        if output is not None:
            output.heading_schema_path = heading_path
        task = await _get_process_task(session, process_task_id)
        await _finish_process_task(session, task, status="success")
        await session.commit()
    return {"document_id": document_id, "status": "success", "heading_count": len(headings), "heading_schema_path": heading_path}


async def _load_heading_records(session, document_id: str) -> list[HeadingRecord]:
    result = await session.execute(
        select(HeadingSchema)
        .where(HeadingSchema.document_id == document_id)
            .order_by(HeadingSchema.line_number.nulls_last(), HeadingSchema.id)
    )
    rows = list(result.scalars().all())
    return [
        HeadingRecord(
            level=row.level,
            title=row.title,
            page=row.page,
            source=row.source,
            confidence=row.confidence or 0.0,
            normalized_title=row.normalized_title or row.title,
            line_number=row.line_number or index + 1,
            matched_md_line=row.matched_md_line,
            fix_status=row.fix_status,
        )
        for index, row in enumerate(rows)
    ]


async def _quality_check_from_storage(document_id: str, celery_task_id: str | None) -> dict[str, Any]:
    """执行文档/页面/表格质检，幂等重建页面质量记录。"""
    process_task_id = await _start_pipeline_step(document_id, STEP_QUALITY_CHECK, celery_task_id)
    async with async_session() as session:
        document = await _get_document(session, document_id)
        markdown = await _read_markdown_object(document.raw_markdown_path)
        headings = await _load_heading_records(session, document_id)

    pages = split_pages(markdown)
    tables = extract_tables(markdown)
    report = quality_check_fn(markdown, headings, pages, tables)
    payload = _quality_payload(report, pages, tables)
    qc_report_path = await _put_json_object(document_id, "qc/report.json", payload)

    async with async_session() as session:
        document = await _get_document(session, document_id)
        await session.execute(delete(DocumentPage).where(DocumentPage.document_id == document_id))
        heading_titles = {(heading.page, heading.title) for heading in headings}
        for page in pages:
            effective_page = page.page_number or page.source_page_index
            session.add(
                DocumentPage(
                    page_id=new_prefixed_id("page"),
                    document_id=document_id,
                    page_number=page.page_number,
                    source_page_index=page.source_page_index,
                    page_offset=page.page_offset,
                    text=page.text,
                    text_length=len(page.text),
                    chinese_ratio=page.chinese_ratio,
                    noise_ratio=page.noise_ratio,
                    has_table=page.has_table,
                    has_image=page.has_image,
                    has_page_number=page.has_page_number,
                    heading_candidates=[
                        title for candidate_page, title in heading_titles if candidate_page in {page.page_number, effective_page}
                    ],
                    quality_score=page.quality_score,
                    processing_engine="mineru-rule-qc",
                    review_status="pending",
                )
            )
        document.qc_report_path = qc_report_path
        document.quality_score = report.score
        document.quality_status = report.status
        output = await _get_latest_markdown_output(session, document_id)
        if output is not None:
            output.qc_report_path = qc_report_path
        task = await _get_process_task(session, process_task_id)
        await _finish_process_task(session, task, status="success")
        await session.commit()
    return {
        "document_id": document_id,
        "status": "success",
        "quality_score": report.score,
        "quality_status": report.status,
        "qc_report_path": qc_report_path,
    }


async def _fix_headings_from_storage(document_id: str, celery_task_id: str | None) -> dict[str, Any]:
    """按标题结构重写 Markdown 标题，并回写匹配状态。"""
    process_task_id = await _start_pipeline_step(document_id, STEP_FIX_HEADINGS, celery_task_id)
    async with async_session() as session:
        document = await _get_document(session, document_id)
        markdown = await _read_markdown_object(document.raw_markdown_path)
        heading_rows = (
            await session.execute(
                select(HeadingSchema)
                .where(HeadingSchema.document_id == document_id)
                .order_by(HeadingSchema.line_number.nulls_last(), HeadingSchema.id)
            )
        ).scalars().all()
        headings = [
            HeadingRecord(
                level=row.level,
                title=row.title,
                page=row.page,
                source=row.source,
                confidence=row.confidence or 0.0,
                normalized_title=row.normalized_title or row.title,
                line_number=row.line_number or index + 1,
                matched_md_line=row.matched_md_line,
                fix_status=row.fix_status,
            )
            for index, row in enumerate(heading_rows)
        ]

    fixed_markdown = fix_headings_fn(markdown, headings)
    filename = _object_filename(document.raw_markdown_path or "")
    fixed_markdown_path = await object_storage.put_parsed_object(
        document_id,
        f"fixed/{filename}",
        fixed_markdown.encode("utf-8"),
        content_type="text/markdown",
    )
    heading_path = await _put_json_object(
        document_id,
        "heading/schema.json",
        _heading_payload(headings, document_id),
    )

    async with async_session() as session:
        document = await _get_document(session, document_id)
        knowledge_file = await _get_file(session, document.file_id)
        await session.execute(delete(KnowledgeChunk).where(KnowledgeChunk.document_id == document_id))
        await session.execute(delete(KnowledgeChunkContext).where(KnowledgeChunkContext.document_id == document_id))
        row_by_record = {row.heading_id: record for row, record in zip(heading_rows, headings, strict=False)}
        result = await session.execute(select(HeadingSchema).where(HeadingSchema.document_id == document_id))
        for row in result.scalars().all():
            record = row_by_record.get(row.heading_id)
            if record is not None:
                row.matched_md_line = record.matched_md_line
                row.fix_status = record.fix_status
        document.fixed_markdown_path = fixed_markdown_path
        document.heading_schema_path = heading_path
        output = await _get_latest_markdown_output(session, document_id)
        if output is not None:
            output.fixed_markdown_path = fixed_markdown_path
            output.heading_schema_path = heading_path
        task = await _get_process_task(session, process_task_id)
        if knowledge_file is not None:
            knowledge_file.chunk_count = 0
            knowledge_file.token_count = 0
        await _finish_process_task(session, task, status="success")
        await session.commit()
    return {
        "document_id": document_id,
        "status": "success",
        "fixed_markdown_path": fixed_markdown_path,
        "matched_headings": sum(heading.fix_status == "matched" for heading in headings),
    }


async def _clean_markdown_from_storage(document_id: str, celery_task_id: str | None) -> dict[str, Any]:
    """清洗 Markdown 并落库表格、图片和最终版本信息。"""
    process_task_id = await _start_pipeline_step(document_id, STEP_CLEAN_MARKDOWN, celery_task_id)
    async with async_session() as session:
        document = await _get_document(session, document_id)
        fixed_markdown = await _read_markdown_object(document.fixed_markdown_path)

    cleaned_markdown = clean_markdown_fn(fixed_markdown)
    pages = split_pages(cleaned_markdown)
    tables = extract_tables(cleaned_markdown)
    images = extract_images(cleaned_markdown)
    filename = _object_filename(document.fixed_markdown_path or "")
    cleaned_markdown_path = await object_storage.put_parsed_object(
        document_id,
        f"cleaned/{filename}",
        cleaned_markdown.encode("utf-8"),
        content_type="text/markdown",
    )

    async with async_session() as session:
        document = await _get_document(session, document_id)
        knowledge_file = await _get_file(session, document.file_id)
        await session.execute(delete(KnowledgeChunk).where(KnowledgeChunk.document_id == document_id))
        await session.execute(delete(KnowledgeChunkContext).where(KnowledgeChunkContext.document_id == document_id))
        await session.execute(delete(DocumentTable).where(DocumentTable.document_id == document_id))
        await session.execute(delete(KnowledgeImage).where(KnowledgeImage.document_id == document_id))
        for table in tables:
            session.add(
                DocumentTable(
                    table_id=new_prefixed_id("table"),
                    document_id=document_id,
                    table_number=table.table_number,
                    table_title=table.table_title,
                    page_start=table.page_start,
                    page_end=table.page_end,
                    markdown_table=table.markdown_table,
                    json_table=_table_json(table),
                    column_names=table.column_names,
                    row_count=table.row_count,
                    column_count=table.column_count,
                    empty_cell_ratio=table.empty_cell_ratio,
                    has_header=table.has_header,
                    quality_score=_table_quality(table),
                    review_status="pending",
                )
            )
        for image in images:
            suffix = Path(urlsplit(image.image_path).path).suffix.lower().lstrip(".")
            session.add(
                KnowledgeImage(
                    image_id=new_prefixed_id("image"),
                    document_id=document_id,
                    image_path=image.image_path,
                    image_type=suffix or None,
                    caption=image.caption,
                    page=image.page,
                    source_position={"page": image.page},
                    review_status="pending",
                )
            )
        document.parse_status = "parsed"
        document.fixed_markdown_path = cleaned_markdown_path
        document.contains_table = bool(tables)
        document.table_count = len(tables)
        document.contains_image = bool(images)
        document.image_count = len(images)
        if knowledge_file is not None:
            knowledge_file.status = "parsed"
            knowledge_file.error_message = None
        output = await _get_latest_markdown_output(session, document_id)
        if output is not None:
            output.fixed_markdown_path = cleaned_markdown_path
            output.page_mapping = _page_mapping(pages)
        task = await _get_process_task(session, process_task_id)
        await _finish_process_task(session, task, status="success")
        await session.commit()
    return {
        "document_id": document_id,
        "status": "parsed",
        "fixed_markdown_path": cleaned_markdown_path,
        "page_count": len(pages),
        "table_count": len(tables),
        "image_count": len(images),
    }


async def _chunk_document_from_storage(
    document_id: str,
    celery_task_id: str | None,
    override_params: dict[str, Any] | None = None,
    *,
    publish: bool = False,
) -> dict[str, Any]:
    """读取解析 Markdown 并幂等重建 PostgreSQL chunk。

    该函数只供显式入库流程调用；publish=True 时发布 RAG chunk。
    """
    process_task_id = await _start_pipeline_step(document_id, STEP_CHUNK_DOCUMENT, celery_task_id)
    async with async_session() as session:
        document = await _get_document(session, document_id)
        knowledge_file = await _get_file(session, document.file_id)
        kb_result = await session.execute(select(KnowledgeBase).where(KnowledgeBase.kb_id == document.kb_id))
        knowledge_base = kb_result.scalar_one_or_none()
        if knowledge_base is None:
            raise ValueError(f"文档所属知识库不存在: {document.kb_id}")
        markdown = await _read_markdown_object(document.fixed_markdown_path)
        normalized_markdown = normalize_html_tables(markdown)


        if normalized_markdown.strip() != markdown.strip():
            filename = _object_filename(document.fixed_markdown_path or "")
            normalized_path = await object_storage.put_parsed_object(
                document_id,
                f"normalized/{filename}",
                normalized_markdown.encode("utf-8"),
                content_type="text/markdown",
            )
            document.fixed_markdown_path = normalized_path
            output = await _get_latest_markdown_output(session, document_id)
            if output is not None:
                output.fixed_markdown_path = normalized_path
            await session.commit()
            markdown = normalized_markdown
        config = resolve_chunking_config(
            request_params=override_params,
            file_params=knowledge_file.processing_params if knowledge_file else None,
            kb_params=knowledge_base.additional_params,
            material_type=document.material_type,
        )
        qa_structure_metadata: dict[str, Any] | None = None
        if config.strategy == "qa_structure":
            chunks, qa_structure_metadata = await QAStructureChunkingService(
                model=knowledge_base.llm_model_spec,
            ).chunk(markdown)
        else:
            chunks = chunk_markdown(markdown, config)
        quality_report = validate_chunks(chunks, config=config, markdown_length=len(markdown))
        if not quality_report["passed"]:
            raise ValueError(f"分块质量校验失败: {'; '.join(quality_report['errors'])}")

        table_rows = (
            await session.execute(select(DocumentTable).where(DocumentTable.document_id == document_id))
        ).scalars().all()
        image_rows = (
            await session.execute(select(KnowledgeImage).where(KnowledgeImage.document_id == document_id))
        ).scalars().all()
        page_rows = (
            await session.execute(select(DocumentPage).where(DocumentPage.document_id == document_id))
        ).scalars().all()

    retrieval_contexts: dict[int, str] = {}
    if config.strategy == "context_retrieval" and chunks:
        retrieval_contexts = await ChunkContextEnrichmentService(
            model=knowledge_base.llm_model_spec,
        ).generate(
            document_title=document.title,
            markdown=markdown,
            chunks=chunks,
            max_context_chars=config.retrieval_context_max_chars or 240,
            hard_context_chars=config.retrieval_context_hard_max_chars or 400,
        )

    images_by_caption = {(row.caption, row.page): row.image_id for row in image_rows if row.caption}
    source_file = (knowledge_file.original_filename or knowledge_file.filename) if knowledge_file else document.title
    context_groups: dict[int, list[Any]] = {}
    source_hashes: set[str] = set()
    for chunk in chunks:
        if chunk.context_index is not None:
            context_groups.setdefault(chunk.context_index, []).append(chunk)
    context_ids = {context_index: new_prefixed_id("chunkctx") for context_index in context_groups}

    async with async_session() as session:
        document = await _get_document(session, document_id)
        knowledge_file = await _get_file(session, document.file_id)
        await session.execute(delete(KnowledgeChunk).where(KnowledgeChunk.document_id == document_id))
        await session.execute(delete(KnowledgeChunkContext).where(KnowledgeChunkContext.document_id == document_id))
        for context_index, group in sorted(context_groups.items()):
            first = group[0]
            pages = sorted({page for chunk in group for page in chunk.context_page_numbers})
            session.add(
                KnowledgeChunkContext(
                    context_id=context_ids[context_index],
                    document_id=document_id,
                    kb_id=document.kb_id,
                    context_index=context_index,
                    content=first.context_content or "",
                    content_length=len(first.context_content or ""),
                    title_path=first.context_title_path,
                    section_title=first.section_title or " / ".join(first.context_title_path),
                    page_start=pages[0] if pages else None,
                    page_end=pages[-1] if pages else None,
                    page_numbers=pages,
                    char_start=first.context_char_start,
                    char_end=first.context_char_end,
                    source_file=source_file,
                    chunk_preset_id=config.preset_id,
                )
            )
        await session.flush()
        for index, chunk in enumerate(chunks):


            if index and index % 200 == 0:
                await _touch_process_task_heartbeat(document_id, STEP_CHUNK_DOCUMENT, celery_task_id)
                await _touch_process_task_heartbeat(document_id, STEP_INDEX, celery_task_id)
            page_scores = [
                page.quality_score
                for page in page_rows
                if chunk.page_start is not None
                and chunk.page_end is not None
                and page.page_number is not None
                and chunk.page_start <= page.page_number <= chunk.page_end
            ]
            related_table = _match_document_table(chunk, table_rows)
            related_tables = [related_table.table_id] if related_table is not None else []
            related_images = [
                image_id
                for (caption, page), image_id in images_by_caption.items()
                if chunk.chunk_type == "figure_caption"
                and caption
                and caption in chunk.content
                and (page is None or not chunk.page_numbers or page in chunk.page_numbers)
            ]
            source_hash = hashlib.sha256(chunk.content.encode("utf-8")).hexdigest()
            duplicate_content = source_hash in source_hashes
            source_hashes.add(source_hash)
            gate_reason = chunk.gate_reason or ("duplicate_content" if duplicate_content else None)
            rag_eligible = chunk.rag_eligible and not duplicate_content
            session.add(
                KnowledgeChunk(
                    chunk_id=new_prefixed_id("chunk"),
                    context_id=context_ids.get(chunk.context_index),
                    document_id=document_id,
                    kb_id=document.kb_id,
                    chunk_index=index,
                    content=chunk.content,
                    content_length=len(chunk.content),
                    retrieval_context=retrieval_contexts.get(index),
                    token_count=_estimate_token_count(chunk.content),
                    start_char_pos=chunk.char_start,
                    end_char_pos=chunk.char_end,
                    title_path=chunk.title_path,
                    title=document.title,
                    year=document.year,
                    section_title=chunk.section_title,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    page_numbers=chunk.page_numbers,
                    source_position={
                        "markdown_path": document.fixed_markdown_path,
                        "line_start": chunk.line_start,
                        "line_end": chunk.line_end,
                        "char_start": chunk.char_start,
                        "char_end": chunk.char_end,
                        "overlap_chars": chunk.overlap_chars,
                        "rag_gate_reason": gate_reason,
                        **_table_source_metadata(chunk, related_table),
                    },
                    source_text_hash=source_hash,
                    source_file=source_file,
                    material_type=document.material_type,
                    doc_type=document.doc_type,
                    authority_level=document.authority_level,
                    permission_level=document.permission_level,
                    review_status="approved" if publish else "pending",
                    quality_score=_chunk_quality_score(
                        chunk,
                        page_scores,
                        document.quality_score,
                        duplicate_content=duplicate_content,
                    ),
                    rag_enabled=publish and rag_eligible,


                    kg_enabled=publish,
                    archived=False,
                    chunk_type=chunk.chunk_type,
                    confidence=(
                        max(0.9, float(qa_structure_metadata.get("confidence", 0)))
                        if qa_structure_metadata
                        else 0.9 if config.preset_id in {"general", "book"} else 0.82
                    ),
                    related_table_ids=related_tables,
                    related_image_ids=related_images,
                    metadata_provenance={
                        "chunk_preset_id": config.preset_id,
                        "chunk_strategy": config.strategy,
                        "chunk_token_num": config.chunk_token_num,
                        "overlapped_percent": config.overlapped_percent,
                        "material_type": config.material_type,
                        "max_chars": config.max_chars,
                        "hard_max_chars": config.hard_max_chars,
                        "parent_context_max_chars": config.parent_context_max_chars,
                        "parent_context_hard_max_chars": config.parent_context_hard_max_chars,
                        "retrieval_context_max_chars": config.retrieval_context_max_chars,
                        "retrieval_context_hard_max_chars": config.retrieval_context_hard_max_chars,
                        **({"qa_structure": qa_structure_metadata} if qa_structure_metadata else {}),
                        "source": "deterministic_chunker",
                        "rag_gate": {
                            "eligible": rag_eligible,
                            "reason": gate_reason,
                            "duplicate_content": duplicate_content,
                        },
                        "quality_report": {
                            "passed": quality_report["passed"],
                            "error_count": quality_report["error_count"],
                            "warning_count": quality_report["warning_count"],
                        },
                    },
                )
            )

        task = await _get_process_task(session, process_task_id)
        if not chunks:
            await _finish_process_task(session, task, status="skipped", error_message="清洗后的 Markdown 没有可分块内容")
        else:
            await _finish_process_task(session, task, status="success")
        if knowledge_file is not None:
            knowledge_file.chunk_count = len(chunks)
            knowledge_file.token_count = sum(_estimate_token_count(chunk.content) for chunk in chunks)
            knowledge_file.status = "indexing" if publish else "manual_review"
            knowledge_file.error_message = None
        await session.commit()

    return {
        "document_id": document_id,
        "status": "chunked" if chunks else "skipped",
        "chunk_count": len(chunks),
        "token_count": sum(_estimate_token_count(chunk.content) for chunk in chunks),
        "chunk_preset_id": config.preset_id,
        "chunk_strategy": config.strategy,
        "context_count": len(context_groups),
        **({"qa_structure": qa_structure_metadata} if qa_structure_metadata else {}),
        "retrieval_context_count": len(retrieval_contexts),
        "published": publish,
        "material_type": config.material_type,
        "effective_max_chars": config.max_chars,
        "overlapped_percent": config.overlapped_percent,
        "quality_report": quality_report,
    }


async def _ingest_document_from_storage(
    document_id: str,
    celery_task_id: str | None,
    override_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """显式入库：以解析 Markdown 为准入档分块并发布到 RAG 索引。

    override_params 为入库参数（chunk_preset_id / chunk_parser_config），
    覆盖文件与知识库的默认分块配置。
    """
    async with async_session() as session:
        document = await _get_document(session, document_id)
        knowledge_file = await _get_file(session, document.file_id)
        if document.parse_status not in {"parsed", "indexed"}:
            raise ValueError("文档尚未解析完成，不能入库")
        active_parse = await _find_active_process_task(session, document_id, STEP_PARSE)
        if active_parse is not None:
            raise ValueError("文档正在解析中，不能同时入库")
        await _claim_queued_process_task(
            session,
            document_id=document_id,
            step=STEP_INDEX,
            celery_task_id=celery_task_id,
        )
        if knowledge_file is not None:
            knowledge_file.status = "indexing"
            knowledge_file.error_message = None
        await session.commit()

    chunk_result = await _chunk_document_from_storage(
        document_id,
        celery_task_id,
        override_params=override_params,
        publish=True,
    )
    index_result = await _build_document_index(document_id, celery_task_id)
    return {**chunk_result, "index": index_result}


def _match_document_table(chunk: Any, table_rows: list[Any]) -> Any | None:
    """把 Markdown 表格 chunk 关联回结构化表格元数据。

    整表和行组都需要保留 table_id；行组按原表数据行切片精确匹配，避免只靠
    子串判断导致同构表格误关联。
    """
    normalized_chunk = chunk.content.strip()
    for row in table_rows:
        if not row.markdown_table:
            continue
        if normalized_chunk == row.markdown_table.strip():
            return row
        if chunk.table_row_start is None or chunk.table_row_end is None:
            continue
        source_rows = [line.strip() for line in row.markdown_table.splitlines()[2:]]
        if len(source_rows) != chunk.table_row_count:
            continue
        start = max(chunk.table_row_start - 1, 0)
        end = min(chunk.table_row_end, len(source_rows))
        expected = source_rows[start:end]
        actual = [line.strip() for line in normalized_chunk.splitlines()[2:]]
        if expected == actual:
            return row
    return None


def _table_source_metadata(chunk: Any, table_row: Any | None) -> dict[str, Any]:
    """为表格行组写入可回溯的结构化行数据与列名。"""
    if table_row is None or chunk.table_row_start is None or chunk.table_row_end is None:
        return {}
    json_rows = list(table_row.json_table or [])
    start = max(chunk.table_row_start - 1, 0)
    end = min(chunk.table_row_end, len(json_rows))
    return {
        "table_id": table_row.table_id,
        "table_number": table_row.table_number,
        "table_title": table_row.table_title,
        "table_row_start": chunk.table_row_start,
        "table_row_end": chunk.table_row_end,
        "table_total_rows": chunk.table_row_count,
        "table_columns": list(table_row.column_names or []),
        "structured_rows": json_rows[start:end],
    }


def _estimate_token_count(content: str) -> int:
    """中文按字符、英文按词长的确定性近似，后续由 embedding 精确回填。"""
    cjk_count = sum(1 for char in content if "\u4e00" <= char <= "\u9fff")
    other_count = len(content) - cjk_count
    return max(1, cjk_count + other_count // 4)


def _chunk_quality_score(
    chunk: Any,
    page_scores: list[int | None],
    document_score: int | None,
    *,
    duplicate_content: bool = False,
) -> int:
    """Deterministic chunk gate score; page/document scores refine, not mask, defects."""
    if duplicate_content:
        structure_score = 50
    elif chunk.gate_reason:
        structure_score = 40
    elif chunk.chunk_type in {"table", "table_row_group"}:
        structure_score = 92
    elif chunk.chunk_type == "figure_caption":
        structure_score = 88
    else:
        content_length = len((chunk.content or "").strip())
        structure_score = 78 if content_length >= 80 else 65

    evidence_scores = [score for score in [*page_scores, document_score] if score is not None]
    if not evidence_scores:
        return structure_score
    evidence_score = round(sum(evidence_scores) / len(evidence_scores))
    return round((structure_score * 0.65) + (evidence_score * 0.35))


async def _store_parse_outputs(document_id: str, result: dict[str, Any], client: MineruClient) -> dict[str, Any]:
    """把 MinerU 输出写入对象存储，并把图片引用替换为稳定对象地址。"""
    task_record = result.get("task") or {}
    markdown_files = task_record.get("markdown_files") or []
    image_files = task_record.get("image_files") or []
    json_files = task_record.get("json_files") or []
    markdown_content = result.get("markdown")
    if not markdown_files or markdown_content is None:
        raise ValueError("MinerU 结果缺少 Markdown 文件或正文")

    content_list, content_list_bytes = await _load_mineru_content_list(json_files, client)
    page_marker_count = 0
    content_list_url: str | None = None
    if content_list_bytes is not None:
        content_list_url = await object_storage.put_parsed_object(
            document_id,
            "metadata/content_list.json",
            content_list_bytes,
            content_type="application/json",
        )
        marked_markdown = inject_page_markers(markdown_content, content_list)
        page_marker_count = len(split_pages(marked_markdown))
        markdown_content = marked_markdown

    markdown_name = Path(markdown_files[0]).name
    raw_url = await object_storage.put_parsed_object(
        document_id,
        f"raw/{markdown_name}",
        markdown_content.encode("utf-8"),
        content_type="text/markdown",
    )

    rewritten_markdown = markdown_content
    image_urls: list[str] = []
    for image_file in image_files:
        image_bytes = await client.download_file(image_file)
        image_name = Path(image_file).name
        image_url = await object_storage.put_parsed_object(
            document_id,
            f"images/{image_name}",
            image_bytes,
            content_type=mimetypes.guess_type(image_name)[0] or "application/octet-stream",
        )
        rewritten_markdown = rewritten_markdown.replace(image_file, image_url).replace(image_name, image_url)
        image_urls.append(image_url)

    fixed_url = await object_storage.put_parsed_object(
        document_id,
        f"fixed/{markdown_name}",
        rewritten_markdown.encode("utf-8"),
        content_type="text/markdown",
    )
    return {
        "raw_markdown_url": raw_url,
        "fixed_markdown_url": fixed_url,
        "content_list_url": content_list_url,
        "image_urls": image_urls,
        "image_count": len(image_urls),
        "page_count": page_marker_count,
    }


async def _load_mineru_content_list(json_files: list[str], client: MineruClient) -> tuple[list[Any], bytes | None]:
    """Load the page-bearing content-list sidecar without blocking OCR output."""
    for file_path in json_files:
        filename = Path(file_path).name.lower()
        if "content_list" not in filename or not filename.endswith(".json"):
            continue
        try:
            content = await client.download_file(file_path)
        except Exception as exc:
            logger.warning("MinerU content_list 下载失败，页码将退化为单页: %s: %s", file_path, exc)
            continue
        try:
            parsed = json.loads(content.decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError, ValueError):
            logger.warning("MinerU content_list 解析失败，页码将退化为单页: %s", file_path)
            continue
        if isinstance(parsed, list):
            return parsed, content
        if isinstance(parsed, dict):
            for key in ("content_list", "items", "pages"):
                if isinstance(parsed.get(key), list):
                    return parsed[key], content
    return [], None


async def _store_text_outputs(document_id: str, text: str) -> dict[str, Any]:
    """把 txt/md 文本直接写成 Markdown 产物（raw 与 fixed 相同），跳过 MinerU。"""
    markdown_name = "document.md"
    content = text.encode("utf-8")
    raw_url = await object_storage.put_parsed_object(
        document_id,
        f"raw/{markdown_name}",
        content,
        content_type="text/markdown",
    )
    fixed_url = await object_storage.put_parsed_object(
        document_id,
        f"fixed/{markdown_name}",
        content,
        content_type="text/markdown",
    )
    return {
        "raw_markdown_url": raw_url,
        "fixed_markdown_url": fixed_url,
        "image_urls": [],
        "image_count": 0,
    }


async def _embed_parse_headings(
    document_id: str,
    raw_markdown_path: str,
    *,
    celery_task_id: str | None,
) -> dict[str, Any]:
    """在解析任务内提取多级标题，并把标题层级写回 fixed Markdown。

    该步骤与 OCR 同属一个 parse 生命周期：只有 OCR 产物、heading schema 和内嵌
    标题的 Markdown 全部生成后，调用方才能把文档置为 parsed。
    """
    markdown = await _read_markdown_object(raw_markdown_path)
    markdown = normalize_html_tables(markdown)
    headings = extract_headings_fn(markdown)
    embedded_markdown = fix_headings_fn(markdown, headings)
    filename = _object_filename(raw_markdown_path)
    fixed_markdown_url = await object_storage.put_parsed_object(
        document_id,
        f"fixed/{filename}",
        embedded_markdown.encode("utf-8"),
        content_type="text/markdown",
    )
    heading_schema_path = await _put_json_object(
        document_id,
        "heading/schema.json",
        _heading_payload(headings, document_id),
    )

    async with async_session() as session:
        document = await _get_document(session, document_id)
        await session.execute(delete(HeadingSchema).where(HeadingSchema.document_id == document_id))
        for heading in headings:
            session.add(
                HeadingSchema(
                    heading_id=new_prefixed_id("heading"),
                    document_id=document_id,
                    level=heading.level,
                    title=heading.title,
                    normalized_title=heading.normalized_title,
                    page=heading.page,
                    source=heading.source,
                    confidence=heading.confidence,
                    line_number=heading.line_number,
                    matched_md_line=heading.matched_md_line,
                    fix_status=heading.fix_status,
                )
            )
        document.heading_schema_path = heading_schema_path
        document.page_count = len(split_pages(markdown))
        await session.commit()

    return {
        "document_id": document_id,
        "celery_task_id": celery_task_id,
        "fixed_markdown_url": fixed_markdown_url,
        "heading_schema_path": heading_schema_path,
        "heading_count": len(headings),
        "matched_heading_count": sum(heading.fix_status == "matched" for heading in headings),
        "page_count": len(split_pages(markdown)),
    }


async def _materialize_minio_input(file_path: str) -> Path:
    """把 minio:// 输入对象下载为 MinerU 可使用的临时文件。"""
    content = await object_storage.get_object(file_path)
    suffix = Path(file_path).suffix
    with tempfile.NamedTemporaryFile(prefix="atlasrag_mineru_", suffix=suffix, delete=False) as handle:
        handle.write(content)
        return Path(handle.name)


async def _build_document_index(document_id: str, celery_task_id: str | None) -> dict[str, Any]:
    async with async_session() as session:
        document = await _get_document(session, document_id)
        knowledge_file = await _get_file(session, document.file_id)
        if document.kb_id is None:
            raise ValueError("上传隔离区文档未归档到知识库，不允许构建索引")
        if document.review_status != "approved":
            raise ValueError("文档未审核通过，不允许构建正式索引")

        task = await _claim_queued_process_task(
            session,
            document_id=document_id,
            step=STEP_INDEX,
            celery_task_id=celery_task_id,
        )
        if knowledge_file is not None:
            knowledge_file.status = "indexing"
        await session.flush()


        await session.commit()

        result = await session.execute(
            select(KnowledgeChunk).where(
                KnowledgeChunk.document_id == document_id,
                KnowledgeChunk.review_status == "approved",
                KnowledgeChunk.rag_enabled.is_(True),
                KnowledgeChunk.archived.is_(False),
            )
        )
        chunks = list(result.scalars().all())
        if not chunks:
            await index_projection_service.delete_document(document.kb_id, document_id)
            await _finish_process_task(session, task, status="skipped", error_message="没有可发布的 approved/rag_enabled chunk")
            if knowledge_file is not None:
                knowledge_file.status = "manual_review"
                knowledge_file.error_message = "没有可发布的 approved/rag_enabled chunk"
            await session.commit()
            return {"document_id": document_id, "status": "skipped", "indexed_chunks": 0}

        try:

            await _touch_process_task_heartbeat(document_id, STEP_INDEX, celery_task_id)
            projection = await index_projection_service.publish_document(document.kb_id, chunks)
            warning_message = None
        except IndexProjectionDegradedError as exc:


            projection = {
                "indexed_chunks": exc.indexed_chunks,
                "vector_dimension": exc.vector_dimension,
                "es_degraded": True,
            }
            warning_message = str(exc)

        document_images = (
            (
                await session.execute(
                    select(KnowledgeImage).where(KnowledgeImage.document_id == document_id)
                )
            )
            .scalars()
            .all()
        )
        indexed_images = 0
        if document_images:
            try:
                await _touch_process_task_heartbeat(document_id, STEP_INDEX, celery_task_id)
                image_projection = await index_projection_service.publish_document_images(
                    document.kb_id, document, list(document_images)
                )
                indexed_images = int(image_projection.get("indexed_images", 0))
            except Exception as exc:
                logger.warning("图版向量发布失败（不影响文档入库）: %s", exc)
        if knowledge_file is not None:
            knowledge_file.status = "indexed"
            knowledge_file.chunk_count = len(chunks)
            knowledge_file.error_message = None
        document.parse_status = "indexed"
        task.warning_message = warning_message
        await _finish_process_task(session, task, status="success")
        await session.commit()
        await notify_common_kb_change(document.kb_id, document.file_id, "index", session=session)
        return {"document_id": document_id, "status": "indexed", "indexed_images": indexed_images, **projection}


async def _extract_entities(
    document_id: str,
    celery_task_id: str | None,
    extractor=None,
) -> dict[str, Any]:
    async with async_session() as session:

        task = await _claim_queued_process_task(
            session,
            document_id=document_id,
            step=STEP_GRAPH_EXTRACT,
            celery_task_id=celery_task_id,
        )
        await session.commit()
        document = await _get_document(session, document_id)
        if document.kb_id is None:
            error = "上传隔离区文档未归档到知识库，不允许抽取图谱"
        elif document.review_status != "approved":
            error = "文档未审核通过，不允许抽取图谱"
        elif document.parse_status not in {"parsed", "indexed"}:
            error = "文档未完成解析，不允许抽取图谱"
        else:
            error = None
        if error:
            await _finish_process_task(session, task, status="failed", error_message=error)
            await session.commit()
            raise ValueError(error)


        if extractor is None:
            extractor = GraphExtractionClient()



        concurrency = max(1, int(settings.graph_extract_concurrency))

        confidence_threshold = DEFAULT_GRAPH_TRIPLE_CONFIDENCE_THRESHOLD


        result = await session.execute(
            select(KnowledgeChunk).where(
                KnowledgeChunk.document_id == document_id,
                KnowledgeChunk.review_status == "approved",
                KnowledgeChunk.kg_enabled.is_(True),
                KnowledgeChunk.archived.is_(False),
                KnowledgeChunk.graph_structure_indexed.is_(False),
            )
        )
        chunks = list(result.scalars().all())
        graph_chunks = []
        for chunk in chunks:
            if _low_information_graph_chunk(chunk):
                chunk.graph_structure_indexed = True
                chunk.extraction_result = {
                    "status": "skipped",
                    "reason": "low_information_chunk",
                    "attempt_count": 1,
                    "entity_count": 0,
                    "triple_count": 0,
                    "last_error": None,
                }
            else:
                graph_chunks.append(chunk)
        chunks = graph_chunks
        if not chunks:
            await _finish_process_task(
                session, task, status="skipped",
                error_message="没有待构建的 chunk（已全部完成或没有 approved/kg_enabled chunk）",
            )
            await session.commit()
            return {"document_id": document_id, "status": "skipped", "candidate_chunks": 0}

        persistence = GraphPersistenceRepository(session)
        totals = {"entities": 0, "triples": 0, "created_entities": 0, "reused_entities": 0, "created_triples": 0, "reused_triples": 0, "evidence": 0}


        semaphore = asyncio.Semaphore(concurrency)

        async def _extract_chunk(chunk: KnowledgeChunk):
            async with semaphore:

                if await _extract_task_cancelled(document_id, celery_task_id):
                    return chunk, None
                return chunk, await extractor.extract(
                    chunk.content,
                    chunk.kb_id,
                    background=chunk.retrieval_context or None,
                    confidence_threshold=confidence_threshold,
                )


        batch_size = 20
        extraction_failed = 0
        skipped_exhausted = 0
        first_failed_error: str | None = None
        for start in range(0, len(chunks), batch_size):

            if await _extract_task_cancelled(document_id, celery_task_id):
                logging.getLogger(__name__).warning(f"图谱抽取任务已取消，中止执行 document_id={document_id}")
                await session.commit()
                return {"document_id": document_id, "status": "cancelled", "candidate_chunks": len(chunks), **totals}
            batch = chunks[start:start + batch_size]
            results = await asyncio.gather(*(_extract_chunk(chunk) for chunk in batch), return_exceptions=True)

            if await _extract_task_cancelled(document_id, celery_task_id):
                logging.getLogger(__name__).warning(
                    f"图谱抽取任务已取消，丢弃已返回批次 document_id={document_id}"
                )
                await session.commit()
                return {
                    "document_id": document_id,
                    "status": "cancelled",
                    "candidate_chunks": len(chunks),
                    **totals,
                }
            for chunk, item in zip(batch, results):
                if isinstance(item, BaseException):
                    failed_state = chunk.extraction_result if isinstance(chunk.extraction_result, dict) else {}
                    attempt_count = int(failed_state.get("attempt_count", 0) or 0) + 1
                    if attempt_count >= MAX_GRAPH_EXTRACT_BUILD_ATTEMPTS:


                        skipped_exhausted += 1
                        chunk.extraction_result = {
                            "status": "skipped",
                            "reason": "max_attempts_exceeded",
                            "attempt_count": attempt_count,
                            "last_error": str(item)[:500] or "图谱抽取失败",
                        }
                        chunk.graph_structure_indexed = True
                    else:
                        extraction_failed += 1
                        chunk_error = str(item)[:500] or "图谱抽取失败"
                        if first_failed_error is None:
                            first_failed_error = chunk_error
                        chunk.extraction_result = {
                            "status": "failed",
                            "attempt_count": attempt_count,
                            "last_error": chunk_error,
                        }
                elif item[1] is None:

                    continue
                else:
                    entities, triples = item[1]

                    counts = await persistence.apply_extraction(document, chunk, entities, triples, auto_approve=True)
                    totals = {key: totals[key] + value for key, value in counts.items()}
            await session.commit()

            await _touch_process_task_heartbeat(document_id, STEP_GRAPH_EXTRACT, celery_task_id)
        if extraction_failed > 0:

            summary = f"{extraction_failed} 个 chunk 抽取失败，可下次构建重试"
            if first_failed_error:
                summary += f"；首个失败原因：{first_failed_error[:200]}"
            await _finish_process_task(
                session,
                task,
                status="failed",
                error_message=summary,
            )
        else:
            await _finish_process_task(session, task, status="success")
        await session.commit()




        try:
            await GraphService(session).rebuild_components(document.kb_id)
            await session.commit()
        except Exception:
            logger.warning(
                "连通块物化缓存预热失败，读取时将懒重建 kb_id=%s", document.kb_id, exc_info=True
            )



        try:
            from app.services.graph_name_index import GraphNameIndexService

            await GraphNameIndexService().sync_document(session, document_id)
        except Exception:
            logger.warning(
                "实体名称索引同步失败，suggest 将回退 PG 检索 document_id=%s", document_id, exc_info=True
            )


        await notify_common_kb_change(document.kb_id, document.file_id, "graph_build", session=session)


        return {
            "document_id": document_id,
            "status": "failed" if extraction_failed else "extracted",
            "candidate_chunks": len(chunks),
            "failed_chunks": extraction_failed,
            **totals,
        }


async def _extract_task_cancelled(document_id: str, celery_task_id: str | None) -> bool:
    """图谱抽取任务是否已被删除/标记失败（管理员删除执行中任务时立即中止，避免长期占用 worker）。"""
    async with async_session() as session:
        row = (
            await session.execute(
                select(DocumentProcessTask)
                .where(
                    DocumentProcessTask.document_id == document_id,
                    DocumentProcessTask.step == STEP_GRAPH_EXTRACT,
                    DocumentProcessTask.celery_task_id == celery_task_id,
                )
                .order_by(DocumentProcessTask.id.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        return row is None or row.status not in {"running", "queued"}


async def _parse_task_cancelled(document_id: str, celery_task_id: str | None) -> bool:
    """解析任务是否已在数据库中被删除或标记为失败（管理员删除/兜底回收）。

    OCR 轮询期间周期性调用：一旦任务行不再是 running/queued，立即中止轮询，
    避免 worker 被已取消的任务一直占用（显存不足、任务被删等场景）。
    """
    async with async_session() as session:
        row = (
            await session.execute(
                select(DocumentProcessTask)
                .where(
                    DocumentProcessTask.document_id == document_id,
                    DocumentProcessTask.step == STEP_PARSE,
                    DocumentProcessTask.celery_task_id == celery_task_id,
                )
                .order_by(DocumentProcessTask.id.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        return row is None or row.status not in {"running", "queued"}


async def _remember_mineru_task(document_id: str, celery_task_id: str | None, mineru_task_id: str) -> None:
    """把 MinerU 的 task_id 记录到 DocumentProcessTask（dispatch_kwargs），便于删除任务时真正取消解析。"""
    async with async_session() as session:
        row = (
            await session.execute(
                select(DocumentProcessTask)
                .where(
                    DocumentProcessTask.document_id == document_id,
                    DocumentProcessTask.step == STEP_PARSE,
                    DocumentProcessTask.celery_task_id == celery_task_id,
                )
                .order_by(DocumentProcessTask.id.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        if row is not None:
            kwargs = dict(row.dispatch_kwargs or {})
            kwargs["mineru_task_id"] = mineru_task_id
            row.dispatch_kwargs = kwargs
            await session.commit()


@celery_app.task(name="tasks.parse_document", bind=True, max_retries=3)
def parse_document(self, document_id: str, file_path: str, mode: str = "ocr", backend: str = "pipeline"):
    """调用 MinerU 解析文献，产物写入 MinIO 并维护文档状态。

    file_path 兼容本地开发路径和 minio:// 地址；backend 为上传时选择的 OCR 引擎，
    任务失败按 Celery 策略重试，重复解析覆盖 parsed/{document_id} 下的同名产物。
    OCR/text 输出后会同步提取多级标题并把标题层级内嵌到 fixed Markdown；
    该步骤完成后才置为 parsed。解析过程不投递元数据、清洗或分块任务。
    """
    celery_task_id = getattr(self.request, "id", None)
    client = MineruClient(base_url=settings.mineru_api_url)
    local_input: Path | None = None
    backend = normalize_ocr_backend(backend)

    try:
        if file_path.startswith("minio://"):
            local_input = _run_async(_materialize_minio_input(file_path))
            mineru_input: str | Path = local_input
        else:
            mineru_input = file_path
        _run_async(_mark_parse_running(document_id, celery_task_id))


        input_suffix = Path(str(mineru_input)).suffix.lower()



        if input_suffix in {".docx", ".pptx", ".xlsx"}:
            mode = "auto"

        if input_suffix in {".txt", ".md"}:
            text = Path(str(mineru_input)).read_bytes().decode("utf-8", errors="replace").lstrip("\ufeff")
            stored = _run_async(_store_text_outputs(document_id, text))
            heading_result = _run_async(
                _embed_parse_headings(
                    document_id,
                    stored["raw_markdown_url"],
                    celery_task_id=celery_task_id,
                )
            )
            _run_async(
                _mark_parse_success(
                    document_id,
                    stored["fixed_markdown_url"],
                    stored["raw_markdown_url"],
                    heading_result["fixed_markdown_url"],
                    0,
                    celery_task_id,
                    heading_result["heading_schema_path"],
                )
            )
            return {
                "document_id": document_id,
                "task_id": None,
                "status": "parsed",
                "celery_task_id": celery_task_id,
                "raw_markdown_url": stored["raw_markdown_url"],
                "fixed_markdown_url": heading_result["fixed_markdown_url"],
                "heading_schema_path": heading_result["heading_schema_path"],
                "heading_count": heading_result["heading_count"],
                "matched_heading_count": heading_result["matched_heading_count"],
                "image_count": 0,
                "parse_mode": "text",
            }

        result = _run_async(
            client.submit_and_wait(
                file_path=mineru_input,
                document_id=document_id,
                mode=mode,
                backend=backend,
                language="ch",
                cancel_check=lambda: _parse_task_cancelled(document_id, celery_task_id),
                on_submit=lambda task_id: _remember_mineru_task(document_id, celery_task_id, task_id),


                on_poll=lambda: _touch_process_task_heartbeat(document_id, STEP_PARSE, celery_task_id),
                max_wait=settings.mineru_ocr_max_wait_seconds,
            )
        )
        if result["status"] == "failed":
            raise RuntimeError(f"MinerU 解析失败: {result.get('error')}")


        _run_async(_touch_process_task_heartbeat(document_id, STEP_PARSE, celery_task_id))
        stored = _run_async(_store_parse_outputs(document_id, result.get("result") or {}, client))
        heading_result = _run_async(
            _embed_parse_headings(
                document_id,
                stored["raw_markdown_url"],
                celery_task_id=celery_task_id,
            )
        )
        _run_async(
            _mark_parse_success(
                document_id,
                stored["fixed_markdown_url"],
                stored["raw_markdown_url"],
                heading_result["fixed_markdown_url"],
                stored["image_count"],
                celery_task_id,
                heading_result["heading_schema_path"],
                backend=backend,
            )
        )
        return {
            "document_id": document_id,
            "task_id": result["task_id"],
            "status": "parsed",
            "celery_task_id": celery_task_id,
                "raw_markdown_url": stored["raw_markdown_url"],
                "fixed_markdown_url": heading_result["fixed_markdown_url"],
                "heading_schema_path": heading_result["heading_schema_path"],
                "heading_count": heading_result["heading_count"],
                "matched_heading_count": heading_result["matched_heading_count"],
                "image_count": stored["image_count"],
        }

    except TaskCancelledError as exc:

        _run_async(_mark_parse_failed(document_id, str(exc), celery_task_id, requeue=False))
        raise
    except Exception as exc:




        if self.request.retries >= self.max_retries:
            _run_async(_mark_parse_failed(document_id, str(exc), celery_task_id))
            raise
        raise self.retry(exc=exc, countdown=30) from exc
    finally:
        if local_input is not None:
            local_input.unlink(missing_ok=True)


@celery_app.task(name="tasks.extract_headings", bind=True, max_retries=3)
def extract_headings(self, document_id: str):
    """手动生成 heading schema；不自动投递后续任务。"""
    celery_task_id = getattr(self.request, "id", None)
    try:
        result = _run_async(_extract_headings_from_storage(document_id, celery_task_id))
        return result
    except ValueError as exc:
        _run_async(_record_pipeline_failure(document_id, STEP_EXTRACT_HEADINGS, str(exc), celery_task_id))
        raise
    except Exception as exc:
        _run_async(_record_pipeline_failure(document_id, STEP_EXTRACT_HEADINGS, str(exc), celery_task_id))
        raise self.retry(exc=exc, countdown=30)


@celery_app.task(name="tasks.quality_check", bind=True, max_retries=3)
def quality_check(self, document_id: str):
    """手动生成文档质检报告和页面记录；不自动投递后续任务。"""
    celery_task_id = getattr(self.request, "id", None)
    try:
        result = _run_async(_quality_check_from_storage(document_id, celery_task_id))
        return result
    except ValueError as exc:
        _run_async(_record_pipeline_failure(document_id, STEP_QUALITY_CHECK, str(exc), celery_task_id))
        raise
    except Exception as exc:
        _run_async(_record_pipeline_failure(document_id, STEP_QUALITY_CHECK, str(exc), celery_task_id))
        raise self.retry(exc=exc, countdown=30)


@celery_app.task(name="tasks.fix_headings", bind=True, max_retries=3)
def fix_headings(self, document_id: str):
    """手动按 heading schema 重写 Markdown 标题；不自动投递后续任务。"""
    celery_task_id = getattr(self.request, "id", None)
    try:
        result = _run_async(_fix_headings_from_storage(document_id, celery_task_id))
        return result
    except ValueError as exc:
        _run_async(_record_pipeline_failure(document_id, STEP_FIX_HEADINGS, str(exc), celery_task_id))
        raise
    except Exception as exc:
        _run_async(_record_pipeline_failure(document_id, STEP_FIX_HEADINGS, str(exc), celery_task_id))
        raise self.retry(exc=exc, countdown=30)


@celery_app.task(name="tasks.clean_markdown", bind=True, max_retries=3)
def clean_markdown(self, document_id: str):
    """手动清洗 Markdown 并落库表格、图片和最终版本；不自动分块。"""
    celery_task_id = getattr(self.request, "id", None)
    try:
        result = _run_async(_clean_markdown_from_storage(document_id, celery_task_id))
        return result
    except ValueError as exc:
        _run_async(_record_pipeline_failure(document_id, STEP_CLEAN_MARKDOWN, str(exc), celery_task_id))
        raise
    except Exception as exc:
        _run_async(_record_pipeline_failure(document_id, STEP_CLEAN_MARKDOWN, str(exc), celery_task_id))
        raise self.retry(exc=exc, countdown=30)


@celery_app.task(name="tasks.chunk_document", bind=True, max_retries=3)
def chunk_document(self, document_id: str, override_params: dict[str, Any] | None = None):
    """兼容历史队列的分块任务；新调度入口只允许入库流程触发分块。"""
    celery_task_id = getattr(self.request, "id", None)
    try:
        result = _run_async(_chunk_document_from_storage(document_id, celery_task_id, override_params))
        return result
    except ValueError as exc:
        _run_async(_record_chunk_failure(document_id, str(exc), celery_task_id))
        raise
    except Exception as exc:
        _run_async(_record_chunk_failure(document_id, str(exc), celery_task_id))
        raise self.retry(exc=exc, countdown=30)


@celery_app.task(name="tasks.build_document_index", bind=True, max_retries=3)
def build_document_index(self, document_id: str):
    """发布已审核 chunk 的索引状态，外部 Qdrant/ES 写入在后续投影服务中幂等补齐。"""
    celery_task_id = getattr(self.request, "id", None)
    try:
        return _run_async(_build_document_index(document_id, celery_task_id))
    except ValueError as exc:
        _run_async(_record_failed_step(document_id, STEP_INDEX, str(exc), celery_task_id))
        raise
    except Exception as exc:
        _run_async(_record_failed_step(document_id, STEP_INDEX, str(exc), celery_task_id))
        raise self.retry(exc=exc, countdown=30)


@celery_app.task(name="tasks.ingest_document", bind=True, max_retries=3)
def ingest_document(self, document_id: str, override_params: dict[str, Any] | None = None):
    """按当前修复版 Markdown 幂等重建 chunk，并立即发布 RAG 索引。"""
    celery_task_id = getattr(self.request, "id", None)
    try:
        return _run_async(_ingest_document_from_storage(document_id, celery_task_id, override_params))
    except ValueError as exc:
        _run_async(_record_ingest_failure(document_id, str(exc), celery_task_id))
        raise
    except Exception as exc:
        _run_async(_record_ingest_failure(document_id, str(exc), celery_task_id))
        raise self.retry(exc=exc, countdown=30)




async def _propagate_common_kb_file_change(
    source_kb_id: str,
    source_file_id: str,
    event: str,
) -> dict[str, Any]:
    """同步常用知识库源文件变化到所有引用库（最终一致性）。"""
    async with async_session() as session:
        service = CommonKnowledgeBaseService(session)
        affected = await service.sync_imports_for_source_change(source_kb_id, source_file_id, event)
        return {
            "source_kb_id": source_kb_id,
            "source_file_id": source_file_id,
            "event": event,
            "affected": affected,
        }


@celery_app.task(name="tasks.propagate_common_kb_file_change", bind=True, max_retries=3)
def propagate_common_kb_file_change(self, source_kb_id: str, source_file_id: str, event: str):
    """常用知识库源文件状态变化后，异步同步所有引用库（允许失败重试，保持最终一致性）。"""
    try:
        return _run_async(_propagate_common_kb_file_change(source_kb_id, source_file_id, event))
    except Exception as exc:
        logger.exception("常用知识库文件状态同步失败 kb=%s file=%s event=%s", source_kb_id, source_file_id, event)
        raise self.retry(exc=exc, countdown=30)


async def _reconcile_common_kb_imports_from_storage() -> dict[str, Any]:
    """兜底重试待同步/失败的常用知识库引用，保证事件丢失后仍能最终一致。"""
    async with async_session() as session:
        service = CommonKnowledgeBaseService(session)
        folders_repaired = await service.repair_shared_import_folders()
        import_rows = (
            await session.execute(
                select(
                    KnowledgeFileImport.source_kb_id,
                    KnowledgeFileImport.source_file_id,
                )
                .where(KnowledgeFileImport.sync_status.in_(["pending", "failed"]))
                .order_by(KnowledgeFileImport.last_synced_at.asc().nulls_first(), KnowledgeFileImport.id.asc())
                .limit(500)
            )
        ).all()
        sources = list(dict.fromkeys(import_rows))[:100]
        affected = 0
        for source_kb_id, source_file_id in sources:
            source_exists = (
                await session.execute(
                    select(KnowledgeFile.id).where(
                        KnowledgeFile.kb_id == source_kb_id,
                        KnowledgeFile.file_id == source_file_id,
                    )
                )
            ).first()
            affected += await service.sync_imports_for_source_change(
                source_kb_id,
                source_file_id,
                "index" if source_exists else "delete",
            )
        return {"sources": len(sources), "affected": affected, "folders_repaired": folders_repaired}


@celery_app.task(name="tasks.reconcile_common_kb_imports", queue="light")
def reconcile_common_kb_imports():
    """周期性兜底：重试常用知识库引用的待同步与失败投影。"""
    return _run_async(_reconcile_common_kb_imports_from_storage())

@celery_app.task(name="tasks.reconcile_stuck_documents", queue="light")
def reconcile_stuck_documents():
    """兜底：把长期卡住的解析/入库/上传任务标记为失败（由 beat 定期调度）。"""
    return _run_async(_reconcile_stuck_documents_from_storage())


@celery_app.task(name="tasks.cleanup_orphan_upload_objects", queue="light")
def cleanup_orphan_upload_objects():
    """兜底：清理未完成上传遗留的 MinIO 对象（由 beat 定期调度）。"""
    return _run_async(_cleanup_orphan_upload_objects_from_storage())


@celery_app.task(name="tasks.build_image_index")
def build_image_index(image_id: str):
    """图片索引依赖 images 表落地；当前阶段返回受控跳过状态。"""
    return {"image_id": image_id, "status": "skipped", "reason": "images 表与图片索引投影尚未接入"}


@celery_app.task(name="tasks.extract_entities", bind=True, max_retries=3)
def extract_entities(self, document_id: str):
    """为已审核且启用 kg 的 chunk 创建图谱抽取批次状态。"""
    celery_task_id = getattr(self.request, "id", None)
    try:
        return _run_async(_extract_entities(document_id, celery_task_id))
    except ValueError:

        raise
    except Exception as exc:
        raise self.retry(exc=exc, countdown=30)











QUEUE_DISPATCH_STEP_NAMES = {
    STEP_PARSE: "tasks.parse_document",
    STEP_INDEX: "tasks.ingest_document",
    STEP_CHUNK_DOCUMENT: "tasks.ingest_document",
    STEP_GRAPH_EXTRACT: "tasks.extract_entities",
    STEP_GRAPH_VECTOR_INDEX: "tasks.graph_vector_index",
    STEP_EXTRACT_HEADINGS: "tasks.extract_headings",
    STEP_QUALITY_CHECK: "tasks.quality_check",
    STEP_FIX_HEADINGS: "tasks.fix_headings",
    STEP_CLEAN_MARKDOWN: "tasks.clean_markdown",
    STEP_ANNOTATE_DOCUMENT_METADATA: "tasks.annotate_document_metadata",
    STEP_ANNOTATE_CHUNKS: "tasks.annotate_chunks",
}


async def _rebuild_dispatch_kwargs(session, task_row: DocumentProcessTask) -> dict[str, Any]:
    """重建重新投递所需的参数；优先使用落库的 dispatch_kwargs，兼容历史排队任务。"""
    kwargs = dict(task_row.dispatch_kwargs or {})

    kwargs.pop("graph_build_total", None)

    kwargs.pop("mineru_task_id", None)
    if kwargs:
        return kwargs
    document = await _get_document(session, task_row.document_id)
    if task_row.step == STEP_PARSE:
        knowledge_file = await _get_file(session, document.file_id)
        file_path = (knowledge_file.minio_url or knowledge_file.path) if knowledge_file else None
        return {
            "document_id": document.document_id,
            "file_path": file_path or "",
            "mode": "ocr",
            "backend": document.ocr_engine or "pipeline",
        }
    if task_row.step == STEP_INDEX:
        knowledge_file = await _get_file(session, document.file_id)
        return {
            "document_id": document.document_id,
            "override_params": (knowledge_file.processing_params if knowledge_file else None) or None,
        }
    return {"document_id": document.document_id}


async def _task_message_queued(celery_task_id: str) -> bool:
    """检查 broker 队列中是否仍存在该任务的消息（含 worker 崩溃后待重投递的消息）。"""
    from app.tasks.broker_utils import task_message_queued as _check_broker

    return _check_broker(celery_task_id)


async def _dispatch_next_queued_task() -> dict[str, Any]:
    """串行队列调度：没有运行中任务时，把队首排队任务投递到 Celery。

    调度范围覆盖两类 GPU 重任务（共用同一个 pipeline worker，显存串行）：
    - DocumentProcessTask queued 行（解析/入库/图谱等文档管线步骤）；
    - EvaluationRun queued 行（评估运行，经调度循环统一排序投递，
      避免直投消息在 worker 空闲瞬间"插队"抢占管线任务）。
    两类候选按创建时间取更早者投递；任一类有 running 任务则整线暂停。
    """
    async with async_session() as session:
        doc_running = int(
            (
                await session.execute(
                    select(func.count())
                    .select_from(DocumentProcessTask)
                    .where(DocumentProcessTask.status == "running")
                )
            ).scalar_one()
        )
        eval_running = int(
            (
                await session.execute(
                    select(func.count())
                    .select_from(EvaluationRun)
                    .where(EvaluationRun.status == "running")
                )
            ).scalar_one()
        )
        running = doc_running + eval_running
        if running > 0:
            return {"dispatched": False, "reason": "running", "running": running}
        task_row = (
            await session.execute(
                select(DocumentProcessTask)
                .where(DocumentProcessTask.status == "queued")
                .order_by(DocumentProcessTask.sort_order.asc(), DocumentProcessTask.id.asc())
                .limit(1)
            )
        ).scalar_one_or_none()
        eval_row = (
            await session.execute(
                select(EvaluationRun)
                .where(EvaluationRun.status == "queued")
                .order_by(EvaluationRun.created_at.asc(), EvaluationRun.id.asc())
                .limit(1)
            )
        ).scalar_one_or_none()
        if task_row is None and eval_row is None:
            return {"dispatched": False, "reason": "empty"}

        def _created_at_utc(value: datetime | None) -> datetime:
            if value is None:
                return datetime.max.replace(tzinfo=UTC)
            if value.tzinfo is None:
                return value.replace(tzinfo=UTC)
            return value

        if eval_row is not None and (
            task_row is None
            or _created_at_utc(eval_row.created_at) < _created_at_utc(task_row.created_at)
        ):
            return await _dispatch_evaluation_run(session, eval_row)

        doc_exists = (
            await session.execute(
                select(Document.document_id).where(Document.document_id == task_row.document_id)
            )
        ).scalar_one_or_none()
        if doc_exists is None:
            task_row.status = "failed"
            task_row.error_message = "文档已删除或归档，无法继续处理，任务已由兜底策略判定为失败"
            task_row.finished_at = datetime.now(UTC)
            await session.commit()
            return {"dispatched": False, "reason": "document_missing", "task_id": task_row.task_id}
        if gpu_gate_blocked(task_row.step):

            return {"dispatched": False, "reason": "gpu_busy", "task_id": task_row.task_id}
        task_name = QUEUE_DISPATCH_STEP_NAMES.get(task_row.step)
        if task_name is None:
            return {"dispatched": False, "reason": f"unsupported step: {task_row.step}"}
        task = celery_app.tasks.get(task_name)
        if task is None:
            return {"dispatched": False, "reason": f"task not registered: {task_name}"}
        kwargs = await _rebuild_dispatch_kwargs(session, task_row)

        if task_row.celery_task_id and await _task_message_queued(task_row.celery_task_id):
            return {"dispatched": False, "reason": "already_queued", "task_id": task_row.task_id}

        if task_row.celery_task_id:
            task.apply_async(kwargs=kwargs, task_id=task_row.celery_task_id)
        else:
            task.apply_async(kwargs=kwargs)
        return {
            "dispatched": True,
            "task_id": task_row.task_id,
            "step": task_row.step,
            "celery_task_id": task_row.celery_task_id,
        }


async def _dispatch_evaluation_run(session: Any, run: EvaluationRun) -> dict[str, Any]:
    """投递队首评估运行：复用预冻结的 celery_task_id，投递成功后标记 dispatched_at。

    dispatched_at 是 reconcile 区分「排队等调度器（不投递，合法等待）」与
    「已投递但消息丢失（超过阈值判定失败）」的依据。
    """
    task = celery_app.tasks.get("tasks.run_evaluation")
    if task is None:
        return {"dispatched": False, "reason": "task not registered: tasks.run_evaluation"}

    if run.celery_task_id and await _task_message_queued(run.celery_task_id):
        return {"dispatched": False, "reason": "already_queued", "run_id": run.run_id}
    if run.celery_task_id:
        task.apply_async(kwargs={"run_id": run.run_id}, task_id=run.celery_task_id)
    else:
        sent = task.apply_async(kwargs={"run_id": run.run_id})
        run.celery_task_id = getattr(sent, "id", None)
    run.dispatched_at = datetime.now(UTC)
    await session.commit()
    return {
        "dispatched": True,
        "run_id": run.run_id,
        "step": "run_evaluation",
        "celery_task_id": run.celery_task_id,
    }


@celery_app.task(name="tasks.dispatch_queued_tasks", queue="light")
def dispatch_queued_tasks():
    """串行队列调度兜底：把无运行任务时的队首排队任务投递出去。

    常规调度由后端进程的后台循环（app/main.py _queue_dispatch_loop）负责；
    本任务保留为手动/应急触发入口，可经 beat 或 celery call 手工调用。
    """
    return _run_async(_dispatch_next_queued_task())
