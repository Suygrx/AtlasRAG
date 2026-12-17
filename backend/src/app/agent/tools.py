"""Agentic RAG 工具层。

七个原子认知动作：列知识库、检索文献、翻原文、文内定位、
搜文件、查图谱、搜图片。工具内部统一做权限二次收敛。
"""

from __future__ import (
    annotations,
)

import asyncio
import json
import logging
import re
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from langchain.tools import (
    tool,
)
from qdrant_client.http.models import (
    FieldCondition,
    Filter,
    MatchValue,
)
from sqlalchemy import (
    func,
    or_,
    select,
)
from sqlalchemy.orm import aliased

from app.agent.context import AgentContext
from app.db.postgres import async_session
from app.db.qdrant import get_qdrant
from app.models.knowledge import (
    Document,
    KnowledgeBase,
    KnowledgeChunk,
    KnowledgeFile,
    KnowledgeFileImport,
)
from app.prompts.fencing import (
    sanitize_untrusted_text,
)
from app.schemas.search import SearchRequest
from app.services.embedding_service import (
    EmbeddingService,
)
from app.services.graph_retrieval_service import (
    GraphRetrievalService,
)
from app.services.indexing_service import (
    IMAGE_EMBEDDINGS_COLLECTION,
)
from app.services.minio_client import (
    ObjectStorageError,
    object_storage,
)
from app.services.retrieval_service import (
    RetrievalService,
)

MAX_TOOL_RESULT_CHARS = 30000

logger = logging.getLogger(__name__)









def _shrink_result_for_limit(payload: Any, limit: int) -> tuple[Any, bool]:
    """把超限 payload 收缩到 limit 以内，且保证仍是可序列化为合法 JSON 的结构。

    策略（按破坏性从低到高）：
    1. 对 dict 中最长的 list 字段从尾部丢条目——检索结果按分数有序，尾部条目信息价值最低；
    2. 列表只剩一条仍超限时，裁剪条目内的超长字符串值（保头 2000 字符）；
    3. 非列表的超长字符串字段同样裁剪。
    """
    changed = False
    shrunk = payload


    while isinstance(shrunk, dict) and len(json.dumps(shrunk, ensure_ascii=False, default=str)) > limit:
        list_items = [
            (key, value) for key, value in shrunk.items() if isinstance(value, list) and value
        ]
        if not list_items:
            break
        longest_key, longest_value = max(
            list_items, key=lambda kv: len(json.dumps(kv[1], ensure_ascii=False, default=str))
        )
        candidate = list(longest_value)
        if len(candidate) > 1:
            candidate.pop()
        else:
            candidate = [_clip_strings_in_node(candidate[0])]
        shrunk = {**shrunk, longest_key: candidate}
        changed = True


    if isinstance(shrunk, dict) and len(json.dumps(shrunk, ensure_ascii=False, default=str)) > limit:
        shrunk = {key: _clip_strings_in_node(value) for key, value in shrunk.items()}
        changed = True
    return shrunk, changed


def _clip_strings_in_node(node: Any, max_len: int = 2000) -> Any:
    if isinstance(node, str) and len(node) > max_len:
        return node[:max_len] + "…[已裁剪]"
    if isinstance(node, list):
        return [_clip_strings_in_node(item, max_len) for item in node]
    if isinstance(node, dict):
        return {key: _clip_strings_in_node(value, max_len) for key, value in node.items()}
    return node


def _sanitize_strings_in_node(node: Any) -> Any:
    """对 payload 内每个字符串值做 sanitize_untrusted_text，再交给序列化。

    为什么必须在序列化**之前**清洗（2026-09-23 生产实证）：旧路径把整个 JSON 文本
    一起 sanitize，`<unverified ...>` / `</unverified ...>` 的 `[^>]*` 会从分块
    原文里的残留标签一路吞到下一个 `>`——中途越过 JSON 的引号/花括号/数组结构，
    整段 JSON 被撕坏 → 编排层 `_extract_json_object` 解析失败 → payload={}，
    **citations / 命中数 / 可信 ID 一起静默丢失**（fail-open 拿到空清单，正文 [N]
    全部退化为不可点击的灰色文本）。值级清洗后，序列化产物里根本不含 fence 标签，
    文本级 sanitize 退化为兜底 no-op，JSON 结构不可能再被清洗破坏。
    """
    if isinstance(node, str):
        return sanitize_untrusted_text(node)
    if isinstance(node, list):
        return [_sanitize_strings_in_node(item) for item in node]
    if isinstance(node, dict):
        return {key: _sanitize_strings_in_node(value) for key, value in node.items()}
    return node







def _clip_result(payload: dict[str, Any] | list[Any]) -> str:
    """序列化工具结果，超长时结构感知收缩（保持 JSON 合法）并提示模型分段读取。

    出口统一做 taint 清洗：文档原文中可伪造消息边界的标记（ChatML/
    角色伪标记/定界标签）在进入 LLM 上下文前剥除，作为 L0 通道隔离
    的单一清洗点覆盖全部工具输出。

    清洗顺序（2026-09-23 定案）：**先值级清洗、再序列化**。旧路径序列化后对
    整段 JSON 文本做清洗，`<unverified ...>` fence 正则的 `[^>]*` 会从分块
    原文残留标签吞到下一个 `>`，越过 JSON 结构导致整段 JSON 撕裂 → 编排层
    解析失败 → payload={} → citations/命中数/可信 ID 静默全丢（生产 09-23
    实证：正文 [N] 全部退化为灰色不可点）。值级清洗后序列化产物不含 fence
    标签，文本级 sanitize 退化为兜底 no-op。
    """
    sanitized = _sanitize_strings_in_node(payload)
    text = json.dumps(sanitized, ensure_ascii=False, default=str)
    if len(text) <= MAX_TOOL_RESULT_CHARS:
        return sanitize_untrusted_text(text)


    shrunk, _changed = _shrink_result_for_limit(sanitized, MAX_TOOL_RESULT_CHARS)
    if isinstance(shrunk, dict):
        shrunk = {
            **shrunk,
            "clipped": True,
            "clip_note": "结果超长已截断裁剪（结构保持合法），完整原文请用 open_document 分段读取",
        }
    text = json.dumps(shrunk, ensure_ascii=False, default=str)
    if len(text) > MAX_TOOL_RESULT_CHARS:
        logger.warning("Tool result still over limit after shrink: %d chars, hard-truncating", len(text))
        return (
            sanitize_untrusted_text(text[:MAX_TOOL_RESULT_CHARS])
            + "\n[结果已截断，请用 open_document 分段读取]"
        )
    logger.info(
        "Tool result clipped structurally: %.0fk -> %.0fk chars",
        len(json.dumps(payload, ensure_ascii=False, default=str)) / 1000,
        len(text) / 1000,
    )
    return sanitize_untrusted_text(text)


async def _accessible_document(db, context: AgentContext, document_id: str):
    """按 document_id 查询当前角色可访问的文档，返回 (document, file) 或 None。

    共享式引用检索会返回源库 document_id。除直接可见库外，也允许用户打开
    “当前可见目标库已引用”的源文档，但必须同时满足源/目标两侧审核与权限约束。
    """
    direct_stmt = (
        select(Document, KnowledgeFile)
        .join(KnowledgeFile, Document.file_id == KnowledgeFile.file_id)
        .where(
            Document.document_id == document_id,
            Document.review_status == "approved",
            Document.permission_level.in_(context.permission_levels),
            Document.kb_id.in_(context.visible_kb_ids),
        )
    )
    row = (await db.execute(direct_stmt)).first()
    if row is not None:
        return row[0], row[1]

    target_document = aliased(Document)
    target_file = aliased(KnowledgeFile)
    shared_stmt = (
        select(Document, KnowledgeFile)
        .join(KnowledgeFile, Document.file_id == KnowledgeFile.file_id)
        .join(KnowledgeFileImport, KnowledgeFileImport.source_document_id == Document.document_id)
        .join(target_document, target_document.document_id == KnowledgeFileImport.target_document_id)
        .join(
            target_file,
            (target_file.file_id == KnowledgeFileImport.target_file_id)
            & (target_file.kb_id == KnowledgeFileImport.target_kb_id),
        )
        .where(
            Document.document_id == document_id,
            Document.review_status == "approved",
            Document.permission_level.in_(context.permission_levels),
            KnowledgeFileImport.target_kb_id.in_(context.visible_kb_ids),
            target_file.is_shared_ref.is_(True),
            target_document.review_status == "approved",
            target_document.permission_level.in_(context.permission_levels),
        )
    )
    row = (await db.execute(shared_stmt)).first()
    return (row[0], row[1]) if row else (None, None)


async def _read_document_lines(document: Document) -> list[str]:
    """从 MinIO 读取文档修复版 Markdown 并按行切分。"""
    if not document.fixed_markdown_path:
        raise ValueError("该文档缺少 Markdown 解析产物，无法翻阅原文")
    raw = await object_storage.get_object(document.fixed_markdown_path)
    return raw.decode("utf-8", errors="replace").splitlines()


def _window_text(lines: list[str], start_line: int, end_line: int) -> str:
    return "\n".join(f"{idx:>6} | {line}" for idx, line in enumerate(lines, start=1) if start_line <= idx <= end_line)







async def _list_kbs(context: AgentContext) -> dict[str, Any]:
    async with async_session() as db:
        document_count = (
            select(func.count())
            .where(
                Document.kb_id == KnowledgeBase.kb_id,
                Document.review_status == "approved",
                Document.permission_level.in_(context.permission_levels),
            )
            .scalar_subquery()
        )
        own_chunk_count = (
            select(func.count())
            .where(
                KnowledgeChunk.kb_id == KnowledgeBase.kb_id,
                KnowledgeChunk.review_status == "approved",
                KnowledgeChunk.rag_enabled.is_(True),
                KnowledgeChunk.archived.is_(False),
                KnowledgeChunk.permission_level.in_(context.permission_levels),
            )
            .scalar_subquery()
        )
        target_document = aliased(Document)
        shared_chunk_count = (
            select(func.count())
            .select_from(KnowledgeChunk)
            .join(KnowledgeFileImport, KnowledgeChunk.document_id == KnowledgeFileImport.source_document_id)
            .join(
                KnowledgeFile,
                (KnowledgeFile.file_id == KnowledgeFileImport.target_file_id)
                & (KnowledgeFile.kb_id == KnowledgeFileImport.target_kb_id),
            )
            .join(target_document, target_document.document_id == KnowledgeFileImport.target_document_id)
            .where(
                KnowledgeFileImport.target_kb_id == KnowledgeBase.kb_id,
                KnowledgeFile.is_shared_ref.is_(True),
                KnowledgeChunk.review_status == "approved",
                KnowledgeChunk.rag_enabled.is_(True),
                KnowledgeChunk.archived.is_(False),
                KnowledgeChunk.permission_level.in_(context.permission_levels),
                target_document.review_status == "approved",
                target_document.permission_level.in_(context.permission_levels),
            )
            .scalar_subquery()
        )
        shared_file_count = (
            select(func.count())
            .select_from(KnowledgeFileImport)
            .join(
                KnowledgeFile,
                (KnowledgeFile.file_id == KnowledgeFileImport.target_file_id)
                & (KnowledgeFile.kb_id == KnowledgeFileImport.target_kb_id),
            )
            .join(target_document, target_document.document_id == KnowledgeFileImport.target_document_id)
            .where(
                KnowledgeFileImport.target_kb_id == KnowledgeBase.kb_id,
                KnowledgeFile.is_shared_ref.is_(True),
                target_document.review_status == "approved",
                target_document.permission_level.in_(context.permission_levels),
            )
            .scalar_subquery()
        )
        rows = (
            (
                await db.execute(
                    select(
                        KnowledgeBase.kb_id,
                        KnowledgeBase.name,
                        KnowledgeBase.description,
                        document_count.label("document_count"),
                        (func.coalesce(own_chunk_count, 0) + func.coalesce(shared_chunk_count, 0)).label("chunk_count"),
                        shared_file_count.label("shared_file_count"),
                    )
                    .where(KnowledgeBase.kb_id.in_(context.visible_kb_ids))
                    .where(document_count > 0)
                    .order_by(KnowledgeBase.kb_id)
                )
            )
            .all()
        )
    return {
        "kbs": [
            {
                "kb_id": kb_id,
                "name": name,
                "description": description,
                "document_count": doc_count,
                "chunk_count": chunk_count,
                "shared_file_count": shared_file_count,
            }
            for kb_id, name, description, doc_count, chunk_count, shared_file_count in rows
        ]
    }






_ENGINE_USE_GRAPH: ContextVar[bool | None] = ContextVar("atlasrag_engine_use_graph", default=None)


def resolve_use_graph(context: AgentContext) -> bool:
    """调用级覆盖（子查询级判定）优先；无覆盖时回落请求级判定（context.use_graph）。

    两级都是引擎决策（分类器/规划器判定 → 工作流代码注入），模型不可见、不可改写。
    """
    override = _ENGINE_USE_GRAPH.get()
    return bool(context.use_graph) if override is None else bool(override)


@contextmanager
def engine_use_graph_override(value: bool | None):
    """供 chain._invoke_search_tool 在子查询/补检粒度注入引擎判定；None 表示取消覆盖。

    set/reset 必须在同一协程内配对（token 机制保证）；gather 并发下各任务上下文
    独立，覆盖不会串扰到并行执行的其他检索调用。
    """
    token = _ENGINE_USE_GRAPH.set(None if value is None else bool(value))
    try:
        yield
    finally:
        _ENGINE_USE_GRAPH.reset(token)


async def _search_documents(
    context: AgentContext,
    query: str,
    kb_id: str | None,
    material_type: str | None,
    year_from: int | None,
    year_to: int | None,
    mode: str,
    use_graph: bool,
    fusion_strategy: str,
    rerank_top_k: int,
    top_k: int,
) -> dict[str, Any]:
    if kb_id and kb_id not in context.visible_kb_ids:
        return {"error": f"知识库 {kb_id} 不存在或当前角色无权访问", "results": [], "citations": []}
    request = SearchRequest(
        query=query,
        kb_id=kb_id,
        material_type=material_type,
        year_from=year_from,
        year_to=year_to,
        mode=mode,
        final_top_k=max(1, min(top_k, 20)),
        use_graph_retrieval=use_graph,
        fusion_strategy=fusion_strategy,
        rerank_top_k=max(5, min(rerank_top_k, 100)),
    )
    async with async_session() as db:
        response = await RetrievalService(db).search(request, context.user_payload)
    results = []
    for item in response.get("results", []):
        meta = item.get("metadata") or {}
        results.append(
            {
                "chunk_id": item.get("chunk_id"),
                "document_id": item.get("document_id"),
                "kb_id": item.get("kb_id"),
                "title": meta.get("title"),
                "page_start": meta.get("page_start"),
                "page_end": meta.get("page_end"),
                "content": (item.get("content") or "")[:500],
                "triple_statement": item.get("triple_statement"),
                "score": item.get("score"),
                "candidate_type": item.get("candidate_type") or "document_chunk",
                "triple_id": item.get("triple_id"),
                "graph_confidence": item.get("graph_confidence"),
                "claim_type": item.get("claim_type"),
                "trust_level": item.get("trust_level"),
                "claim_type_downgraded": item.get("claim_type_downgraded"),
                "sources": item.get("sources"),
                "corroboration_score": item.get("corroboration_score"),
                "corroborated_by": item.get("corroborated_by"),
                "corroboration_basis": item.get("corroboration_basis"),
                "graph_has_conflict": item.get("graph_has_conflict"),
                "graph_conflict_reason": item.get("graph_conflict_reason"),
                "conflicting_triple_ids": item.get("conflicting_triple_ids"),
                "matched_content": item.get("matched_content"),
            }
        )
    return {
        "results": results,
        "citations": response.get("citations", []),
    }


async def _open_document(
    context: AgentContext,
    document_id: str,
    line: int | None,
    window_size: int,
) -> dict[str, Any]:
    window_size = max(20, min(window_size, 300))
    async with async_session() as db:
        document, file = await _accessible_document(db, context, document_id)
        if document is None:
            return {"error": f"文档 {document_id} 不存在或当前角色无权访问"}
        try:
            lines = await _read_document_lines(document)
        except (ObjectStorageError, ValueError) as exc:
            return {"error": str(exc), "document_id": document_id}
    total = len(lines)
    start = max(1, min(line or 1, total))
    end = min(total, start + window_size - 1)
    content = _window_text(lines, start, end)
    return {
        "document_id": document_id,
        "title": document.title,
        "source_file": file.filename if file else None,
        "start_line": start,
        "end_line": end,
        "total_lines": total,
        "has_more_before": start > 1,
        "has_more_after": end < total,
        "next_line": end + 1 if end < total else None,
        "content": content,
    }


async def _find_in_document(
    context: AgentContext,
    document_id: str,
    patterns: list[str],
    use_regex: bool,
    case_sensitive: bool,
    max_windows: int,
    window_size: int,
    from_line: int,
) -> dict[str, Any]:
    max_windows = max(1, min(max_windows, 10))
    window_size = max(5, min(window_size, 50))
    async with async_session() as db:
        document, _file = await _accessible_document(db, context, document_id)
        if document is None:
            return {"error": f"文档 {document_id} 不存在或当前角色无权访问"}
        try:
            lines = await _read_document_lines(document)
        except (ObjectStorageError, ValueError) as exc:
            return {"error": str(exc), "document_id": document_id}

    flags = 0 if case_sensitive else re.IGNORECASE
    compiled: list[re.Pattern[str] | None] = []
    for pattern in patterns[:10]:
        try:
            compiled.append(re.compile(pattern, flags) if use_regex else re.compile(re.escape(pattern), flags))
        except re.error:
            compiled.append(None)

    windows: list[dict[str, Any]] = []
    total_matches = 0
    next_search_line: int | None = None
    for idx, text in enumerate(lines, start=1):
        if idx < from_line:
            continue
        matched = [pattern for pattern, regex in zip(patterns[:10], compiled) if regex and regex.search(text)]
        if not matched:
            continue
        total_matches += 1
        if len(windows) < max_windows:
            start = max(1, idx - window_size // 2)
            end = min(len(lines), start + window_size - 1)
            if windows and start <= windows[-1]["end_line"]:
                windows[-1]["end_line"] = end
                windows[-1]["matched_patterns"] = list(
                    dict.fromkeys([*windows[-1]["matched_patterns"], *matched])
                )
            else:
                windows.append(
                    {
                        "line": idx,
                        "start_line": start,
                        "end_line": end,
                        "matched_patterns": matched,
                    }
                )
        elif next_search_line is None:
            next_search_line = idx

    for window in windows:
        window["content"] = _window_text(lines, window["start_line"], window["end_line"])
    return {
        "document_id": document_id,
        "total_matches": total_matches,
        "windows": windows,
        "next_search_line": next_search_line,
    }


async def _search_files(
    context: AgentContext,
    query: str | None,
    kb_id: str | None,
    limit: int,
) -> dict[str, Any]:
    limit = max(1, min(limit, 50))
    if kb_id and kb_id not in context.visible_kb_ids:
        return {"error": f"知识库 {kb_id} 不存在或当前角色无权访问", "files": []}
    async with async_session() as db:
        stmt = (
            select(Document, KnowledgeFile)
            .join(KnowledgeFile, Document.file_id == KnowledgeFile.file_id)
            .where(
                Document.review_status == "approved",
                Document.permission_level.in_(context.permission_levels),
                Document.kb_id.in_(context.visible_kb_ids if not kb_id else [kb_id]),
            )
            .order_by(Document.created_at.desc())
            .limit(limit)
        )
        if query:
            like = f"%{query}%"
            stmt = stmt.where(
                or_(
                    Document.title.ilike(like),
                    KnowledgeFile.filename.ilike(like),
                    KnowledgeFile.original_filename.ilike(like),
                )
            )
        rows = (await db.execute(stmt)).all()
    files = [
        {
            "document_id": doc.document_id,
            "title": doc.title,
            "source_file": file.filename,
            "doc_type": doc.doc_type,
            "year": doc.year,
            "page_count": doc.page_count,
        }
        for doc, file in rows
    ]
    return {"total": len(files), "files": files}


async def _graph_query(context: AgentContext, query: str, kb_id: str | None, top_k: int) -> dict[str, Any]:
    top_k = max(1, min(top_k, 10))
    if kb_id and kb_id not in context.visible_kb_ids:
        return {"error": f"知识库 {kb_id} 不存在或当前角色无权访问", "results": []}
    async with async_session() as db:
        service = GraphRetrievalService(db)
        target_kbs = [kb_id] if kb_id and kb_id in context.visible_kb_ids else context.visible_kb_ids
        rows: list[dict[str, Any]] = []
        for target_kb in target_kbs:
            rows.extend(await service.search_items(query, target_kb, context.agent_code, top_k=top_k))
    results = []
    for item in rows[: top_k * 2]:
        item_type = item.get("item_type")
        entry: dict[str, Any] = {
            "item_type": item_type,
            "score": item.get("graph_score"),
        }
        if item_type == "entity":
            entry.update(
                {
                    "entity_id": item.get("id") or item.get("entity_id"),
                    "name": item.get("name"),
                    "type": item.get("entity_type") or item.get("type"),
                    "description": item.get("description"),
                }
            )
        else:
            entry.update(
                {
                    "triple_id": item.get("id") or item.get("triple_id"),
                    "source": item.get("source_name") or item.get("source"),
                    "relation": item.get("relation_name") or item.get("relation"),
                    "target": item.get("target_name") or item.get("target"),
                }
            )
        evidence_doc = item.get("document_id") or item.get("evidence_document_id")
        if evidence_doc:
            entry["evidence"] = {
                "document_id": evidence_doc,
                "chunk_id": item.get("chunk_id") or item.get("evidence_chunk_id"),
                "page_start": item.get("page_start"),
                "page_end": item.get("page_end"),
            }
        results.append(entry)
    return {"results": results}


async def _shared_image_document_ids(visible_kb_ids: list[str]) -> set[str]:
    """共享式引用允许检索源库图版：返回可见库引用的源文档 id 集合。"""
    async with async_session() as db:
        rows = (
            (
                await db.execute(
                    select(KnowledgeFileImport.source_document_id)
                    .join(KnowledgeFile, KnowledgeFile.file_id == KnowledgeFileImport.target_file_id)
                    .where(
                        KnowledgeFileImport.target_kb_id.in_(visible_kb_ids),
                        KnowledgeFile.is_shared_ref.is_(True),
                        KnowledgeFileImport.source_document_id.isnot(None),
                    )
                )
            )
            .scalars()
            .all()
        )
    return {str(row) for row in rows if row}


async def _image_search(context: AgentContext, query: str, limit: int = 5) -> str:
    try:
        vector = await EmbeddingService().embed_query(query)
        permission_filter = Filter(
            should=[
                FieldCondition(key="permission_level", match=MatchValue(value=value))
                for value in sorted(context.permission_levels)
            ]
        )


        response = await asyncio.to_thread(
            get_qdrant().query_points,
            collection_name=IMAGE_EMBEDDINGS_COLLECTION,
            query=vector,
            query_filter=permission_filter,
            limit=max(limit * 4, 20),
            with_payload=True,
        )
    except Exception as exc:
        return f"图片检索失败: {exc}"
    shared_doc_ids = await _shared_image_document_ids(context.visible_kb_ids)
    results = []
    for point in response.points:
        meta = point.payload or {}
        kb_id = meta.get("kb_id")
        document_id = str(meta.get("document_id") or "")

        if kb_id and kb_id not in context.visible_kb_ids and document_id not in shared_doc_ids:
            continue
        if meta.get("permission_level") not in context.permission_levels:
            continue
        results.append(
            {
                "image_name": meta.get("image_name", "未知"),
                "source_document": meta.get("source_document", ""),
                "document_id": meta.get("document_id"),
                "description": meta.get("description", ""),
            }
        )
        if len(results) >= limit:
            break
    return _clip_result({"results": results}) if results else "未找到相关图片。"







TOOL_MATRIX = {
    "visitor": {"list_kbs", "search_documents", "open_document", "graph_query", "image_search"},
    "docent": {"list_kbs", "search_documents", "open_document", "find_in_document", "search_files", "graph_query", "image_search"},
    "researcher": {"list_kbs", "search_documents", "open_document", "find_in_document", "search_files", "graph_query", "image_search"},
    "admin": {"list_kbs", "search_documents", "open_document", "find_in_document", "search_files", "graph_query", "image_search"},
}


def get_agent_tools(
    context: AgentContext,
    user_question: str | None = None,
) -> list[Any]:
    """按角色矩阵构造工具集合，context 与检索预处理信息通过闭包注入。"""
    allowed = TOOL_MATRIX.get(context.agent_code, TOOL_MATRIX["visitor"])
    tools: list[Any] = []

    @tool
    async def list_kbs() -> str:
        """列出当前角色可访问的知识库，返回每个库的基本信息与文档/分块计数。"""
        return _clip_result(await _list_kbs(context))

    @tool
    async def search_documents(
        query: str,
        kb_id: str | None = None,
        material_type: str | None = None,
        year_from: int | None = None,
        year_to: int | None = None,
        mode: str = "hybrid",


        fusion_strategy: str = "cross_encoder",
        rerank_top_k: int = 36,
        top_k: int = 5,
    ) -> str:
        """在知识库中混合检索文献片段。返回 chunk_id / document_id，可用 open_document 继续翻阅原文。

        图谱通道是否参与本次检索由系统按问题类型决定，不由本工具的入参控制。
        """
        result = await _search_documents(
            context,
            query,
            kb_id,
            material_type,
            year_from,
            year_to,
            mode,
            resolve_use_graph(context),
            fusion_strategy,
            rerank_top_k,
            top_k,
        )
        if isinstance(result, dict):
            result["answer_guidance"] = {
                "priority": "final_answer_synthesis",
                "user_question": user_question or query,
                "must": (
                    "检索结果只作证据使用；最终回答第一句必须直接回答 user_question，"
                    "再综合说明关键证据、范围和不确定性。"
                ),
                "must_not": (
                    "不得把结果整理成研究历史、文献目录、逐篇摘要或'以下几个方面'；"
                    "正文不得出现文献标题、作者、页码或 document_id；不得复述长段原文。"
                ),
            }
        return _clip_result(result)

    @tool
    async def open_document(
        document_id: str,
        line: int | None = None,
        window_size: int = 120,
    ) -> str:
        """按行窗口阅读文档原文。document_id 来自 search_documents 或 graph_query 返回。"""
        result = await _open_document(context, document_id, line, window_size)
        return _clip_result(result)

    @tool
    async def find_in_document(
        document_id: str,
        patterns: list[str],
        use_regex: bool = False,
        case_sensitive: bool = False,
        max_windows: int = 5,
        window_size: int = 15,
        from_line: int = 1,
    ) -> str:
        """在指定文档内按关键词或正则定位，返回匹配行号与上下文窗口。适合查找遗迹编号、设施号等精确术语。"""
        result = await _find_in_document(context, document_id, patterns, use_regex, case_sensitive, max_windows, window_size, from_line)
        return _clip_result(result)

    @tool
    async def search_files(
        query: str | None = None,
        kb_id: str | None = None,
        limit: int = 30,
    ) -> str:
        """按文件名或标题搜索文档，返回 document_id 供后续 open_document 使用。"""
        result = await _search_files(context, query, kb_id, limit)
        return _clip_result(result)

    @tool
    async def graph_query(
        query: str,
        kb_id: str | None = None,
        top_k: int = 5,
    ) -> str:
        """在知识图谱中查询实体和关系。evidence 中包含 document_id，可直接传给 open_document 回溯原文。"""
        result = await _graph_query(context, query, kb_id, top_k)
        return _clip_result(result)

    @tool
    async def image_search(query: str) -> str:
        """在图片库中搜索与查询相关的图片，返回图片描述和来源。"""
        return await _image_search(context, query)

    registry = {
        "list_kbs": list_kbs,
        "search_documents": search_documents,
        "open_document": open_document,
        "find_in_document": find_in_document,
        "search_files": search_files,
        "graph_query": graph_query,
        "image_search": image_search,
    }
    for name in ("list_kbs", "search_documents", "open_document", "find_in_document", "search_files", "graph_query", "image_search"):
        if name in allowed:
            tools.append(registry[name])
    return tools
