"""Qdrant 与 Elasticsearch 文档投影服务。"""


from __future__ import annotations


import asyncio
import json
import logging
import re
import uuid

from collections.abc import Iterable
from pathlib import Path
from typing import Any


from elasticsearch import ApiError, AsyncElasticsearch

from qdrant_client import QdrantClient


from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)


from app.knowledge.base import KnowledgeBase

from app.knowledge.implementations.qdrant import _chunk_mappings, _index_settings

from app.services.embedding_service import EmbeddingService


logger = logging.getLogger(__name__)


BATCH_SIZE = 200

IMAGE_EMBEDDINGS_COLLECTION = "image_embeddings"

DOCUMENT_PROJECTION_FIELDS = {
    "title",
    "year",
    "doc_type",
    "material_type",
    "authority_level",
    "permission_level",
}
CHUNK_PROJECTION_FIELDS = {
    "keywords",
    "chunk_type",
    "review_status",
    "rag_enabled",
    "archived",
    "quality_score",
    "authority_level",
    "permission_level",

    "ent_ids",
}



_C14_RE = re.compile(r"(?<![A-Za-z0-9])ZK-\d+(?:-[A-Za-z0-9]+)?", re.IGNORECASE)

_GRID_RE = re.compile(r"(?<![A-Za-z0-9])\d{4}[ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ][A-Z]\d+", re.IGNORECASE)

_RELIC_RE = re.compile(r"(?<![A-Za-z0-9])(?:H|F|G|M|Y|Q)\d{1,4}(?:[A-Z]\d{1,3})?", re.IGNORECASE)



class IndexProjectionError(RuntimeError):
    """索引投影写入失败。"""


class IndexProjectionDegradedError(IndexProjectionError):
    """Qdrant 已写入成功但 ES 关键词索引不可用时的降级结果。"""


    def __init__(self, message: str, *, indexed_chunks: int = 0, vector_dimension: int | None = None):

        super().__init__(message)

        self.indexed_chunks = indexed_chunks
        self.vector_dimension = vector_dimension


class IndexProjectionService:
    """把已审核 chunk 幂等发布到 Qdrant 与 ES。"""

    def __init__(
        self,
        *,
        embedding_service: EmbeddingService | None = None,
        qdrant: QdrantClient | None = None,
        elasticsearch: AsyncElasticsearch | None = None,
        batch_size: int = BATCH_SIZE,
    ):

        from app.db.qdrant import get_qdrant
        from app.db.search_engine import get_es


        self.embedding_service = embedding_service or EmbeddingService()
        self.qdrant = qdrant or get_qdrant()
        self.elasticsearch = elasticsearch or get_es()
        self.batch_size = batch_size

    async def publish_document(self, kb_id: str, chunks: Iterable[Any]) -> dict[str, Any]:
        """整文档重建投影；写入前清理旧向量与旧 ES 文档。"""

        chunks = list(chunks)

        eligible = [
            chunk
            for chunk in chunks
            if chunk.review_status == "approved" and chunk.rag_enabled is True and chunk.archived is False
        ]

        if not eligible:

            await self.delete_document(kb_id, next(iter(chunks), None))
            return {"indexed_chunks": 0, "vector_dimension": None}

        first = eligible[0]
        document_id = first.document_id

        if any(chunk.document_id != document_id for chunk in eligible):
            raise IndexProjectionError("一次只能发布单个文档的投影")



        vectors = await self.embedding_service.embed_documents([_chunk_embedding_text(chunk) for chunk in eligible])

        vector_dimension = len(vectors[0])

        collection_name = KnowledgeBase.vector_collection_name(kb_id)
        index_name = KnowledgeBase.keyword_index_name(kb_id)

        await self._ensure_qdrant_collection(collection_name, vector_dimension)

        await self._delete_qdrant_document(collection_name, document_id)


        indexed = 0
        try:

            for offset in range(0, len(eligible), self.batch_size):

                batch_chunks = eligible[offset : offset + self.batch_size]
                batch_vectors = vectors[offset : offset + self.batch_size]

                points = [
                    PointStruct(

                        id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"atlasrag:{chunk.chunk_id}")),
                        vector=vector,
                        payload=_chunk_payload(chunk),
                    )

                    for chunk, vector in zip(batch_chunks, batch_vectors, strict=True)
                ]

                await asyncio.to_thread(
                    self.qdrant.upsert,
                    collection_name=collection_name,
                    points=points,
                    wait=True,
                )
                indexed += len(batch_chunks)
        except Exception as exc:

            raise IndexProjectionError(f"写入文档投影失败: {document_id}") from exc




        try:
            await self._ensure_es_index(index_name)

            await self._delete_es_document(index_name, document_id)
            for offset in range(0, len(eligible), self.batch_size):
                batch_chunks = eligible[offset : offset + self.batch_size]
                operations: list[dict[str, Any]] = []

                for chunk in batch_chunks:

                    operations.append({"index": {"_index": index_name, "_id": chunk.chunk_id}})

                    operations.append(_chunk_payload(chunk))
                await self._es_bulk_with_recovery(index_name, operations)
        except IndexProjectionError as exc:

            raise IndexProjectionDegradedError(
                f"关键词索引写入失败，已降级（向量索引可用）: {index_name}: {exc}",
                indexed_chunks=indexed,
                vector_dimension=vector_dimension,
            ) from exc
        except Exception as exc:

            raise IndexProjectionDegradedError(
                f"关键词索引写入失败，已降级（向量索引可用）: {index_name}: {exc}",
                indexed_chunks=indexed,
                vector_dimension=vector_dimension,
            ) from exc

        return {"indexed_chunks": indexed, "vector_dimension": vector_dimension}

    async def delete_document(self, kb_id: str, document_or_id: Any, *, strict: bool = False) -> None:
        """删除文档在两个派生索引中的全部投影。"""

        document_id = getattr(document_or_id, "document_id", document_or_id)

        if not document_id:
            return
        collection_name = KnowledgeBase.vector_collection_name(kb_id)
        index_name = KnowledgeBase.keyword_index_name(kb_id)
        await self._delete_qdrant_document(collection_name, document_id)
        await self._delete_es_document(index_name, document_id, strict=strict)

        await self._delete_qdrant_images(document_id)

    async def publish_document_images(self, kb_id: str, document: Any, images: list[Any]) -> dict[str, Any]:
        """把文档图版描述向量发布到共享 image_embeddings 集合。

        门禁跟随文档审核状态（本方法只在文档 approved 后的入库链路调用）：
        图版说明本身来自文档内容，不单独设置图片级发布门槛；图片自身的
        review_status 只写入 payload，供后续图片审核流程收紧。
        """
        document_id = document.document_id

        eligible = [image for image in images if _image_embedding_text(document, image)]

        await self._delete_qdrant_images(document_id)
        if not eligible:
            return {"indexed_images": 0}


        vectors = await self.embedding_service.embed_documents(
            [_image_embedding_text(document, image) for image in eligible]
        )

        await self._ensure_qdrant_collection(IMAGE_EMBEDDINGS_COLLECTION, len(vectors[0]))

        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"atlasrag:image:{image.image_id}")),
                vector=vector,
                payload=_image_payload(kb_id, document, image),
            )
            for image, vector in zip(eligible, vectors, strict=True)
        ]
        try:
            for offset in range(0, len(points), self.batch_size):
                await asyncio.to_thread(
                    self.qdrant.upsert,
                    collection_name=IMAGE_EMBEDDINGS_COLLECTION,
                    points=points[offset : offset + self.batch_size],
                    wait=True,
                )
        except Exception as exc:
            raise IndexProjectionError(f"写入图版向量投影失败: {document_id}") from exc
        return {"indexed_images": len(points)}

    async def _delete_qdrant_images(self, document_id: str) -> None:
        """删除文档的全部图版向量；集合不存在时静默跳过。"""

        if not await asyncio.to_thread(
            self.qdrant.collection_exists, IMAGE_EMBEDDINGS_COLLECTION
        ):
            return
        try:
            await asyncio.to_thread(
                self.qdrant.delete,
                collection_name=IMAGE_EMBEDDINGS_COLLECTION,

                points_selector=Filter(
                    must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
                ),
            )
        except Exception:

            logger.warning("清理图版向量投影失败: %s", document_id, exc_info=True)

    async def sync_document_metadata(self, kb_id: str, document: Any, updates: dict[str, Any]) -> None:
        """同步文档级元数据到该文档全部 chunk 投影。"""

        if getattr(document, "review_status", None) != "approved" or getattr(document, "archived", False):
            await self.delete_document(kb_id, document)
            return

        payload = _projection_updates(updates, DOCUMENT_PROJECTION_FIELDS)
        if not payload:
            return
        collection_name = KnowledgeBase.vector_collection_name(kb_id)
        index_name = KnowledgeBase.keyword_index_name(kb_id)

        await self._update_qdrant_payload(collection_name, {"document_id": document.document_id}, payload)
        await self._update_es_payload(index_name, {"document_id": document.document_id}, payload)

    async def sync_chunk_metadata(self, kb_id: str, chunk: Any, updates: dict[str, Any]) -> None:
        """同步 chunk 元数据；失去发布门禁时删除对应投影。"""

        if chunk.review_status != "approved" or chunk.rag_enabled is not True or chunk.archived is True:
            await self.delete_chunk(kb_id, chunk)
            return
        payload = _projection_updates(updates, CHUNK_PROJECTION_FIELDS)
        if not payload:
            return
        collection_name = KnowledgeBase.vector_collection_name(kb_id)
        index_name = KnowledgeBase.keyword_index_name(kb_id)
        await self._update_qdrant_payload(collection_name, {"chunk_id": chunk.chunk_id}, payload)
        await self._update_es_payload(index_name, {"chunk_id": chunk.chunk_id}, payload)

    async def delete_chunk(self, kb_id: str, chunk_or_id: Any) -> None:
        """删除单个 chunk 的向量与关键词投影。"""
        chunk_id = getattr(chunk_or_id, "chunk_id", chunk_or_id)
        collection_name = KnowledgeBase.vector_collection_name(kb_id)
        index_name = KnowledgeBase.keyword_index_name(kb_id)

        if await asyncio.to_thread(self.qdrant.collection_exists, collection_name):
            selector = Filter(must=[FieldCondition(key="chunk_id", match=MatchValue(value=chunk_id))])
            await asyncio.to_thread(
                self.qdrant.delete,
                collection_name=collection_name,
                points_selector=selector,
            )

        if await self.elasticsearch.indices.exists(index=index_name):
            await self.elasticsearch.delete_by_query(
                index=index_name,
                query={"term": {"chunk_id": chunk_id}},
                conflicts="proceed",
                refresh=True,
            )

    async def _ensure_qdrant_collection(self, collection_name: str, vector_dimension: int) -> None:

        exists = await asyncio.to_thread(self.qdrant.collection_exists, collection_name)
        if exists:
            existing_size = await self.embedding_service.ensure_collection_size(collection_name, self.qdrant)

            if existing_size != vector_dimension:
                raise IndexProjectionError(
                    f"Qdrant 向量维度不匹配: collection={existing_size}, embedding={vector_dimension}"
                )
            return

        await asyncio.to_thread(
            self.qdrant.create_collection,
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_dimension, distance=Distance.COSINE),
        )

    async def _ensure_es_index(self, index_name: str) -> None:

        if not await self.elasticsearch.indices.exists(index=index_name):

            await self._es_write_with_recovery(
                index_name,

                lambda: self.elasticsearch.indices.create(
                    index=index_name,
                    mappings=_chunk_mappings(),
                    settings=_index_settings(),
                ),
            )
            return

        await self._es_write_with_recovery(
            index_name,
            lambda: self.elasticsearch.indices.put_mapping(
                index=index_name,

                properties={
                    "identifiers": {"type": "keyword"},
                    "quality_score": {"type": "integer"},
                    "context_id": {"type": "keyword"},
                    "ent_ids": {"type": "keyword"},
                    "retrieval_context": {
                        "type": "text",
                        "analyzer": "standard",
                    },
                    "retrieval_content": {
                        "type": "text",
                        "analyzer": "standard",
                    },
                },
            ),
        )

    async def _delete_qdrant_document(self, collection_name: str, document_id: str) -> None:

        if not await asyncio.to_thread(self.qdrant.collection_exists, collection_name):
            return
        selector = Filter(must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))])
        await asyncio.to_thread(
            self.qdrant.delete,
            collection_name=collection_name,
            points_selector=selector,
        )

    async def _delete_es_document(self, index_name: str, document_id: str, *, strict: bool = False) -> None:
        try:
            if not await self.elasticsearch.indices.exists(index=index_name):
                return



            await self._es_write_with_recovery(
                index_name,
                lambda: self.elasticsearch.delete_by_query(
                    index=index_name,
                    query={"term": {"document_id": document_id}},
                    conflicts="proceed",
                ),
            )
        except Exception as exc:

            if strict:
                raise

            logger.warning("清理 ES 旧投影失败（新写入会覆盖）: %s: %s", index_name, exc)

    async def _es_write_with_recovery(self, index_name: str, operation) -> Any:
        """执行 ES 写操作；遇 flood-stage 只读块时自动解除并重试一次。"""
        try:

            return await operation()
        except Exception as exc:

            if not _es_error_is_blocked(exc):
                raise
            logger.warning("ES 索引处于只读块，尝试解除后重试: %s", index_name)

            await self._clear_es_read_only_block(index_name)
            await asyncio.sleep(1.0)
            return await operation()

    async def _es_bulk_with_recovery(self, index_name: str, operations: list[dict[str, Any]]) -> Any:
        """bulk 写入；响应报 flood-stage 只读块时自动解除并重试一次。"""

        bulk_response = await self.elasticsearch.bulk(operations=operations, refresh="wait_for")

        if not _bulk_response_has_errors(bulk_response):
            return bulk_response

        if not _bulk_response_is_blocked(bulk_response):
            raise IndexProjectionError(
                f"写入 ES 投影失败: {index_name}{_bulk_response_error_detail(bulk_response)}"
            )

        logger.warning("ES bulk 命中只读块，尝试解除后重试: %s", index_name)
        await self._clear_es_read_only_block(index_name)
        await asyncio.sleep(1.0)
        bulk_response = await self.elasticsearch.bulk(operations=operations, refresh="wait_for")
        if _bulk_response_has_errors(bulk_response):
            raise IndexProjectionError(
                f"写入 ES 投影失败: {index_name}{_bulk_response_error_detail(bulk_response)}"
            )
        return bulk_response

    async def _clear_es_read_only_block(self, index_name: str) -> None:
        """解除 ES flood-stage 自动设置的只读块（磁盘水位恢复后允许继续写入）。"""
        try:
            await self.elasticsearch.indices.put_settings(
                index=index_name,

                settings={"index.blocks.read_only_allow_delete": None},
            )
            logger.info("已解除 ES 索引只读块: %s", index_name)
        except Exception as exc:

            logger.warning("解除 ES 只读块失败: %s: %s", index_name, exc)

    async def _update_qdrant_payload(
        self,
        collection_name: str,
        selector_values: dict[str, str],
        payload: dict[str, Any],
    ) -> None:
        if not await asyncio.to_thread(self.qdrant.collection_exists, collection_name):
            return

        selector = Filter(
            must=[FieldCondition(key=field, match=MatchValue(value=value)) for field, value in selector_values.items()]
        )

        await asyncio.to_thread(
            self.qdrant.set_payload,
            collection_name=collection_name,
            payload=payload,
            points=selector,
        )

    async def _update_es_payload(
        self,
        index_name: str,
        selector_values: dict[str, str],
        payload: dict[str, Any],
    ) -> None:
        if not await self.elasticsearch.indices.exists(index=index_name):
            return
        await self.elasticsearch.update_by_query(
            index=index_name,
            query={"term": selector_values},

            script={
                "lang": "painless",
                "source": "for (def item : params.entrySet()) { ctx._source[item.getKey()] = item.getValue() }",
                "params": payload,
            },
            conflicts="proceed",
            refresh=True,
        )



def _chunk_payload(chunk: Any) -> dict[str, Any]:
    """构建召回过滤和引用定位所需的最小稳定 payload。"""

    title_path = list(chunk.title_path or [])
    keywords = list(chunk.keywords or [])
    return {
        "chunk_id": chunk.chunk_id,

        "context_id": getattr(chunk, "context_id", None),
        "document_id": chunk.document_id,
        "kb_id": chunk.kb_id,
        "content": chunk.content,
        "retrieval_context": _retrieval_context(chunk),
        "retrieval_content": _retrieval_content(chunk),
        "title": chunk.title,
        "title_path": title_path,
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "source_file": chunk.source_file,
        "doc_type": chunk.doc_type,
        "material_type": chunk.material_type,
        "authority_level": chunk.authority_level,
        "permission_level": chunk.permission_level,
        "year": chunk.year,
        "keywords": keywords,
        "chunk_type": chunk.chunk_type,
        "review_status": chunk.review_status,
        "rag_enabled": chunk.rag_enabled,
        "archived": chunk.archived,
        "quality_score": chunk.quality_score,
        "ent_ids": list(getattr(chunk, "ent_ids", None) or []),

        "identifiers": _extract_identifiers(chunk.content, title_path, keywords),
    }


def _image_payload(kb_id: str, document: Any, image: Any) -> dict[str, Any]:
    """图版向量 payload：字段与 agent 图片检索工具的读取口径对齐。"""

    image_name = Path(str(image.image_path or "")).name or "未知"
    return {
        "image_id": image.image_id,
        "document_id": document.document_id,
        "kb_id": kb_id,
        "permission_level": document.permission_level,
        "review_status": getattr(image, "review_status", "pending"),
        "image_name": image_name,
        "source_document": document.title,
        "description": _image_embedding_text(document, image),
        "page": image.page,
        "caption": image.caption,
    }


def _image_embedding_text(document: Any, image: Any) -> str:
    """图版向量文本：优先图注/OCR，缺失时退化为文档标题+页码的定位描述。"""
    caption = str(image.caption or "").strip()
    if caption:
        return caption[:512]
    ocr_text = str(getattr(image, "ocr_text", "") or "").strip()
    if ocr_text:
        return ocr_text[:512]
    title = str(document.title or "").strip()
    if not title:
        return ""

    return f"{title} 第{image.page}页图版" if image.page is not None else f"{title} 图版"


def _chunk_embedding_text(chunk: Any) -> str:
    """构造 embedding 专用文本，增强标题、年份、类型和专业编号召回。

    增强文本只进入向量模型，不落库、不进入引用内容；`content` 仍是原始证据。
    """

    title_path = [str(item) for item in (chunk.title_path or []) if str(item).strip()]
    context_parts = [
        item
        for item in (
            chunk.title,
            str(chunk.year) if chunk.year is not None else "",
            chunk.material_type,
            chunk.doc_type,
            " / ".join(title_path),
            getattr(chunk, "section_title", None),
        )
        if item
    ]

    table_context = _table_embedding_context(chunk)
    if table_context:
        context_parts.append(table_context)
    retrieval_context = _retrieval_context(chunk)

    identifiers = _extract_identifiers(
        chunk.content,
        title_path,
        list(chunk.keywords or []),
    )
    if identifiers:
        context_parts.extend(identifiers)

    parts = ["检索语境: " + " | ".join(context_parts)]
    if retrieval_context:
        parts.extend(["文档上下文:", retrieval_context])

    parts.extend(["原文证据:", chunk.content])

    return "\n".join(parts)


def _retrieval_context(chunk: Any) -> str:

    return str(getattr(chunk, "retrieval_context", None) or "").strip()


def _table_embedding_context(chunk: Any) -> str:
    """Build a compact table description for vectors only from provenance."""
    source_position = getattr(chunk, "source_position", None)

    if not isinstance(source_position, dict):
        return ""

    if chunk.chunk_type not in {"table", "table_row_group"}:
        return ""
    table_number = str(source_position.get("table_number") or "").strip()

    columns = [str(item) for item in source_position.get("table_columns") or [] if str(item).strip()]
    parts = [
        f"{table_number}表格" if table_number else "结构化表格",
        f"字段: {'、'.join(columns)}" if columns else "",
    ]

    if source_position.get("table_row_start") is not None and source_position.get("table_row_end") is not None:
        parts.append(
            f"数据行 {source_position['table_row_start']}-{source_position['table_row_end']}"
            f"/{source_position.get('table_total_rows')}"
        )

    return " | ".join(part for part in parts if part)


def _bulk_response_has_errors(response: Any) -> bool:
    """兼容 dict 与 elastic_transport.ObjectApiResponse。"""

    if hasattr(response, "get"):
        return bool(response.get("errors", False))
    return bool(getattr(response, "errors", False))


def _bulk_response_error_detail(response: Any) -> str:
    items = response.get("items", []) if hasattr(response, "get") else getattr(response, "items", [])
    if not isinstance(items, list):
        return ""

    for item in items:
        if not isinstance(item, dict):
            continue
        for result in item.values():
            if not isinstance(result, dict):
                continue
            error = result.get("error")
            if not isinstance(error, dict):
                continue

            error_type = str(error.get("type") or "").strip()
            reason = str(error.get("reason") or "").strip()
            return f": {error_type}: {reason}" if error_type and reason else f": {reason or error_type}"
    return ""


def _bulk_response_is_blocked(response: Any) -> bool:
    """判断 bulk 错误是否为 flood-stage 磁盘水位只读块。"""
    detail = _bulk_response_error_detail(response)

    return (
        "cluster_block_exception" in detail
        or "read_only_allow_delete" in detail
        or "flood-stage" in detail
    )


def _es_error_is_blocked(exc: BaseException) -> bool:
    """判断 API 异常是否为 flood-stage 磁盘水位只读块。"""
    body: Any = None

    if isinstance(exc, ApiError) and exc.body is not None:
        body = exc.body
    elif getattr(exc, "message", None):
        body = exc.message

    text = json.dumps(body, ensure_ascii=False) if isinstance(body, (dict, list)) else str(body or "")
    return (
        "cluster_block_exception" in text
        or "read_only_allow_delete" in text
        or "flood-stage" in text
    )


def _retrieval_content(chunk: Any) -> str:
    """BM25 使用 Context + 原文；引用与重排继续使用原始 content。"""
    context = _retrieval_context(chunk)

    return f"{context}\n\n{chunk.content}" if context else str(chunk.content)


def _extract_identifiers(content: str, title_path: list[Any], keywords: list[Any]) -> list[str]:

    text = " ".join([content, *(str(item) for item in title_path), *(str(item) for item in keywords)])

    found = [match.group(0).upper() for pattern in (_C14_RE, _GRID_RE, _RELIC_RE) for match in pattern.finditer(text)]

    return list(dict.fromkeys(found))


def _projection_updates(updates: dict[str, Any], allowed_fields: set[str]) -> dict[str, Any]:

    return {field: updates[field] for field in allowed_fields if field in updates}
