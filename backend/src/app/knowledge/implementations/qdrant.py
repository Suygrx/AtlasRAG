"""Qdrant 向量存储与 Elasticsearch 关键词索引生命周期实现。"""

import asyncio
import logging
from typing import Any

from qdrant_client.http.models import Distance, VectorParams

from app.core.config import get_settings
from app.db.qdrant import get_qdrant
from app.db.search_engine import get_es
from app.knowledge.base import KBOperationError, KnowledgeBase
from app.knowledge.factory import KnowledgeBaseFactory

settings = get_settings()
logger = logging.getLogger(__name__)


STAGE_VECTOR = "Qdrant 向量库"
STAGE_KEYWORD = "Elasticsearch 关键词索引"


QDRANT_REST_PORT = 6333
QDRANT_GRPC_PORT = 6334


PROTOCOL_ERROR_MARKERS = (
    "illegal request line",
    "remote protocol error",
    "local protocol error",
    "illegal status line",
    "server disconnected without sending a response",
)

_QDRANT_PROTOCOL_HINT = (
    f"该地址未提供 HTTP REST 服务：Qdrant 的 REST 端口默认 {QDRANT_REST_PORT}，"
    f"gRPC 端口 {QDRANT_GRPC_PORT} 不接受 HTTP 客户端请求。"
    "请核对 QDRANT_HOST / QDRANT_PORT（容器部署应填服务名 qdrant 与 6333，"
    "不要填宿主机发布端口，也不要填 6334）"
)

_ES_PROTOCOL_HINT = (
    "该地址未提供 HTTP 服务，请核对 ES_HOST（应为 http://<主机或服务名>:9200，"
    "若已启用 TLS 需使用 https:// 前缀）"
)


@KnowledgeBaseFactory.register
class QdrantKnowledgeBase(KnowledgeBase):
    """管理项目A知识库的 Qdrant collection 与 ES index。"""

    kb_type = "qdrant"
    name = "Qdrant + Elasticsearch"
    description = "使用 Qdrant 进行向量召回，Elasticsearch 进行 BM25 与编号精确匹配"

    def __init__(
        self,
        *,
        qdrant=None,
        elasticsearch=None,
        vector_size: int = 1024,
        qdrant_endpoint: str | None = None,
        elasticsearch_endpoint: str | None = None,
    ):
        self.qdrant = qdrant or get_qdrant()
        self.elasticsearch = elasticsearch or get_es()
        if vector_size <= 0:
            raise ValueError("vector_size 必须大于 0")
        self.vector_size = vector_size

        self.qdrant_endpoint = qdrant_endpoint or f"http://{settings.qdrant_host}:{settings.qdrant_port}"
        self.elasticsearch_endpoint = elasticsearch_endpoint or settings.es_host
        if self.qdrant_endpoint.rstrip("/").endswith(f":{QDRANT_GRPC_PORT}"):
            logger.warning(
                "QDRANT_PORT 指向 Qdrant 的 gRPC 端口 %s，HTTP 客户端无法访问；REST 端口应为 %s。当前端点：%s",
                QDRANT_GRPC_PORT,
                QDRANT_REST_PORT,
                self.qdrant_endpoint,
            )

    @classmethod
    def get_create_params_config(cls) -> dict[str, Any]:
        """声明 bge-m3 默认向量维度。"""
        return {
            "options": [
                {
                    "key": "vector_size",
                    "label": "向量维度",
                    "type": "number",
                    "default": 1024,
                    "min": 1,
                }
            ]
        }

    async def initialize_storage(self, kb_id: str) -> dict[str, str]:
        """幂等创建向量 collection 和关键词 index。"""
        collection_name = self.vector_collection_name(kb_id)
        index_name = self.keyword_index_name(kb_id)
        collection_created = False
        index_created = False

        stage = STAGE_VECTOR
        endpoint = self.qdrant_endpoint
        try:
            collection_exists = await asyncio.to_thread(self.qdrant.collection_exists, collection_name)
            if not collection_exists:
                await asyncio.to_thread(
                    self.qdrant.create_collection,
                    collection_name=collection_name,
                    vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
                )
                collection_created = True
            stage = STAGE_KEYWORD
            endpoint = self.elasticsearch_endpoint
            if not await self.elasticsearch.indices.exists(index=index_name):
                await self.elasticsearch.indices.create(
                    index=index_name,
                    mappings=_chunk_mappings(),
                    settings=_index_settings(),
                )
                index_created = True
        except Exception as exc:
            logger.exception(
                "初始化知识库存储失败: kb_id=%s, stage=%s, endpoint=%s, collection=%s, index=%s",
                kb_id,
                stage,
                endpoint,
                collection_name,
                index_name,
            )

            if collection_created:
                try:
                    await asyncio.to_thread(self.qdrant.delete_collection, collection_name)
                except Exception:
                    logger.warning("回滚 Qdrant collection 失败: %s", collection_name, exc_info=True)
            if index_created:
                try:
                    await self.elasticsearch.indices.delete(index=index_name)
                except Exception:
                    logger.warning("回滚 ES index 失败: %s", index_name, exc_info=True)
            raise KBOperationError(_describe_storage_failure(kb_id, stage, endpoint, exc)) from exc
        return {"vector_collection": collection_name, "keyword_index": index_name}

    async def delete_storage(self, kb_id: str) -> None:
        """幂等删除派生索引；PostgreSQL 权威数据由服务层事务管理。"""
        collection_name = self.vector_collection_name(kb_id)
        index_name = self.keyword_index_name(kb_id)
        try:
            if await asyncio.to_thread(self.qdrant.collection_exists, collection_name):
                await asyncio.to_thread(self.qdrant.delete_collection, collection_name)
            if await self.elasticsearch.indices.exists(index=index_name):
                await self.elasticsearch.delete_by_query(
                    index=index_name,
                    query={"term": {"kb_id": self._safe_kb_id(kb_id)}},
                    conflicts="proceed",
                    refresh=True,
                )
        except Exception as exc:
            raise KBOperationError(f"删除知识库存储失败: {kb_id}") from exc


def _describe_storage_failure(kb_id: str, stage: str, endpoint: str, exc: Exception) -> str:
    """拼装可直接排障的失败信息：知识库 + 失败依赖 + 实际地址 + 原始错误 + 处置建议。"""
    message = f"初始化知识库存储失败: {kb_id}（{stage} {endpoint}）: {exc}"
    hint = _diagnose_storage_error(stage, exc)
    return f"{message}；{hint}" if hint else message


def _diagnose_storage_error(stage: str, exc: Exception) -> str | None:
    """按错误特征给出处置建议；无法识别时返回 None，保持信息原样。"""
    text = f"{type(exc).__name__}: {exc}".lower()
    if any(marker in text for marker in PROTOCOL_ERROR_MARKERS):
        if stage == STAGE_VECTOR:
            return _QDRANT_PROTOCOL_HINT
        return _ES_PROTOCOL_HINT
    if "connection refused" in text or "connect error" in text or "all connection attempts failed" in text:
        if stage == STAGE_VECTOR:
            return f"Qdrant 未在 {QDRANT_REST_PORT} 端口提供 REST 服务或服务未启动，请先启动 Qdrant 并核对 QDRANT_HOST / QDRANT_PORT"
        return "Elasticsearch 未启动或地址不可达，请先启动 Elasticsearch 并核对 ES_HOST"
    return None


def _index_settings() -> dict[str, Any]:
    """返回不依赖 IK 插件的基础索引配置，部署时可再切换中文 analyzer。"""
    return {"number_of_shards": 1, "number_of_replicas": 0}


def _chunk_mappings() -> dict[str, Any]:
    """定义召回阶段权限和审核门禁所需的精确过滤字段。"""
    keyword_fields = {
        field: {"type": "keyword"}
        for field in (
            "chunk_id",
            "context_id",
            "document_id",
            "kb_id",
            "source_file",
            "doc_type",
            "material_type",
            "authority_level",
            "permission_level",
            "chunk_type",
            "review_status",
            "identifiers",
            "ent_ids",
        )
    }
    return {
        "dynamic": "strict",
        "properties": {
            **keyword_fields,
            "content": {"type": "text", "analyzer": "standard"},
            "retrieval_context": {"type": "text", "analyzer": "standard"},
            "retrieval_content": {"type": "text", "analyzer": "standard"},
            "title": {"type": "text", "analyzer": "standard"},
            "title_path": {"type": "keyword"},
            "keywords": {"type": "keyword"},
            "page_start": {"type": "integer"},
            "page_end": {"type": "integer"},
            "year": {"type": "integer"},
            "quality_score": {"type": "integer"},
            "rag_enabled": {"type": "boolean"},
            "archived": {"type": "boolean"},
        },
    }
