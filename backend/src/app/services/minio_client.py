"""MinIO 对象存储客户端封装。

知识库上传、解析产物和后续图片资源通过该模块读写，PostgreSQL 只保存对象名
和 minio:// 地址，不保存对象内容。
"""







from __future__ import annotations


import asyncio

import io

from collections.abc import AsyncIterator

from datetime import datetime

from pathlib import Path

from typing import BinaryIO




from urllib.parse import quote, unquote, urlsplit


from minio import Minio

from minio.error import S3Error


from app.core.config import get_settings


class ObjectStorageError(Exception):
    """对象存储访问失败或传入的对象地址不合法。"""







_THREAD_ITER_DONE = object()


class MinioObjectStorage:
    """封装项目所需的异步 MinIO put/get/delete 操作。"""









    def __init__(self, *, endpoint: str | None = None, secure: bool | None = None,
                 access_key: str | None = None, secret_key: str | None = None,
                 bucket: str | None = None, client: Minio | None = None):

        settings = get_settings()

        self.bucket = bucket or settings.minio_bucket


        self._client = client or Minio(
            endpoint or settings.minio_endpoint,
            access_key=access_key or settings.minio_access_key,
            secret_key=secret_key or settings.minio_secret_key,
            secure=settings.minio_secure if secure is None else secure,
        )

        self._bucket_ready = False

        self._public_client_cached: Minio | None = None

    async def put_object(self, object_name: str, content: bytes, *, content_type: str = "application/octet-stream") -> str:
        """写入对象并返回稳定 minio:// 地址。

        对象名由调用方保证不含桶名；同名重复写入采用覆盖语义，用于解析任务重跑。
        """


        try:

            return await asyncio.to_thread(
                self._put_object_sync, object_name, content, content_type
            )
        except ObjectStorageError:

            raise
        except Exception as exc:



            raise ObjectStorageError(f"MinIO 对象写入失败: {object_name}") from exc

    async def put_file(
        self,
        object_name: str,
        fileobj: BinaryIO,
        *,
        length: int,
        content_type: str = "application/octet-stream",
    ) -> str:
        """以文件流写入大对象，避免上传请求把完整文件读入进程内存。"""


        try:

            return await asyncio.to_thread(
                self._put_file_sync, object_name, fileobj, length, content_type
            )
        except ObjectStorageError:

            raise
        except Exception as exc:

            raise ObjectStorageError(f"MinIO 对象写入失败: {object_name}") from exc

    async def put_parsed_object(self, document_id: str, filename: str, content: bytes, *,
                                content_type: str = "application/octet-stream") -> str:
        """按文档隔离解析产物，返回可写入 Markdown 的对象地址。"""

        safe_name = _safe_object_name(filename)


        object_name = f"parsed/{document_id}/{safe_name}"

        return await self.put_object(object_name, content, content_type=content_type)

    async def get_object(self, object_url: str) -> bytes:
        """受控读取对象内容，禁止通过 minio:// 地址访问其他桶。"""

        bucket, object_name = self.parse_object_url(object_url)
        if bucket != self.bucket:

            raise ObjectStorageError("不允许读取配置桶之外的 MinIO 对象")
        try:

            return await asyncio.to_thread(self._get_object_sync, bucket, object_name)
        except ObjectStorageError:

            raise
        except Exception as exc:

            raise ObjectStorageError(f"MinIO 对象读取失败: {object_name}") from exc

    async def object_size(self, object_url: str) -> int:
        """读取对象大小，供流式响应 Content-Length 与预览截断使用。"""

        bucket, object_name = self.parse_object_url(object_url)
        if bucket != self.bucket:
            raise ObjectStorageError("不允许读取配置桶之外的 MinIO 对象")
        try:

            return await asyncio.to_thread(self._stat_object_size_sync, bucket, object_name)
        except ObjectStorageError:
            raise
        except Exception as exc:
            raise ObjectStorageError(f"MinIO 对象信息读取失败: {object_name}") from exc

    async def get_object_prefix(self, object_url: str, length: int) -> bytes:
        """只读取对象前缀，供大 Markdown 预览限载使用。"""

        if length <= 0:

            raise ObjectStorageError("对象前缀长度必须大于 0")

        bucket, object_name = self.parse_object_url(object_url)
        if bucket != self.bucket:
            raise ObjectStorageError("不允许读取配置桶之外的 MinIO 对象")
        try:

            return await asyncio.to_thread(
                self._get_object_range_sync, bucket, object_name, 0, length
            )
        except ObjectStorageError:
            raise
        except Exception as exc:
            raise ObjectStorageError(f"MinIO 对象前缀读取失败: {object_name}") from exc

    async def iter_object(self, object_url: str, *, chunk_size: int = 512 * 1024) -> AsyncIterator[bytes]:
        """分块流式读取对象，避免大文件预览把完整对象载入进程内存。"""



        bucket, object_name = self.parse_object_url(object_url)
        if bucket != self.bucket:
            raise ObjectStorageError("不允许读取配置桶之外的 MinIO 对象")
        if chunk_size <= 0:
            raise ObjectStorageError("对象分块大小必须大于 0")

        iterator = self._iter_object_sync(bucket, object_name, chunk_size)
        try:

            while True:



                chunk = await asyncio.to_thread(next, iterator, _THREAD_ITER_DONE)
                if chunk is _THREAD_ITER_DONE:

                    break

                yield chunk
        except ObjectStorageError:
            raise
        except Exception as exc:

            raise ObjectStorageError(f"MinIO 对象流式读取失败: {object_name}") from exc
        finally:



            await asyncio.to_thread(iterator.close)

    async def list_object_summaries(self, prefix: str) -> list[tuple[str, datetime]]:
        """列出指定前缀的对象与修改时间，供上传对象兜底清理任务对账。"""

        if not prefix or prefix.startswith("/"):

            raise ObjectStorageError("MinIO 对象前缀必须是非空相对路径")
        try:
            return await asyncio.to_thread(self._list_object_summaries_sync, prefix)
        except ObjectStorageError:
            raise
        except Exception as exc:
            raise ObjectStorageError(f"MinIO 对象列表读取失败: {prefix}") from exc

    async def delete_object(self, object_url: str) -> None:
        """删除对象；对象不存在时视为成功，保证清理任务可重试。"""

        bucket, object_name = self.parse_object_url(object_url)
        if bucket != self.bucket:
            raise ObjectStorageError("不允许删除配置桶之外的 MinIO 对象")
        try:

            await asyncio.to_thread(self._delete_object_sync, bucket, object_name)
        except S3Error as exc:

            if exc.code != "NoSuchKey":

                raise ObjectStorageError(f"MinIO 对象删除失败: {object_name}") from exc
        except Exception as exc:

            raise ObjectStorageError(f"MinIO 对象删除失败: {object_name}") from exc

    async def delete_prefix(self, prefix: str) -> int:
        """删除指定前缀下的全部对象，用于文档重解析或删除时清理派生产物。"""

        if not prefix or prefix.startswith("/"):

            raise ObjectStorageError("MinIO 删除前缀必须是非空相对路径")
        try:
            return await asyncio.to_thread(self._delete_prefix_sync, prefix)
        except Exception as exc:


            raise ObjectStorageError(f"MinIO 前缀删除失败: {prefix}") from exc

    def _public_client(self) -> Minio:
        """返回用于预签名的外部可达客户端（懒加载并缓存）。

        预签名 URL 的 SigV4 签名包含 Host，因此必须用「浏览器实际访问的地址」来签：
        配置了 minio_public_endpoint 时用它构造独立客户端，否则退回内部客户端。
        """
        settings = get_settings()
        public_endpoint = getattr(settings, "minio_public_endpoint", None)
        if not public_endpoint:

            return self._client
        if self._public_client_cached is None:
            public_secure = getattr(settings, "minio_public_secure", None)
            self._public_client_cached = Minio(
                public_endpoint,
                access_key=settings.minio_access_key,
                secret_key=settings.minio_secret_key,
                secure=settings.minio_secure if public_secure is None else public_secure,
            )
        return self._public_client_cached

    async def presigned_get_url(self, object_url: str, *, expires_seconds: int = 3600) -> str:
        """生成短期预签名下载 URL，供浏览器直连 MinIO（支持 Range 渐进加载）。

        与 get_object 的桶校验口径一致：只允许对配置桶内对象签名。
        签名计算是纯 CPU 字符串操作但走同步 SDK，仍放线程池执行保持口径统一。
        """
        if expires_seconds <= 0:
            raise ObjectStorageError("预签名有效期必须大于 0 秒")
        bucket, object_name = self.parse_object_url(object_url)
        if bucket != self.bucket:
            raise ObjectStorageError("不允许对配置桶之外的 MinIO 对象签名")
        try:
            return await asyncio.to_thread(
                self._presigned_get_url_sync, bucket, object_name, expires_seconds
            )
        except ObjectStorageError:
            raise
        except Exception as exc:
            raise ObjectStorageError(f"MinIO 预签名 URL 生成失败: {object_name}") from exc

    def _presigned_get_url_sync(self, bucket: str, object_name: str, expires_seconds: int) -> str:

        return self._public_client().presigned_get_object(
            bucket,
            object_name,
            expires=timedelta(seconds=expires_seconds),
        )

    def parse_object_url(self, object_url: str) -> tuple[str, str]:
        """解析本模块生成的 minio:// 地址。"""



        parsed = urlsplit(object_url)
        if parsed.scheme != "minio" or not parsed.netloc or not parsed.path:

            raise ObjectStorageError("无效的 MinIO 对象地址")

        object_name = unquote(parsed.path).lstrip("/")
        if not object_name or ".." in Path(object_name).parts or "\x00" in object_name:


            raise ObjectStorageError("MinIO 对象地址包含非法路径")

        return parsed.netloc, object_name

    def object_url(self, object_name: str) -> str:
        """生成对象在当前桶下的稳定地址。"""

        if not object_name or object_name.startswith("/") or ".." in Path(object_name).parts:

            raise ObjectStorageError("MinIO 对象名必须是非空相对安全路径")


        return f"minio://{self.bucket}/{quote(object_name, safe='/-._~')}"

    def _put_object_sync(self, object_name: str, content: bytes, content_type: str) -> str:


        self._ensure_bucket()
        self._client.put_object(
            self.bucket,
            object_name,
            io.BytesIO(content),
            length=len(content),
            content_type=content_type,
        )

        return self.object_url(object_name)

    def _put_file_sync(self, object_name: str, fileobj: BinaryIO, length: int, content_type: str) -> str:

        self._ensure_bucket()
        self._client.put_object(
            self.bucket,
            object_name,
            fileobj,
            length=length,
            content_type=content_type,
        )
        return self.object_url(object_name)

    def _list_object_summaries_sync(self, prefix: str) -> list[tuple[str, datetime]]:


        return [
            (item.object_name, item.last_modified)
            for item in self._client.list_objects(self.bucket, prefix=prefix, recursive=True)
        ]

    def _get_object_sync(self, bucket: str, object_name: str) -> bytes:

        response = self._client.get_object(bucket, object_name)
        try:

            return response.read()
        finally:


            response.close()
            response.release_conn()

    def _get_object_range_sync(self, bucket: str, object_name: str, offset: int, length: int) -> bytes:

        response = self._client.get_object(bucket, object_name, offset=offset, length=length)
        try:

            return response.read(length)
        finally:

            response.close()
            response.release_conn()

    def _iter_object_sync(self, bucket: str, object_name: str, chunk_size: int):

        response = self._client.get_object(bucket, object_name)
        try:
            while True:

                chunk = response.read(chunk_size)
                if not chunk:
                    break

                yield chunk
        finally:

            response.close()
            response.release_conn()

    def _stat_object_size_sync(self, bucket: str, object_name: str) -> int:

        return self._client.stat_object(bucket, object_name).size

    def _delete_object_sync(self, bucket: str, object_name: str) -> None:

        self._client.remove_object(bucket, object_name)

    def _delete_prefix_sync(self, prefix: str) -> int:



        objects = list(self._client.list_objects(self.bucket, prefix=prefix, recursive=True))
        for item in objects:
            self._client.remove_object(self.bucket, item.object_name)

        return len(objects)

    def _ensure_bucket(self) -> None:

        if self._bucket_ready:

            return
        if not self._client.bucket_exists(self.bucket):

            self._client.make_bucket(self.bucket)

        self._bucket_ready = True


def _safe_object_name(filename: str) -> str:
    """压缩路径分隔符并保留中文文件名，避免对象键逃逸解析目录。"""


    normalized = filename.replace("\\", "/")


    parts = [part for part in normalized.split("/") if part not in {"", ".", ".."}]

    name = "/".join(parts)

    return name or "object"




object_storage = MinioObjectStorage()
