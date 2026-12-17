"""
MinerU OCR API 客户端

对接服务器上已部署的 MinerU OCR API 服务（端口 8040）。
API 文档参见：需求文档/模型Docker部署文件/mineru-ocr/README.md
"""

import asyncio
import logging

from collections.abc import Awaitable, Callable

from pathlib import Path

from typing import Any


import httpx


from app.core.config import get_settings

from app.schemas.ocr import normalize_ocr_backend


settings = get_settings()

_HTTP_STATUS_ERROR = httpx.HTTPStatusError




class MineruError(Exception):
    """MinerU OCR 服务调用错误的基类。"""


class MineruResponseError(MineruError):
    """MinerU OCR 服务返回了不符合约定格式的响应。"""


class MineruBusinessError(MineruError):
    """MinerU OCR 服务在业务层面返回了失败。"""


class TaskCancelledError(Exception):
    """MinerU 任务等待期间被外部取消（管理员删除或兜底回收），应中止而不是继续轮询。"""



def _raise_for_status(resp: httpx.Response) -> None:
    """Raise httpx's status error while preserving upstream validation detail."""
    try:

        resp.raise_for_status()
    except _HTTP_STATUS_ERROR as exc:


        detail = resp.text.strip()

        if not detail:
            raise

        message = f"{exc} | response: {detail[:2000]}"

        raise _HTTP_STATUS_ERROR(message, request=exc.request, response=resp) from exc


class MineruClient:
    """
    调用 MinerU OCR API 的客户端。

    接口列表：
      POST /api/v1/admin/ocr/tasks              提交解析任务
      GET  /api/v1/admin/ocr/tasks/{task_id}         查询任务状态
      GET  /api/v1/admin/ocr/tasks/{task_id}/result  获取 Markdown 结果
      GET  /api/v1/admin/ocr/tasks/{task_id}/logs    获取任务日志
      DELETE /api/v1/admin/ocr/tasks/{task_id}       取消正在运行/排队中的解析任务
      GET  /api/v1/admin/ocr/files/{file_path}       下载输出文件
      POST /api/v1/admin/documents/{document_id}/parse/mineru  对已有文献启动解析

    统一响应契约：
      {"code": "OK", "message": "...", "data": ..., "request_id": "..."}
    业务方法统一解包并返回内部 data；协议异常抛出 MineruResponseError /
    MineruBusinessError，由调用方转换成受控的 HTTP 错误。
    """


    def __init__(self, base_url: str | None = None, timeout: float = 600):


        self.base_url = (base_url or settings.mineru_api_url).rstrip("/")

        self.api_base_url = f"{self.base_url}/api/v1"
        self.timeout = timeout

    def _unwrap_envelope(self, resp: httpx.Response) -> Any:

        try:
            payload = resp.json()
        except ValueError as exc:

            raise MineruResponseError("MinerU OCR 服务返回了非 JSON 响应") from exc

        if not isinstance(payload, dict):
            raise MineruResponseError("MinerU OCR 服务响应不是 JSON 对象")

        if payload.get("code") != "OK":

            message = payload.get("message") or "MinerU OCR 服务返回业务错误"

            raise MineruBusinessError(message)

        if "data" not in payload:
            raise MineruResponseError("MinerU OCR 服务成功响应缺少 data 字段")

        return payload["data"]

    async def health_check(self) -> dict:
        """健康检查（上游 /health 不使用统一 envelope，原样返回 JSON）"""


        async with httpx.AsyncClient(timeout=10, trust_env=False, verify=False) as client:

            resp = await client.get(f"{self.base_url}/health")

            _raise_for_status(resp)

            return resp.json()

    async def submit_task(
        self,
        file_path: str | Path,
        document_id: str | None = None,
        mode: str = "ocr",
        backend: str = "pipeline",
        language: str = "ch",
    ) -> dict:
        """
        提交 PDF/图片文件到 MinerU OCR API 进行解析。

        Args:
            file_path: 本地文件路径
            document_id: 关联的文献 ID（可选）
            mode: 解析模式 auto/ocr/txt
            backend: 后端引擎 pipeline/hybrid-engine/vlm-engine
            language: 语言 ch/en 等

        Returns:
            解包后的任务 data dict（包含 task_id）
        """

        file_path = Path(file_path)
        async with httpx.AsyncClient(timeout=self.timeout, trust_env=False, verify=False) as client:

            backend = normalize_ocr_backend(backend)

            data = {
                "mode": mode,
                "backend": backend,
                "language": language,
            }

            if document_id:
                data["document_id"] = document_id



            with open(file_path, "rb") as f:

                resp = await client.post(
                    f"{self.api_base_url}/admin/ocr/tasks",
                    files={"file": (file_path.name, f)},
                    data=data,
                )
            _raise_for_status(resp)

            return self._unwrap_envelope(resp)

    async def get_task_status(self, task_id: str) -> dict:
        """
        查询任务状态。

        状态流转：pending → running → success / failed
        """
        async with httpx.AsyncClient(timeout=30, trust_env=False, verify=False) as client:

            resp = await client.get(f"{self.api_base_url}/admin/ocr/tasks/{task_id}")
            _raise_for_status(resp)
            return self._unwrap_envelope(resp)

    async def get_result(self, task_id: str) -> dict:
        """获取解析结果（Markdown 内容和文件列表）"""
        async with httpx.AsyncClient(timeout=60, trust_env=False, verify=False) as client:
            resp = await client.get(f"{self.api_base_url}/admin/ocr/tasks/{task_id}/result")
            _raise_for_status(resp)
            return self._unwrap_envelope(resp)

    async def get_logs(self, task_id: str) -> str:
        """获取任务执行日志"""
        async with httpx.AsyncClient(timeout=30, trust_env=False, verify=False) as client:
            resp = await client.get(f"{self.api_base_url}/admin/ocr/tasks/{task_id}/logs")
            _raise_for_status(resp)

            return resp.text

    async def cancel_task(self, task_id: str) -> dict:
        """取消一个正在运行/排队中的 MinerU 解析任务。

        MinerU API 会立即终止对应子进程（连同 vllm 子进程树，释放 GPU 显存），
        并把任务置为 cancelled。任务已结束（success/failed/cancelled）时幂等返回。
        """
        async with httpx.AsyncClient(timeout=30, trust_env=False, verify=False) as client:

            resp = await client.delete(f"{self.api_base_url}/admin/ocr/tasks/{task_id}")
            _raise_for_status(resp)
            return self._unwrap_envelope(resp)

    async def download_file(self, file_path: str) -> bytes:
        """下载输出目录中的文件（图片、Markdown 等）"""
        async with httpx.AsyncClient(timeout=60, trust_env=False, verify=False) as client:
            resp = await client.get(f"{self.api_base_url}/admin/ocr/files/{file_path}")
            _raise_for_status(resp)

            return resp.content

    async def parse_existing_document(
        self,
        document_id: str,
        file_name: str,
        mode: str = "ocr",
        backend: str = "pipeline",
        language: str = "ch",
    ) -> dict:
        """
        对后端已有的文献启动 MinerU 解析。
        文件必须已存在于 MinerU input 目录中。
        """
        async with httpx.AsyncClient(timeout=self.timeout, trust_env=False, verify=False) as client:

            resp = await client.post(
                f"{self.api_base_url}/admin/documents/{document_id}/parse/mineru",
                json={
                    "file_name": file_name,
                    "mode": mode,
                    "backend": backend,
                    "language": language,
                },
            )
            _raise_for_status(resp)
            return self._unwrap_envelope(resp)

    async def wait_for_result(
        self,
        task_id: str,
        poll_interval: float = 3,
        max_wait: float = 3600,
        cancel_check: Callable[[], Awaitable[bool]] | None = None,
        on_poll: Callable[[], Awaitable[None]] | None = None,
    ) -> dict:
        """
        轮询等待任务完成，返回解包后的任务状态 data。

        Args:
            task_id: 任务 ID
            poll_interval: 轮询间隔秒数
            max_wait: 最大等待秒数（大 PDF 建议 3600）
            on_poll: 每轮轮询前回调一次，供调用方刷新任务心跳/进度（回调内部自行节流）
        """
        elapsed = 0.0

        while elapsed < max_wait:

            if on_poll is not None:
                try:
                    await on_poll()
                except Exception:
                    logging.getLogger(__name__).debug("on_poll 心跳回调失败", exc_info=True)

            if cancel_check is not None and await cancel_check():
                raise TaskCancelledError(f"MinerU OCR 任务已被取消: task_id={task_id}")

            result = await self.get_task_status(task_id)

            status = result.get("status")

            if status in ("success", "failed"):
                return result

            if status == "cancelled":
                raise TaskCancelledError(f"MinerU OCR 任务已被取消: task_id={task_id}")

            await asyncio.sleep(poll_interval)
            elapsed += poll_interval

        raise TimeoutError(f"MinerU OCR 任务超时: task_id={task_id}, 已等待 {max_wait}s")

    async def submit_and_wait(
        self,
        file_path: str | Path,
        document_id: str | None = None,
        mode: str = "ocr",
        backend: str = "pipeline",
        language: str = "ch",
        cancel_check: Callable[[], Awaitable[bool]] | None = None,
        on_submit: Callable[[str], Awaitable[None]] | None = None,
        on_poll: Callable[[], Awaitable[None]] | None = None,
        max_wait: float = 3600,
    ) -> dict:
        """
        一站式调用：提交文件 → 等待完成 → 返回结果。

        on_submit 在任务提交后、开始轮询前回调（参数为 MinerU task_id），
        供调用方持久化 MinerU task_id，以便删除任务时调用 cancel_task 真正取消解析。
        on_poll 每轮轮询前回调一次，供调用方刷新任务心跳。
        """

        submit_resp = await self.submit_task(file_path, document_id, mode, backend, language)

        task_id = submit_resp["task_id"]

        if on_submit is not None:
            await on_submit(task_id)

        status_resp = await self.wait_for_result(
            task_id, cancel_check=cancel_check, on_poll=on_poll, max_wait=max_wait
        )


        if status_resp.get("status") == "success":

            result = await self.get_result(task_id)

            return {"task_id": task_id, "status": "success", "result": result}


        logs = await self.get_logs(task_id)

        error = status_resp.get("message") or status_resp.get("error") or "unknown error"
        return {"task_id": task_id, "status": "failed", "error": error, "logs": logs}



mineru_client = MineruClient()
