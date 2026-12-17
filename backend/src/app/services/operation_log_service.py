"""管理操作审计日志服务。"""

from __future__ import annotations

import logging
import re
from typing import Annotated, Any

from fastapi import BackgroundTasks, Depends, Request

from app.core.deps import get_current_user
from app.db.postgres import async_session
from app.models.knowledge import OperationLog, new_prefixed_id
from app.repositories.operation_log import OperationLogRepository

logger = logging.getLogger(__name__)

_WRITE_METHODS = {"POST", "PUT", "DELETE"}
_ADMIN_PREFIX = "/api/v1/admin/"


class OperationLogService:
    """把管理写操作写入 operation_logs，避免在接口响应中返回原文。"""

    @staticmethod
    async def record(
        *,
        user: dict,
        method: str,
        path: str,
        detail: dict[str, Any] | None = None,
    ) -> None:
        target_type, target_id = _parse_target(path)
        log = OperationLog(
            log_id=new_prefixed_id("op"),
            user_id=_user_id(user),
            action=f"{method} {_action_name(path)}",
            target_type=target_type,
            target_id=target_id,
            detail={"path": path, **(detail or {})},
        )
        async with async_session() as session:
            await OperationLogRepository(session).add(log)
            await session.commit()

    @staticmethod
    async def list_logs(*, page: int = 1, page_size: int = 20) -> tuple[list[dict[str, Any]], int]:
        async with async_session() as session:
            repo = OperationLogRepository(session)
            total = await repo.count_all()
            rows = await repo.list_paginated(page=page, page_size=page_size)
            return [OperationLogService.out(row) for row in rows], total

    @staticmethod
    def out(row: OperationLog) -> dict[str, Any]:
        return {
            "log_id": row.log_id,
            "user_id": row.user_id,
            "action": row.action,
            "target_type": row.target_type,
            "target_id": row.target_id,
            "detail": row.detail or {},
            "created_at": row.created_at,
        }


async def _safe_record(*, user: dict, method: str, path: str) -> None:
    try:
        await OperationLogService.record(user=user, method=method, path=path)
    except Exception as exc:
        logger.warning("operation log write failed: %s", exc)

async def log_admin_operation(
    request: Request,
    user: Annotated[dict, Depends(get_current_user)],
    background_tasks: BackgroundTasks,
) -> None:
    """FastAPI 依赖；管理写操作成功后由 BackgroundTasks 落审计日志。"""
    if request.method not in _WRITE_METHODS or not request.url.path.startswith(_ADMIN_PREFIX):
        return
    background_tasks.add_task(
        _safe_record,
        user=user,
        method=request.method,
        path=request.url.path,
    )


def _parse_target(path: str) -> tuple[str, str]:
    relative = path[len(_ADMIN_PREFIX):] if path.startswith(_ADMIN_PREFIX) else path.strip("/")
    segments = [segment for segment in relative.split("/") if segment]
    if not segments:
        return "admin", path
    if segments[0] in {"documents", "evaluation", "dictionaries", "metadata", "graph"}:
        target_type = segments[0]
        target_id = segments[1] if len(segments) > 1 else path
    elif segments[0] == "knowledge" and len(segments) >= 3 and segments[1] == "databases":
        target_type = "knowledge_base"
        target_id = segments[2]
    else:
        target_type = segments[0]
        target_id = segments[1] if len(segments) > 1 else path
    return target_type, target_id


def _action_name(path: str) -> str:
    relative = path.removeprefix(_ADMIN_PREFIX)
    return re.sub(r"/[0-9a-fA-F-]{8,}", "/{id}", relative).strip("/") or "admin"


def _user_id(user: dict) -> str | None:
    value = user.get("sub") or user.get("uid") or user.get("username")
    return str(value) if value else None
