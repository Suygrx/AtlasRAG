"""超级管理员任务管理接口。

在知识库管理下方提供平台级任务管理：查看全部任务（任务类型/状态/提交人/提交时间）、
删除任务并回滚文档状态。任务按串行队列执行，正在执行的任务不允许删除或被打断。
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.deps import require_roles
from app.db.postgres import get_db
from app.services.management_service import ManagementService
from app.tasks.knowledge import _dispatch_next_queued_task

router = APIRouter(tags=["任务管理"])
DatabaseSession = Annotated[AsyncSession, Depends(get_db)]
super_admin_required = Depends(require_roles("super_admin"))


@router.get("/task-management/tasks", summary="列出平台全部任务")
async def list_platform_tasks(
    db: DatabaseSession,
    _user: dict = super_admin_required,
    status: Annotated[str | None, Query(description="任务状态过滤")] = None,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=500)] = 100,
):
    """分页返回平台任务：任务类型、状态、提交人、提交时间与队列顺序。"""
    return await ManagementService(db).list_platform_tasks(
        status=status, page=page, page_size=page_size
    )


@router.delete("/task-management/tasks/{task_id}", summary="删除任务并回滚状态")
async def delete_platform_task(
    task_id: str,
    db: DatabaseSession,
    _user: dict = super_admin_required,
):
    """删除任务；排队任务取消并回滚为解析失败/入库失败，执行中任务终止并标记为失败。"""
    result = await ManagementService(db).delete_platform_task(task_id)

    await _dispatch_next_queued_task()
    return result
