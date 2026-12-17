"""后台管理总路由。

统一施加管理员角色校验，并挂载已实现的 OCR 与知识库子路由；其他管理模块应在各自
子路由完成后再显式挂载，避免占位端点遮蔽真实实现。
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.admin.evaluation import router as evaluation_router
from app.api.admin.graph import router as graph_router
from app.api.admin.knowledge import router as knowledge_router
from app.api.admin.management import router as management_router
from app.api.admin.models import router as models_router
from app.api.admin.skills import router as skills_router
from app.api.admin.tasks import router as tasks_router
from app.api.admin.users import router as users_router
from app.api.model.ocr import router as ocr_router
from app.core.deps import require_roles
from app.db.postgres import get_db
from app.services.operation_log_service import OperationLogService, log_admin_operation

admin_required = Depends(require_roles("knowledge_admin", "system_admin"))


router = APIRouter(
    prefix="/admin",
    tags=["后台管理"],
    dependencies=[Depends(require_roles("knowledge_admin", "system_admin")), Depends(log_admin_operation)],
)
router.include_router(management_router)
router.include_router(users_router)
router.include_router(tasks_router)
router.include_router(models_router)
router.include_router(skills_router)
router.include_router(ocr_router)
router.include_router(knowledge_router)
router.include_router(graph_router)
router.include_router(evaluation_router)


@router.get("/operation-logs", summary="查询管理操作日志")
async def list_operation_logs(
    db: Annotated[AsyncSession, Depends(get_db)],
    _user: dict = admin_required,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
):
    logs, total = await OperationLogService.list_logs(page=page, page_size=page_size)
    return {"logs": logs, "page": page, "page_size": page_size, "total": total}
