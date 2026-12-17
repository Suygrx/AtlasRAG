"""后台管理接口统一导出。"""

from app.api.admin.knowledge import router as knowledge_router
from app.api.admin.router import router

__all__ = ["knowledge_router", "router"]
