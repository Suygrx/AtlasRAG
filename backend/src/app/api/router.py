from fastapi import APIRouter

from app.api.admin.router import router as admin_router
from app.api.auth.router import router as auth_router
from app.api.chat.router import router as chat_router
from app.api.docent.router import router as docent_router
from app.api.graph.router import router as graph_router
from app.api.internal.router import router as internal_router
from app.api.metrics.router import router as metrics_router
from app.api.multimodal.router import router as multimodal_router
from app.api.research.router import router as research_router
from app.api.search.router import router as search_router
from app.api.user.router import router as user_router

api_router = APIRouter(prefix="/api/v1")

api_router.include_router(auth_router)
api_router.include_router(chat_router)
api_router.include_router(search_router)
api_router.include_router(graph_router)
api_router.include_router(multimodal_router)
api_router.include_router(user_router)
api_router.include_router(metrics_router)
api_router.include_router(research_router)
api_router.include_router(docent_router)
api_router.include_router(admin_router)
api_router.include_router(internal_router)
