import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse

from app.api.router import api_router
from app.core.config import get_settings
from app.core.observability import get_langfuse
from app.knowledge.base import KBNotFoundError, KBOperationError

settings = get_settings()
logger = logging.getLogger(__name__)


def _configure_app_logging() -> None:
    """给 `app.*` 命名空间装上 handler 并设定级别。

    本仓此前**没有任何 logging 配置**（全仓无 basicConfig / dictConfig / addHandler /
    setLevel），于是所有 `app.*` 的 `logger.info` 都被静默丢弃——Python 的 lastResort
    只把 WARNING 及以上写到 stderr。日志里唯一可见的 INFO 来自 SQLAlchemy 的
    `echo=settings.debug`，那是库自带 handler，与应用日志无关。

    后果是"为什么要降级"这类诊断（如意图门控校验违例时落的 INFO 级原始输出）
    在真实部署里完全不可见，等于静默失效。故在此显式配置一次。

    只作用于 `app` 命名空间：uvicorn 与 sqlalchemy 各自的 logger 都已自带 handler 且
    `propagate=False`，不会被本配置影响（也不会重复打印）。
    """
    level_name = str(getattr(settings, "log_level", "") or "INFO").strip().upper()
    app_logger = logging.getLogger("app")
    if not app_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        app_logger.addHandler(handler)
    app_logger.setLevel(getattr(logging, level_name, logging.INFO))


_configure_app_logging()


QUEUE_DISPATCH_INTERVAL_SECONDS = 5


COMMON_KB_RETRY_INTERVAL_SECONDS = 10


async def _queue_dispatch_loop() -> None:
    """串行任务队列调度循环。

    调度逻辑放在后端进程而不是 Celery worker 里，避免 worker 正在执行长任务
    （如 OCR 解析）时，调度任务与长任务共用一个 solo worker 而排队等待，
    导致排队任务迟迟不被投递。
    """
    from app.tasks.knowledge import _dispatch_next_queued_task

    while True:
        try:
            await _dispatch_next_queued_task()
        except Exception:
            logger.exception("任务队列调度失败")
        await asyncio.sleep(QUEUE_DISPATCH_INTERVAL_SECONDS)


async def _ensure_common_kb() -> None:
    """启动时确保系统知识库（常用知识库）存在，不存在则自动创建。

    数据库表结构由 Alembic 迁移建好后此检查才会成功；数据库或迁移暂未就绪时
    每 COMMON_KB_RETRY_INTERVAL_SECONDS 秒重试，直到创建成功后退出。
    """
    from app.db.postgres import async_session
    from app.services.knowledge_service import KnowledgeService

    while True:
        try:
            async with async_session() as session:
                await KnowledgeService(session).ensure_common_kb()
            return
        except Exception:
            logger.exception("系统知识库初始化失败，稍后重试")
        await asyncio.sleep(COMMON_KB_RETRY_INTERVAL_SECONDS)

OPENAPI_TAGS = [
    {"name": "认证", "description": "登录、刷新 Token 与当前用户身份接口"},
    {"name": "公共检索", "description": "面向用户端的关键词检索与语义检索接口"},
    {"name": "知识图谱", "description": "实体、关系与图谱查询接口"},
    {"name": "图文检索", "description": "图片检索与文搜图接口"},
    {"name": "用户端问答", "description": "Web 用户端对话与问答接口"},
    {"name": "研究人员工作台", "description": "研究检索、观点对比与导出接口"},
    {"name": "讲解员工作台", "description": "讲解内容生成与素材管理接口"},
    {"name": "后台管理", "description": "知识管理、用户管理、系统配置与运营接口"},
    {"name": "MinerU OCR", "description": "文献/PDF/图片 OCR 识别与 MinerU 解析任务接口"},
    {"name": "内部接口", "description": "仅供内网或服务间调用的调试、索引和 Agent 接口"},
]


def configure_openapi(app: FastAPI) -> None:
    def custom_openapi():
        if app.openapi_schema:
            return app.openapi_schema
        openapi_schema = get_openapi(
            title=app.title,
            version=app.version,
            description=app.description,
            routes=app.routes,
            tags=OPENAPI_TAGS,
        )
        openapi_schema.setdefault("components", {}).setdefault("securitySchemes", {})["BearerAuth"] = {
            "type": "http",
            "scheme": "bearer",
            "bearerFormat": "JWT",
        }
        for path, path_item in openapi_schema.get("paths", {}).items():
            if path == "/health":
                continue
            for operation in path_item.values():
                if isinstance(operation, dict):
                    operation.setdefault("security", [{"BearerAuth": []}])
        app.openapi_schema = openapi_schema
        return app.openapi_schema

    app.openapi = custom_openapi


@asynccontextmanager
async def lifespan(_app: FastAPI):




    logger.info(
        "应用启动 | app_env=%s debug=%s log_level=%s | workflow_mode=%s intent_gate=%s(gate_timeout=%ss) "
        "intake_graph=%s intent_confirm=%s aggregate_graph=%s composite_graph=%s parallel_graph=%s",
        settings.app_env,
        settings.debug,
        settings.log_level,
        settings.agent_workflow_mode,
        settings.agent_intent_gate,
        settings.intent_gate_timeout_seconds,
        settings.agent_intake_graph_mode,
        settings.agent_intent_confirm_mode,
        settings.agent_aggregate_graph_mode,
        settings.agent_composite_graph_mode,
        settings.agent_parallel_graph_mode,
    )
    get_langfuse()



    if get_settings().agent_intent_confirm_mode.strip().lower() == "active":
        from app.agent.graphs.checkpoint import checkpoint_enabled, init_checkpoint

        await init_checkpoint()



        logger.info(
            "HITL 检查点: %s",
            "ready（存疑时会挂起等用户确认）" if checkpoint_enabled() else "UNAVAILABLE —— 确认功能不会挂起",
        )
    common_kb_task = asyncio.create_task(_ensure_common_kb())
    dispatch_task = asyncio.create_task(_queue_dispatch_loop())
    yield
    for task in (common_kb_task, dispatch_task):
        task.cancel()
    for task in (common_kb_task, dispatch_task):
        try:
            await task
        except asyncio.CancelledError:
            pass
    from app.agent.graphs.checkpoint import close_checkpoint

    await close_checkpoint()
    lf = get_langfuse()
    if lf is not None:
        lf.flush()


def create_app() -> FastAPI:
    app = FastAPI(
        title="AtlasRAG V2.0 API",
        description="AtlasRAG V2.0 后端服务接口文档，包含用户端、研究端、讲解端、后台管理与 OCR 等接口。",
        version="0.1.0",
        docs_url="/docs" if settings.debug else None,
        redoc_url="/redoc" if settings.debug else None,
        openapi_url="/openapi.json" if settings.debug else None,
        swagger_ui_parameters={
            "docExpansion": "none",
            "displayRequestDuration": True,
            "filter": True,
            "persistAuthorization": True,
        },
        openapi_tags=OPENAPI_TAGS,
        lifespan=lifespan,
        contact={
            "name": "AtlasRAG V2.0 后端服务",
        },
    )

    async def _knowledge_not_found_handler(_request: Request, exc: KBNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_404_NOT_FOUND, content={"detail": str(exc)})

    async def _knowledge_operation_error_handler(_request: Request, exc: KBOperationError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content={"detail": str(exc)})

    app.add_exception_handler(KBNotFoundError, _knowledge_not_found_handler)
    app.add_exception_handler(KBOperationError, _knowledge_operation_error_handler)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if settings.debug else [],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router)
    configure_openapi(app)

    @app.get("/health")
    async def health_check():
        return {"status": "ok"}

    return app


app = create_app()
