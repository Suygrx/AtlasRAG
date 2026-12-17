"""超级管理员模型管理接口。

管理员基础上新增的能力：查看项目全部模型状态、停用/启用模型。
停用后的模型在管理员选择模型时标记为不可用。
"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.deps import require_roles
from app.db.postgres import get_db
from app.services.chat_model_service import (
    ChatModelNotFoundError,
    KEEP_CHAT_MODEL,
    ModuleModelNotFoundError,
    get_chat_model_config,
    set_chat_model_config,
)
from app.services.model_registry import (
    ChatModelTypeError,
    ModelNotFoundError,
    list_model_statuses,
    server_status,
    set_model_enabled,
    test_chat_model,
)

router = APIRouter(tags=["模型管理"])
DatabaseSession = Annotated[AsyncSession, Depends(get_db)]
super_admin_required = Depends(require_roles("super_admin"))


class ModelStatusUpdate(BaseModel):
    enabled: bool


class ChatModelTestRequest(BaseModel):
    message: str = Field(
        default="你好，请用一句话回复确认模型可用。",
        min_length=1,
        max_length=2000,
    )


class ChatModelSelectRequest(BaseModel):


    model_key: str | None = None



    module_models: dict[str, str | None] | None = None


@router.get("/models", summary="列出项目全部模型及状态")
async def list_models(db: DatabaseSession, _user: dict = super_admin_required):
    """返回全部模型的状态（启用/停用、在线可用性、错误信息）。"""
    models = await list_model_statuses(db)
    return {"models": models}


@router.get("/models/server-status", summary="查询服务器 GPU 与模型资源占用状态")
async def server_status_api(db: DatabaseSession, _user: dict = super_admin_required):
    """返回三张 GPU 卡的显存占用/剩余、当前项目全部模型的卡位与估算显存，以及任务概况。

    数据来自宿主机 nvidia-smi（后端需具备 GPU 或挂载 NVIDIA 运行时才能读到真实值），
    模型卡位来自环境配置（gpu_*_device），估算显存仅供展示。
    """
    return await server_status(db)


@router.post("/models/{model_key}/chat-test", summary="向对话模型发送测试消息")
async def test_chat_model_api(
    model_key: str,
    payload: ChatModelTestRequest,
    db: DatabaseSession,
    _user: dict = super_admin_required,
):
    """验证对话模型连通性与生成能力，返回回复内容、耗时与 token 用量。"""
    try:
        result = await test_chat_model(db, model_key, payload.message)
    except ModelNotFoundError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"模型不存在: {model_key}")
    except ChatModelTypeError:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"模型不是对话模型: {model_key}")
    return result


@router.put("/models/{model_key}/status", summary="停用或启用模型")
async def update_model_status(
    model_key: str,
    payload: ModelStatusUpdate,
    db: DatabaseSession,
    _user: dict = super_admin_required,
):
    """停用后管理员在模型选择列表中不可选用该模型。"""
    try:
        result = await set_model_enabled(db, model_key, payload.enabled)
    except ModelNotFoundError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"模型不存在: {model_key}")
    return {"model": result}


@router.get("/chat-model", summary="查询对话模型配置")
async def get_chat_model_api(db: DatabaseSession, _user: dict = super_admin_required):
    """返回对话管理当前选择（None = 跟随部署默认）与全部可选对话模型。"""
    return await get_chat_model_config(db)


@router.put("/chat-model", summary="切换对话模型")
async def set_chat_model_api(
    payload: ChatModelSelectRequest,
    db: DatabaseSession,
    _user: dict = super_admin_required,
):
    """选择对话模型/模块模型后，用户端对话链路即使用该模型（下一次请求生效）。

    - model_key 未提供（对话管理面板已移除对话模型卡片，保存只带 module_models）
      时不改动现有对话模型选择；显式传 None 表示清除选择，恢复跟随部署默认；
    - module_models 可同时更新检索分类/问题分类/输出/答案复审四个模块的专属模型；
    - 所选模型必须处于启用状态，停用模型返回 400。
    """
    model_key = payload.model_key if "model_key" in payload.model_fields_set else KEEP_CHAT_MODEL
    try:
        config = await set_chat_model_config(db, model_key, payload.module_models)
    except (ChatModelNotFoundError, ModuleModelNotFoundError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"模型不存在或不可选: {exc}")
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    return {"config": config}
