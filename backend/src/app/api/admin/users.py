"""超级管理员用户管理与数据总览接口。"""

from datetime import datetime, time
from typing import Annotated
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.deps import require_roles
from app.db.postgres import get_db
from app.repositories.metrics import MetricEventRepository
from app.repositories.user import UserRepository
from app.services.user_service import UserService, public_user, roles_for_frontend_role

router = APIRouter(tags=["用户管理"])
DatabaseSession = Annotated[AsyncSession, Depends(get_db)]
admin_required = Depends(require_roles("knowledge_admin", "system_admin"))
super_admin_required = Depends(require_roles("super_admin"))
LOCAL_TIMEZONE = ZoneInfo("Asia/Shanghai")


class UserCreateRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    phone: str = Field(min_length=11, max_length=11, pattern=r"^1[3-9]\d{9}$")
    password: str = Field(min_length=8, max_length=64)
    display_name: str | None = Field(default=None, min_length=1, max_length=64)
    role: str = Field(default="visitor")


class UserUpdateRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    phone: str | None = Field(default=None, min_length=11, max_length=11, pattern=r"^1[3-9]\d{9}$")
    password: str | None = Field(default=None, min_length=8, max_length=64)
    display_name: str | None = Field(default=None, min_length=1, max_length=64)
    role: str | None = None
    status: str | None = Field(default=None, pattern="^(active|disabled)$")
@router.get("/users", summary="查询平台用户")
async def list_users(
    db: DatabaseSession,
    _user: dict = admin_required,
    search: str | None = Query(default=None, max_length=64),
    role: str | None = Query(default=None, pattern="^(visitor|researcher|docent|admin|superadmin)$"),
    user_status: str | None = Query(default=None, alias="status", pattern="^(active|disabled)$"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
):
    try:
        users, total = await UserService(db).list_users(
            search=search,
            role=role,
            user_status=user_status,
            page=page,
            page_size=page_size,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
    return {"users": users, "total": total, "page": page, "page_size": page_size}


@router.get("/users/{user_id}", summary="查询用户详情")
async def get_user(user_id: str, db: DatabaseSession, _user: dict = super_admin_required):
    row = await UserService(db).get_by_id(user_id)
    if row is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="用户不存在")
    return {"user": public_user(row)}


@router.post("/users", status_code=status.HTTP_201_CREATED, summary="新增用户")
async def create_user(payload: UserCreateRequest, db: DatabaseSession, _user: dict = super_admin_required):
    try:
        row = await UserService(db).create(
            phone=payload.phone,
            password=payload.password,
            roles=roles_for_frontend_role(payload.role),
            display_name=payload.display_name,
        )
    except ValueError as exc:
        error_status = (
            status.HTTP_409_CONFLICT
            if str(exc) == "该手机号已注册"
            else status.HTTP_422_UNPROCESSABLE_ENTITY
        )
        raise HTTPException(status_code=error_status, detail=str(exc)) from exc
    return {"user": public_user(row)}


@router.put("/users/{user_id}", summary="修改用户信息与权限")
async def update_user(
    user_id: str,
    payload: UserUpdateRequest,
    db: DatabaseSession,
    current_user: dict = super_admin_required,
):
    try:
        row = await UserService(db).update(
            user_id=user_id,
            current_user_id=str(current_user.get("sub") or ""),
            phone=payload.phone,
            display_name=payload.display_name,
            roles=roles_for_frontend_role(payload.role) if payload.role is not None else None,
            user_status=payload.status,
            password=payload.password,
        )
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        error_status = (
            status.HTTP_409_CONFLICT
            if str(exc) == "该手机号已注册"
            else status.HTTP_422_UNPROCESSABLE_ENTITY
        )
        raise HTTPException(status_code=error_status, detail=str(exc)) from exc
    return {"user": public_user(row)}


@router.delete("/users/{user_id}", summary="删除用户")
async def delete_user(
    user_id: str,
    db: DatabaseSession,
    current_user: dict = super_admin_required,
):
    try:
        row = await UserService(db).delete(
            user_id=user_id,
            current_user_id=str(current_user.get("sub") or ""),
        )
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return {"deleted": row.id}


@router.get("/overview", summary="平台数据总览")
async def platform_overview(db: DatabaseSession, _user: dict = super_admin_required):
    now = datetime.now(LOCAL_TIMEZONE)
    today = now.date()
    day_start = datetime.combine(today, time.min, tzinfo=LOCAL_TIMEZONE)

    users = UserRepository(db)
    metrics = MetricEventRepository(db)
    total_users = await users.count_non_system()
    today_registered = await users.count_non_system(registered_since=day_start)
    today_visits = await metrics.count_by_type_and_date("visit", today)
    today_chats = await metrics.count_by_type_and_date("chat", today)
    return {
        "date": today.isoformat(),
        "timezone": "Asia/Shanghai",
        "total_registered_users": total_users,
        "today_registered_users": today_registered,
        "today_visits": today_visits,
        "today_chat_count": today_chats,
    }
