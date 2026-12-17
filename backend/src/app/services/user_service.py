"""手机号用户注册、认证与超级管理服务。"""

from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import hash_password, verify_password
from app.models.user import User
from app.repositories.user import UserRepository

CHINA_PHONE_RE = re.compile(r"^1[3-9]\d{9}$")
PASSWORD_RE = re.compile(r"^(?=.*[A-Za-z])(?=.*\d).{8,64}$")
ALLOWED_BACKEND_ROLES = {"visitor", "docent", "researcher", "knowledge_admin", "system_admin", "super_admin"}
SUPER_ADMIN_ROLES = ["super_admin", "knowledge_admin", "system_admin"]


def normalize_phone(phone: str) -> str:
    value = phone.strip()
    if not CHINA_PHONE_RE.fullmatch(value):
        raise ValueError("请输入正确的手机号")
    return value


def validate_password(password: str) -> None:
    if not PASSWORD_RE.fullmatch(password):
        raise ValueError("密码需为 8-64 位，且同时包含字母和数字")


def validate_roles(roles: list[str]) -> list[str]:
    if not roles or len(roles) != len(set(roles)):
        raise ValueError("请至少选择一个有效角色")
    invalid = set(roles) - ALLOWED_BACKEND_ROLES
    if invalid:
        raise ValueError(f"不支持的角色: {', '.join(sorted(invalid))}")
    return list(dict.fromkeys(roles))


def frontend_role(roles: list[str]) -> str:
    role_set = set(roles)
    if "super_admin" in role_set:
        return "superadmin"
    if role_set & {"knowledge_admin", "system_admin"}:
        return "admin"
    if "researcher" in role_set:
        return "researcher"
    if "docent" in role_set:
        return "docent"
    return "visitor"


def roles_for_frontend_role(role: str) -> list[str]:
    if role == "superadmin":
        return SUPER_ADMIN_ROLES.copy()
    if role == "admin":
        return ["knowledge_admin", "system_admin"]
    if role in {"visitor", "docent", "researcher"}:
        return [role]
    raise ValueError("不支持的角色")


def default_display_name(phone: str) -> str:
    return f"{phone[:3]}****{phone[-4:]}"


def public_user(row: User) -> dict[str, Any]:
    return {
        "id": row.id,
        "user_id": row.id,
        "username": row.display_name or default_display_name(row.phone),
        "display_name": row.display_name or default_display_name(row.phone),
        "phone": row.phone,
        "roles": list(row.roles or []),
        "role": frontend_role(list(row.roles or [])),
        "status": row.status,
        "is_system": row.is_system,
        "last_login_at": row.last_login_at,
        "created_at": row.created_at,
    }


def token_payload(row: User) -> dict[str, Any]:
    display_name = row.display_name or default_display_name(row.phone)
    roles = list(row.roles or [])
    return {
        "sub": row.id,
        "uid": row.id,
        "phone": row.phone,
        "username": display_name,
        "roles": roles,
        "role": frontend_role(roles),
        "token_version": row.token_version,
    }


def _new_user_id() -> str:
    return f"usr_{uuid.uuid4().hex[:24]}"


def _is_super_admin(row: User) -> bool:
    return "super_admin" in set(row.roles or [])


class UserService:
    def __init__(self, db: AsyncSession):
        self.db = db
        self.users = UserRepository(db)

    async def get_by_phone(self, phone: str) -> User | None:
        phone = normalize_phone(phone)
        return await self.users.get_by_phone(phone)

    async def get_by_id(self, user_id: str) -> User | None:
        return await self.users.get_by_id(user_id)

    async def phone_available(self, phone: str) -> bool:
        return await self.get_by_phone(phone) is None

    async def create(
        self,
        *,
        phone: str,
        password: str,
        roles: list[str],
        display_name: str | None = None,
        is_system: bool = False,
    ) -> User:
        phone = normalize_phone(phone)
        validate_password(password)
        roles = validate_roles(roles)
        if await self.get_by_phone(phone) is not None:
            raise ValueError("该手机号已注册")

        row = User(
            id=_new_user_id(),
            phone=phone,
            password_hash=hash_password(password),
            display_name=(display_name or default_display_name(phone)).strip()[:64],
            roles=roles,
            is_system=is_system,
        )
        try:
            await self.users.add(row)
            await self.db.commit()
        except IntegrityError as exc:
            await self.db.rollback()
            raise ValueError("该手机号已注册") from exc
        return row

    async def authenticate(self, *, phone: str, password: str) -> User:
        row = await self.get_by_phone(phone)
        if row is None or not verify_password(password, row.password_hash):
            raise LookupError("手机号或密码错误")
        if row.status != "active":
            raise LookupError("账号已被禁用，请联系管理员")
        row.last_login_at = datetime.now(UTC)
        await self.db.commit()
        return row

    async def list_users(
        self,
        *,
        search: str | None = None,
        role: str | None = None,
        user_status: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[dict[str, Any]], int]:
        if user_status and user_status not in {"active", "disabled"}:
            raise ValueError("无效的用户状态")
        backend_roles = roles_for_frontend_role(role) if role else None
        rows, total = await self.users.list_users(
            search=search,
            backend_roles=backend_roles,
            user_status=user_status,
            page=page,
            page_size=page_size,
        )
        return [public_user(row) for row in rows], total

    async def active_super_admin_count(self, *, exclude_id: str | None = None) -> int:
        return await self.users.count_active_super_admins(exclude_id=exclude_id)

    async def update(
        self,
        *,
        user_id: str,
        current_user_id: str,
        phone: str | None = None,
        display_name: str | None = None,
        roles: list[str] | None = None,
        user_status: str | None = None,
        password: str | None = None,
    ) -> User:
        row = await self.get_by_id(user_id)
        if row is None:
            raise LookupError("用户不存在")

        next_phone = normalize_phone(phone) if phone is not None else row.phone
        if next_phone != row.phone and await self.get_by_phone(next_phone) is not None:
            raise ValueError("该手机号已注册")
        next_roles = validate_roles(roles) if roles is not None else list(row.roles or [])
        if user_status is not None and user_status not in {"active", "disabled"}:
            raise ValueError("无效的用户状态")
        next_status = user_status or row.status

        is_self = row.id == current_user_id
        if is_self and (roles is not None or user_status is not None):
            raise ValueError("不能修改当前登录账号的角色或状态")
        loses_super_admin = _is_super_admin(row) and (
            not _is_super_admin_roles(next_roles) or next_status != "active"
        )
        if loses_super_admin and await self.active_super_admin_count(exclude_id=row.id) == 0:
            raise ValueError("系统至少需要保留一个可用的超级管理员")

        if phone is not None:
            row.phone = next_phone
        if display_name is not None:
            value = display_name.strip()
            if not value:
                value = default_display_name(next_phone)
            row.display_name = value[:64]
        if roles is not None:
            row.roles = next_roles
        if user_status is not None:
            row.status = next_status
        if password is not None:
            validate_password(password)
            row.password_hash = hash_password(password)
        row.token_version += 1
        await self.db.commit()
        return row

    async def delete(self, *, user_id: str, current_user_id: str) -> User:
        row = await self.get_by_id(user_id)
        if row is None:
            raise LookupError("用户不存在")
        if row.id == current_user_id:
            raise ValueError("不能删除当前登录账号")
        if _is_super_admin(row) and await self.active_super_admin_count(exclude_id=row.id) == 0:
            raise ValueError("系统至少需要保留一个可用的超级管理员")
        row.deleted_at = datetime.now(UTC)
        row.token_version += 1
        await self.db.commit()
        return row


def _is_super_admin_roles(roles: list[str]) -> bool:
    return "super_admin" in set(roles)
