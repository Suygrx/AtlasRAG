"""用户与平台统计事件相关 Repository。"""

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.user import User


class UserRepository:
    """封装 users 表访问；事务边界（commit/rollback）由调用方管理。"""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def get_by_id(self, user_id: str) -> User | None:
        """按用户 ID 查询未删除用户。"""
        result = await self.session.execute(
            select(User).where(User.id == user_id, User.deleted_at.is_(None))
        )
        return result.scalar_one_or_none()

    async def get_by_phone(self, phone: str) -> User | None:
        """按手机号查询未删除用户。"""
        result = await self.session.execute(
            select(User).where(User.phone == phone, User.deleted_at.is_(None))
        )
        return result.scalar_one_or_none()

    async def count_non_system(self, *, registered_since=None) -> int:
        """统计非系统注册用户数；registered_since 传入时只统计该时间之后注册的。"""
        stmt = select(func.count()).select_from(User).where(
            User.deleted_at.is_(None),
            User.is_system.is_(False),
        )
        if registered_since is not None:
            stmt = stmt.where(User.created_at >= registered_since)
        result = await self.session.execute(stmt)
        return int(result.scalar_one())

    async def count_active_super_admins(self, *, exclude_id: str | None = None) -> int:
        """统计在职超级管理员数量，可排除指定用户（用于"至少保留一人"校验）。"""
        conditions = [
            User.deleted_at.is_(None),
            User.status == "active",
            User.roles.contains(["super_admin"]),
        ]
        if exclude_id:
            conditions.append(User.id != exclude_id)
        result = await self.session.execute(select(func.count()).select_from(User).where(*conditions))
        return int(result.scalar_one())

    async def list_users(
        self,
        *,
        search: str | None = None,
        backend_roles: list[str] | None = None,
        user_status: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[User], int]:
        """分页查询用户与总数；角色筛选由服务层映射为 backend_roles 后传入。"""
        conditions = [User.deleted_at.is_(None)]
        if search:
            keyword = f"%{search.strip()}%"
            conditions.append(or_(User.phone.ilike(keyword), User.display_name.ilike(keyword)))
        if backend_roles:
            conditions.append(User.roles.contains(backend_roles))
        if user_status:
            conditions.append(User.status == user_status)

        total_result = await self.session.execute(
            select(func.count()).select_from(User).where(*conditions)
        )
        rows_result = await self.session.execute(
            select(User)
            .where(*conditions)
            .order_by(User.created_at.desc())
            .offset((page - 1) * page_size)
            .limit(page_size)
        )
        return list(rows_result.scalars().all()), int(total_result.scalar_one())

    async def add(self, user: User) -> User:
        """登记新用户（flush 以尽早暴露唯一约束冲突，commit 由调用方负责）。"""
        self.session.add(user)
        await self.session.flush()
        return user
