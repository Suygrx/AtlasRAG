from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import decode_token
from app.db.postgres import get_db
from app.repositories.user import UserRepository
from app.services.user_service import frontend_role

security_scheme = HTTPBearer()

"获取用户的身份"
async def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials, Depends(security_scheme)],
    db: Annotated[AsyncSession, Depends(get_db)],
) -> dict:
    try:
        payload = decode_token(credentials.credentials)
        if payload.get("type") != "access":
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="无效的令牌类型")
        user_id = str(payload.get("sub") or "")
        user = await UserRepository(db).get_by_id(user_id)
        if (
            user is None
            or user.status != "active"
            or payload.get("token_version") != user.token_version
        ):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="令牌无效或已过期")
        return {
            "sub": user.id,
            "uid": user.id,
            "phone": user.phone,
            "username": user.display_name,
            "roles": list(user.roles or []),
            "role": frontend_role(list(user.roles or [])),
            "token_version": user.token_version,
        }
    except Exception:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="令牌无效或已过期")


def require_roles(*roles: str):
    async def checker(user: Annotated[dict, Depends(get_current_user)]) -> dict:
        user_roles = user.get("roles", [])
        if not any(r in user_roles for r in roles):
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="权限不足")
        return user
    return checker
