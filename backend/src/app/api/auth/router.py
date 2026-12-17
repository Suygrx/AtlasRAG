"""手机号注册与登录接口。"""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.security import create_access_token, create_refresh_token, decode_token
from app.db.postgres import get_db
from app.models.user import User
from app.repositories.user import UserRepository
from app.services.user_service import UserService, public_user, token_payload

router = APIRouter(prefix="/auth", tags=["认证"])
settings = get_settings()


class PhoneRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    phone: str = Field(min_length=11, max_length=11, pattern=r"^1[3-9]\d{9}$")


class PasswordRequest(BaseModel):
    password: str = Field(min_length=8, max_length=64)
    confirm_password: str = Field(min_length=8, max_length=64)

    @model_validator(mode="after")
    def passwords_match(self):
        if self.password != self.confirm_password:
            raise ValueError("两次输入的密码不一致")
        return self


class RegisterRequest(PhoneRequest, PasswordRequest):
    display_name: str | None = Field(default=None, min_length=1, max_length=64)


class LoginRequest(PhoneRequest):
    password: str = Field(min_length=1, max_length=64)


class PhoneCheckResponse(BaseModel):
    valid: bool = True
    available: bool


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    expires_in: int
    user: dict


class RefreshRequest(BaseModel):
    refresh_token: str = Field(min_length=1)


def _token_response(row) -> TokenResponse:
    payload = token_payload(row)
    return TokenResponse(
        access_token=create_access_token(payload),
        refresh_token=create_refresh_token(payload),
        expires_in=settings.access_token_expire_minutes * 60,
        user=public_user(row),
    )


async def _validated_user_from_refresh(token: str, db: AsyncSession) -> User:
    """校验刷新令牌并返回仍可用的用户；任何失败都统一转换为 401。"""
    try:
        payload = decode_token(token)
    except Exception:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="刷新凭证无效")
    if payload.get("type") != "refresh":
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="刷新凭证类型无效")

    user_id = str(payload.get("sub") or "")
    user = await UserRepository(db).get_by_id(user_id)
    if (
        user is None
        or user.status != "active"
        or payload.get("token_version") != user.token_version
    ):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="刷新凭证已失效")
    return user


@router.post("/phone/check", response_model=PhoneCheckResponse, summary="校验手机号是否可注册")
async def check_phone(req: PhoneRequest, db: Annotated[AsyncSession, Depends(get_db)]):
    available = await UserService(db).phone_available(req.phone)
    return PhoneCheckResponse(available=available)


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED, summary="手机号注册")
async def register(req: RegisterRequest, db: Annotated[AsyncSession, Depends(get_db)]):
    try:
        row = await UserService(db).create(
            phone=req.phone,
            password=req.password,
            roles=["visitor"],
            display_name=req.display_name,
        )
    except ValueError as exc:
        error_status = (
            status.HTTP_409_CONFLICT
            if str(exc) == "该手机号已注册"
            else status.HTTP_422_UNPROCESSABLE_ENTITY
        )
        raise HTTPException(status_code=error_status, detail=str(exc)) from exc
    return _token_response(row)


@router.post("/login", response_model=TokenResponse, summary="手机号密码登录")
async def login(req: LoginRequest, db: Annotated[AsyncSession, Depends(get_db)]):
    try:
        row = await UserService(db).authenticate(phone=req.phone, password=req.password)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc
    return _token_response(row)


@router.post("/refresh", response_model=TokenResponse, summary="刷新访问令牌")
async def refresh_token(req: RefreshRequest, db: Annotated[AsyncSession, Depends(get_db)]):
    """使用刷新令牌换取新的访问令牌；刷新后同时轮换刷新令牌，实现滑动会话。"""
    user = await _validated_user_from_refresh(req.refresh_token, db)
    return _token_response(user)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout():
    return None
