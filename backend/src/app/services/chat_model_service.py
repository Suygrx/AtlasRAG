"""对话模型管理服务。

支撑超级管理员"对话管理"：从对话模型清单（本地 Qwen2.5 两档 + 本地 vLLM
Qwen3-32B + DeepSeek 云端两档）中选择一个作为用户端对话使用的模型，
选择持久化到 system_settings。chat 路由每请求解析一次配置，经 agent.llm
的 ContextVar 覆盖注入整条对话链路。

设计要点：
- 未配置（value 为空）= 跟随部署级配置（.env 的 llm_model* 分级），行为与
  引入本功能前逐字一致；
- 所选模型被停用时，运行时安全回退部署默认并记录日志，不阻断对话。
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.llm import (
    MODULE_MODEL_NAMES,
    reset_chat_model_runtime,
    reset_module_models_runtime,
    set_chat_model_runtime,
    set_module_models_runtime,
)
from app.models.system import SystemSetting
from app.repositories.system import ModelConfigRepository, SystemSettingRepository
from app.services.model_registry import get_model_enabled, get_registry

logger = logging.getLogger(__name__)


CHAT_MODEL_CHOICES: list[str] = [
    "qwen3-32b-instruct",
    "deepseek-v4-flash",
    "deepseek-v4-pro",
]

CHAT_MODEL_SETTING_KEY = "chat_model_key"




KEEP_CHAT_MODEL: Any = object()





MODULE_MODEL_KEYS: tuple[str, ...] = tuple(MODULE_MODEL_NAMES)


class ModuleModelNotFoundError(KeyError):
    """模块标识不在可配置范围内。"""


def _module_setting_key(module: str) -> str:
    return f"{module}_model_key"


async def list_module_model_options(db: AsyncSession) -> list[dict[str, Any]]:
    """返回按模块可选的全部可用模型：注册表全部 llm 条目中处于启用状态的（不止对话四档）。"""
    registry = get_registry()
    config_rows = await ModelConfigRepository(db).list_all()
    enabled_map = {row.model_key: row.enabled for row in config_rows}
    options: list[dict[str, Any]] = []
    for entry in registry.values():
        if entry.model_type != "llm":
            continue
        if not enabled_map.get(entry.key, True):
            continue
        options.append(_option_payload(entry))
    return options


class ChatModelNotFoundError(KeyError):
    """所选模型不在对话管理可选范围内。"""


async def _load_setting(db: AsyncSession) -> str | None:
    """读取当前对话模型选择；未配置返回 None。"""
    return await _load_setting_by_key(db, CHAT_MODEL_SETTING_KEY)


async def _load_setting_by_key(db: AsyncSession, key: str) -> str | None:
    """按 system_settings 键读取字符串配置；缺失或空值返回 None。"""
    row = await SystemSettingRepository(db).get(key)
    if row is None or not row.value:
        return None
    return str(row.value)


async def _load_module_settings(db: AsyncSession) -> dict[str, str | None]:
    """读取全部 LLM 模块的模型选择（键缺失 = None = 跟随上层默认）。"""
    settings_map: dict[str, str | None] = {}
    for module in MODULE_MODEL_KEYS:
        settings_map[module] = await _load_setting_by_key(db, _module_setting_key(module))
    return settings_map


async def _upsert_setting(db: AsyncSession, value: str | None, *, setting_key: str = CHAT_MODEL_SETTING_KEY) -> None:
    """写入或更新模型选择（对话模型默认键或模块专属键）。"""
    repo = SystemSettingRepository(db)
    row = await repo.get(setting_key)
    if row is None:
        await repo.add(SystemSetting(key=setting_key, value=value))
    else:
        row.value = value
    await db.commit()


async def resolve_module_model_overrides(db: AsyncSession) -> dict[str, dict[str, Any]]:
    """解析全部 LLM 模块的运行时模型覆盖；未配置/已停用的模块不出现在返回值中（跟随上层）。

    返回 {module: {model_key, spec, base_url, api_key}}，供 agent.llm 的
    ContextVar 注入；停用模型安全跳过并记日志，不阻断对话。
    """
    registry = get_registry()
    overrides: dict[str, dict[str, Any]] = {}
    for module, key in (await _load_module_settings(db)).items():
        if not key:
            continue
        entry = registry.get(key)
        if entry is None or entry.model_type != "llm":
            logger.warning("模块 %s 配置的模型 %s 已不在注册表，回退上层默认", module, key)
            continue
        if not await get_model_enabled(db, key):
            logger.warning("模块 %s 配置的模型 %s 已停用，回退上层默认", module, key)
            continue
        overrides[module] = {
            "model_key": entry.key,
            "spec": entry.spec,
            "base_url": entry.base_url,
            "api_key": entry.api_key,
        }
    return overrides


def _option_payload(entry) -> dict[str, Any]:
    """把注册表条目转成对话管理选项负载。"""
    return {
        "model_key": entry.key,
        "display_name": entry.display_name,
        "spec": entry.spec,
        "base_url": entry.base_url,
        "cloud": entry.cloud,
    }


def list_chat_model_options() -> list[dict[str, Any]]:
    """返回对话管理可选模型列表（按 CHAT_MODEL_CHOICES 顺序）。"""
    registry = get_registry()
    options: list[dict[str, Any]] = []
    for key in CHAT_MODEL_CHOICES:
        entry = registry.get(key)
        if entry is None or entry.model_type != "llm":
            logger.warning("对话模型选项 %s 不在注册表中，已跳过", key)
            continue
        options.append(_option_payload(entry))
    return options


async def get_chat_model_config(db: AsyncSession) -> dict[str, Any]:
    """返回对话管理配置：默认对话模型选择 + 全部 LLM 模块的模型选择 + 各自的全部选项。

    - model_key：对话模型默认（None = 跟随部署默认），作用于未被模块覆盖的链路；
    - module_models：{module: model_key | None}，None = 跟随上层（对话模型 → 部署分级）；
    - module_options：模块可选模型清单（注册表全部启用的 llm 条目，不止对话四档）。
    """
    return {
        "model_key": await _load_setting(db),
        "options": list_chat_model_options(),
        "module_models": await _load_module_settings(db),
        "module_options": await list_module_model_options(db),
        "module_labels": dict(MODULE_MODEL_NAMES),
    }


async def set_chat_model_config(
    db: AsyncSession,
    model_key: Any = KEEP_CHAT_MODEL,
    module_models: dict[str, str | None] | None = None,
) -> dict[str, Any]:
    """设置对话模型与模块级模型；model_key 传 None 表示清除默认选择。

    校验链（默认对话模型）：必须在可选范围内 → 注册表存在 → 处于启用状态。
    校验链（模块模型）：模块标识合法 → 注册表 llm 条目存在 → 处于启用状态；
    值为 None 表示清除该模块的专属选择（跟随上层默认）。
    model_key 为 KEEP_CHAT_MODEL 哨兵（请求未提供该字段）时不触碰对话模型配置。
    """
    if model_key is not KEEP_CHAT_MODEL:
        if model_key is not None:
            if model_key not in CHAT_MODEL_CHOICES:
                raise ChatModelNotFoundError(model_key)
            registry = get_registry()
            entry = registry.get(model_key)
            if entry is None or entry.model_type != "llm":
                raise ChatModelNotFoundError(model_key)
            if not await get_model_enabled(db, model_key):
                raise ValueError(f"模型已停用，无法选为对话模型: {model_key}")
        await _upsert_setting(db, model_key)

    if module_models:
        registry = get_registry()
        for module, key in module_models.items():
            if module not in MODULE_MODEL_KEYS:
                raise ModuleModelNotFoundError(module)
            if key is None:
                await _upsert_setting(db, None, setting_key=_module_setting_key(module))
                continue
            entry = registry.get(key)
            if entry is None or entry.model_type != "llm":
                raise ChatModelNotFoundError(key)
            if not await get_model_enabled(db, key):
                raise ValueError(f"模型已停用，无法选为{MODULE_MODEL_NAMES.get(module, module)}: {key}")
            await _upsert_setting(db, key, setting_key=_module_setting_key(module))
    return await get_chat_model_config(db)


async def resolve_chat_model_override(db: AsyncSession) -> dict[str, Any] | None:
    """解析当前请求应使用的对话模型覆盖；返回 None 表示跟随部署默认。

    覆盖负载 {model_key, spec, base_url, api_key} 供 agent.llm 的
    ContextVar 注入。所选模型被停用时回退默认（不阻断对话）。
    """
    model_key = await _load_setting(db)
    if not model_key:
        return None
    entry = get_registry().get(model_key)
    if entry is None or entry.model_type != "llm":
        logger.warning("对话模型配置 %s 已失效（注册表缺失），回退部署默认", model_key)
        return None
    if not await get_model_enabled(db, model_key):
        logger.warning("对话模型 %s 已被停用，本次对话回退部署默认", model_key)
        return None
    return {
        "model_key": entry.key,
        "spec": entry.spec,
        "base_url": entry.base_url,
        "api_key": entry.api_key,
    }


@asynccontextmanager
async def chat_model_scope(db: AsyncSession) -> AsyncIterator[None]:
    """请求级对话模型覆盖作用域：进入时按 DB 配置注入，退出时恢复。

    用法（chat 路由）：
        async with chat_model_scope(db):
            result = await run_agent(...)
    """
    config = await resolve_chat_model_override(db)
    token = set_chat_model_runtime(config) if config else None
    module_cfgs = await resolve_module_model_overrides(db)
    module_token = set_module_models_runtime(module_cfgs) if module_cfgs else None
    try:
        yield
    finally:
        if token is not None:
            reset_chat_model_runtime(token)
        if module_token is not None:
            reset_module_models_runtime(module_token)
