"""系统配置（模型启停 / system_settings）相关 Repository。"""

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.system import ModelConfig, SystemSetting


class ModelConfigRepository:
    """封装 model_configs 表访问；commit 由调用方管理。"""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def list_all(self) -> list[ModelConfig]:
        """返回全部模型启停配置。"""
        result = await self.session.execute(select(ModelConfig))
        return list(result.scalars().all())

    async def get_by_model_key(self, model_key: str) -> ModelConfig | None:
        """按 model_key 查询模型启停配置。"""
        result = await self.session.execute(select(ModelConfig).where(ModelConfig.model_key == model_key))
        return result.scalar_one_or_none()

    async def add(self, config: ModelConfig) -> ModelConfig:
        """登记模型启停配置（commit 由调用方负责）。"""
        self.session.add(config)
        return config


class SystemSettingRepository:
    """封装 system_settings 表访问；commit 由调用方管理。"""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def get(self, key: str) -> SystemSetting | None:
        """按键查询配置项。"""
        result = await self.session.execute(select(SystemSetting).where(SystemSetting.key == key))
        return result.scalar_one_or_none()

    async def add(self, setting: SystemSetting) -> SystemSetting:
        """登记配置项（commit 由调用方负责）。"""
        self.session.add(setting)
        return setting
