"""长期记忆读写门面：把 `off` / `shadow` / `active` 的分派收在唯一一处。

设计文档：`docs/memory-v2-rebuild-plan-20261006.md`（§8 切换与灰度）。

**为什么要这个模块**：切换灰度一旦散落在 `agent/chain.py`、`tasks/memory.py`、
`api/user/router.py` 各写一份 `if mode == ...`，就会出现「三个入口对同一模式的
理解不一致」——这正是本项目在 gating / 路由判定上反复踩过的坑。因此：

- 模式归一化只在这里做（非法值一律回落 `off`，安全侧）；
- 「谁写、谁读、谁做对照」的规则只在 `store` / `retrieve` 两个方法里表达；
- 调用方（链路 / 任务 / API）只调方法，不看模式。

三条模式语义（与 §8 表格逐条对应）：

| 模式 | 写入 | 检索 |
|---|---|---|
| `off` | 旧链路 | 旧链路 |
| `shadow` | 旧链路 + v2 **并行写**（v2 失败不影响主链路） | 旧链路 |
| `active` | 仅 v2 | v2 |

`shadow` 的检索**刻意不跑 v2**：线上每条请求多跑一次嵌入 + N 次向量查询会让
延迟翻倍，而对照本来就需要「同一批 query」而不是「同一时刻」。对照改为离线
重放（`scripts/compare_memory_v2_shadow.py`），写入侧的双写已经在攒真实数据。
"""

from __future__ import annotations

import logging

from typing import Any

from app.core.config import get_settings

logger = logging.getLogger(__name__)


MEMORY_MODES: tuple[str, ...] = ("off", "shadow", "active")


MEMORY_V3_MODES: tuple[str, ...] = ("off", "shadow", "active")


def resolve_memory_v2_mode() -> str:
    """读取并归一化 `memory_v2_mode`。

    非法值（拼错 / 空串 / 历史值）一律回落 `off`——**且必须留痕**：
    配错模式导致「以为切了 shadow 其实什么都没写」是最难查的一类问题
    （改配置的人以为生效了，日志里却什么都没有）。
    """
    raw = str(getattr(get_settings(), "memory_v2_mode", "off") or "off").strip().lower()
    if raw in MEMORY_MODES:
        return raw
    logger.warning("memory_v2_mode 取值非法 %r，已回落 off（合法值：%s）", raw, list(MEMORY_MODES))
    return "off"


def resolve_memory_v3_mode() -> str:
    """读取并归一化 `memory_v3_mode`（v3 专属，语义与 v2 版一致：非法回落 off）。"""
    raw = str(getattr(get_settings(), "memory_v3_mode", "off") or "off").strip().lower()
    if raw in MEMORY_V3_MODES:
        return raw
    logger.warning("memory_v3_mode 取值非法 %r，已回落 off（合法值：%s）", raw, list(MEMORY_V3_MODES))
    return "off"


class MemoryGateway:
    """长期记忆的读写门面；调用方不需要知道当前是哪种模式。

    两个服务实例都是**延迟构造**的：`off` 模式下永远不该构造 v2 服务
    （它会在导入期拉 Qdrant 客户端与嵌入服务），构造时的异常也不该影响 `off` 链路。
    """

    def __init__(self, legacy: Any | None = None, v2: Any | None = None, v3: Any | None = None):
        self._legacy = legacy
        self._v2 = v2
        self._v3 = v3



    @property
    def mode(self) -> str:
        return resolve_memory_v2_mode()

    @property
    def v3_mode(self) -> str:
        return resolve_memory_v3_mode()

    def _legacy_service(self) -> Any:
        if self._legacy is None:
            from app.services.memory_service import MemoryService

            self._legacy = MemoryService()
        return self._legacy

    def _v2_service(self) -> Any:
        if self._v2 is None:
            from app.services.memory_service_v2 import MemoryServiceV2

            self._v2 = MemoryServiceV2()
        return self._v2

    def _v3_service(self) -> Any:
        if self._v3 is None:
            from app.services.memory_service_v3 import MemoryServiceV3

            self._v3 = MemoryServiceV3()
        return self._v3

    @property
    def uses_v2_read(self) -> bool:
        """检索是否走 v2（只有 `active` 走）。"""
        return self.mode == "active"

    @property
    def writes_v2(self) -> bool:
        """写入是否落 v2（`shadow` 与 `active` 都落）。"""
        return self.mode in ("shadow", "active")



    async def store(
        self,
        user_id: str,
        session_id: str,
        turns: list[dict[str, Any]],
        anchor: Any | None = None,
    ) -> int:
        """按模式写入长期记忆，返回**对外生效**的写入条数。

        - `off`：只写旧链路；
        - `shadow`：先写旧链路（对外结果以它为准），再并行写 v2；
          v2 的任何异常都被吞掉并记日志——新链路的问题绝不能污染线上记忆（§8 关键设计）；
        - `active`：只写 v2，返回 v2 条数。

        返回值语义刻意不统一成「两条链路之和」：调用方关心的是「这条链路的写入结果
        是多少条」，不是「总共往几个表里插了行」。shadow 下返回旧链路条数，
        才能让既有的「按条数决定后续动作」等下游逻辑行为不变。
        """
        mode = self.mode
        v3 = self.v3_mode
        if mode == "off" and v3 == "off":
            return await self._legacy_store(user_id, session_id, turns)

        if mode == "shadow":
            legacy_count = await self._legacy_store(user_id, session_id, turns)
            v2_count = await self._shadow_store(user_id, session_id, turns, anchor)
            logger.info(
                "v2 影子写入 uid=%s 旧链路=%d 条 / v2=%d 条（对外以旧链路为准）",
                user_id, legacy_count, v2_count,
            )
            if v3 == "shadow":
                v3_count = await self._v3_store(user_id, session_id, turns, anchor)
                logger.info(
                    "v3 影子写入 uid=%s v3=%d 条（对照用，不对外生效）", user_id, v3_count
                )
            return legacy_count

        if v3 == "active":
            return await self._v3_store(user_id, session_id, turns, anchor)


        if v3 == "shadow":
            v2_count = await self._v2_store(user_id, session_id, turns, anchor)
            v3_count = await self._v3_store(user_id, session_id, turns, anchor)
            logger.info(
                "v3 影子写入（v2 active 下）uid=%s v2=%d 条 / v3=%d 条（对外以 v2 为准）",
                user_id, v2_count, v3_count,
            )
            return v2_count
        return await self._v2_store(user_id, session_id, turns, anchor)

    async def _v3_store(
        self,
        user_id: str,
        session_id: str,
        turns: list[dict[str, Any]],
        anchor: Any | None,
    ) -> int:
        try:
            return await self._v3_service().store_memories(
                user_id, session_id, turns, anchor=anchor
            )
        except Exception as exc:
            logger.warning("v3 长期记忆写入失败 uid=%s: %s", user_id, exc)
            return 0

    async def _legacy_store(self, user_id: str, session_id: str, turns: list[dict[str, Any]]) -> int:
        try:
            return await self._legacy_service().store_memories(user_id, session_id, turns)
        except Exception as exc:
            logger.warning("旧链路长期记忆写入失败 uid=%s: %s", user_id, exc)
            return 0

    async def _v2_store(
        self,
        user_id: str,
        session_id: str,
        turns: list[dict[str, Any]],
        anchor: Any | None,
    ) -> int:
        try:
            return await self._v2_service().store_memories(
                user_id, session_id, turns, anchor=anchor
            )
        except Exception as exc:
            logger.warning("v2 长期记忆写入失败 uid=%s: %s", user_id, exc)
            return 0

    async def _shadow_store(
        self,
        user_id: str,
        session_id: str,
        turns: list[dict[str, Any]],
        anchor: Any | None,
    ) -> int:
        """影子写入：异常一律吞掉，只返回条数（0 表示失败或被拒）。"""
        try:
            return await self._v2_service().store_memories(
                user_id, session_id, turns, anchor=anchor
            )
        except Exception as exc:
            logger.warning("v2 影子写入失败（不影响旧链路）uid=%s: %s", user_id, exc)
            return 0



    async def retrieve(self, user_id: str, query: str) -> list[str]:
        """按模式召回长期记忆；`shadow` 与 `off` 都返回旧链路结果，v3 active 走 v3。"""
        if self.v3_mode == "active":
            try:
                return await self._v3_service().retrieve_memories(user_id, query)
            except Exception as exc:
                logger.warning("v3 长期记忆检索失败 uid=%s: %s", user_id, exc)
                return []
        if self.mode == "active":
            try:
                return await self._v2_service().retrieve_memories(user_id, query)
            except Exception as exc:
                logger.warning("v2 长期记忆检索失败 uid=%s: %s", user_id, exc)
                return []
        try:
            return await self._legacy_service().retrieve_memories(user_id, query)
        except Exception as exc:
            logger.warning("旧链路长期记忆检索失败 uid=%s: %s", user_id, exc)
            return []



    async def review(self, user_id: str, dry_run: bool = True) -> dict[str, Any]:
        """健康审查；v3 active 走 v3（当前显式 skipped），off 直接跳过。"""
        if self.v3_mode == "active":
            try:
                return await self._v3_service().review_memories(user_id, dry_run=dry_run)
            except Exception as exc:
                logger.warning("v3 健康审查失败 uid=%s: %s", user_id, exc)
                return {"skipped": "error", "error": str(exc)}
        if self.mode == "off":
            logger.info("健康审查跳过：memory_v2_mode=off uid=%s", user_id)
            return {"skipped": "mode_off"}
        try:
            return await self._v2_service().review_memories(user_id, dry_run=dry_run)
        except Exception as exc:
            logger.warning("健康审查失败 uid=%s: %s", user_id, exc)
            return {"skipped": "error", "error": str(exc)}



    async def get_user_memory_overview(self, user_id: str, limit: int = 50) -> dict[str, Any]:
        """设置页概览：v3 active 读 Store（schema=v3），否则 off 读旧表 / 其余读 v2 表。"""
        if self.v3_mode == "active":
            return await self._v3_service().get_user_memory_overview(user_id, limit=limit)
        if self.mode == "off":
            return await self._legacy_service().get_user_memory_overview(user_id, limit=limit)
        return await self._v2_service().get_user_memory_overview(user_id, limit=limit)

    async def delete_memory(self, user_id: str, identifier: str) -> Any:
        """删除一条记忆。

        `identifier` 语义随数据源变化：`off` 是旧链路的 `entity`（主题名），
        非 off 是 v2/v3 的 `memory_id`。v2/v3 服务提供同名方法，因此无需分支。
        """
        if self.v3_mode == "active":
            return await self._v3_service().delete_memory(user_id, identifier)
        if self.mode == "off":
            return await self._legacy_service().delete_memory(user_id, identifier)
        return await self._v2_service().delete_memory(user_id, identifier)

    async def delete_by_user(self, user_id: str) -> Any:
        """清空某用户全部记忆（三种服务提供同名契约）。"""
        if self.v3_mode == "active":
            return await self._v3_service().delete_by_user(user_id)
        if self.mode == "off":
            return await self._legacy_service().delete_by_user(user_id)
        return await self._v2_service().delete_by_user(user_id)


__all__ = ["MEMORY_MODES", "MEMORY_V3_MODES", "MemoryGateway", "resolve_memory_v2_mode", "resolve_memory_v3_mode"]
