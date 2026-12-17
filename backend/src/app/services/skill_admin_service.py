"""Skill 超管后台服务层（docs/skill-module-design-20261025.md §3.3 / §5.1）。

核心纪律：
- **编辑 ≠ 发布**：`PUT` 只写新 version 快照，不动 status / current_version；
  `publish` 原子地移动指针 + 设状态，受流转矩阵约束（无旁路）；
- **版本号分配**：主表行 `FOR UPDATE` 锁定后取 max(version)+1；并发冲突捕获
  IntegrityError → 409（不自动重试）；
- **每次 admin 写操作后调用 `resolver.invalidate_local(stage)`**（同时清缓存与
  空表短路窗口，P1-B）；
- 状态机 `_check_transition` 是 publish/status 两个端点的**单一事实源**。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.skills import scanner
from app.agent.skills.resolver import (
    AUTO_DISABLE_PREFIX,
    CHAR_BUDGET,
    EMERGENCY_CUTOFF_KEY,
    RESOURCE_BUDGET,
    RETRIEVE_ROUTE_CATEGORIES,
    STAGES,
    _resolve_from_rows,
    fail_open_counts_last_hour,
    invalidate_local,
    sentinel_unavailable_count_last_hour,
)
from app.core.config import get_settings
from app.db.redis import redis_client
from app.models.system import (
    SKILL_ACTIVE_LIMIT,
    SKILL_SHADOW_LIMIT,
    AgentSkill,
    AgentSkillResource,
    AgentSkillVersion,
)

logger = logging.getLogger(__name__)


_TRANSITIONS: dict[str, set[str]] = {
    "draft": {"shadow", "archived"},
    "shadow": {"draft", "active", "disabled", "archived"},
    "active": {"shadow", "disabled", "archived"},
    "disabled": {"shadow", "archived"},
    "archived": {"disabled"},
}


_PUBLISH_TARGETS: dict[str, set[str]] = {
    "draft": {"shadow"},
    "shadow": {"active"},
    "active": {"shadow"},
}


EMERGENCY_TTL_SECONDS = 3600


class SkillNotFoundError(LookupError):
    """skill 或版本不存在 → 404。"""


class SkillValidationError(ValueError):
    """scanner 命中 / 参数违规 / 非法流转 → 422；rule_ids 携带命中规则。"""

    def __init__(self, message: str, rule_ids: list[str] | None = None):
        super().__init__(message)
        self.rule_ids = rule_ids or []


class SkillVersionConflict(Exception):
    """并发写版本冲突（IntegrityError 转译）→ 409。"""


@dataclass(frozen=True)
class TransitionPolicy:
    """状态机策略（测试表驱动引用）。"""

    transitions: dict[str, set[str]]
    publish_targets: dict[str, set[str]]


POLICY = TransitionPolicy(transitions=_TRANSITIONS, publish_targets=_PUBLISH_TARGETS)


def _check_transition(from_status: str, to_status: str) -> None:
    """非法流转统一 422；publish 与 status 端点共用，无旁路。"""
    if to_status not in _TRANSITIONS.get(from_status, set()):
        raise SkillValidationError(f"非法状态流转: {from_status} → {to_status}", ["invalid_transition"])


async def _gate_checks(db: AsyncSession, skill_id: int, version: int) -> None:
    """发布灰度门禁（Phase 5，settings.skills_rollout_gate_enabled=true 时生效）：
    1) eval_baseline 新鲜度：版本 metadata.eval_baseline.run_at 距今 ≤ N 天；
    2) 稳定性：最近 1h 任一 stage fail-open 计数 ≤ 阈值。
    违反任一条 → SkillValidationError（422，publish 中止）。
    """
    settings = get_settings()
    ver = await SkillAdminService.get_version(db, skill_id, version)
    baseline = (ver.skill_metadata or {}).get("eval_baseline")
    run_at = baseline.get("run_at") if isinstance(baseline, dict) else None
    max_age = settings.skills_gate_eval_max_age_days
    fresh = False
    if run_at:
        from datetime import datetime, timezone

        try:
            dt = datetime.fromisoformat(str(run_at).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            fresh = (datetime.now(timezone.utc) - dt).days <= max_age
        except ValueError:
            fresh = False
    if not fresh:
        raise SkillValidationError(
            f"灰度门禁：eval_baseline 缺失或超过 {max_age} 天（metadata.eval_baseline.run_at 需为 ISO 日期）",
            ["eval_baseline_stale"],
        )
    threshold = settings.skills_gate_failopen_threshold
    hot = {s: c for s, c in fail_open_counts_last_hour().items() if c > threshold}
    if hot:
        raise SkillValidationError(
            f"灰度门禁：fail-open 计数超阈值（{threshold}）: {hot}，先排查稳定性再发布",
            ["fail_open_above_threshold"],
        )


def _validate_metadata_fields(skill_metadata: dict, stage: str) -> None:
    """scanner 之外的轻量结构校验（triggers 形状 / priority / category 值域）。"""
    priority = skill_metadata.get("priority", 100)
    if not isinstance(priority, int) or isinstance(priority, bool):
        raise SkillValidationError("priority 必须为整数", ["invalid_priority"])
    category = skill_metadata.get("category")
    if stage == "retrieve_route" and category not in RETRIEVE_ROUTE_CATEGORIES:
        raise SkillValidationError(
            f"retrieve_route 的 category 必须为 {RETRIEVE_ROUTE_CATEGORIES}", ["retrieve_route_category_invalid"]
        )
    if stage != "retrieve_route" and category:
        raise SkillValidationError("仅 retrieve_route 允许设置 category", ["retrieve_route_category_invalid"])


class SkillAdminService:
    """CRUD + 状态机 + 版本并发 + dry-run / rescan / emergency / health。"""



    @staticmethod
    async def get_skill(db: AsyncSession, skill_id: int) -> AgentSkill:
        skill = await db.get(AgentSkill, skill_id)
        if skill is None:
            raise SkillNotFoundError(f"skill {skill_id} 不存在")
        return skill

    @staticmethod
    async def get_version(db: AsyncSession, skill_id: int, version: int) -> AgentSkillVersion:
        stmt = select(AgentSkillVersion).where(
            AgentSkillVersion.skill_id == skill_id, AgentSkillVersion.version == version
        )
        ver = (await db.execute(stmt)).scalar_one_or_none()
        if ver is None:
            raise SkillNotFoundError(f"skill {skill_id} 版本 v{version} 不存在")
        return ver

    @staticmethod
    def out_summary(skill: AgentSkill, *, version_count: int, max_version: int) -> dict:
        """列表项：含版本数、当前生效版本摘要、是否有未发布草稿版本。"""
        return {
            "id": skill.id,
            "skill_key": skill.skill_key,
            "stage": skill.stage,
            "skill_type": skill.skill_type,
            "status": skill.status,
            "current_version": skill.current_version,
            "version_count": version_count,
            "has_unpublished": max_version > skill.current_version,
            "metadata": skill.skill_metadata,
            "instructions_preview": (skill.instructions or "")[:120],
            "published_at": skill.published_at,
            "updated_at": skill.updated_at,
            "updated_by": skill.updated_by,
        }

    @staticmethod
    def out_detail(skill: AgentSkill, versions: list[AgentSkillVersion]) -> dict:
        return {
            "id": skill.id,
            "skill_key": skill.skill_key,
            "stage": skill.stage,
            "skill_type": skill.skill_type,
            "status": skill.status,
            "current_version": skill.current_version,
            "has_unpublished": any(v.version > skill.current_version for v in versions),
            "metadata": skill.skill_metadata,
            "instructions": skill.instructions,
            "published_at": skill.published_at,
            "created_by": skill.created_by,
            "created_at": skill.created_at,
            "updated_at": skill.updated_at,
            "updated_by": skill.updated_by,
            "versions": [
                {
                    "version": v.version,
                    "metadata": v.skill_metadata,
                    "instructions": v.instructions,
                    "change_note": v.change_note,
                    "created_by": v.created_by,
                    "created_at": v.created_at,
                    "is_current": v.version == skill.current_version,
                }
                for v in sorted(versions, key=lambda x: x.version, reverse=True)
            ],
        }

    @staticmethod
    async def list_skills(db: AsyncSession, *, stage: str | None = None, status: str | None = None) -> list[dict]:
        stmt = select(AgentSkill).order_by(AgentSkill.stage, AgentSkill.id)
        if stage:
            stmt = stmt.where(AgentSkill.stage == stage)
        if status:
            stmt = stmt.where(AgentSkill.status == status)
        skills = list((await db.execute(stmt)).scalars().all())
        out = []
        for skill in skills:
            counts = await db.execute(
                select(func.count(), func.max(AgentSkillVersion.version)).where(
                    AgentSkillVersion.skill_id == skill.id
                )
            )
            version_count, max_version = counts.one()
            out.append(
                SkillAdminService.out_summary(
                    skill, version_count=int(version_count or 0), max_version=int(max_version or 0)
                )
            )
        return out

    @staticmethod
    async def list_versions(db: AsyncSession, skill_id: int) -> list[AgentSkillVersion]:
        stmt = (
            select(AgentSkillVersion)
            .where(AgentSkillVersion.skill_id == skill_id)
            .order_by(AgentSkillVersion.version.desc())
        )
        return list((await db.execute(stmt)).scalars().all())



    @staticmethod
    async def create_skill(
        db: AsyncSession,
        *,
        skill_key: str,
        stage: str,
        skill_metadata: dict,
        instructions: str,
        skill_type: str = "prompt_block",
        change_note: str | None = None,
        actor: str = "",
    ) -> AgentSkill:
        """创建：scanner 同步扫描 → 生成 v1 快照 → current_version=1、status=draft（P1-E 方案 A）。"""

        exists = (
            await db.execute(select(AgentSkill.id).where(AgentSkill.skill_key == skill_key))
        ).scalar_one_or_none()
        if exists is not None:
            raise SkillValidationError(f"skill_key 已存在: {skill_key}", ["duplicate_skill_key"])

        verdict = scanner.scan_skill(
            instructions=instructions, skill_metadata=skill_metadata, stage=stage, skill_type=skill_type
        )
        if not verdict.passed:
            raise SkillValidationError("内容扫描未通过", list(verdict.rule_ids))
        _validate_metadata_fields(skill_metadata, stage)

        skill = AgentSkill(
            skill_key=skill_key,
            stage=stage,
            skill_type=skill_type,
            skill_metadata=skill_metadata,
            instructions=instructions,
            status="draft",
            current_version=1,
            created_by=actor,
            updated_by=actor,
        )
        db.add(skill)
        await db.flush()
        db.add(
            AgentSkillVersion(
                skill_id=skill.id,
                version=1,
                skill_metadata=skill_metadata,
                instructions=instructions,
                change_note=change_note or "创建（v1）",
                created_by=actor,
            )
        )
        await db.commit()
        invalidate_local(stage)
        return skill





    @staticmethod
    async def publish_skill(
        db: AsyncSession,
        skill_id: int,
        *,
        version: int,
        target_status: str,
        confirm: bool,
        actor: str = "",
    ) -> AgentSkill:
        """publish = 换版本 + 设状态（原子）；target_status 仅 shadow/active；需 confirm。"""
        if not confirm:
            raise SkillValidationError("publish 需要显式 confirm=true", ["confirm_required"])
        if target_status not in ("shadow", "active"):
            raise SkillValidationError("target_status 仅允许 shadow/active", ["invalid_target_status"])

        skill = (
            await db.execute(select(AgentSkill).where(AgentSkill.id == skill_id).with_for_update())
        ).scalar_one_or_none()
        if skill is None:
            raise SkillNotFoundError(f"skill {skill_id} 不存在")


        if target_status not in _PUBLISH_TARGETS.get(skill.status, set()):
            raise SkillValidationError(
                f"publish 不允许 {skill.status} → {target_status}（经 status 端点流转）", ["invalid_transition"]
            )
        _check_transition(skill.status, target_status)


        if get_settings().skills_rollout_gate_enabled and target_status == "active":
            await _gate_checks(db, skill_id, version)

        await SkillAdminService.get_version(db, skill_id, version)


        if target_status == "active":
            active_count = (
                await db.execute(
                    select(func.count())
                    .select_from(AgentSkill)
                    .where(AgentSkill.stage == skill.stage, AgentSkill.status == "active")
                )
            ).scalar_one()
            if skill.status != "active" and int(active_count) >= SKILL_ACTIVE_LIMIT:
                raise SkillValidationError(
                    f"active 数量已达上限 {SKILL_ACTIVE_LIMIT}", ["active_limit_exceeded"]
                )
        elif target_status == "shadow":
            shadow_count = (
                await db.execute(
                    select(func.count())
                    .select_from(AgentSkill)
                    .where(AgentSkill.stage == skill.stage, AgentSkill.status == "shadow")
                )
            ).scalar_one()
            if skill.status != "shadow" and int(shadow_count) >= SKILL_SHADOW_LIMIT:
                raise SkillValidationError(
                    f"shadow 数量已达上限 {SKILL_SHADOW_LIMIT}", ["shadow_limit_exceeded"]
                )

        skill.current_version = version
        skill.status = target_status
        if skill.published_at is None:
            from sqlalchemy import func as _func

            skill.published_at = _func.now()
        skill.updated_by = actor
        try:
            await db.commit()
        except IntegrityError as exc:
            await db.rollback()
            raise SkillVersionConflict(
                statement=str(getattr(exc, "statement", "")),
                params=getattr(exc, "params", None),
                orig=getattr(exc, "orig", Exception("duplicate version")),
            ) from exc
        invalidate_local(skill.stage)
        await db.refresh(skill)
        return skill

    @staticmethod
    async def set_status(
        db: AsyncSession,
        skill_id: int,
        *,
        target_status: str,
        actor: str = "",
    ) -> AgentSkill:
        """只设状态、**不动 current_version**（降级观察/停用/归档/恢复链）。"""
        skill = (
            await db.execute(select(AgentSkill).where(AgentSkill.id == skill_id).with_for_update())
        ).scalar_one_or_none()
        if skill is None:
            raise SkillNotFoundError(f"skill {skill_id} 不存在")
        _check_transition(skill.status, target_status)
        skill.status = target_status
        skill.updated_by = actor
        await db.commit()
        invalidate_local(skill.stage)
        await db.refresh(skill)
        return skill

    @staticmethod
    async def rollback_skill(
        db: AsyncSession,
        skill_id: int,
        *,
        version: int,
        actor: str = "",
    ) -> AgentSkill:
        """回滚：移动指针到目标版本（状态沿用当前 status）。"""
        skill = (
            await db.execute(select(AgentSkill).where(AgentSkill.id == skill_id).with_for_update())
        ).scalar_one_or_none()
        if skill is None:
            raise SkillNotFoundError(f"skill {skill_id} 不存在")
        await SkillAdminService.get_version(db, skill_id, version)
        skill.current_version = version
        skill.updated_by = actor
        await db.commit()
        invalidate_local(skill.stage)
        await db.refresh(skill)
        return skill



    @staticmethod
    async def delete_skill(db: AsyncSession, skill_id: int, *, actor: str = "") -> dict:
        """删除：draft 且无发布历史 → 硬删；archived → 二次删除硬删（终态留档后可清除）；
        其余 → 自动转 archived（软删留档，审计合规）。返回 {"archived": bool} 供前端区分提示。"""
        skill = await SkillAdminService.get_skill(db, skill_id)
        stage = skill.stage
        hard_delete = (skill.status == "draft" and skill.published_at is None) or skill.status == "archived"
        if hard_delete:
            await db.execute(
                AgentSkillVersion.__table__.delete().where(AgentSkillVersion.skill_id == skill_id)
            )
            await db.execute(
                AgentSkillResource.__table__.delete().where(AgentSkillResource.skill_id == skill_id)
            )
            await db.delete(skill)
            await db.commit()
            invalidate_local(stage)
            logger.info("skill deleted: id=%s key=%s actor=%s", skill_id, skill.skill_key, actor)
            return {"archived": False}
        _check_transition(skill.status, "archived")
        skill.status = "archived"
        skill.updated_by = actor
        await db.commit()
        invalidate_local(stage)
        logger.info("skill archived (soft delete): id=%s key=%s actor=%s", skill_id, skill.skill_key, actor)
        return {"archived": True}



    @staticmethod
    async def dry_run(
        db: AsyncSession,
        skill_id: int,
        *,
        question: str,
        version: int | None = None,
        slot: str | None = None,
    ) -> dict:
        """对指定版本做并排渲染 + scanner 扫描；**只渲染不调 LLM**。"""
        skill = await SkillAdminService.get_skill(db, skill_id)
        target_version = version if version is not None else skill.current_version
        ver = await SkillAdminService.get_version(db, skill_id, target_version)


        verdict = scanner.scan_skill(
            instructions=ver.instructions,
            skill_metadata=ver.skill_metadata,
            stage=skill.stage,
            skill_type=skill.skill_type,
        )


        if skill.stage == "retrieve_route" and slot not in RETRIEVE_ROUTE_CATEGORIES:
            return {
                "without_skill": "【样例 system prompt】",
                "with_skill": "【样例 system prompt】",
                "injected_keys": [],
                "matched_triggers": [],
                "scanner_hits": list(verdict.rule_ids),
                "bundle_chars": 0,
                "token_estimate": 0,
                "truncated_at": None,
                "note": "retrieve_route 需要显式 slot（tool_intent/query_rewrite），当前未注入",
            }


        stmt = (
            select(AgentSkill, AgentSkillVersion)
            .join(
                AgentSkillVersion,
                (AgentSkillVersion.skill_id == AgentSkill.id)
                & (AgentSkillVersion.version == AgentSkill.current_version),
            )
            .where(AgentSkill.status == "active", AgentSkill.stage == skill.stage)
        )
        rows = [
            {
                "skill_key": s.skill_key,
                "skill_type": s.skill_type,
                "stage": s.stage,
                "status": "active",
                "version": v.version,
                "metadata": dict(v.skill_metadata or {}),
                "instructions": v.instructions,
            }
            for s, v in (await db.execute(stmt)).all()
            if s.id != skill.id
        ]
        rows.append(
            {
                "skill_key": skill.skill_key,
                "skill_type": skill.skill_type,
                "stage": skill.stage,
                "status": "active",
                "version": ver.version,
                "metadata": dict(ver.skill_metadata or {}),
                "instructions": ver.instructions,
                "resources": [
                    {"path": r.path, "content": r.content, "triggers": list(r.triggers or [])}
                    for r in (
                        await db.execute(
                            select(AgentSkillResource).where(
                                AgentSkillResource.skill_id == skill.id,
                                AgentSkillResource.version == ver.version,
                            )
                        )
                    ).scalars().all()
                ],
            }
        )
        bundle = _resolve_from_rows(skill.stage, question, slot, rows)

        base = "【样例 system prompt】"
        from app.agent.skills.renderer import _append_blocks

        with_skill = _append_blocks(
            base, bundle.injected, "dry-run-nonce", "CANARY-dryrun00", resources=bundle.resources
        )
        chars = bundle.total_chars
        return {
            "without_skill": base,
            "with_skill": with_skill,
            "injected_keys": [s.skill_key for s in bundle.injected],
            "matched_triggers": [t for s in bundle.injected for t in s.matched_triggers],
            "matched_resources": [
                {"skill": r.skill_key, "path": r.path, "triggers": list(r.matched_triggers)}
                for r in bundle.resources
            ],
            "resource_budget": RESOURCE_BUDGET,
            "resource_chars": bundle.resource_chars,
            "scanner_hits": list(verdict.rule_ids),
            "bundle_chars": chars,
            "token_estimate": max(1, chars // 2),
            "truncated_at": bundle.truncated_at,
            "char_budget": CHAR_BUDGET,
        }

    @staticmethod
    async def rescan(db: AsyncSession, skill_id: int) -> dict:
        """用当前扫描规则重扫指定 skill（含全部版本）；命中 → 建议转 disabled（不自动改状态）。"""
        skill = await SkillAdminService.get_skill(db, skill_id)
        versions = await SkillAdminService.list_versions(db, skill_id)
        per_version: list[dict] = []
        all_rules: set[str] = set()
        for ver in versions:
            verdict = scanner.scan_skill(
                instructions=ver.instructions,
                skill_metadata=ver.skill_metadata,
                stage=skill.stage,
                skill_type=skill.skill_type,
            )
            if not verdict.passed:
                per_version.append({"version": ver.version, "hits": list(verdict.rule_ids)})
                all_rules.update(verdict.rule_ids)
        return {
            "skill_id": skill_id,
            "skill_key": skill.skill_key,
            "clean": not all_rules,
            "rules": sorted(all_rules),
            "versions_with_hits": per_version,
            "recommendation": "转 disabled 并人工核验" if all_rules else "无命中",
        }



    @staticmethod
    async def auto_disable_skill(
        skill_id: int,
        *,
        clear: bool = False,
        confirm: bool = False,
        ttl_seconds: int = EMERGENCY_TTL_SECONDS,
        actor: str = "",
    ) -> dict:
        """设置/解除单 skill 回退哨兵 `skills:autodisable:{skill_key}`（resolver 秒级剔除）。"""
        from app.db.postgres import async_session

        async with async_session() as session:
            skill = await session.get(AgentSkill, skill_id)
            if skill is None:
                raise SkillNotFoundError(f"skill {skill_id} 不存在")
            skill_key = skill.skill_key
        key = f"{AUTO_DISABLE_PREFIX}{skill_key}"
        if clear:
            if not confirm:
                raise SkillValidationError("解除回退哨兵需显式 confirm=true", ["confirm_required"])
            await redis_client.delete(key)
            logger.info("skill auto-disable cleared: key=%s actor=%s", skill_key, actor)
            return {"disabled": False, "key": key, "skill_key": skill_key}
        await redis_client.set(key, str(int(time.time())), ex=max(60, ttl_seconds))
        logger.warning("skill auto-disabled: key=%s ttl=%s actor=%s", skill_key, max(60, ttl_seconds), actor)
        return {"disabled": True, "key": key, "skill_key": skill_key, "ttl_seconds": max(60, ttl_seconds)}



    @staticmethod
    async def emergency_disable_all(*, clear: bool = False, confirm: bool = False, ttl_seconds: int = EMERGENCY_TTL_SECONDS) -> dict:
        """Redis 哨兵键：秒级全进程熔断；解除必须 confirm=true（P2-B）。"""
        if clear:
            if not confirm:
                raise SkillValidationError("解除紧急熔断需显式 confirm=true（恢复无观察期）", ["confirm_required"])
            await redis_client.delete(EMERGENCY_CUTOFF_KEY)
            return {"cutoff": False, "key": EMERGENCY_CUTOFF_KEY}
        await redis_client.set(EMERGENCY_CUTOFF_KEY, str(int(time.time())), ex=max(60, ttl_seconds))
        return {"cutoff": True, "key": EMERGENCY_CUTOFF_KEY, "ttl_seconds": max(60, ttl_seconds)}

    @staticmethod
    async def health() -> dict:
        """fail-open 计数（单 worker 进程内视角）+ 哨兵键状态 + worker_pid。"""
        import os

        sentinel_active = False
        sentinel_available = True
        try:
            sentinel_active = bool(await redis_client.exists(EMERGENCY_CUTOFF_KEY))
        except Exception as exc:
            sentinel_available = False
            logger.warning("skill_sentinel_unavailable: health check failed (%s)", type(exc).__name__)
        return {
            "worker_pid": os.getpid(),
            "fail_open_counts_last_hour": fail_open_counts_last_hour(),
            "sentinel_unavailable_count_last_hour": sentinel_unavailable_count_last_hour(),
            "sentinel": {
                "key": EMERGENCY_CUTOFF_KEY,
                "active": sentinel_active,
                "available": sentinel_available,
            },
        }
