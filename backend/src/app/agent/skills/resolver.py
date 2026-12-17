"""Skill 运行链路解析器（docs/skill-module-design-20261025.md §4.1）。

每请求入口：`resolve_skills(stage, question, slot=None) -> SkillBundle`。

设计纪律：
- **数据源是 PG，绝不走 Settings**（lru_cache 会让「添加即生效」变假）；
- **按 stage 粒度 TTL 缓存（30s）+ 空表短路**：灰度初期零 DB 开销；
- **哨兵 EXISTS 在缓存命中与未命中路径均执行**：紧急熔断秒级生效不受 TTL 限制；
- **降级语义分轨**（v1.2 P1-4）：
  - DB 不可达 → fail-open 返回空 bundle + WARNING `skill_resolve_fail_open` + 计数；
  - Redis 不可达 → 跳过哨兵检查 + WARNING `skill_sentinel_unavailable`，skill 照常生效。
  两条路径独立标记，监控可分别定位。
- **slot 语义**（v1.3 P1-D/P2-E）：retrieve_route 且 slot=None → 空 bundle + WARNING
  `skill_slot_required`（防误注入优先于宽松）；非 retrieve_route 收到 slot → 忽略 +
  DEBUG `skill_slot_ignored`。

`invalidate_local(stage)` 由 admin 写操作调用，**必须同时清除 skills 缓存与
empty_until_ts**（v1.3 P1-B：否则「空表 → publish → 本地 30s 内仍返空」违背
publish 原子生效语义）。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass, field

from sqlalchemy import and_, select

from app.core.config import get_settings
from app.db.redis import redis_client
from app.models.system import AgentSkill, AgentSkillVersion

logger = logging.getLogger(__name__)


EMERGENCY_CUTOFF_KEY = "skills:emergency_cutoff"



AUTO_DISABLE_PREFIX = "skills:autodisable:"




CHAR_BUDGET = 6000


RESOURCE_BUDGET = 6000


STAGES = ("output", "review", "classify", "retrieve_route")
RETRIEVE_ROUTE_CATEGORIES = ("tool_intent", "query_rewrite")


@dataclass(frozen=True)
class ResolvedSkill:
    """单个待注入 skill 的解析结果（版本已 pin）。"""

    skill_key: str
    version: int
    status: str
    display_name: str
    instructions: str
    priority: int
    matched_triggers: tuple[str, ...] = ()
    description: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ResolvedResource:
    """按需命中的 L3 资源（Phase 5）：references/ 单文件解析结果。"""

    skill_key: str
    path: str
    content: str
    matched_triggers: tuple[str, ...] = ()


@dataclass(frozen=True)
class SkillBundle:
    """一次解析的完整结论：注入集 + shadow 集 + 候选清单 + 截断位置。"""

    injected: tuple[ResolvedSkill, ...] = ()
    shadow: tuple[ResolvedSkill, ...] = ()
    candidates: tuple[str, ...] = ()
    truncated_at: str | None = None
    fail_open: bool = False
    resources: tuple[ResolvedResource, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not self.injected and not self.shadow

    @property
    def total_chars(self) -> int:
        return sum(len(s.instructions) + len(s.display_name) + 4 for s in self.injected)

    @property
    def resource_chars(self) -> int:
        return sum(len(r.content) for r in self.resources)




_cache: dict[str, tuple[float, list[dict]]] = {}
_empty_until: dict[str, float] = {}
_failopen_events: dict[str, deque[float]] = {stage: deque() for stage in STAGES}
_sentinel_unavailable_events: deque[float] = deque()
_LOCK = asyncio.Lock()


def invalidate_local(stage: str | None = None) -> None:
    """admin 写操作后调用：清除 stage 缓存与空表短路窗口（必须两者同清，P1-B）。

    stage=None 时全量失效（emergency/迁移场景）。
    """
    stages = STAGES if stage is None else (stage,)
    for s in stages:
        _cache.pop(s, None)
        _empty_until.pop(s, None)


def _record_fail_open(stage: str) -> None:
    now = time.monotonic()
    dq = _failopen_events.setdefault(stage, deque())
    dq.append(now)
    while dq and now - dq[0] > 3600:
        dq.popleft()


def fail_open_counts_last_hour() -> dict[str, int]:
    """health 端点用：最近 1h 各 stage fail-open 次数（单 worker 进程内视角）。"""
    now = time.monotonic()
    out: dict[str, int] = {}
    for stage, dq in _failopen_events.items():
        while dq and now - dq[0] > 3600:
            dq.popleft()
        out[stage] = len(dq)
    return out


def record_sentinel_unavailable() -> None:
    now = time.monotonic()
    _sentinel_unavailable_events.append(now)
    while _sentinel_unavailable_events and now - _sentinel_unavailable_events[0] > 3600:
        _sentinel_unavailable_events.popleft()


def sentinel_unavailable_count_last_hour() -> int:
    now = time.monotonic()
    dq = _sentinel_unavailable_events
    while dq and now - dq[0] > 3600:
        dq.popleft()
    return len(dq)





def _row_to_payload(skill: AgentSkill, ver: AgentSkillVersion) -> dict:
    return {
        "skill_key": skill.skill_key,
        "skill_type": skill.skill_type,
        "stage": skill.stage,
        "status": skill.status,
        "version": ver.version,
        "metadata": dict(ver.skill_metadata or {}),
        "instructions": ver.instructions,
    }


async def _load_stage_rows(stage: str) -> list[dict]:
    """查 PG：active/shadow 状态 + JOIN current_version 快照（+ L3 资源随行加载）。"""
    stmt = (
        select(AgentSkill, AgentSkillVersion)
        .join(
            AgentSkillVersion,
            and_(
                AgentSkillVersion.skill_id == AgentSkill.id,
                AgentSkillVersion.version == AgentSkill.current_version,
            ),
        )
        .where(AgentSkill.status.in_(("active", "shadow")), AgentSkill.stage == stage)
        .order_by(AgentSkill.id)
    )

    from app.db.postgres import async_session

    async with async_session() as session:
        rows_all = (await session.execute(stmt)).all()
        payloads = [_row_to_payload(s, v) for s, v in rows_all]

        from app.models.system import AgentSkillResource

        id_to_key = {s.id: s.skill_key for s, _ in rows_all}
        by_key: dict[str, list[dict]] = {key: [] for key in id_to_key.values()}
        if id_to_key:
            res_stmt = select(AgentSkillResource).where(
                AgentSkillResource.skill_id.in_(id_to_key),
                AgentSkillResource.version == AgentSkill.current_version,
            )
            for res in (await session.execute(res_stmt)).scalars():
                by_key.setdefault(id_to_key.get(res.skill_id, ""), []).append(
                    {"path": res.path, "content": res.content, "triggers": list(res.triggers or [])}
                )
        for p in payloads:
            p["resources"] = by_key.get(p["skill_key"], [])
        return payloads


async def _check_emergency_cutoff() -> bool | None:
    """哨兵检查。返回 True=熔断中 / False=未熔断 / None=Redis 不可用（跳过检查）。

    在缓存命中与未命中路径均执行（§4.1：否则熔断有最长 30s 延迟）。
    """
    try:
        exists = await redis_client.exists(EMERGENCY_CUTOFF_KEY)
        return bool(exists)
    except Exception as exc:
        logger.warning(
            "skill_sentinel_unavailable: emergency cutoff check skipped (%s: %s)",
            type(exc).__name__,
            exc,
        )
        record_sentinel_unavailable()
        return None


def _trigger_match(payload: dict, question: str) -> tuple[str, ...]:
    """triggers 关键词预筛：子串匹配、大小写折叠；返回命中的 trigger 列表。"""
    q = (question or "").casefold()
    if not q:
        return ()
    matched = []
    for t in payload["metadata"].get("triggers") or []:
        token = str(t).strip().casefold()
        if token and token in q:
            matched.append(str(t))
    return tuple(matched)


def _budget_select(items: list[ResolvedSkill]) -> tuple[list[ResolvedSkill], str | None]:
    """确定性截断：按 priority 升序累加，遇到第一个超限的 skill 即停止。"""
    kept: list[ResolvedSkill] = []
    total = 0
    truncated_at: str | None = None
    for s in items:
        cost = len(s.instructions) + len(s.display_name) + 4
        if total + cost > CHAR_BUDGET:
            truncated_at = s.skill_key
            break
        kept.append(s)
        total += cost
    return kept, truncated_at


def _resolve_resources(rows: list[dict], injected_keys: set[str], question: str) -> tuple[ResolvedResource, ...]:
    """L3 资源按需匹配（Phase 5）：仅对注入集 skill 的资源做 triggers 子串匹配。

    确定性预算：按 (skill_key, path) 升序累加，超出 RESOURCE_BUDGET 即停止
    （被截断的资源一字不进上下文 + WARNING，可观测归因口径与 skill 预算一致）。
    """
    q = (question or "").casefold()
    if not q:
        return ()
    candidates: list[ResolvedResource] = []
    for row in rows:
        if row["skill_key"] not in injected_keys:
            continue
        for res in row.get("resources") or []:
            if not isinstance(res, dict):
                continue
            matched = tuple(
                str(t) for t in (res.get("triggers") or []) if str(t).strip() and str(t).strip().casefold() in q
            )
            if matched:
                candidates.append(
                    ResolvedResource(
                        skill_key=row["skill_key"],
                        path=str(res.get("path") or ""),
                        content=str(res.get("content") or ""),
                        matched_triggers=matched,
                    )
                )
    candidates.sort(key=lambda r: (r.skill_key, r.path))
    kept: list[ResolvedResource] = []
    total = 0
    for r in candidates:
        if total + len(r.content) > RESOURCE_BUDGET:
            logger.warning(
                "skill_resource_budget_truncated: skill=%s path=%s budget=%s",
                r.skill_key,
                r.path,
                RESOURCE_BUDGET,
            )
            break
        kept.append(r)
        total += len(r.content)
    return tuple(kept)


def _resolve_from_rows(stage: str, question: str, slot: str | None, rows: list[dict]) -> SkillBundle:
    """纯函数筛选管线（顺序固定，§4.1）：可独立测试，不触 DB/缓存。"""

    if stage == "retrieve_route":
        rows = [r for r in rows if r["metadata"].get("category") == slot]

    candidates: list[str] = []
    actives: list[ResolvedSkill] = []
    shadows: list[ResolvedSkill] = []
    for row in rows:

        if row["skill_type"] != "prompt_block":
            logger.warning(
                "skill skipped: unsupported skill_type=%s key=%s",
                row["skill_type"],
                row["skill_key"],
            )
            continue
        meta = row["metadata"]


        if stage in ("classify", "retrieve_route"):
            matched = _trigger_match(row, question)
            if not matched:
                candidates.append(str(meta.get("description") or row["skill_key"]))
                continue
            resolved_kwargs = {"matched_triggers": matched}
        else:
            resolved_kwargs = {}
        item = ResolvedSkill(
            skill_key=row["skill_key"],
            version=row["version"],
            status=row["status"],
            display_name=str(meta.get("display_name") or ""),
            instructions=row["instructions"],
            priority=int(meta.get("priority") or 100),
            description=str(meta.get("description") or ""),
            metadata=meta,
            **resolved_kwargs,
        )
        (shadows if row["status"] == "shadow" else actives).append(item)


    actives.sort(key=lambda s: s.priority)
    shadows.sort(key=lambda s: s.priority)


    actives = actives[:10]
    shadows = shadows[:20]


    actives, truncated_at = _budget_select(actives)
    if truncated_at is not None:


        logger.warning(
            "skill_budget_truncated: stage=%s truncated_at=%s dropped_chars=%s",
            stage,
            truncated_at,
            sum(len(s.instructions) for s in actives if s.skill_key == truncated_at),
        )

    return SkillBundle(
        injected=tuple(actives),
        shadow=tuple(shadows),
        candidates=tuple(candidates),
        truncated_at=truncated_at,
        resources=_resolve_resources(rows, {s.skill_key for s in actives}, question),
    )


async def _check_auto_disabled(skill_keys: tuple[str, ...]) -> set[str]:
    """单 skill 自动回退哨兵（Phase 5）：命中的 skill_key 集合；Redis 不可达 → 空集（fail-open 生效）。"""
    if not skill_keys:
        return set()
    disabled: set[str] = set()
    try:
        for k in skill_keys:
            if await redis_client.exists(f"{AUTO_DISABLE_PREFIX}{k}"):
                disabled.add(k)
        return disabled
    except Exception as exc:
        logger.warning(
            "skill_sentinel_unavailable: auto-disable check skipped (%s: %s)",
            type(exc).__name__,
            exc,
        )
        record_sentinel_unavailable()
        return set()


def _drop_auto_disabled(bundle: SkillBundle, disabled: set[str]) -> SkillBundle:
    """从 bundle 中剔除被自动回退的 skill（含其 shadow 与资源），逐个 WARNING 留痕。"""
    if not disabled:
        return bundle
    for s in bundle.injected:
        if s.skill_key in disabled:
            logger.warning("skill_auto_disabled: key=%s version=%s (sentinel hit)", s.skill_key, s.version)
    return SkillBundle(
        injected=tuple(s for s in bundle.injected if s.skill_key not in disabled),
        shadow=tuple(s for s in bundle.shadow if s.skill_key not in disabled),
        candidates=bundle.candidates,
        truncated_at=None if bundle.truncated_at in disabled else bundle.truncated_at,
        fail_open=bundle.fail_open,
        resources=tuple(r for r in bundle.resources if r.skill_key not in disabled),
    )





async def resolve_skills(
    stage: str,
    question: str,
    *,
    slot: str | None = None,
) -> SkillBundle:
    """按 stage 解析 skill；失败一律 fail-open 返回空 bundle（绝不阻断主链路）。"""
    settings = get_settings()


    if not settings.skills_enabled:
        return SkillBundle()


    if stage == "retrieve_route":
        if slot is None:
            logger.warning("skill_slot_required: stage=retrieve_route called without slot")
            return SkillBundle()
        if slot not in RETRIEVE_ROUTE_CATEGORIES:
            logger.warning("skill_slot_required: unknown slot=%r for retrieve_route", slot)
            return SkillBundle()
    elif slot is not None:
        logger.debug("skill_slot_ignored: slot=%r passed for stage=%s", slot, stage)

    if stage not in STAGES:
        logger.warning("skill_resolve_fail_open: unknown stage=%r", stage)
        return SkillBundle()


    cutoff = await _check_emergency_cutoff()
    if cutoff:
        return SkillBundle()

    now = time.monotonic()

    if now < _empty_until.get(stage, 0.0):
        return SkillBundle()


    async with _LOCK:
        cached = _cache.get(stage)
    rows: list[dict] | None = None
    if cached is not None and now - cached[0] < settings.skills_cache_ttl_seconds:
        rows = cached[1]
    else:
        try:
            rows = await _load_stage_rows(stage)
        except Exception as exc:
            logger.warning(
                "skill_resolve_fail_open: stage=%s db unreachable (%s: %s)",
                stage,
                type(exc).__name__,
                exc,
            )
            _record_fail_open(stage)
            return SkillBundle(fail_open=True)
        async with _LOCK:
            _cache[stage] = (now, rows)
            if not rows:
                _empty_until[stage] = now + settings.skills_cache_ttl_seconds

    bundle = _resolve_from_rows(stage, question, slot, rows)


    all_keys = tuple({s.skill_key for s in (*bundle.injected, *bundle.shadow)})
    if all_keys:
        disabled = await _check_auto_disabled(all_keys)
        if disabled:
            bundle = _drop_auto_disabled(bundle, disabled)



    return bundle
