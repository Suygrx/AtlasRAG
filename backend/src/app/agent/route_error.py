"""路由错分检测的确定性判据。

定位（docs/routing-error-detection-plan-20260922.md §1-D3）
----------------------------------------------------------
评审（reflection）发现 `coverage_missing` 且存在零命中子题时，对零命中子题做
**一次有界的补检重试**，新证据喂给修订阶段——补上"评审只改答案、不改路由"的缺口。

本模块只做两件事，与 `reflection.py` 同一定位（不依赖 LangGraph、不发 LLM 调用）：
1. 确定性检测：从评审 issues + 零命中子题算出补检目标；
2. 确定性的备选检索式构造（补检重试**不**再调改写 LLM——零命中子题的 query 与
   原问题都已在工作流首跳/补跳试过，原样重试必然还是零命中；改用 purpose 增强
   式构造出真正不同的检索式，把 LLM 改写留给后续阶段按误报率数据决策）。

检测为常开逻辑（2026-09-30 定案：不设部署开关，直接使用）——防护由
"双条件触发 + 代价上界"承担，而非由部署档位承担。

2026-10-03 定案（撤销零命中判定链）：零命中**不再参与错分判定**——原
"补检仍零命中→判定错分→升级综合型"策略层（still_zero_after_recheck /
mark_zero_hit_sub_queries）已整体撤销，错分判定改为工作流执行前的
小模型二分 + 规则校验双否决（见 `workflow_misroute.py`）。本模块只保留
D2/D3 的**补救语义**：零命中子题的改式补检（救回"词错"的子题），与
"资料真没有"在终局由覆盖契约明写"未找到记载"。

双条件触发（防评审误报直接烧检索预算）
------------------------------------
`coverage_missing` 存在 **且** 零命中子题非空，二者同时满足才产出补检目标。
单看评审结论会把"证据在但答案漏写"的误报也送去检索；单看零命中会把
"评审没提覆盖"的请求也拦下重查。

三条设计纪律（与 reflection.py 同源）
------------------------------------
1. **任何异常不上抛**：检测是附加环节，最坏退化为"不补检"（fail-open 到原修订路径）；
2. **不采信模型自报置信度**：判据只吃 kind 白名单与检索命中数这两个确定性事实；
3. **代价上界写死**：单请求补检目标 ≤ `MAX_RECHECK_TARGETS` 个，防循环升级。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


MAX_RECHECK_TARGETS = 2



_COVERAGE_MISSING_KIND = "coverage_missing"


@dataclass(frozen=True)
class RecheckTarget:
    """补检目标契约：id 贯穿工作流步骤轨迹（`steps[].sub_query_id`）与证据头。"""

    sub_id: int
    query: str
    purpose: str


def zero_hit_sub_queries(
    classification: Any,
    steps: list[dict[str, Any]] | None,
) -> tuple[RecheckTarget, ...]:
    """口径与 `chain._coverage_plan_text` 的 `zero_hit_ids` 一致：任一跳零命中即计入。

    这里取的是"整个子问题累计零命中"——步骤轨迹里该 `sub_query_id` 的所有跳
    `hit_count` 全为 0（工作流已做过原问题补跳，仍零命中才是真检索不到）。
    """
    sub_by_id: dict[int, Any] = {}
    for sq in getattr(classification, "sub_queries", None) or []:
        try:
            sub_by_id[int(getattr(sq, "id", 0))] = sq
        except (TypeError, ValueError):
            continue
    if not sub_by_id:
        return ()
    zero_ids: set[int] = set()
    hit_seen: set[int] = set()
    for step in steps or []:
        if not isinstance(step, dict):
            continue
        raw_id = step.get("sub_query_id")
        if raw_id is None:
            continue
        try:
            sq_id = int(raw_id)
        except (TypeError, ValueError):
            continue
        if step.get("hit_count"):
            hit_seen.add(sq_id)
        else:
            zero_ids.add(sq_id)
    targets: list[RecheckTarget] = []
    for sq_id in sorted(zero_ids - hit_seen):
        sq = sub_by_id.get(sq_id)
        query = " ".join(str(getattr(sq, "query", "") or "").split())
        if not query:
            continue
        targets.append(
            RecheckTarget(
                sub_id=sq_id,
                query=query,
                purpose=" ".join(str(getattr(sq, "purpose", "") or "").split()),
            )
        )
    return tuple(targets)


def execution_recheck_targets(
    zero_hits: tuple[RecheckTarget, ...] | None,
) -> tuple[RecheckTarget, ...]:
    """D2（执行期）与 D3（评审后）的唯一差别在触发条件：前者只要零命中即候选。

    零命中本身已是确定性事实（工作流首跳 + 原问题补跳全空），补检代价被
    ≤2 目标 × 每 1 次检索的上界锁死，无需评审二次确认；确认型的双条件判定
    （coverage_missing ∧ 零命中）留给 D3——那是评审后的第二班车。
    """
    return tuple(zero_hits or ())[:MAX_RECHECK_TARGETS]


def recheck_targets(
    issues: tuple[dict[str, Any], ...] | None,
    zero_hits: tuple[RecheckTarget, ...] | None,
) -> tuple[RecheckTarget, ...]:
    """coverage_missing 存在 **且** 零命中子题非空 → 取前 `MAX_RECHECK_TARGETS` 个。

    刻意不做"issue.span ↔ 子题"的文本映射：评审的 span 指向答案原句，
    与子问句没有可靠的对齐关系，强行映射只会引入第二种误报；补检对象
    就是**全部**零命中子题（封顶截断），误报代价被 ≤2 次检索的上界锁死。
    """
    has_coverage_gap = any(
        isinstance(issue, dict) and issue.get("kind") == _COVERAGE_MISSING_KIND
        for issue in issues or ()
    )
    if not has_coverage_gap:
        return ()
    targets = tuple(zero_hits or ())
    return targets[:MAX_RECHECK_TARGETS]


def alt_query_for(target: RecheckTarget, question: str) -> str:
    """为零命中子题构造一个**必然不同于已试检索式**的备选。

    已试过的检索式（工作流首跳 `query`、补跳原问题）都零命中，原样重试没有意义。
    优先用 purpose 增强式（purpose 是分类器对该子查询意图的描述，含增量信息）；
    purpose 缺失或与 query 同义时回退原问题（与 `_search_with_hops` 的 fallback 同口径）。
    返回空串表示"构造不出不同的检索式"（调用方跳过该目标）。
    """
    base = " ".join(str(target.query or "").split())
    purpose = " ".join(str(target.purpose or "").split())
    if purpose and purpose != base:
        return f"{base} {purpose}"[:120].strip()
    fallback = " ".join(str(question or "").split())
    return fallback[:120] if fallback and fallback != base else ""
