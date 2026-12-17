"""工具调用预算的动态解析（研究模式）。

"研究模式"是一条**放宽预算**的通道：常规问题的工具
调用预算是 ≤6 次，研究模式的总预算放宽到 ≤15 次，同时放大子问题跳数、聚合轮次
与抽取规模——综述级问题（"项目A社会分层的证据体系"）需要更多取证跳数。

"动态"的含义：预算由 **(是否为研究模式, 问题类型)** 共同决定，而不是所有问题
一律加预算。简单型与元对话即使开了研究模式也不放宽（它们本来一次检索就够），
只有真正需要覆盖面／深度的类型才拿到更高档位。

不变式（有单测守护）：

1. 非研究模式一律返回 `NORMAL_BUDGET`，各字段与改造前硬编码常量逐字一致
   （6 / 2 / 3 / 20 / 20）——保证"默认行为不变"这条 以来的约定继续成立。
2. 任意档位的 `max_tool_calls` 都不得超过 `RESEARCH_MAX_TOOL_CALLS`（15）。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

NORMAL_MAX_TOOL_CALLS = 6
RESEARCH_MAX_TOOL_CALLS = 15
NORMAL_SUB_QUERY_MAX_HOPS = 2
NORMAL_AGGREGATE_MAX_ROUNDS = 3
NORMAL_AGGREGATE_TOOL_TOP_K = 20
NORMAL_EXTRACT_MAX_CHUNKS = 20

TIER_NORMAL = "normal"
TIER_RESEARCH_CHAIN = "research-chain"
TIER_RESEARCH_PARALLEL = "research-parallel"
TIER_RESEARCH_AGGREGATE = "research-aggregate"
TIER_RESEARCH_COMPOSITE = "research-composite"
TIER_RESEARCH_BASIC = "research-basic"


@dataclass(frozen=True)
class ToolBudget:
    """一次请求生效的工具调用预算。

    frozen 保证预算在同一请求内不可被下游就地篡改（工作流只读它做循环上界）；
    需要调整档位时一律走 `resolve_tool_budget()` 重新解析。
    """

    max_tool_calls: int
    sub_query_max_hops: int
    aggregate_max_rounds: int
    aggregate_top_k: int
    extract_max_chunks: int
    tier: str = TIER_NORMAL
    research: bool = False

    def as_dict(self) -> dict[str, Any]:
        """投影为可 JSON 序列化的字典（SSE 事件与 retrieval_trace 共用）。"""
        return {
            "tier": self.tier,
            "research": self.research,
            "max_tool_calls": self.max_tool_calls,
            "sub_query_max_hops": self.sub_query_max_hops,
            "aggregate_max_rounds": self.aggregate_max_rounds,
            "aggregate_top_k": self.aggregate_top_k,
            "extract_max_chunks": self.extract_max_chunks,
        }


NORMAL_BUDGET = ToolBudget(
    max_tool_calls=NORMAL_MAX_TOOL_CALLS,
    sub_query_max_hops=NORMAL_SUB_QUERY_MAX_HOPS,
    aggregate_max_rounds=NORMAL_AGGREGATE_MAX_ROUNDS,
    aggregate_top_k=NORMAL_AGGREGATE_TOOL_TOP_K,
    extract_max_chunks=NORMAL_EXTRACT_MAX_CHUNKS,
    tier=TIER_NORMAL,
    research=False,
)


_RESEARCH_TIERS: dict[str, ToolBudget] = {

    "chain": ToolBudget(10, 3, 3, 24, 28, tier=TIER_RESEARCH_CHAIN, research=True),

    "parallel": ToolBudget(12, 3, 3, 24, 36, tier=TIER_RESEARCH_PARALLEL, research=True),

    "aggregate": ToolBudget(15, 2, 5, 30, 40, tier=TIER_RESEARCH_AGGREGATE, research=True),

    "composite": ToolBudget(15, 3, 4, 30, 36, tier=TIER_RESEARCH_COMPOSITE, research=True),

    "simple": ToolBudget(
        NORMAL_MAX_TOOL_CALLS, NORMAL_SUB_QUERY_MAX_HOPS, NORMAL_AGGREGATE_MAX_ROUNDS,
        NORMAL_AGGREGATE_TOOL_TOP_K, NORMAL_EXTRACT_MAX_CHUNKS,
        tier=TIER_RESEARCH_BASIC, research=True,
    ),
    "meta": ToolBudget(
        NORMAL_MAX_TOOL_CALLS, NORMAL_SUB_QUERY_MAX_HOPS, NORMAL_AGGREGATE_MAX_ROUNDS,
        NORMAL_AGGREGATE_TOOL_TOP_K, NORMAL_EXTRACT_MAX_CHUNKS,
        tier=TIER_RESEARCH_BASIC, research=True,
    ),
}


def resolve_tool_budget(*, research: bool = False, qtype: str | None = None) -> ToolBudget:
    """解析一次请求生效的工具预算。

    - `research=False`（默认）→ 恒返回 `NORMAL_BUDGET`，与改造前行为逐字一致；
    - `research=True` → 按 `qtype` 选档；`qtype` 为空或不认识时按链式型档兜底
      （链式型是系统的默认兜底工作流，给它中等偏上的额度最安全）。

    额外保险：任何档位的 `max_tool_calls` 都被夹取到 ≤15，避免将来改表时越界。
    """
    if not research:
        return NORMAL_BUDGET
    tier = _RESEARCH_TIERS.get(str(qtype or "").strip().lower()) or _RESEARCH_TIERS["chain"]
    if tier.max_tool_calls <= RESEARCH_MAX_TOOL_CALLS:
        return tier

    return replace(tier, max_tool_calls=RESEARCH_MAX_TOOL_CALLS)
