"""混合意图确认（HITL）的纯函数部件。

把"能独立测的部分"从图节点里拆出来，是本项目 的既有做法
（`graphs/aggregate.py` 的 `_sanitize_plan` 同理）。这里承载四件事：

1. **确认负载构造**（`build_confirm_event`）——同一份负载既是 `interrupt()` 的值，
   也是 SSE 的 `intent_confirm` 事件体，避免两处形状漂移；
2. **用户回应的归一化**（`normalize_confirm_answer`）——"是/否/超时"三态，
   未知输入收敛到 `timeout`（= 未否决即默认），绝不因脏输入而误判为"否决"；
3. **重拆结果的校验与收敛**（`parse_resplit_payload`）——复用 的
   `validate_split`（铺满校验：去掉全部标点与空白后必须恰好铺满原句），保证
   "不得修改本意"在重拆路径同样成立；并追加"本轮必须与上一轮不同"的硬约束
   （否则重拆等于掷骰子）；
4. **触发判据**（`should_confirm`）——`split_uncertain` 为主判据、置信度阈值为
   并列的第二道闸。**不要**把阈值改回唯一判据：实测模型自报置信度恒高于 0.9，
   那样会让功能静默失效；
5. **终态构造**（`whole_yes_result` / `reject_result`）——失败终点一律 fail-open。

不含任何图/LLM 依赖，因此可以纯同步单测。
"""

from __future__ import annotations

from typing import Any

from app.agent.intent_gate import (
    IntentGateResult,
    decision_from_groups,
    split_clauses,
    validate_split,
)


ANSWER_YES = "yes"
ANSWER_NO = "no"
ANSWER_TIMEOUT = "timeout"



MAX_RESPLIT_ROUNDS = 3


EXHAUSTED_RETRIEVE_ALL = "retrieve_all"
EXHAUSTED_REJECT = "reject_message"


REJECT_MESSAGE = "对不起，意图识别失败，请重新输入"


_YES_WORDS = ("yes", "y", "true", "1", "是", "对", "确认", "正确", "ok", "好的")
_NO_WORDS = ("no", "n", "false", "0", "否", "不", "不对", "错误", "重试")
_TIMEOUT_WORDS = ("timeout", "超时", "expired")


def normalize_confirm_answer(raw: Any) -> str:
    """归一化用户回应。

    未知输入的收敛方向刻意选 `timeout` 而不是 `no`：`no` 会额外消耗一次重拆预算
    并改变分组，而 `timeout` 的语义是"未否决即默认"，对脏输入最安全（不放大影响面）。
    """
    text = str(raw or "").strip().lower()
    if not text:
        return ANSWER_TIMEOUT
    if text in _YES_WORDS:
        return ANSWER_YES
    if text in _NO_WORDS:
        return ANSWER_NO
    if text in _TIMEOUT_WORDS:
        return ANSWER_TIMEOUT
    return ANSWER_TIMEOUT


def groups_of(result: IntentGateResult | None) -> tuple[list[str], list[str]]:
    """取门控结果的两组子句；结果缺失时返回两个空列表（调用方各自兜底）。"""
    if result is None:
        return [], []
    return list(result.retrieval_subqueries or []), list(result.non_retrieval_subqueries or [])


def build_confirm_event(
    result: IntentGateResult,
    *,
    round_index: int,
    timeout_seconds: int,
    confirm_token: str,
    session_id: str,
    clause_display: dict[str, str] | None = None,
) -> dict[str, Any]:
    """确认卡片负载。

    `confirm_token` 就是图线程键（`<session_id>:<turn_token>`）——恢复请求靠它定位
    挂起态，因此必须与 SSE 事件一起下发；前端把它原样回传即可。
    """
    retrieval, non_retrieval = groups_of(result)
    display = dict(clause_display or {})

    def _displayed(clauses: list[str]) -> list[str]:
        return [display.get(clause, clause) for clause in clauses]

    return {
        "type": "intent_confirm",
        "stage": "request",
        "confirm_token": confirm_token,
        "session_id": session_id,
        "round": int(round_index),
        "max_rounds": MAX_RESPLIT_ROUNDS,
        "timeout_seconds": int(timeout_seconds),
        "groups": {
            "retrieval": retrieval,
            "non_retrieval": non_retrieval,
        },


        "resolved_groups": {
            "retrieval": _displayed(retrieval),
            "non_retrieval": _displayed(non_retrieval),
        },


        "split_uncertain": bool(getattr(result, "split_uncertain", False)),
        "uncertain_clauses": list(getattr(result, "uncertain_clauses", None) or []),
        "confidence": float(result.confidence or 0.0),
        "reason": str(result.reason or ""),
    }


def same_groups(left: tuple[list[str], list[str]], right: tuple[list[str], list[str]]) -> bool:
    """比较两组子句是否完全一致（顺序敏感：顺序即合成顺序）。"""
    return list(left[0]) == list(right[0]) and list(left[1]) == list(right[1])


def resplit_constraint_text(
    previous: IntentGateResult,
    message: str,
    round_index: int,
) -> str:
    """构造注入重拆提示词的约束段。

    原需求里用户点"否"只表达"你错了"，**没有说错在哪**——模型拿不到任何新信号，
    只会在同一分布里重采样。这里固定注入三样东西把它变成有效动作：
    ① 上一次的分组；② 用户否决这一事实；③ 本轮必须与上一轮不同的硬约束。
    """
    retrieval, non_retrieval = groups_of(previous)
    return (
        f"用户已否决你上一轮的分组（这是第 {int(round_index)} 次重试，最多 {MAX_RESPLIT_ROUNDS} 次）。\n"
        f"上一轮的分组是：\n"
        f"- 需要检索：{retrieval or '（空）'}\n"
        f"- 无需检索：{non_retrieval or '（空）'}\n"
        f"本次必须给出**与上一轮不同**的分组，且仍需满足：\n"
        f"1. 只能引用「子句清单」中的子句原文，不得改写、增删、翻译或合并；\n"
        f"2. 两组并集必须恰好铺满原句，不漏字、不多字、不重复、不改顺序；\n"
        f"3. 原句为：{message}"
    )


def parse_resplit_payload(
    payload: Any,
    message: str,
    *,
    previous: IntentGateResult | None = None,
) -> tuple[list[str], list[str]] | None:
    """收敛重拆结果；任何不可用产出返回 `None`（调用方保留上一轮分组并继续计数）。

    两道防线：
    1. `validate_split` 的白名单回填 + 覆盖校验——重拆路径同样不得修改本意；
    2. **必须与上一轮不同**——相同即视为无效产出（模型没听进去否决），
       但**不额外豁免计数**：轮次照样消耗，避免"无限重拆"。
    """
    if not isinstance(payload, dict):
        return None
    retrieval = payload.get("retrieval")
    non_retrieval = payload.get("non_retrieval")
    if not isinstance(retrieval, list) or not isinstance(non_retrieval, list):
        return None
    if not retrieval:
        return None
    ok, mapped_r, mapped_n = validate_split(
        message,
        True,
        [str(item) for item in retrieval],
        [str(item) for item in non_retrieval],
    )
    if not ok:
        return None
    if previous is not None and same_groups((mapped_r, mapped_n), groups_of(previous)):
        return None
    return mapped_r, mapped_n


def result_from_groups(
    message: str,
    retrieval: list[str],
    non_retrieval: list[str],
    *,
    confidence: float,
    reason: str,
    source: str,
    split_uncertain: bool = False,
    uncertain_clauses: list[str] | None = None,
) -> IntentGateResult:
    """按两组子句组装门控结果（决策枚举由两组共同推导，不采信外部结论）。"""
    return IntentGateResult(
        decision=decision_from_groups(retrieval, non_retrieval),
        retrieval_subqueries=list(retrieval),
        non_retrieval_subqueries=list(non_retrieval),
        confidence=float(confidence),
        reason=str(reason or ""),
        source=source,
        separation_source=source,
        valid=True,


        split_uncertain=bool(split_uncertain),
        uncertain_clauses=list(uncertain_clauses or []),
    )


def whole_yes_result(message: str, *, reason: str, source: str = "fallback") -> IntentGateResult:
    """整条按检索（fail-open 终态）。**重试耗尽、超时降级、状态丢失一律落到这里。**

    这是安全底线：用户输入的是合法问题，系统拆解失败不该由用户承担——
    整条检索时分类器、检索、工作流、合成全套仍在，完全能给出合格答案。
    """
    text = str(message or "").strip()
    return IntentGateResult(
        decision="yes",
        retrieval_subqueries=[text] if text else [],
        non_retrieval_subqueries=[],
        confidence=1.0,
        reason=reason,
        source=source,
        separation_source="whole_yes_fallback",
        valid=True,
    )


def whole_no_result(message: str, *, reason: str, source: str = "fallback") -> IntentGateResult:
    """整条无需检索（`no` 分支的兜底形态，供重拆把整句判为元话术时使用）。"""
    text = str(message or "").strip()
    return IntentGateResult(
        decision="no",
        retrieval_subqueries=[],
        non_retrieval_subqueries=[text] if text else [],
        confidence=1.0,
        reason=reason,
        source=source,
        separation_source="whole_no_fallback",
        valid=True,
    )


def should_confirm(
    result: IntentGateResult | None,
    *,
    confidence_threshold: float,
    gate_active: bool,
    client_supported: bool,
    mode: str,
) -> bool:
    """触发条件：`mode=active` + 双 active 已分流 + 客户端声明支持 + 混合题 + **归属存疑**。

    判据的演化（2026-09-20 实测驱动）：

    原判据是"低置信 mixed"（`confidence < 0.75`，真实带 `[0.6, 0.75)`，因
    `GATE_CONFIDENCE_FLOOR=0.6` 会把更低的非 yes 决策改写成 yes）。**该判据被
    实测证伪**：60 次真实门控调用中，模型自报 confidence 只取 `0.9/0.95/0.98/0.99`
    四个值，无一低于 0.75——它是恒高的离散标签，不是概率，阈值永远打不穿，
    功能因此表现为"请求正常、日志无错、永不触发"的静默失效。

    现在的判据是**把决策问题直接问出来**：由模型在 `split_uncertain` 中显式回答
    "是否存在归属真正两可的子句"。置信度阈值降级为**并列的第二道闸**（保持
    "低置信也值得打断"的原意图），因此判定为 `存疑 或 低置信`——不是"且"，
    否则阈值会继续把这唯一的触发通道堵死。
    """
    if mode != "active" or not gate_active or not client_supported:
        return False
    if result is None or result.decision != "mixed":
        return False
    uncertain = bool(getattr(result, "split_uncertain", False))
    low_confidence = float(result.confidence or 0.0) < float(confidence_threshold)
    return uncertain or low_confidence


def clause_count(message: str) -> int:
    return len(split_clauses(message))
