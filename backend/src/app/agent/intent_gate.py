"""意图门控（L0）：「是否需要检索语料」二分 + 混合题子句分离。

职责：在六类分类器之前，用一次小模型结构化调用回答路由真正需要的第一个决策——
「要不要检索语料文档」；并把同时含有"需要检索"与"不需要检索"子句的混合题
（如"你是谁？项目A在哪里？"）拆成两组原文子句，交给双分支串行执行。

设计要点（docs/agent-intent-gate-plan.md 修订三）：
1. 模型主判、规则兜底（G7）：每次请求一次小模型调用；规则层只在模型失败/
   超时/解析失败/校验不过时兜底，未命中一律默认 yes（宁可多查不可漏查）。
2. 不得修改本意（不变式，不依赖提示词自觉）：分离结果去掉**全部**标点与空白
   后，必须恰好铺满原句——既不漏字（丢内容）、也不多字（编造）、更不重排。
   任一违例视同模型失败，走规则兜底。
3. 子句边界由本模块切分后**明确告知模型**，模型只做归属、可选进一步细分，
   不负责发现边界（2026-09-20 实测：让模型自己找边界曾使 29% 的请求因
   "边界与正则不一致"整体退化为规则兜底，并连带把 mixed 压成 yes）。
4. 归属置信**不采信模型自报的 confidence**：实测该值是恒高的离散标签
   （60 次调用仅 0.9/0.95/0.98/0.99，无一低于 0.75），无法充当控制流判据。
   "是否存疑"改为由 `split_uncertain` 显式回答（见 graphs/hitl.py）。
5. 置信门：confidence < 0.6 一律按 yes 处理（整条进检索分支，让门控兜底）。
6. 异常隔离：本模块任何异常都不上抛，最坏退化为规则兜底（多查不漏查）。
7. 规则先行快路径（2026-10-18，`intent_gate_rule_first`）：所有子句均正向命中
   no 模式时直接判 no、跳过模型主判（省 ~4s 云端调用）；yes/混合不短路
   （默认 yes 不是证据），误判 no 由常开的 gate_misroute 检测兜底（G6）。

依赖方向：与 workflows 相同——顶层 `import chain as chain_mod` 并以属性访问
正则口径（运行期查找，测试 monkeypatch 才生效）；chain 在函数内延迟 import
本模块，避免模块级循环依赖。
"""

from __future__ import annotations

import logging
import re
from typing import Any

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
)
from pydantic import (
    BaseModel,
    field_validator,
)


from app.agent import chain as chain_mod
from app.agent.injection_guard import detect_injection
from app.agent.llm import (
    MODULE_INTENT_GATE,
    TIER_SMALL,
    get_langchain_llm,
    resolve_tier_model,
)
from app.agent.llm_fallback import ainvoke_with_fallback
from app.agent.text_utils import (
    extract_json_object,
    format_history_text,
)
from app.core.config import get_settings
from app.prompts import INTENT_GATE, INTENT_GATE_GUARD
from app.prompts.fencing import new_nonce, wrap_data_block
from app.prompts.registry import PROMPT_REGISTRY

logger = logging.getLogger(__name__)


GATE_DECISIONS: tuple[str, ...] = ("yes", "no", "mixed")


GATE_CONFIDENCE_FLOOR = 0.6



_CLAUSE_STRIP_CHARS = " \t\r\n\u3000，。；？！、,.:;?!"




_CLAUSE_SPLIT_RE = re.compile(r"[？！。；?!;\n]+")



_STRIP_ALL_RE = re.compile(rf"[{re.escape(_CLAUSE_STRIP_CHARS)}\s]+")



INTENT_GATE_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "needs_retrieval": {"type": "boolean"},
        "retrieval": {"type": "array", "items": {"type": "string"}},
        "non_retrieval": {"type": "array", "items": {"type": "string"}},


        "split_uncertain": {"type": "boolean"},
        "uncertain_clauses": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": [
        "needs_retrieval", "retrieval", "non_retrieval",
        "split_uncertain", "uncertain_clauses", "confidence", "reason",
    ],
    "additionalProperties": False,
}


def normalize_clause(text: str) -> str:
    """剥除子句首尾的空白与标点符号；白名单之外的任何差异都保留原样。"""
    return str(text or "").strip(_CLAUSE_STRIP_CHARS)


def strip_all(text: str) -> str:
    """剥除**任意位置**的空白与标点。

    这是"不得修改本意"的比对口径：标点与空白的差异不影响语义，而任何增删字、
    改写措辞、调换次序都会在剥离后暴露为不等。刻意不做小写化或同义归一，
    以便"改写"仍被拒绝。
    """
    return _STRIP_ALL_RE.sub("", str(text or ""))


def split_clauses(message: str) -> list[str]:
    """按中英文问号/句号/分号/感叹号与换行拆句；剥首尾空白（白名单允许），归一化后为空的片段丢弃。"""
    raw_parts = _CLAUSE_SPLIT_RE.split(str(message or ""))
    return [part.strip() for part in raw_parts if normalize_clause(part)]


class IntentGateResult(BaseModel):
    """L0 门控结果：二分结论 + 两组原文子句 + 决策来源；供 chain 分流与 trace 落库。"""

    decision: str = "yes"
    retrieval_subqueries: list[str] = []
    non_retrieval_subqueries: list[str] = []
    confidence: float = 0.5
    reason: str = ""
    source: str = "rules"
    separation_source: str = "model"
    valid: bool = True


    split_uncertain: bool = False
    uncertain_clauses: list[str] = []


    blocked: bool = False
    block_reason: str = ""

    @field_validator("decision", mode="before")
    @classmethod
    def _coerce_decision(cls, value: Any) -> str:
        text = str(value or "").strip().lower()
        return text if text in GATE_DECISIONS else "yes"

    def to_event(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "confidence": self.confidence,
            "reason": self.reason,
            "source": self.source,

            "blocked": self.blocked,
            "block_reason": self.block_reason,

            "split_uncertain": self.split_uncertain,
            "uncertain_clauses": list(self.uncertain_clauses),
            "split": {
                "is_mixed": self.decision == "mixed",
                "retrieval_subqueries": list(self.retrieval_subqueries),
                "non_retrieval_subqueries": list(self.non_retrieval_subqueries),
                "separation_source": self.separation_source,
                "valid": self.valid,
                "split_uncertain": self.split_uncertain,
                "uncertain_clauses": list(self.uncertain_clauses),
            },
        }


def _clamp_confidence(value: Any) -> float:
    try:
        return max(0.0, min(float(value), 1.0))
    except (TypeError, ValueError):
        return 0.5


def _coerce_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    text = str(value or "").strip().lower()
    if text in ("true", "1", "yes"):
        return True
    if text in ("false", "0", "no"):
        return False
    return None


def _tile_target(
    target: str,
    retrieval: list[str],
    non_retrieval: list[str],
) -> tuple[list[str], list[str]] | None:
    """判定"两组条目能否恰好铺满 target"。

    为什么不是"和我们的子句清单逐字一致"：真正要守的不变式是**不得修改本意**
    （不得改写、增删、重排用户文本），而不是"模型必须和我们的正则切得一样"。
    实测中模型常按中文逗号自然细分（"样品是怎么做出来的？/ 你觉得…"），
    内容一字未删却因边界错位被判违例，导致请求整体退化为规则兜底——防线口径
    比它要保护的东西更窄，就会把合法输入当攻击挡掉。

    本实现把不变式写成可直接检查的形式：
    - 两组条目各自保持内部顺序（顺序即合成顺序，不得重排）；
    - 二者交替拼接（"铺满"）后必须**逐字符等于** target；
    - 因此：丢字、编造、改写、跨组重排一律拼接不上 → 违例。

    刻意**允许**比正则切得更细的分组（"切得更细但一字未改"是合法的），
    也**允许**合并相邻子句；这正是原口径误伤的来源，也是本实现要放开的自由度。
    条目数量很小（≤ 十余条），用带失败缓存的深度优先即可，无需担心复杂度。
    """
    norm_r = [normalize_clause(item) for item in (retrieval or [])]
    norm_n = [normalize_clause(item) for item in (non_retrieval or [])]
    if any(not strip_all(item) for item in norm_r + norm_n):
        return None
    keys_r = [strip_all(item) for item in norm_r]
    keys_n = [strip_all(item) for item in norm_n]
    memo_fail: set[tuple[int, int, int]] = set()

    def walk(pos: int, ri: int, ni: int) -> tuple[list[str], list[str]] | None:
        if pos == len(target):
            return ([], []) if (ri == len(keys_r) and ni == len(keys_n)) else None
        state = (pos, ri, ni)
        if state in memo_fail:
            return None
        if ri < len(keys_r) and target.startswith(keys_r[ri], pos):
            rest = walk(pos + len(keys_r[ri]), ri + 1, ni)
            if rest is not None:
                return [norm_r[ri], *rest[0]], rest[1]
        if ni < len(keys_n) and target.startswith(keys_n[ni], pos):
            rest = walk(pos + len(keys_n[ni]), ri, ni + 1)
            if rest is not None:
                return rest[0], [norm_n[ni], *rest[1]]
        memo_fail.add(state)
        return None

    return walk(0, 0, 0)


def _validate_split(
    message: str,
    needs_retrieval: bool,
    retrieval: list[str],
    non_retrieval: list[str],
) -> tuple[bool, list[str], list[str]]:
    """校验模型的两组条目是否合法（docs/agent-intent-gate-plan.md 4.1/4.5）。

    三道检查：
    1. **铺满**：两组条目去掉全部标点与空白后，交替拼接必须恰好等于原句同口径形态
       ——不得漏字、编造、改写或跨组重排；
    2. **有序**：各组内部条目顺序即合成顺序，由铺满算法天然保证（不得重排）；
    3. **自洽**：needs_retrieval 与两组的一致性（true 要求检索组非空，false 要求为空）。

    任一违例 → 视同模型失败，走规则兜底。
    """
    if not split_clauses(message):
        return False, [], []
    tiled = _tile_target(strip_all(message), list(retrieval or []), list(non_retrieval or []))
    if tiled is None:
        return False, [], []
    mapped_r, mapped_n = tiled
    if needs_retrieval and not mapped_r:
        return False, [], []
    if not needs_retrieval and mapped_r:
        return False, [], []
    return True, mapped_r, mapped_n





validate_split = _validate_split


def _has_domain_evidence_term(text: str) -> bool:
    terms = getattr(chain_mod, "_DOMAIN_EVIDENCE_TERMS", ())
    return any(term in text for term in terms)


def _rule_decide_clause(clause: str) -> bool:
    """规则兜底的子句级口径（与 chain 既有正则完全同源，经 chain_mod 属性访问防漂移）：
    问候/身份/帮助 → no；资料范围 → no；会话指代且无专业实体词 → no；其余 → yes。"""
    text = normalize_clause(clause)
    if not text:
        return True
    direct_re = getattr(chain_mod, "_DIRECT_ALLOWED_RE", None)
    if direct_re is not None and direct_re.fullmatch(text):
        return False
    if chain_mod._is_resource_scope_meta_question(text):
        return False
    if chain_mod._is_conversation_meta_question(text):
        return _has_domain_evidence_term(text)
    return True


def _fallback_result(
    message: str,
    clauses: list[str],
    decisions: list[bool],
    reason: str,
) -> IntentGateResult:
    if decisions and all(decisions):
        return IntentGateResult(
            decision="yes",
            retrieval_subqueries=list(clauses),
            confidence=0.9,
            reason=reason,
            source="rules",
            separation_source="rules",
            valid=True,
        )
    if decisions and not any(decisions):
        return IntentGateResult(
            decision="no",
            non_retrieval_subqueries=list(clauses),
            confidence=0.9,
            reason=reason,
            source="rules",
            separation_source="rules",
            valid=True,
        )
    return IntentGateResult(
        decision="yes",
        retrieval_subqueries=[message.strip()] if message.strip() else [],
        confidence=0.9,
        reason="规则兜底：混合意图无法判定归属，整体按检索处理（宁可多查不可漏查）",
        source="rules",
        separation_source="whole_yes_fallback",
        valid=True,
    )


def rule_fallback(message: str) -> IntentGateResult:
    """按 chain 既有正则口径做零成本判定；分句结论冲突时整体回退 yes。"""
    clauses = split_clauses(message)
    decisions = [_rule_decide_clause(clause) for clause in clauses]
    return _fallback_result(message, clauses, decisions, "规则兜底：问候/身份/资料范围/会话指代类判定")


def rule_fast_path(message: str) -> IntentGateResult | None:
    """规则先行：**所有子句均正向命中 no 模式**时直接判 no，跳过模型主判（2026-10-18）。

    非对称设计（为什么不是"规则全权主判"）：
    - `_rule_decide_clause` 的 False 只在三种**正向命中**下产生（整句问候/身份/帮助
      的 fullmatch、资料范围元问题、会话指代且无领域词）——命中即证据，判 no 可靠；
    - True（需要检索）是**默认值**而非证据——"没命中 no 模式"≠"确定要检索"，
      拿默认值做混合拆组会产生假混合（这正是规则兜底对冲突整体回退 yes 的原因）。
    因此只有"每个子句都被正向 no 模式命中"才允许短路；任何默认 yes 或冲突子句
    一律返回 None 交模型主判。误判 no 的最坏结局 = 被常开的 gate_misroute 检测
    升级回检索（G6 对称容错），不是答错。

    返回 None 表示"规则不足以单独定夺"，调用方照常走模型主判。结果结构与
    `rule_fallback` 的全 no 分支逐字段同构（仅 separation_source 独立取值，
    供 trace / diag 脚本区分"快路径命中"与"模型失败兜底"）。
    """
    clauses = split_clauses(message)
    if not clauses:
        return None
    decisions = [_rule_decide_clause(clause) for clause in clauses]
    if not all(decision is False for decision in decisions):
        return None
    return IntentGateResult(
        decision="no",
        non_retrieval_subqueries=list(clauses),
        confidence=0.9,
        reason="规则先行：问候/身份/资料范围/会话指代类，跳过模型主判",
        source="rules",
        separation_source="rules_fast_path",
        valid=True,
    )


def _decision_from_groups(
    retrieval: list[str],
    non_retrieval: list[str],
) -> str:
    if retrieval and non_retrieval:
        return "mixed"
    if retrieval:
        return "yes"
    return "no"



decision_from_groups = _decision_from_groups


def clause_catalog(message: str) -> str:
    """把本模块切好的子句清单渲染成编号列表（模型只需在其中选择归属）。

    公开给重拆路径（`graphs/intake`）复用：两条路径必须看到**同一份**清单，
    否则重拆会在与首次分组不同的边界上作答。
    """
    clauses = split_clauses(message)
    return "\n".join(f"{index}. {clause}" for index, clause in enumerate(clauses, start=1)) or "（无）"


def _normalize_uncertain_clauses(raw: Any, message: str) -> list[str]:
    """把模型给出的存疑子句收敛为**原句中的合法子句**；不合法的一律丢弃。

    存疑子句只用于展示与统计（"为什么打断你"），因此刻意做成"尽力而为"：
    丢弃非法项不构成对模型输出的采信，也不会放宽任何防线（分组本身另有铺满校验）。
    """
    allowed = {strip_all(clause) for clause in split_clauses(message)}
    picked: list[str] = []
    for item in raw or []:
        norm = normalize_clause(str(item or ""))
        key = strip_all(norm)
        if key and key in allowed and norm not in picked:
            picked.append(norm)
    return picked


async def _model_gate(
    message: str,
    resolved_question: str | None,
    chat_history: list[dict] | None,
) -> IntentGateResult | None:
    """模型主判。所有失败路径（超时/解析失败/校验违例/低置信外的异常）都返回 None。"""
    nonce = new_nonce()

    history_value = wrap_data_block("history", format_history_text(chat_history) or "（无）", nonce)
    question_value = wrap_data_block("question", message, nonce)
    clauses_value = wrap_data_block("clauses", clause_catalog(message), nonce)
    resolved_value = wrap_data_block("resolved_question", (resolved_question or message).strip() or message, nonce)
    response = await ainvoke_with_fallback(
        [
            SystemMessage(content=INTENT_GATE_GUARD.render()),
            HumanMessage(
                content=PROMPT_REGISTRY.render(
                    INTENT_GATE.name,
                    history=history_value,
                    clauses=clauses_value,
                    question=question_value,
                    resolved_question=resolved_value,
                )
            ),
        ],
        builder=get_langchain_llm,
        stage="intent_gate",
        module=MODULE_INTENT_GATE,
        model=resolve_tier_model(TIER_SMALL),
        temperature=0.0,
        per_attempt_timeout=float(get_settings().intent_gate_timeout_seconds),
        bind_json=("IntentGateDecision", INTENT_GATE_RESPONSE_SCHEMA),
    )
    parsed = extract_json_object(str(response.content))
    if not parsed:
        logger.info("intent gate: model output is not a JSON object, falling back to rules")
        return None
    needs_retrieval = _coerce_bool(parsed.get("needs_retrieval"))
    if needs_retrieval is None:
        logger.info("intent gate: missing needs_retrieval, falling back to rules")
        return None
    ok, retrieval, non_retrieval = _validate_split(
        message,
        needs_retrieval,
        list(parsed.get("retrieval") or []),
        list(parsed.get("non_retrieval") or []),
    )
    if not ok:


        logger.info(
            "intent gate: split failed tiling validation, falling back to rules | clauses=%s "
            "| raw_retrieval=%s | raw_non_retrieval=%s",
            split_clauses(message),
            list(parsed.get("retrieval") or []),
            list(parsed.get("non_retrieval") or []),
        )
        return None
    confidence = _clamp_confidence(parsed.get("confidence"))
    reason = str(parsed.get("reason") or "").strip()
    decision = _decision_from_groups(retrieval, non_retrieval)
    split_uncertain = bool(_coerce_bool(parsed.get("split_uncertain")))
    uncertain_clauses = _normalize_uncertain_clauses(
        parsed.get("uncertain_clauses"), message
    )
    if split_uncertain and not uncertain_clauses:

        split_uncertain = False
    if confidence < GATE_CONFIDENCE_FLOOR and decision != "yes":
        return IntentGateResult(
            decision="yes",
            retrieval_subqueries=[message.strip()] if message.strip() else [],
            confidence=confidence,
            reason=reason or "主判置信度不足，按检索处理（宁可多查不可漏查）",
            source="model",
            separation_source="whole_yes_fallback",
            valid=True,
        )
    return IntentGateResult(
        decision=decision,
        retrieval_subqueries=retrieval,
        non_retrieval_subqueries=non_retrieval,
        confidence=confidence,
        reason=reason,
        source="model",
        separation_source="model",
        valid=True,
        split_uncertain=split_uncertain,
        uncertain_clauses=uncertain_clauses,
    )


async def run_intent_gate(
    message: str,
    resolved_question: str | None = None,
    chat_history: list[dict] | None = None,
    context: Any = None,
) -> IntentGateResult:
    """L0 意图门控入口。

    **第一件事是注入检测**（零成本规则，且必须在任何模型调用之前）：命中即返回
    blocked 结果，由编排层短路拒答——注入载荷不得进入门控主判，也不得进入
    后续的检索与生成流程。

    其次是**规则先行快路径**（`intent_gate_rule_first` 开，默认开）：所有子句均
    正向命中 no 模式时直接判 no、不发起模型调用；未命中（任何默认 yes/冲突）
    落回模型主判。此后与原有链路一致：模型主判一次调用完成「是否检索」二分与
    混合题分离；超时/解析失败/白名单校验不过时降级规则兜底。整体 try/except
    异常隔离——本模块的最坏行为是"多查不漏查"，绝不阻塞主链路。
    """
    verdict = detect_injection(message)
    if verdict.blocked:
        logger.warning(
            "intent gate blocked injection | category=%s | rule=%s | matched=%r",
            verdict.category, verdict.rule_id, verdict.matched,
        )
        return IntentGateResult(
            decision="no",
            reason=verdict.reason,
            confidence=1.0,
            source="injection_guard",
            separation_source="injection_guard",
            valid=True,
            blocked=True,
            block_reason=f"{verdict.category}/{verdict.rule_id}: {verdict.matched}",
        )
    if bool(getattr(get_settings(), "intent_gate_rule_first", False)):
        fast = rule_fast_path(message)
        if fast is not None:
            logger.info(
                "intent gate: rule fast-path hit (no), skipping model call | clauses=%s",
                split_clauses(message),
            )
            return fast
    try:
        result = await _model_gate(message, resolved_question, chat_history)
        if result is not None:
            return result
    except TimeoutError:
        logger.warning(
            "intent gate timed out after %ss, falling back to rules",
            get_settings().intent_gate_timeout_seconds,
        )
    except Exception:


        logger.warning("intent gate failed, falling back to rules", exc_info=True)
    return rule_fallback(message)
