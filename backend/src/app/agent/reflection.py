"""合成阶段 Reflection：草稿 → 结构化评审 → 定向修订 → 保真闸。

定位与 `QUALITY_GATE` 的关系
---------------------------
`QUALITY_GATE` 判的是「证据够不够」（检索阶段，驱动下一跳工具选择）；
本模块判的是「证据齐了之后答案写得对不对」（合成阶段，驱动一次定向修订）。
两者正交，互不替代：`FINAL_ANSWER` 里那批"模型一次成稿必然偶发违反"的硬约束
（覆盖契约、跨主体嫁接、多源冲突归因、限定条件保留、引用标注）此前**完全没有回路**。

与 `graphs/synthesis.py` 的分工
------------------------------
本模块不依赖 LangGraph，只做三件事：触发门控、提示词调用与解析、确定性判据。
图只负责编排与节点间状态传递，因此全部判据都能脱离图单独单测
（与 `budget.py` / `evidence_pool.py` 同一定位）。

三条设计纪律（写错即静默改变行为）
--------------------------------
1. **评审失败一律 fail-open 到草稿**：超时、格式错、端点不可用都不产生修订，
   只留下 WARNING。方向与 `_rewrite_fidelity_check` 的 fail-closed **相反**——
   因为代价函数不同：这里"多跑一次修订"的损失远小于"把已经写对的答案改坏"。
2. **保真闸全部用确定性判据，不用模型自评**：篇幅比、引用标记完整性、越界编号。
   模型自报 confidence 恒 ≥0.9 无区分度（HITL 教训），不得进入控制流。
3. **收敛判据是代码而不是提示词**：第二轮修订的准入由 `should_continue_revision`
   在边函数里算，提示词无权决定继续几轮。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.agent import chain as chain_mod
from app.agent.llm import (
    MODULE_REFLECTION,
    TIER_LARGE,
    get_langchain_llm,
    resolve_tier_model,
)
from app.agent.llm_fallback import ainvoke_with_fallback
from app.prompts import (
    PROMPT_REGISTRY,
    REFLECTION_CRITIQUE,
    REFLECTION_CRITIQUE_GUARD,
    REFLECTION_REVISE,
)

logger = logging.getLogger(__name__)



MODE_OFF = "off"
MODE_SHADOW = "shadow"
MODE_ACTIVE = "active"
REFLECTION_MODES: tuple[str, ...] = (MODE_OFF, MODE_SHADOW, MODE_ACTIVE)







MAX_ROUNDS_DEFAULT = 2
MIN_REVISION_RATIO_DEFAULT = 0.85
MIN_DRAFT_CHARS_DEFAULT = 120
MAX_EVIDENCE_CHARS = 12000
CRITIQUE_TIMEOUT_SECONDS = 20.0







REVISION_TIMEOUT_SECONDS = 60.0
REVISION_BUDGET_SECONDS = 90.0
REVISE_FALLBACK_RATIO = 0.8
REPLAY_CHUNK_CHARS_DEFAULT = 12
REPLAY_INTERVAL_MS_DEFAULT = 6




ISSUE_KINDS: frozenset[str] = frozenset({
    "coverage_missing",
    "citation_missing",
    "citation_invalid",
    "cross_subject",
    "conflict_flattened",
    "attribution_missing",
    "qualifier_dropped",
    "fabricated_object",
    "source_field_leaked",
    "structure_violation",
})








MUST_FIX_KINDS: frozenset[str] = frozenset({
    "coverage_missing",
    "cross_subject",
    "conflict_flattened",
    "qualifier_dropped",
    "fabricated_object",
    "source_field_leaked",
    "structure_violation",
})



STOP_NO_MUST_FIX = "no-must-fix"

SEVERITY_HIGH = "high"
SEVERITY_MEDIUM = "medium"
VERDICT_PASS = "pass"
VERDICT_REVISE = "revise"


_SOURCE_FIELD_LITERALS: tuple[str, ...] = ("document_id", "chunk_id", "文件编号", "文献编号")







@dataclass(frozen=True)
class ReflectionSettings:
    """一次请求生效的 Reflection 配置（由部署开关解析而来，请求内不可变）。"""

    mode: str = MODE_OFF
    max_rounds: int = MAX_ROUNDS_DEFAULT
    must_fix_only: bool = True
    min_revision_ratio: float = MIN_REVISION_RATIO_DEFAULT
    min_draft_chars: int = MIN_DRAFT_CHARS_DEFAULT
    critique_timeout_seconds: float = CRITIQUE_TIMEOUT_SECONDS
    revision_timeout_seconds: float = REVISION_TIMEOUT_SECONDS
    revision_budget_seconds: float = REVISION_BUDGET_SECONDS
    max_evidence_chars: int = MAX_EVIDENCE_CHARS
    replay_chunk_chars: int = REPLAY_CHUNK_CHARS_DEFAULT
    replay_interval_ms: int = REPLAY_INTERVAL_MS_DEFAULT


@dataclass(frozen=True)
class ReflectionInput:
    """评审与修订所需的**全部原始素材**。

    刻意不复用 `_final_messages` 渲染出的消息序列：评审需要的是结构化字段
    （哪部分是问题、哪部分是证据、哪部分是覆盖契约），而不是已经拼成一整块的提示词。
    引用清单文本由 `chain._citation_index_for()` 统一渲染，保证两侧编号口径一致。
    """

    question: str
    resolved_question: str
    evidence_text: str
    coverage_plan: str
    citation_index: str
    citation_markers: frozenset[int]
    settings: ReflectionSettings
    trigger: str = ""
    canary: str | None = None
    known_ids: set[str] | frozenset[str] | None = None


    citations_raw: tuple[dict, ...] = ()
    zero_hit_sub_queries: tuple = ()
    recheck_hook: Any = None




    skeleton: str = ""


@dataclass(frozen=True)
class CritiqueResult:
    """一次评审的产物。"""

    verdict: str
    issues: tuple[dict[str, Any], ...] = ()
    degraded: bool = False
    reason: str = ""

    @property
    def high_count(self) -> int:
        return sum(1 for issue in self.issues if issue.get("severity") == SEVERITY_HIGH)

    def as_event(self, *, round_index: int) -> dict[str, Any]:
        return {
            "type": "reflection",
            "stage": "critique",
            "round": round_index,
            "verdict": self.verdict,
            "degraded": self.degraded,
            "reason": self.reason,
            "issue_count": len(self.issues),
            "high_count": self.high_count,
            "issues": [dict(issue) for issue in self.issues],
        }







def _coerce_mode(raw: Any) -> str:
    value = str(raw or "").strip().lower()
    return value if value in REFLECTION_MODES else MODE_OFF


def resolve_reflection_settings(settings: Any = None) -> ReflectionSettings:
    """从全局配置解析生效档位与调参；任何字段缺失/非法都回退默认值（永不抛）。"""
    if settings is None:
        try:
            from app.core.config import get_settings

            settings = get_settings()
        except Exception:
            logger.debug("Reflection settings unavailable, using defaults", exc_info=True)
            settings = None
    get = (lambda name, default: getattr(settings, name, default)) if settings is not None else (lambda name, default: default)

    def _positive_int(name: str, default: int) -> int:
        try:
            value = int(get(name, default))
        except (TypeError, ValueError):
            return default
        return value if value >= 0 else default

    def _ratio(name: str, default: float) -> float:
        try:
            value = float(get(name, default))
        except (TypeError, ValueError):
            return default
        return value if 0.0 < value <= 1.0 else default

    def _positive_float(name: str, default: float) -> float:



        try:
            value = float(get(name, default))
        except (TypeError, ValueError):
            return default
        return value if value > 0 else default

    def _flag(name: str, default: bool) -> bool:
        value = get(name, default)
        if isinstance(value, bool):
            return value
        text = str(value or "").strip().lower()
        if text in ("true", "1", "yes", "on"):
            return True
        if text in ("false", "0", "no", "off"):
            return False
        return default

    return ReflectionSettings(
        mode=_coerce_mode(get("agent_synthesis_reflection_mode", MODE_OFF)),
        max_rounds=_positive_int("agent_synthesis_reflection_max_rounds", MAX_ROUNDS_DEFAULT),
        must_fix_only=_flag("agent_synthesis_reflection_must_fix_only", True),
        min_revision_ratio=_ratio("agent_synthesis_reflection_min_ratio", MIN_REVISION_RATIO_DEFAULT),
        min_draft_chars=_positive_int("agent_synthesis_reflection_min_draft_chars", MIN_DRAFT_CHARS_DEFAULT),
        critique_timeout_seconds=float(get("agent_synthesis_reflection_critique_timeout", CRITIQUE_TIMEOUT_SECONDS) or CRITIQUE_TIMEOUT_SECONDS),
        revision_timeout_seconds=_positive_float("agent_synthesis_reflection_revision_timeout", REVISION_TIMEOUT_SECONDS),
        revision_budget_seconds=_positive_float("agent_synthesis_reflection_revision_budget", REVISION_BUDGET_SECONDS),
        max_evidence_chars=_positive_int("agent_synthesis_reflection_max_evidence_chars", MAX_EVIDENCE_CHARS),
        replay_chunk_chars=max(1, _positive_int("agent_synthesis_reflection_replay_chunk_chars", REPLAY_CHUNK_CHARS_DEFAULT)),
        replay_interval_ms=_positive_int("agent_synthesis_reflection_replay_interval_ms", REPLAY_INTERVAL_MS_DEFAULT),
    )


def reflection_trigger(
    settings: ReflectionSettings,
    *,
    research: bool,
) -> str | None:
    """仅研究模式触发：游客与常规请求一律不做答案复核。

    2026-09-23 口径收紧：游客与研究人员的 Agent 流程保持一致，差异只保留
    工具权限、角色契约提示词与答案复核三处。原先的 depth-detailed /
    coverage-contract 触发分支移除——游客的 detailed 档与覆盖契约请求
    不再触发评审，省一次 LLM 调用。默认行为（off 档）与改造前逐字一致。
    """
    if settings.mode == MODE_OFF:
        return None
    if settings.max_rounds <= 0:
        return None
    if research:
        return "research-mode"
    return None


def early_exit_reason(draft: str, source: ReflectionInput) -> str | None:
    """判定草稿是否"没有任何可被修订的空间"。

    与 `_rewrite_confidence` 的"结构性零增益不复核"同构：能在本地确定性判定
    "跑了也不会有收益"时，绝不发一次 LLM 调用。**只做零假阳性判定**——
    拿不准一律放行（宁可多跑一次，不可漏评审）。
    """
    text = (draft or "").strip()
    if not text:
        return "empty-draft"
    if len(text) < source.settings.min_draft_chars:
        return "draft-too-short"
    has_grounding = bool((source.evidence_text or "").strip()) or bool(source.citation_index.strip())
    if not has_grounding:

        return "no-grounding"
    return None







def _markers_of(text: str) -> set[int]:
    return {int(item) for item in chain_mod._CITATION_MARKER_RE.findall(text or "")}


def revision_fidelity(
    revision: str,
    base: str,
    *,
    allowed_markers: frozenset[int],
    min_ratio: float,
) -> tuple[bool, str]:
    """四条零假阳性判据，任一不过即回退上一版。

    设计取向：**只拦"明确退化"**。篇幅比用下限而非区间（修正是允许变长的）；
    引用标记只拦"整批消失"（个别句子被重写而丢标注属正常）；越界编号只拦"新增"
    （修订按 issue 要求删越界编号是合法行为）。
    """
    text = (revision or "").strip()
    if not text:
        return False, "empty-revision"
    base_len = max(len((base or "").strip()), 1)
    ratio = len(text) / base_len
    if ratio < min_ratio:
        return False, f"length-shrunk:{ratio:.2f}<{min_ratio:.2f}"
    if ratio < REVISE_FALLBACK_RATIO:
        logger.warning("Revision unusually short: ratio=%.2f (base=%d revised=%d)", ratio, base_len, len(text))
    base_markers = _markers_of(base)
    revision_markers = _markers_of(text)
    if base_markers and not revision_markers:
        return False, "citations-dropped"
    introduced = revision_markers - base_markers
    allowed = set(allowed_markers)
    if introduced - allowed:
        return False, f"invalid-marker-added:{sorted(introduced - allowed)}"
    for literal in _SOURCE_FIELD_LITERALS:
        if literal in text and literal not in (base or ""):
            return False, f"source-field-leaked:{literal}"
    return True, ""


def should_continue_revision(
    round_index: int,
    current: CritiqueResult,
    *,
    previous_high: int = 0,
    max_rounds: int,
    must_fix_only: bool = True,
) -> tuple[bool, str]:
    """轮次上限 + 必须类准入 + 严格下降三闸。

    首轮准入（2026-09-22 收紧）：`must_fix_only` 开启时，纯非必须类（引用标注与格式）
    的问题**不触发修订**——评测显示这类请求占触发量的约五成，各付一次 ≈16s 的非流式修订
    纯属浪费；发现但未修的事实以 `stop_reason="no-must-fix"` 留痕，与"没发现问题"可区分。
    第二轮（round_index ≥ 1）额外要求"high 级问题数严格下降"——同量级问题数不降
    说明修订没有真正收敛，再修只会引入新漂移（Reflexion 类工作的典型失效模式）。
    判据只吃整数与 kind 白名单，不吃模型自报分数：自报 confidence 恒 ≥0.9 无区分度（HITL 教训）。
    """
    if round_index >= max_rounds:
        return False, "max-rounds"
    if not current.issues:
        return False, "no-issues"
    if round_index == 0:
        if must_fix_only and not any(issue.get("kind") in MUST_FIX_KINDS for issue in current.issues):
            return False, STOP_NO_MUST_FIX
        return True, ""
    if current.high_count <= 0:
        return False, "no-high-issues"
    if current.high_count < max(previous_high, 0):
        return True, ""
    return False, f"no-strict-decrease:{current.high_count}>={max(previous_high, 0)}"







def normalize_issues(raw: Any) -> tuple[tuple[dict[str, Any], ...], int]:
    """白名单过滤 + 必填字段校验；返回 (保留的问题, 丢弃条数)。

    丢弃规则（对应 REFLECTION_CRITIQUE 硬规则 1/5 的代码级兜底）：
    kind 不在白名单、span 为空、非 dict —— 一律丢弃。**span 为空即丢弃**是关键：
    指不出正文原句的意见无法定向修订，只会诱导修订器自由发挥。
    """
    if not isinstance(raw, list):
        return (), 0
    kept: list[dict[str, Any]] = []
    dropped = 0
    for item in raw:
        if not isinstance(item, dict):
            dropped += 1
            continue
        kind = str(item.get("kind") or "").strip()
        span = " ".join(str(item.get("span") or "").split())
        if kind not in ISSUE_KINDS or not span:
            dropped += 1
            continue
        severity = str(item.get("severity") or "").strip().lower()
        kept.append(
            {
                "kind": kind,
                "severity": severity if severity in (SEVERITY_HIGH, SEVERITY_MEDIUM) else SEVERITY_MEDIUM,
                "span": span[:200],
                "detail": " ".join(str(item.get("detail") or "").split())[:200],
                "fix": " ".join(str(item.get("fix") or "").split())[:200],
            }
        )
    return tuple(kept), dropped


def parse_critique(raw_content: str) -> CritiqueResult:
    """严格 schema：`verdict` 必须是 pass/revise，issues 必须是列表。

    格式不符一律 `degraded=True + verdict=pass`（fail-open 到草稿），
    由调用方打 WARNING——"评审静默失效"与"草稿确实没问题"在产出上不可区分，
    日志是唯一的失效可见性来源（沿用引用 fail-open 的审计口径）。
    """
    parsed = chain_mod._extract_json_object(str(raw_content or ""))
    if not isinstance(parsed, dict):
        return CritiqueResult(verdict=VERDICT_PASS, degraded=True, reason="malformed-critique-json")
    verdict = str(parsed.get("verdict") or "").strip().lower()
    if verdict not in (VERDICT_PASS, VERDICT_REVISE):
        return CritiqueResult(verdict=VERDICT_PASS, degraded=True, reason="malformed-verdict")
    issues, dropped = normalize_issues(parsed.get("issues"))
    if dropped:
        logger.info("Reflection critique dropped %d malformed issue(s)", dropped)
    if verdict == VERDICT_REVISE and not issues:
        return CritiqueResult(verdict=VERDICT_PASS, degraded=True, reason="revise-without-usable-issue")
    return CritiqueResult(verdict=verdict, issues=issues, reason="")


def merge_structure_issues(
    result: CritiqueResult,
    violations: tuple[str, ...] | list[str],
) -> CritiqueResult:
    """把结构门控的确定性违规并入评审结论（纯函数，供评审节点调用）。

    为什么用 issue 通道而不是独立节点：修订器已经会按 issue 清单定向修复，
    structure_violation 以同一形状流入，修订提示词天然可见——不需要新事件类型、
    不需要改收敛判据（structure_violation 属 MUST_FIX_KINDS，必触发修订）。

    违规是**零假阳性判据**（行数/空格/正则级检查），因此：
    - 有违规 ⇒ verdict 强制 revise（模型报 pass 也拦不住）；
    - 每条违规 severity=high（结构形态错了，整份答案的组织就不对，非格式小瑕疵）。
    无违规时原样返回（不改 verdict、不加 issues——模型判 pass 不得被门控推翻）。
    """
    if not violations:
        return result
    merged: list[dict[str, Any]] = [dict(issue) for issue in result.issues]
    for v in violations:
        merged.append({
            "kind": "structure_violation",
            "severity": SEVERITY_HIGH,
            "span": str(v)[:200],
            "detail": "结构校验器判定的骨架违规（确定性规则，非主观意见）",
            "fix": "按本题系统指定骨架重排结构（如补齐矩阵表格/补总评节），事实与引用编号绑定关系不得变",
        })
    return CritiqueResult(
        verdict=VERDICT_REVISE,
        issues=tuple(merged),
        degraded=result.degraded,
        reason=result.reason or "structure-gate",
    )


def _clip(text: str, limit: int) -> str:
    value = str(text or "")
    if limit <= 0 or len(value) <= limit:
        return value
    head = limit * 2 // 3
    tail = limit - head
    return f"{value[:head]}\n\n…（中间 {len(value) - limit} 字证据已省略）…\n\n{value[-tail:]}"







async def run_critique(
    source: ReflectionInput,
    draft: str,
    *,
    round_index: int = 0,
) -> CritiqueResult:
    """评审草稿，产出问题清单。任何失败形态都返回 `degraded=True` 的 pass。"""
    settings = source.settings
    evidence_text = _clip(source.evidence_text, settings.max_evidence_chars)
    prompt = PROMPT_REGISTRY.render(
        REFLECTION_CRITIQUE.name,
        question=source.question,
        resolved_question=source.resolved_question or source.question,
        coverage_plan=source.coverage_plan or "（无）",
        citation_index=source.citation_index or "（无）",
        evidence=evidence_text or "（无）",
        draft=draft,
    )
    try:
        response = await ainvoke_with_fallback(
            [
                SystemMessage(content=REFLECTION_CRITIQUE_GUARD.render()),
                HumanMessage(content=prompt),
            ],
            builder=get_langchain_llm,
            stage="reflection_critique",
            module=MODULE_REFLECTION,
            model=resolve_tier_model(TIER_LARGE),
            temperature=0.0,
            per_attempt_timeout=settings.critique_timeout_seconds,
        )
    except TimeoutError:
        logger.warning(
            "Synthesis reflection critique timed out after %ss (round=%d, draft=%d chars)",
            settings.critique_timeout_seconds, round_index, len(draft or ""),
        )
        return CritiqueResult(verdict=VERDICT_PASS, degraded=True, reason="critique-timeout")
    except Exception:
        logger.warning("Synthesis reflection critique unavailable (round=%d)", round_index, exc_info=True)
        return CritiqueResult(verdict=VERDICT_PASS, degraded=True, reason="critique-unavailable")
    result = parse_critique(str(getattr(response, "content", "") or ""))
    if result.degraded:
        logger.warning(
            "Synthesis reflection critique degraded (round=%d): %s", round_index, result.reason
        )
    return result


async def run_revision(
    source: ReflectionInput,
    base: str,
    critique: CritiqueResult,
    *,
    round_index: int = 0,
) -> str | None:
    """按问题清单定向修订，返回修订稿全文；任何失败返回 None。"""
    settings = source.settings
    issues_json = json.dumps(list(critique.issues), ensure_ascii=False)
    prompt = PROMPT_REGISTRY.render(
        REFLECTION_REVISE.name,
        question=source.question,
        resolved_question=source.resolved_question or source.question,
        coverage_plan=source.coverage_plan or "（无）",
        citation_index=source.citation_index or "（无）",
        evidence=_clip(source.evidence_text, settings.max_evidence_chars) or "（无）",
        draft=base,
        issues=issues_json,
    )
    try:
        response = await ainvoke_with_fallback(
            [
                SystemMessage(content=REFLECTION_CRITIQUE_GUARD.render()),
                HumanMessage(content=prompt),
            ],
            builder=get_langchain_llm,
            stage="reflection_revision",
            module=MODULE_REFLECTION,
            model=resolve_tier_model(TIER_LARGE),
            builder_timeout=settings.revision_timeout_seconds,
            per_attempt_timeout=settings.revision_timeout_seconds,
            total_budget=settings.revision_budget_seconds,
        )
    except Exception:
        logger.warning("Synthesis reflection revision failed (round=%d)", round_index, exc_info=True)
        return None
    text = str(getattr(response, "content", "") or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        for prefix in ("markdown", "text", "json"):
            text = text.removeprefix(prefix)
        text = text.strip()
    return text or None


def filter_candidate(text: str, source: ReflectionInput) -> str:
    """修订稿必须与草稿同口径清洗（canary / 伪造 fence / 越界 ID / 目录行）。

    用**非流式**喂法：整段一次喂入再冲洗缓冲——保真闸必须看到"用户实际会看到的那份文本"，
    否则会出现"未过滤稿过了长度闸、过滤后却比草稿还短"的错判。
    """
    answer_filter = chain_mod._StreamingAnswerFilter(canary=source.canary, known_ids=source.known_ids)
    return (answer_filter.feed(text) + answer_filter.close()).strip()


def with_settings(source: ReflectionInput, settings: ReflectionSettings) -> ReflectionInput:
    return replace(source, settings=settings)
