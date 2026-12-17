"""Skill 按需加载选择器（模型判断是否需要使用 skill）。

取代「output 环节无条件全量挂载」：
1. 把可用 skill 目录（skill_key + display_name + description）与用户问题交给小模型；
2. 模型返回 JSON 字符串数组（命中的 skill_key，≤ skills_max_selected）；
3. 只把选中项渲染进合成提示词——模型说不需要就一个都不挂。

fail-open 纪律（skill 链路故障绝不阻断主链路）：
- 调用超时/异常/输出不可解析 → **全量保留**候选 skill（退回 v1 行为）；
- 模型返回空数组 = 模型判断「本问题不需要任何 skill」→ 合法结果，一个不挂；
- 输出里的未知 key / 重复 key 一律丢弃；超出上限按目录顺序截断。
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import replace

from app.agent.llm import get_langchain_llm, resolve_tier_model, TIER_SMALL
from app.agent.llm_fallback import ainvoke_with_fallback
from app.agent.skills.resolver import ResolvedSkill, SkillBundle
from app.core.config import get_settings

logger = logging.getLogger(__name__)


_SELECTOR_STAGE = "skill_selector"


_SELECTION_PROMPT = """你是一个技能调度器。下面是当前可用的技能目录（编号. 名称：描述），以及用户的问题。

## 技能目录
{catalog}

## 用户问题
{question}

## 任务
判断回答该问题**需要**应用哪些技能。判断标准：
- 技能的描述与问题的主题、意图或回答要求相关才选择；
- 问候、闲聊、与技能描述无关的问题一律不选；
- 宁缺毋滥：最多选 {max_selected} 个。

只输出一个 JSON 字符串数组（如 ["skill-a","skill-b"]），不需要的输出 []。
禁止输出数组之外的任何文字。"""


def _build_catalog(skills: list[ResolvedSkill]) -> str:
    lines = []
    for i, s in enumerate(skills, start=1):
        desc = s.description or s.display_name or s.skill_key
        lines.append(f"{i}. {s.skill_key}（{s.display_name or s.skill_key}）：{desc}")
    return "\n".join(lines)


def _parse_selection(raw: str, valid_keys: list[str], max_selected: int) -> list[str]:
    """解析模型输出：JSON 数组 → 交集 + 去重 + 上限截断；不可解析抛 ValueError。"""
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        raise ValueError("selection output is not a JSON array")
    valid = set(valid_keys)
    selected: list[str] = []
    for item in parsed:
        key = str(item).strip()
        if key in valid and key not in selected:
            selected.append(key)
        if len(selected) >= max_selected:
            break
    return selected


async def select_skills(question: str, skills: list[ResolvedSkill]) -> tuple[list[ResolvedSkill], dict]:
    """模型挑选：返回 (入选 skill 列表, trace)。任何故障 fail-open 全量保留。"""
    if not skills:
        return [], {"source": "no_candidates", "selected": [], "skipped": []}
    settings = get_settings()
    max_selected = max(1, int(settings.skills_max_selected))
    if not settings.skills_model_selection_enabled:
        return list(skills), {"source": "disabled", "selected": [s.skill_key for s in skills], "skipped": []}
    if len(skills) == 1 and max_selected >= 1:


        pass

    catalog = _build_catalog(skills)
    prompt = _SELECTION_PROMPT.format(catalog=catalog, question=str(question or "").strip()[:1000], max_selected=max_selected)
    valid_keys = [s.skill_key for s in skills]
    try:
        from langchain_core.messages import HumanMessage, SystemMessage

        response = await ainvoke_with_fallback(
            [
                SystemMessage(content="你是技能调度器，只输出 JSON 数组。"),
                HumanMessage(content=prompt),
            ],
            builder=get_langchain_llm,
            stage=_SELECTOR_STAGE,
            model=resolve_tier_model(TIER_SMALL),
            temperature=0.0,
            per_attempt_timeout=float(settings.skills_selector_timeout_seconds),
        )
        selected_keys = _parse_selection(str(response.content), valid_keys, max_selected)
    except asyncio.TimeoutError:
        logger.warning("skill selector timed out after %ss, fail-open full load", settings.skills_selector_timeout_seconds)
        return list(skills), {"source": "timeout_fail_open", "selected": valid_keys, "skipped": []}
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        logger.warning("skill selector output unparseable (%s: %s), fail-open full load", type(exc).__name__, exc)
        return list(skills), {"source": "parse_fail_open", "selected": valid_keys, "skipped": []}
    except Exception as exc:
        logger.warning("skill selector failed (%s: %s), fail-open full load", type(exc).__name__, exc)
        return list(skills), {"source": "error_fail_open", "selected": valid_keys, "skipped": []}

    selected = [s for s in skills if s.skill_key in set(selected_keys)]
    skipped = [k for k in valid_keys if k not in set(selected_keys)]
    trace = {"source": "llm", "selected": selected_keys, "skipped": skipped}
    logger.info("skill selection: question=%r selected=%s skipped=%s", str(question)[:60], selected_keys, skipped)
    return selected, trace


def filter_bundle_skills(bundle, selected_keys: list[str]):
    """按选择结果重建 bundle（frozen dataclass → replace）；shadow 集不动。"""
    keep = set(selected_keys)
    return replace(bundle, injected=tuple(s for s in bundle.injected if s.skill_key in keep))





def qtype_of_skill(skill: ResolvedSkill) -> list[str]:
    """读 skill metadata 的 match_qtype 声明；缺省/非法一律视为无路由（无条件注入）。"""
    raw = (skill.metadata or {}).get("match_qtype")
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if str(x).strip()]
    return []


def split_routed_skills(skills: list[ResolvedSkill]) -> tuple[list[ResolvedSkill], list[ResolvedSkill]]:
    """候选二分：结构类（声明 match_qtype）走确定性路由，语义类走小模型挑选。"""
    semantic = [s for s in skills if not qtype_of_skill(s)]
    routed = [s for s in skills if qtype_of_skill(s)]
    return semantic, routed


def filter_bundle_by_qtype(bundle: SkillBundle, qtype: str | None) -> tuple[SkillBundle, dict]:
    """按问题类型过滤 bundle 中声明了 match_qtype 的 skill。

    语义：qtype 为 None/空 → fail-open 全量保留（分类缺失时不改变现网行为）；
    声明了 match_qtype 且 qtype 不在其列表 → 剔除（该 skill 本不该服务此形态）；
    未声明 match_qtype 的 skill 不受影响。
    返回 (过滤后 bundle, trace)：trace 记 qtype / kept / dropped，供 Langfuse 留痕与漏加载归因。
    """
    qt = str(qtype or "").strip()
    if not qt:
        return bundle, {"source": "no_qtype_fail_open", "qtype": None, "kept": [], "dropped": []}
    kept: list[ResolvedSkill] = []
    dropped: list[str] = []
    for s in bundle.injected:
        allowed = qtype_of_skill(s)
        if allowed and qt not in allowed:
            dropped.append(s.skill_key)
            continue
        kept.append(s)
    new_bundle = replace(bundle, injected=tuple(kept))
    trace = {"source": "qtype_routing", "qtype": qt, "kept": [s.skill_key for s in kept], "dropped": dropped}
    if dropped:
        logger.info("skill qtype routing: qtype=%s dropped=%s", qt, dropped)
    return new_bundle, trace
