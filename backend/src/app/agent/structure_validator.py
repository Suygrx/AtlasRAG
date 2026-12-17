"""骨架感知的结构校验器（output-structured-answer skill 的运行时落点）。

与 skill 的关系
----------------
`agent_skills/output-structured-answer/` 是同一套规则的「资料面」：SKILL.md 是生成纪律，
references/ 是各骨架细则，scripts/check_structure.py 是 CI/离线校验器。本模块是规则在
**运行链路**的可执行形态（容器内没有 agent_skills 目录，也不该 subprocess 起进程），
检查项与脚本逐条对应；两边规则改动必须同步（脚本 docstring 已注明）。

设计纪律
--------
- 纯函数、零 IO、零 LLM：全部判定确定性的，任何异常形态都宁可放行（fail-open），
  绝不允许校验器本身把回答链路拖垮；
- 「骨架由系统侧判定」（SKILL.md 最高规则）：`determine_skeleton()` 按工作流形态
  机械映射，合成器与评审器都不得自行归类。
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)


SKELETON_SIMPLE = "simple"
SKELETON_PARALLEL = "parallel"
SKELETON_CHAIN = "chain"
SKELETON_AGGREGATE = "aggregate"
SKELETON_COMPOSITE = "composite"
SKELETON_TABLE = "table"
SKELETONS = frozenset({
    SKELETON_SIMPLE, SKELETON_PARALLEL, SKELETON_CHAIN,
    SKELETON_AGGREGATE, SKELETON_COMPOSITE, SKELETON_TABLE,
})

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
CN_NUM_RE = re.compile(r"^[一二三四五六七八九十]+、")
TABLE_ROW_RE = re.compile(r"^\|.*\|\s*$")

TABLE_SEP_RE = re.compile(r"^\|[\s:-]*-[\s:|-]*\|\s*$")
CITATION_RE = re.compile(r"\[\d+\]")


def determine_skeleton(workflow: str, sub_query_count: int = 0) -> str:
    """工作流形态 → 骨架名（系统侧判定，SKILL.md 最高规则的代码落点）。

    映射依据：
    - simple：单一事实问句 → 简单型两段式；
    - chain：环节顺序链 → 链式型；
    - aggregate：汇总评估 → 聚合型（维度评述 + 收口总评）；
    - parallel：并列多对象且分解计划 ≥2 条子查询（对象与属性维度俱备）→
      矩阵表格型（FINAL_ANSWER Q1 表格硬触发的确定性化）；
    - composite：多层混合 → 综合型（先总后分）；
    - 其余（meta / direct / 未知）：空串 = 不启用结构门控。
    """
    workflow = str(workflow or "").strip().lower()
    if workflow == "simple":
        return SKELETON_SIMPLE
    if workflow == "chain":
        return SKELETON_CHAIN
    if workflow == "aggregate":
        return SKELETON_AGGREGATE
    if workflow == "parallel":
        return SKELETON_TABLE if sub_query_count >= 2 else SKELETON_PARALLEL
    if workflow == "composite":
        return SKELETON_COMPOSITE
    return ""







def _headings(text: str) -> list[tuple[int, str, int]]:
    out: list[tuple[int, str, int]] = []
    for i, line in enumerate(text.splitlines(), 1):
        m = HEADING_RE.match(line.strip())
        if m:
            out.append((len(m.group(1)), m.group(2).strip(), i))
    return out


def _sections(headings: list[tuple[int, str, int]], lines: list[str]) -> list[tuple[int, str, list[str]]]:
    """按标题切节，返回 [(级别, 标题, 正文行)]。"""
    out: list[tuple[int, str, list[str]]] = []
    if headings and headings[0][2] > 1:
        out.append((0, "_preamble_", lines[: headings[0][2] - 1]))
    for idx, (level, title, lineno) in enumerate(headings):
        start = lineno
        end = headings[idx + 1][2] - 1 if idx + 1 < len(headings) else len(lines)
        out.append((level, title, lines[start:end]))
    return out


def _paras(body_lines: list[str]) -> list[str]:
    """正文按空行切段，返回非空段文本列表。"""
    paras: list[str] = []
    cur: list[str] = []
    for ln in body_lines:
        if ln.strip():
            cur.append(ln.strip())
        elif cur:
            paras.append("\n".join(cur))
            cur = []
    if cur:
        paras.append("\n".join(cur))
    return paras







def _check_simple(lines: list[str], headings: list[tuple[int, str, int]]) -> list[str]:
    """简单型：不设标题；全文 ≤3 段；不得出现表格。"""
    issues: list[str] = []
    if headings:
        issues.append(f"简单型不得设小标题（发现 {len(headings)} 个）")
    paras = _paras(lines)
    if len(paras) > 3:
        issues.append(f"简单型全文不得超过 3 段（实际 {len(paras)} 段）")
    if any(TABLE_ROW_RE.match(ln.strip()) for ln in lines):
        issues.append("简单型不得使用表格")
    if not paras:
        issues.append("简单型正文为空")
    return issues


def _check_parallel(headings: list[tuple[int, str, int]], lines: list[str]) -> list[str]:
    """并列型：≥2 个同级主节；每节 ≥2 句；节内等长律（最长 ≤ 最短 ×3）。"""
    issues: list[str] = []
    top = [(t, b) for lv, t, b in _sections(headings, lines) if lv > 0]
    if len(top) < 2:
        issues.append(f"并列型至少需要 2 个并列节（实际 {len(top)}）")
    lens: list[int] = []
    for title, body in top:
        text_body = "\n".join(body)
        sents = len(re.findall(r"[。！？]", text_body))
        if sents < 2:
            issues.append(f"并列型每节至少 2 句（「{title}」仅 {sents} 句）")
        lens.append(len(text_body))
    if len(lens) >= 2 and min(lens) > 0 and max(lens) > 3 * min(lens):
        issues.append(f"并列型节内等长律破坏：最长节 {max(lens)} 字符 > 最短节 {min(lens)} 字符 ×3")
    return issues


def _check_chain(headings: list[tuple[int, str, int]]) -> list[str]:
    """链式型：≥2 个环节节（顺序语义无法静态判定，衔接词属软规则）。"""
    issues: list[str] = []
    top = [(t, b) for lv, t, b in _sections(headings, []) if lv > 0]
    if len(top) < 2:
        issues.append(f"链式型至少需要 2 个环节节（实际 {len(top)}）")
    return issues


def _check_aggregate(headings: list[tuple[int, str, int]], lines: list[str]) -> list[str]:
    """聚合型：≥2 个维度节 + 末节必须是总评。"""
    issues: list[str] = []
    top = [(t, b) for lv, t, b in _sections(headings, lines) if lv > 0]
    if len(top) < 2:
        issues.append(f"聚合型至少需要 2 个维度节（实际 {len(top)}）")
    if top:
        last_title = top[-1][0]
        if not re.search(r"总评|总述|综上|总体", last_title):
            issues.append(f"聚合型末节应为收口总评（末节标题「{last_title}」不含总评类词）")
    return issues


def _check_composite(headings: list[tuple[int, str, int]], lines: list[str]) -> list[str]:
    """综合型：标题 ≤2 级；总述篇幅 ≤ 全文 1/4；分节 ≥2。"""
    issues: list[str] = []
    if any(lv > 2 for lv, _, _ in headings):
        issues.append("综合型只允许两级标题（发现 H3+）")
    if headings:
        first_title = headings[0][1]
        body = next(b for lv, t, b in _sections(headings, lines) if t == first_title)
        intro_len = len("\n".join(body).strip())
        total = len("\n".join(lines).strip())
        if total > 0 and intro_len > total / 4:
            issues.append(f"综合型总述占全文 {int(intro_len / total * 100)}%，超过 1/4 上限（头重脚轻）")
        if len(headings) < 3:
            issues.append("综合型应先总述后分节（分节不足 2 节）")
    return issues


def _check_table(lines: list[str]) -> list[str]:
    """矩阵表格型：必须含 ≥2 对象行的表格；空单元格须写「未见记载」；表内须有引用编号。"""
    issues: list[str] = []
    rows = [ln.strip() for ln in lines if TABLE_ROW_RE.match(ln.strip())]
    data_rows = [r for r in rows if not TABLE_SEP_RE.match(r)]
    if not rows:
        issues.append("矩阵表格型必须包含 Markdown 表格（未发现任何表格行）")
        return issues
    if len(data_rows) < 2:
        issues.append(f"表格数据行不足：对象行至少 2 行（实际数据行 {max(len(data_rows) - 1, 0)}）")
    object_rows = [
        r for r in data_rows[1:]
        if any(c.strip() for c in r.strip("|").split("|"))
    ]
    if len(object_rows) < 2 and len(data_rows) >= 2:
        issues.append(f"表格对象行不足：非空对象行至少 2 行（实际 {len(object_rows)}）")
    for r in data_rows[1:]:
        cells = [c.strip() for c in r.strip("|").split("|")]
        if any(not c for c in cells):
            issues.append(f"表格存在空单元格，取不到的值须明写「未见记载」：{r[:40]}…")
    if data_rows and not any(CITATION_RE.search(r) for r in data_rows):
        issues.append("表格单元格未标注引用编号 [N]（编号应标在对应单元格内容之后）")
    return issues


def validate_structure(text: str, skeleton: str) -> list[str]:
    """按骨架校验回答文本，返回违规清单（空 = 通过）。任何异常都返回空清单（fail-open）。"""
    skeleton = str(skeleton or "").strip().lower()
    if skeleton not in SKELETONS or not str(text or "").strip():
        return []
    try:
        headings = _headings(text)
        lines = text.splitlines()
        if skeleton == SKELETON_SIMPLE:
            return _check_simple(lines, headings)
        if skeleton == SKELETON_PARALLEL:
            return _check_parallel(headings, lines)
        if skeleton == SKELETON_CHAIN:
            return _check_chain(headings)
        if skeleton == SKELETON_AGGREGATE:
            return _check_aggregate(headings, lines)
        if skeleton == SKELETON_COMPOSITE:
            return _check_composite(headings, lines)
        return _check_table(lines)
    except Exception:
        logger.warning("structure_validator failed; fail-open", exc_info=True)
        return []
