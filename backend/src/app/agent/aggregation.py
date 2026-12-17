"""聚合型工作流的确定性聚合层。

对应"确定性聚合：代码执行排序 / TopN / 计数（不让 LLM 算数）"。

三条设计原则：

1. **数值运算只由代码完成。** LLM 只负责"从片段里读出数值"（结构化抽取）与
   "把聚合结果讲成人话"（最终合成），排序、TopN、计数、比较一律不交给模型。
2. **规则来自自然语言但必须落成可执行算子。** 分类器的 `synthesis` 字段与用户原问题
   都是自然语言（"按尺寸降序取前 3""共发现几座"），本模块把它们解析成
   `AggregateRule(op, top_n)`；解析不出来时保守地不排序（op="none"），
   宁可让模型照着表格陈述，也不猜排序意图。
3. **单位不一致不做换算。** "12.5 厘米"与"0.03 平方米"没有可比性，强行换算需要
   领域知识（是长度还是面积？哪个维度？）。因此按 (field, unit) 分组，
   组内排序、组间并列展示，并在结论里显式标注"单位不一致，未做换算"。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


AGGREGATE_OPS: tuple[str, ...] = ("sort_desc", "sort_asc", "max", "min", "count", "none")

_CN_DIGITS: dict[str, int] = {
    "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}


_TOPN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:前|头)\s*([0-9]+|[一二三四五六七八九十])"),
    re.compile(r"top\s*([0-9]+|[一二三四五六七八九十])", re.IGNORECASE),
    re.compile(
        r"最(?:大|高|长|深|多|重|厚|宽|早)\s*的\s*([0-9]+|[一二三四五六七八九十]+)\s*"
        r"(?:件|座|处|个|条|种|项|篇|座|批)"
    ),
)


_COUNT_HINTS = ("共几", "几座", "几处", "几件", "几个", "几类", "几种", "几样",
                "多少座", "多少处", "多少件", "多少个", "多少类", "多少种", "多少样",
                "总数", "总量", "合计", "总计", "数量是", "有几",

                "共多少", "一共多少", "共有多少")
_DESC_HINTS = ("最多", "最大", "最高", "最长", "最深", "最重", "最厚", "最早", "尺寸最大", "排在前面", "降序")
_ASC_HINTS = ("最少", "最小", "最矮", "最短", "最浅", "最轻", "最薄", "最晚", "升序")


def _cn_to_int(token: str) -> int | None:
    token = token.strip()
    if not token:
        return None
    if token.isdigit():
        return int(token)
    if token in _CN_DIGITS:
        return _CN_DIGITS[token]
    if token.startswith("十") and len(token) == 2 and token[1] in _CN_DIGITS:
        return 10 + _CN_DIGITS[token[1]]
    if len(token) == 2 and token[0] in _CN_DIGITS and token[1] == "十":
        return _CN_DIGITS[token[0]] * 10
    return None


def extract_top_n(text: str) -> int | None:
    for pattern in _TOPN_PATTERNS:
        match = pattern.search(text or "")
        if match:
            value = _cn_to_int(match.group(1))
            if value and value > 0:
                return value
    return None


@dataclass(frozen=True)
class AggregateRecord:
    """一条"对象 + 字段 + 数值 + 单位"。

    chunk_id 由代码从片段序号映射回真实分块 ID —— 抽取模型只回序号，
    因此模型无法把编造的 ID 带进引用链。
    """

    chunk_id: str = ""
    object: str = ""
    field_name: str = ""
    value: float | None = None
    unit: str = ""
    note: str = ""

    def to_row(self, index: int) -> str:
        value_text = "-" if self.value is None else _format_number(self.value)
        unit_text = self.unit or "未标注"
        object_text = self.object or "未具名"
        field_text = self.field_name or "未标注"
        note_text = self.note.replace("|", "/")
        return f"| {index} | {object_text} | {field_text} | {value_text} | {unit_text} | {note_text} |"


@dataclass
class AggregateRule:
    op: str = "none"
    top_n: int | None = None
    basis: str = "default"


@dataclass
class AggregateGroup:
    field_name: str
    unit: str
    rows: list[AggregateRecord] = field(default_factory=list)
    sorted_by_value: bool = False


@dataclass
class AggregationResult:
    op: str
    total: int
    groups: list[AggregateGroup]
    table: str
    warnings: list[str] = field(default_factory=list)
    described: str = ""

    @property
    def comparable(self) -> bool:
        return any(group.sorted_by_value for group in self.groups)


def _format_number(value: float) -> str:
    if value == int(value):
        return str(int(value))
    return f"{value:g}"


def parse_aggregation_rule(synthesis: str | None, question: str = "") -> AggregateRule:
    """把分类器 synthesis 与用户原问题解析成排序/计数算子。

    优先级：synthesis 明确给了规则就用它；否则从问题里推断；都不明确则 op="none"
    （不排序，只把抽取到的条目按原顺序罗列，由合成器照表陈述）。
    """
    rule_text = (synthesis or "").strip()
    question_text = (question or "").strip()

    for text, source in ((rule_text, "synthesis"), (question_text, "question")):
        if not text:
            continue
        if any(hint in text for hint in _COUNT_HINTS):
            return AggregateRule(op="count", top_n=None, basis=source)
        if any(hint in text for hint in _DESC_HINTS):
            return AggregateRule(op="sort_desc", top_n=extract_top_n(text), basis=source)
        if any(hint in text for hint in _ASC_HINTS):
            return AggregateRule(op="sort_asc", top_n=extract_top_n(text), basis=source)

    top_n = extract_top_n(rule_text or question_text)
    if top_n:
        return AggregateRule(op="sort_desc", top_n=top_n, basis="default-desc")

    return AggregateRule(op="none", top_n=None, basis="default")


def aggregate_records(
    records: list[AggregateRecord],
    rule: AggregateRule,
) -> AggregationResult:
    """按规则对抽取条目做分组、排序、截断与计数，产出可直接喂给合成器的表格。

    分组键是 (field, unit)：字段不同（通高 vs 面积）或单位不同（厘米 vs 米）
    的数值不可直接比较，分组后各自排序，避免产出错误的混合榜单。
    """
    usable = [record for record in records if record is not None]
    warnings: list[str] = []

    if rule.op == "count":
        distinct_objects = {record.object for record in usable if record.object}
        header = "| 序号 | 对象 | 字段 | 数值 | 单位 | 备注 |\n|---|---|---|---|---|---|"
        body = "\n".join(record.to_row(index) for index, record in enumerate(usable, start=1))
        table = f"{header}\n{body}" if body else "（未抽取到可用于计数的条目）"
        described = (
            f"确定性计数：抽取条目 {len(usable)} 条，涉及不同对象 {len(distinct_objects)} 个。"
            "结论中的数字必须与这里一致，不得自行加减。"
        )
        return AggregationResult(op="count", total=len(usable), groups=[], table=table,
                                 warnings=warnings, described=described)

    groups: dict[tuple[str, str], list[AggregateRecord]] = {}
    for record in usable:
        key = (record.field_name or "未标注", record.unit or "")
        groups.setdefault(key, []).append(record)

    need_value = rule.op in ("sort_desc", "sort_asc", "max", "min")
    top_n = rule.top_n
    if rule.op in ("max", "min"):
        top_n = 1

    built: list[AggregateGroup] = []
    for (field_name, unit), rows in groups.items():
        numeric = [record for record in rows if record.value is not None]
        if need_value and not numeric:
            warnings.append(f"字段「{field_name}」的条目均无数值，未参与排序")
            built.append(AggregateGroup(field_name=field_name, unit=unit, rows=rows, sorted_by_value=False))
            continue
        if need_value:
            reverse = rule.op in ("sort_desc", "max")
            ordered = sorted(numeric, key=lambda item: item.value or 0.0, reverse=reverse)
            dropped = len(rows) - len(numeric)
            if dropped:
                warnings.append(f"字段「{field_name}」有 {dropped} 条无数值条目未参与排序")
            if top_n:
                ordered = ordered[:top_n]
            built.append(AggregateGroup(field_name=field_name, unit=unit, rows=ordered, sorted_by_value=True))
        else:
            built.append(AggregateGroup(field_name=field_name, unit=unit, rows=rows, sorted_by_value=False))

    built.sort(key=lambda group: (not group.sorted_by_value, group.field_name, group.unit))

    if len(built) > 1 and need_value:
        warnings.append(
            "抽取到的数值分属多个字段或单位，已分组独立排序，未做跨组换算比较；"
            "陈述时不得把不同组的名次混在一起。"
        )

    header = "| 序号 | 对象 | 字段 | 数值 | 单位 | 备注 |\n|---|---|---|---|---|---|"
    blocks: list[str] = []
    cursor = 1
    for group in built:
        title = f"【{group.field_name}／{group.unit or '未标注'}】"
        if group.sorted_by_value:
            direction = "降序" if rule.op in ("sort_desc", "max") else "升序"
            title += f"（已按数值{direction}排列）"
        body = "\n".join(group.rows[i].to_row(cursor + i) for i in range(len(group.rows)))
        cursor += len(group.rows)
        blocks.append(f"{title}\n{header}\n{body}")

    table = "\n\n".join(blocks) if blocks else "（未抽取到可用于聚合的条目）"
    described = _describe(rule, built)
    return AggregationResult(op=rule.op, total=len(usable), groups=built, table=table,
                             warnings=warnings, described=described)


def _describe(rule: AggregateRule, groups: list[AggregateGroup]) -> str:
    op_text = {
        "sort_desc": "按数值降序排列", "sort_asc": "按数值升序排列",
        "max": "取数值最大的一条", "min": "取数值最小的一条",
        "count": "统计条目数量", "none": "按抽取顺序罗列",
        "multi": "按计划多阶段执行",
    }.get(rule.op, "按抽取顺序罗列")
    limit_text = f"，每个可比组最多保留 {rule.top_n} 条" if rule.top_n else ""
    comparable = sum(1 for group in groups if group.sorted_by_value)

    if rule.op in ("sort_desc", "sort_asc", "max", "min") and comparable == 0:
        return (
            f"确定性聚合未执行：{op_text}需要可比较的数值，但抽取到的条目均无数值。"
            "下表按抽取顺序罗列，序号不代表名次；回答中不得出现排行、最值或名次表述，"
            "只能据原文陈述事实。"
        )
    return (
        f"确定性聚合已完成：{op_text}{limit_text}；可比组 {comparable} 个。"
        "以下名次与数字均由代码计算得出，必须原样使用，不得重新排序或自行计算。"
    )











_QUALITATIVE_HINTS: tuple[str, ...] = (
    "价值", "重要", "意义", "地位", "影响", "代表性", "典型", "著名", "有名",
    "珍贵", "精美", "声望", "知名度", "学术价值", "艺术价值", "科学价值",
)


_CRITERION_BY_RE = re.compile(
    r"按\s*([^\s，,。；;、]{1,10}?)\s*(?:排序|排列|降序|升序|取前|取最大|取最高|取最多)"
)
_CRITERION_PRE_RE = re.compile(
    r"([\u4e00-\u9fa5]{1,8})(?:最|排名最)(?:大|高|长|深|多|重|厚|宽|早|晚|小|短|轻|薄)"
)
_CRITERION_POST_RE = re.compile(
    r"最(?:为|具|有)?([\u4e00-\u9fa5]{1,6}?)(?:的|是什么|\?|？|$|[，,。；;])"
)
_SUPERLATIVE_RE = re.compile(r"最(?:为|具|有)?[\u4e00-\u9fa5]{1,6}")


_CRITERION_NOISE_PREFIXES: tuple[str, ...] = (
    "哪一座", "哪座", "哪一件", "哪件", "哪一处", "哪处", "哪一个", "哪个", "哪些", "哪一", "哪",
    "什么", "何", "谁", "其中", "这里面", "这些", "那些",
)


def _clean_criterion(text: str) -> str:
    result = (text or "").strip()
    changed = True
    while changed and result:
        changed = False
        for prefix in _CRITERION_NOISE_PREFIXES:
            if result.startswith(prefix) and len(result) > len(prefix):
                result = result[len(prefix):].strip()
                changed = True
                break
    return result


def extract_criterion(text: str) -> str:
    text = text or ""
    for pattern in (_CRITERION_BY_RE, _CRITERION_PRE_RE, _CRITERION_POST_RE):
        match = pattern.search(text)
        if match:
            return _clean_criterion(match.group(1))
    return ""


def criterion_is_qualitative(criterion: str) -> bool:
    return any(hint in (criterion or "") for hint in _QUALITATIVE_HINTS)


@dataclass(frozen=True)
class PlanStage:
    """一个可独立执行的归约阶段。长成"对象 + 算子 + 依据"的形态。"""

    op: str = "list"
    field_name: str = ""
    top_n: int | None = None
    criterion: str = ""
    criterion_kind: str = "unspecified"
    source: str = "question"

    @property
    def blocked(self) -> bool:
        return self.op in ("sort_desc", "sort_asc", "max", "min") and self.criterion_kind == "qualitative"

    @property
    def computable(self) -> bool:
        if self.op == "count":
            return True
        if self.op in ("sort_desc", "sort_asc", "max", "min"):
            return not self.blocked
        return False


@dataclass(frozen=True)
class AggregationPlan:
    kind: str = "homogeneous"
    universe: str = ""
    stages: tuple[PlanStage, ...] = ()
    queries: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    source: str = "rules"

    @property
    def block_ranking(self) -> bool:
        return any(stage.blocked for stage in self.stages)

    @property
    def computable(self) -> bool:
        return any(stage.computable for stage in self.stages)


def _first_hint_pos(text: str, hints: tuple[str, ...]) -> int:
    positions = [text.find(hint) for hint in hints if hint in text]
    return min(positions) if positions else -1


def _count_stage(*texts: str) -> PlanStage | None:
    for source, text in zip(("synthesis", "question"), texts):
        if not text:
            continue
        if any(hint in text for hint in _COUNT_HINTS):
            return PlanStage(op="count", field_name="", source=source)
    return None


def _ranking_stage(*texts: str) -> PlanStage | None:
    for source, text in zip(("synthesis", "question"), texts):
        if not text:
            continue
        criterion = extract_criterion(text)
        kind = "qualitative" if criterion_is_qualitative(criterion) else "unspecified"
        top_n = extract_top_n(text)
        if any(hint in text for hint in _DESC_HINTS):
            return PlanStage(op="sort_desc", top_n=top_n, criterion=criterion,
                             criterion_kind=kind, source=source)
        if any(hint in text for hint in _ASC_HINTS):
            return PlanStage(op="sort_asc", top_n=top_n, criterion=criterion,
                             criterion_kind=kind, source=source)
        if _SUPERLATIVE_RE.search(text) or top_n:
            return PlanStage(op="max" if not top_n else "sort_desc", top_n=top_n or 1,
                             criterion=criterion, criterion_kind=kind, source=source)
    return None


def build_aggregation_plan(
    question: str,
    synthesis: str | None = None,
    *,
    bare_query_fn: Any = None,
) -> AggregationPlan:
    """把聚合意图规划成一份可执行计划。

    关键点是**顺序**：一条需求可以同时含计数与排序两个阶段（"多少种，其中最有价值的是
    什么"），两个阶段作用在**同一批证据**上，因此不违反"单次全集"不变式——这与把问题
    拆成多个子问题（多次抽样）有本质区别。

    阶段顺序按提示词在**原问题**中的出现位置决定，不做语义猜测；出现位置相同或无位置
    信息时保持"计数在前、排序在后"（统计口径先立，再做比较）。
    """
    question = (question or "").strip()
    synthesis = (synthesis or "").strip() or None
    stages: list[PlanStage] = []

    count_stage = _count_stage(synthesis or "", question)
    ranking_stage = _ranking_stage(synthesis or "", question)
    if count_stage and ranking_stage:
        count_pos = _first_hint_pos(question, _COUNT_HINTS)
        superlative = _SUPERLATIVE_RE.search(question)
        rank_pos = superlative.start() if superlative else _first_hint_pos(question, _DESC_HINTS)
        if rank_pos >= 0 and count_pos >= 0 and rank_pos < count_pos:
            stages = [ranking_stage, count_stage]
        else:
            stages = [count_stage, ranking_stage]
    elif count_stage:
        stages = [count_stage]
    elif ranking_stage:
        stages = [ranking_stage]
    else:
        stages = [PlanStage(op="list", criterion="", source="question")]

    notes: list[str] = []
    for stage in stages:
        if stage.blocked:
            notes.append(
                f"排序依据「{stage.criterion or '未指明'}」属主观评价，片段中不存在可定位、"
                "可比较的数值字段 → 该阶段不做排序，只能据原文陈述，不得给出名次。"
            )
    if not any(stage.computable for stage in stages):
        notes.append("未识别出可由代码确定性执行的聚合算子，本次不产出名次或统计数字。")

    queries: list[str] = [question] if question else []
    if bare_query_fn is not None and question:
        try:
            bare = (bare_query_fn(question) or "").strip()
        except (TypeError, ValueError, AttributeError):
            bare = ""
        if bare and bare != question and bare not in queries:
            queries.append(bare)

    return AggregationPlan(
        kind="heterogeneous" if len(stages) >= 2 else "homogeneous",
        universe=question,
        stages=tuple(stages),
        queries=tuple(queries),
        notes=tuple(notes),
        source="rules",
    )


_STAGE_OP_TEXT: dict[str, str] = {
    "count": "计数", "sort_desc": "降序取前", "sort_asc": "升序取前",
    "max": "取最大", "min": "取最小", "list": "罗列",
}


def render_plan_text(plan: AggregationPlan) -> str:
    lines = [f"聚合计划（{plan.kind}，来源 {plan.source}）"]
    for index, stage in enumerate(plan.stages, start=1):
        label = _STAGE_OP_TEXT.get(stage.op, stage.op)
        if stage.op == "count":
            detail = "按对象名去重统计种类数"
        elif stage.criterion:
            detail = f"依据「{stage.criterion}」" + ("（主观评价，不可排序）" if stage.blocked else "")
        else:
            detail = "未指明依据"
        if stage.top_n and stage.op != "count":
            detail += f"，取前 {stage.top_n}"
        lines.append(f"  {index}) {label}：{detail}")
    if plan.queries:
        lines.append("  检索式：" + " → ".join(plan.queries))
    if plan.notes:
        lines.extend(f"  限制：{note}" for note in plan.notes)
    return "\n".join(lines)


def _blocked_result(records: list[AggregateRecord], stage: PlanStage) -> AggregationResult:
    """依据不可比较时**在规划期就拒绝排序**：只罗列，并显式声明序号不代表名次。"""
    usable = [record for record in records if record is not None]
    grouped: dict[tuple[str, str], list[AggregateRecord]] = {}
    for record in usable:
        grouped.setdefault((record.field_name or "未标注", record.unit or ""), []).append(record)
    groups = [AggregateGroup(field_name=field_name, unit=unit, rows=rows, sorted_by_value=False)
              for (field_name, unit), rows in grouped.items()]
    header = "| 序号 | 对象 | 字段 | 数值 | 单位 | 备注 |\n|---|---|---|---|---|---|"
    blocks: list[str] = []
    cursor = 1
    for group in groups:
        body = "\n".join(group.rows[i].to_row(cursor + i) for i in range(len(group.rows)))
        cursor += len(group.rows)
        blocks.append(f"【{group.field_name}／{group.unit or '未标注'}】（未排序）\n{header}\n{body}")
    table = "\n\n".join(blocks) if blocks else "（未抽取到可用于聚合的条目）"
    name = stage.criterion or "未指明字段"
    return AggregationResult(
        op="none", total=len(usable), groups=groups, table=table,
        warnings=[f"「{name}」非可比较数值字段，已按计划跳过排序"],
        described=(
            f"确定性聚合未执行：排序依据「{name}」属主观评价，片段中不存在可定位、"
            "可比较的数值字段。下表按抽取顺序罗列，序号不代表名次；"
            "回答中不得给出排行或名次，只能据原文陈述。"
        ),
    )


def aggregate_plan_records(records: list[AggregateRecord], plan: AggregationPlan) -> AggregationResult:
    """按计划**顺序**执行各阶段，产出可喂给合成器的证据。

    单阶段直接复用 `aggregate_records`（保持既有行为逐字一致）；多阶段则逐阶段执行后
    合并成一份证据——各阶段自带各自的结论与声明，合并时**不追加全局性"必须原样使用"**，
    避免把被阻断阶段的名次也盖上确定性印章。
    """
    if not plan.stages or (len(plan.stages) == 1 and plan.stages[0].op == "list"):
        return aggregate_records(records, AggregateRule(op="none"))
    if len(plan.stages) == 1:
        stage = plan.stages[0]
        if stage.op == "count":
            return aggregate_records(records, AggregateRule(op="count"))
        if stage.blocked:
            return _blocked_result(records, stage)
        return aggregate_records(
            records, AggregateRule(op=stage.op, top_n=stage.top_n, basis=stage.source)
        )

    parts: list[tuple[int, PlanStage, AggregationResult]] = []
    for index, stage in enumerate(plan.stages, start=1):
        if stage.op == "count":
            result = aggregate_records(records, AggregateRule(op="count"))
        elif stage.blocked:
            result = _blocked_result(records, stage)
        else:
            result = aggregate_records(
                records, AggregateRule(op=stage.op, top_n=stage.top_n, basis=stage.source)
            )
        parts.append((index, stage, result))

    labels = [
        f"阶段 {index}｜{_STAGE_OP_TEXT.get(stage.op, stage.op)}"
        + (f"（依据「{stage.criterion}」）" if stage.criterion else "")
        for index, stage, _ in parts
    ]
    conclusions = [f"{label}：{result.described}" for label, (_, _, result) in zip(labels, parts)]
    tables = [f"{label}\n{result.table}" for label, (_, _, result) in zip(labels, parts) if result.table]
    warnings = [warning for _, _, result in parts for warning in result.warnings]
    groups = [group for _, _, result in parts for group in result.groups]
    total = len([record for record in records if record is not None])
    return AggregationResult(
        op="multi", total=total, groups=groups,
        table="\n\n".join(tables) if tables else "（未抽取到可用于聚合的条目）",
        warnings=warnings,
        described=f"确定性聚合按计划分 {len(parts)} 个阶段执行：\n" + "\n".join(conclusions),
    )
