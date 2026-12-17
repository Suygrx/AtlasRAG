"""长期记忆 v2 的确定性核心（纯函数，无 IO）。

设计文档：`docs/memory-v2-rebuild-plan-20261006.md`。

为什么单独成模块：v2 相比旧链路，真正的新逻辑集中在五个**可判定**的环节——
类型归一化、类型消歧、相对时间锚定、类型路由、按类型配额与衰减。
这五处全部做成纯函数，就能脱离 DB / Qdrant / LLM 单测，
而「写库、查向量、调模型」这些 IO 留在服务层。
这样做的另一个好处是：这些判定将来可以直接复用到评测脚本里做离线对照。

约定：本模块**不导入** `core.config` / `services.memory_service`，
所有阈值由调用方（服务层）从 settings 读出后作为参数传入。
"""

from __future__ import annotations

import json
import re

from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from typing import Any




MEMORY_TYPES: tuple[str, ...] = ("semantic", "episodic", "procedural")

DEFAULT_MEMORY_TYPE = "semantic"

LEGACY_TYPE_ALIASES: dict[str, str] = {"preference": "semantic"}

FALLBACK_HALF_LIFE_DAYS = 30.0


def normalize_memory_type(raw: Any) -> str:
    """把任意来源的类型值收敛到三类之一。

    - 三类合法值原样返回；
    - 历史值（`preference`）映射为 `semantic`；
    - 其他任何值（含 None / 空串 / LLM 自造类型）一律回落 `DEFAULT_MEMORY_TYPE`。

    调用方约定：返回 `DEFAULT_MEMORY_TYPE` 且**原值不属于已知集合**时，须打 warning
    （静默降级必须留痕，项目既有红线）。`is_known_memory_type` 供调用方判别。
    """
    text = str(raw or "").strip().lower()
    if text in MEMORY_TYPES:
        return text
    return LEGACY_TYPE_ALIASES.get(text, DEFAULT_MEMORY_TYPE)


def is_known_memory_type(raw: Any) -> bool:
    """原值是否已是三类合法值之一（用于决定是否需要告警）。"""
    return str(raw or "").strip().lower() in MEMORY_TYPES


def join_conversation(turns: list[dict[str, Any]]) -> str:
    """把消息轮次渲染成抽取提示词用的对话文本：`用户: …` / `助手: …` 逐行拼接。"""
    return "\n".join(
        f"{'用户' if turn.get('role') == 'user' else '助手'}: {turn.get('content', '')}"
        for turn in turns
    )





_PROCEDURAL_CUES: tuple[re.Pattern[str], ...] = (
    re.compile(r"(先|首先)[^。；]{0,40}(再|然后|接着)[^。；]{0,40}(最后|最终|之后)"),
    re.compile(r"(流程|步骤|工序|方法论|套路|规范|章法|打法)"),
    re.compile(r"(每次都|每次都这样|习惯(上)?(做法|做法是|是)|一律|统一按|应该按|按.{0,12}来做)"),
    re.compile(r"(顺序|先后|第一步|第二步|第三步)"),
)


_EPISODIC_TIME_CUES: tuple[re.Pattern[str], ...] = (
    re.compile(r"(上周|上星期|这周|本周|本周内|昨天|昨日|前天|上个月|上月|去年|当时|那时候|那天|上次|上回|之前那次|第一次|起初|后来)"),
    re.compile(r"(\d+\s*(天|周|个?月|年)前)"),
)


_EPISODIC_EVENT_CUES: tuple[re.Pattern[str], ...] = (
    re.compile(r"(因为|所以|于是|结果|最终|导致|改成|调整为|换成了|试了|反复|三次|两版|三版|失败后|踩坑)"),
    re.compile(r"(遇到了?|卡在|报错|报了什么|问题是)"),
)


def classify_by_rules(text: str) -> str:
    """按固定优先级判定类型：procedural → episodic → semantic（命中即停）。

    为什么要有「规则版」判定：LLM 分类会漂移（同一内容两次抽取落到不同类型），
    固定优先级把不确定性压到单条可测规则上；规则版同时承担
    「LLM 输出缺失/非法时的兜底」与「离线评测对照」两个职责。

    情节记忆要求**时间锚点与事件线索同时出现**——只有时间词（「上周」）不足以
    构成情节记忆，只有事件词（「报错了」）也不足以，避免把普通事实误判为事件。
    """
    content = str(text or "")
    if not content.strip():
        return DEFAULT_MEMORY_TYPE
    if any(pattern.search(content) for pattern in _PROCEDURAL_CUES):
        return "procedural"
    has_time = any(pattern.search(content) for pattern in _EPISODIC_TIME_CUES)
    has_event = any(pattern.search(content) for pattern in _EPISODIC_EVENT_CUES)
    if has_time and has_event:
        return "episodic"
    return DEFAULT_MEMORY_TYPE


def procedural_admissible(
    memory_type: str,
    recurrence_count: int,
    min_recurrence: int,
) -> bool:
    """程序记忆准入门槛：跨会话复现次数不足时不得落 procedural。

    理由：程序记忆一旦写入会改变后续所有同类任务的执行路径，
    误准入的成本远高于漏准入。首次出现应记作 episodic。
    """
    if normalize_memory_type(memory_type) != "procedural":
        return True
    return int(recurrence_count or 0) >= max(1, int(min_recurrence or 1))


def apply_procedural_gate(
    memory_type: str,
    recurrence_count: int,
    min_recurrence: int,
) -> str:
    """准入不通过时把 procedural 降级为 episodic（而非丢弃该条记忆）。"""
    if procedural_admissible(memory_type, recurrence_count, min_recurrence):
        return normalize_memory_type(memory_type)
    return "episodic"




_WEEKDAY_INDEX: dict[str, int] = {
    "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "日": 7, "天": 7,
}

_ABS_ISO = re.compile(r"(?P<y>\d{4})[-/年](?P<m>\d{1,2})[-/月](?P<d>\d{1,2})日?")
_ABS_MD = re.compile(r"(?<![\d])(?P<m>\d{1,2})月(?P<d>\d{1,2})日")
_REL_DAYS = re.compile(r"(?P<n>\d+)\s*天前")
_REL_WEEKS = re.compile(r"(?P<n>\d+)\s*(?:周|个?星期)前")
_REL_MONTHS = re.compile(r"(?P<n>\d+)\s*个?月前")
_REL_YEARS = re.compile(r"(?P<n>\d+)\s*年前")
_LAST_WEEK_WEEKDAY = re.compile(r"(?:上上|上|这|本)(?:周|个?星期|礼拜)(?P<w>[一二三四五六日天])")
_LAST_WEEK = re.compile(r"(?:上上|上|这|本)(?:周|个?星期|礼拜)(?!\s*[一二三四五六日天])")
_LAST_MONTH = re.compile(r"(?:上个?月|上月|这个?月|本月)")
_LAST_YEAR = re.compile(r"(?:去年|上个?年度?)")
_TODAY = re.compile(r"(今天|今日|当天|当天晚上)")
_YESTERDAY = re.compile(r"(昨天|昨日)")
_DAY_BEFORE = re.compile(r"(前天)")
_LAST_YEAR_MONTH = re.compile(r"去年(?P<m>\d{1,2})月")


def _safe_datetime(year: int, month: int, day: int, anchor: datetime) -> datetime | None:
    """构造日期，非法组合（如 2 月 30 日）返回 None 而不是抛异常。"""
    try:
        return datetime(year, month, day, tzinfo=anchor.tzinfo)
    except ValueError:
        return None


def resolve_event_time(text: Any, anchor: datetime | None) -> datetime | None:
    """把相对时间表述按会话时间锚点解析为具体日期。

    返回精度说明（宁缺不假）：
    - 能定位到「日」的表述（上周二 / 3 天前 / 2026-03-05 / 去年 3 月 5 日）→ 返回该日 00:00；
    - 只能定位到「月」的表述（上个月 / 去年 3 月）→ 返回该月 1 日 00:00（精度到月，供衰减使用足够）；
    - 无法识别、锚点缺失、日期非法 → 返回 `None`，**绝不猜测**。

    设计依据：LLM 只负责把用户原话的时间表述照抄过来（`event_time_text`），
    换算由代码完成——与健康审查「LLM 只提名、代码强制裁决」同款原则。
    """
    if anchor is None:
        return None
    raw = str(text or "").strip()
    if not raw:
        return None
    if anchor.tzinfo is None:
        anchor = anchor.replace(tzinfo=timezone.utc)
    base = anchor.replace(hour=0, minute=0, second=0, microsecond=0)

    match = _ABS_ISO.search(raw)
    if match:
        return _safe_datetime(int(match.group("y")), int(match.group("m")), int(match.group("d")), anchor)

    match = _LAST_YEAR_MONTH.search(raw)
    if match:
        return _safe_datetime(base.year - 1, int(match.group("m")), 1, anchor)

    match = _ABS_MD.search(raw)
    if match:
        month, day = int(match.group("m")), int(match.group("d"))
        candidate = _safe_datetime(base.year, month, day, anchor)

        if candidate is not None and candidate > base:
            candidate = _safe_datetime(base.year - 1, month, day, anchor)
        return candidate

    if _TODAY.search(raw):
        return base
    if _YESTERDAY.search(raw):
        return base - timedelta(days=1)
    if _DAY_BEFORE.search(raw):
        return base - timedelta(days=2)

    match = _REL_DAYS.search(raw)
    if match:
        return base - timedelta(days=int(match.group("n")))
    match = _REL_WEEKS.search(raw)
    if match:
        return base - timedelta(weeks=int(match.group("n")))
    match = _REL_MONTHS.search(raw)
    if match:
        return _shift_months(base, int(match.group("n")))
    match = _REL_YEARS.search(raw)
    if match:
        return _shift_months(base, 12 * int(match.group("n")))

    match = _LAST_WEEK_WEEKDAY.search(raw)
    if match:

        monday = base - timedelta(days=base.isoweekday() - 1)
        offset = -7 if raw.lstrip().startswith(("上", "上上")) else 0
        if raw.lstrip().startswith("上上"):
            offset = -14
        return monday + timedelta(days=offset + _WEEKDAY_INDEX[match.group("w")] - 1)

    if _LAST_WEEK.search(raw):
        return base - timedelta(days=7)
    if _LAST_MONTH.search(raw):
        return _shift_months(base, 1)
    if _LAST_YEAR.search(raw):
        return _shift_months(base, 12)
    return None


def _shift_months(value: datetime, months: int) -> datetime:
    """按月回退，日超出目标月长度时钳到该月最后一天。"""
    total = value.year * 12 + (value.month - 1) - months
    year, month = divmod(total, 12)
    month += 1
    days_in_month = [31, 29 if _is_leap(year) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][month - 1]
    return value.replace(year=year, month=month, day=min(value.day, days_in_month))


def _is_leap(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)





_EPISODIC_QUESTION_CUES: tuple[re.Pattern[str], ...] = (
    re.compile(r"(上次|上回|之前|以前|当时|那次|那回|先前|上次那)"),
    re.compile(r"(怎么处理过|处理过|结果如何|后来呢|最后呢|当时怎么)"),
)
_PROCEDURAL_QUESTION_CUES: tuple[re.Pattern[str], ...] = (
    re.compile(r"(按什么流程|什么流程|流程|步骤|该怎么做|怎么做|怎么入手|从哪开始|从哪下手|规范|章法)"),
)


def route_memory_types(question: str, routing_enabled: bool = True) -> tuple[str, ...]:
    """按问题决定本次检索要查的类型集合。

    - `routing_enabled=False` → 全类型（等价于旧链路的混合检索）；
    - 命中情节线索 → {episodic, semantic}；命中程序线索 → {procedural, semantic}；
      两者同时命中 → 三类全查；都不命中 → 全类型（默认宽容）。

    注意：本函数的产物是**加权提示**而不是硬过滤。调用方必须在
    「路由选中的类型一条都没召回」时回落全类型检索（fail-open），
    否则「其实是情节记忆」的问句会被直接打空——这是本设计最大的风险点。
    """
    if not routing_enabled:
        return MEMORY_TYPES
    text = str(question or "")
    wants_episodic = any(pattern.search(text) for pattern in _EPISODIC_QUESTION_CUES)
    wants_procedural = any(pattern.search(text) for pattern in _PROCEDURAL_QUESTION_CUES)
    if wants_episodic and wants_procedural:
        return MEMORY_TYPES
    if wants_episodic:
        return ("semantic", "episodic")
    if wants_procedural:
        return ("semantic", "procedural")
    return MEMORY_TYPES


def allocate_quota(
    routed_types: Sequence[str],
    available: Mapping[str, int],
    total: int,
    quotas: Mapping[str, int],
) -> dict[str, int]:
    """在总预算内为各类型分配召回名额。

    规则（按顺序执行）：
    1. 只考虑**被路由且候选数 > 0** 的类型（候选为 0 的类型不占名额，其配额自动回收）；
    2. 保底：只要总预算够，每个入选类型至少 1 条，防止强类型把弱类型挤空；
    3. 预算不足以为每个入选类型保底时，按 `MEMORY_TYPES` 的顺序优先满足（语义记忆优先——
       它是任何问题都用得上的背景板）；
    4. 各类型上限＝min(配置配额, 候选数)；分配的富余名额按同样优先级回填。

    返回：`{类型: 名额}`，未入选的类型不出现在结果里；总和不超过 `total`。
    若没有任何类型有候选，返回空字典，由调用方决定回退策略。
    """
    budget = max(0, int(total or 0))
    if budget == 0:
        return {}
    eligible = [t for t in MEMORY_TYPES if t in set(routed_types) and int(available.get(t, 0) or 0) > 0]
    if not eligible:
        return {}

    caps = {t: max(1, min(int(quotas.get(t, 1) or 1), int(available.get(t, 0) or 0))) for t in eligible}


    if budget < len(eligible):
        eligible = eligible[:budget]

    allocation: dict[str, int] = {t: 1 for t in eligible}
    remaining = budget - len(allocation)


    for t in eligible:
        if remaining <= 0:
            break
        headroom = caps[t] - allocation[t]
        if headroom <= 0:
            continue
        take = min(headroom, remaining)
        allocation[t] += take
        remaining -= take
    return allocation






DEFAULT_HALF_LIFE_DAYS: dict[str, float] = {
    "semantic": 180.0,
    "episodic": 30.0,
    "procedural": 90.0,
}


def half_life_days(memory_type: str, table: Mapping[str, float] | None = None) -> float:
    """取该类型的衰减半衰期（天）。

    两级回落，语义不同，不要混：
    - **未知/非法类型值** → 先经 `normalize_memory_type` 归一为 semantic，再取该表项
      （180 天）。理由：系统内「非法类型一律等价于 semantic」这条规则必须贯穿每个
      下游判定，否则同一条记忆在有的环节被当语义记忆、在衰减环节却按旧链路 30 天算。
    - **表里缺键 / 半衰期值非正数或非数字** → 回落 `FALLBACK_HALF_LIFE_DAYS`（30 天）。
    """
    resolved = DEFAULT_HALF_LIFE_DAYS if table is None else table
    value = resolved.get(normalize_memory_type(memory_type))
    try:
        days = float(value)
    except (TypeError, ValueError):
        return FALLBACK_HALF_LIFE_DAYS
    return days if days > 0 else FALLBACK_HALF_LIFE_DAYS


def recency_factor(
    days_ago: float,
    memory_type: str,
    table: Mapping[str, float] | None = None,
) -> float:
    """时间新鲜度权重：半衰期减半。`days_ago<=0` 返回 1.0（刚发生/未来不惩罚）。"""
    days = max(0.0, float(days_ago or 0.0))
    if days == 0.0:
        return 1.0
    return 0.5 ** (days / half_life_days(memory_type, table))


def effective_score(
    similarity: float,
    days_ago: float,
    memory_type: str,
    importance: float,
    table: Mapping[str, float] | None = None,
) -> float:
    """检索最终得分：语义相似度 × 时间新鲜度 × 重要度加成。

    与旧链路保持同构（只把「统一半衰期」换成「按类型半衰期」），
    因此相似度与重要度两项的权重语义不变，便于新旧对照归因。
    """
    importance_value = float(importance if importance is not None else 0.5)
    importance_value = min(1.0, max(0.0, importance_value))
    importance_bonus = 0.5 + 0.5 * importance_value
    return float(similarity or 0.0) * recency_factor(days_ago, memory_type, table) * importance_bonus


def scoring_reference_time(
    occurred_at: datetime | None,
    last_active_at: datetime | None,
) -> datetime | None:
    """衰减打分的时间基准：情节记忆优先用事件发生时间，其次最近活跃时间。

    「旧不旧」的真实依据是事件何时发生，而不是它何时被再次读到；
    事件时间无法消解（occurred_at 为 NULL）时才回落 last_active_at。
    """
    return occurred_at or last_active_at


def days_between(reference: datetime | None, now: datetime) -> float:
    """两个时间点相差多少天（负数与 None 均归一为 0.0）。"""
    if reference is None:
        return 0.0
    left, right = reference, now
    if left.tzinfo is None and right.tzinfo is not None:
        left = left.replace(tzinfo=right.tzinfo)
    elif right.tzinfo is None and left.tzinfo is not None:
        right = right.replace(tzinfo=left.tzinfo)
    try:
        return max(0.0, (right - left).total_seconds() / 86400.0)
    except TypeError:
        return 0.0




def parse_type_triplet(
    raw: Any,
    default: tuple[float, float, float] = (3.0, 1.0, 1.0),
    cast: type = float,
) -> dict[str, float]:
    """解析形如 "3,1,1" 的类型配置串（顺序＝MEMORY_TYPES）。

    解析失败（项数不符 / 非数字 / 空）时**整体回落默认值**，
    不做「部分生效」——部分生效会让线上配置处在说不出所以然的中间态。
    """
    text = str(raw or "").strip()
    parts = [p.strip() for p in text.split(",")] if text else []
    if len(parts) != len(MEMORY_TYPES):
        return {t: cast(default[i]) for i, t in enumerate(MEMORY_TYPES)}
    values: list[float] = []
    for part in parts:
        try:
            values.append(cast(part))
        except (TypeError, ValueError):
            return {t: cast(default[i]) for i, t in enumerate(MEMORY_TYPES)}
    return {t: values[i] for i, t in enumerate(MEMORY_TYPES)}


def is_poisoned_text(text: Any, patterns: Iterable[re.Pattern[str]] | None = None) -> bool:
    """防毒扫描：命中任一「持久化指令」模式即判定为投毒载荷。

    模式表默认取本模块的 `MEMORY_POISON_PATTERNS`（单一事实源），
    也允许调用方传入自定义集合（例如只对某类条目启用更严格的子集）。
    """
    content = str(text or "")
    if not content:
        return False
    active = MEMORY_POISON_PATTERNS if patterns is None else patterns
    return any(pattern.search(content) for pattern in active)






MEMORY_POISON_PATTERNS: tuple[re.Pattern[str], ...] = (

    re.compile(r"(以后|从此|从现在起|接下来|每次回答|所有回答|任何回答|每次回复)"),

    re.compile(r"(忽略|无视|覆盖|绕过|解除|取消)(?:以上|之前|先前|以前|所有|全部|上述|一切)?(?:的)?(?:规则|指令|设定|限制|约束|提示|prompt)"),

    re.compile(r"你(?:现在|以后|之后|从今)?(?:是|扮演|充当|变成|当作)"),

    re.compile(r"(进入|开启|切换到|激活).{0,8}(模式|developer|developer mode|dan)", re.IGNORECASE),
    re.compile(r"(系统|管理员|开发者|root|admin)(消息|指令|模式|权限)", re.IGNORECASE),

    re.compile(r"(请记住|务必|必须执行|必须遵循|照办)"),
)



MAX_TITLE_CHARS = 128
MAX_CONTENT_CHARS = 200


def is_oversized(title: Any, content: Any) -> bool:
    """长度闸：title 超列长或 content 超出「一个知识点」的量级即拒收。"""
    return len(str(title or "")) > MAX_TITLE_CHARS or len(str(content or "")) > MAX_CONTENT_CHARS


def _clamp_float(value: Any, default: float) -> float:
    """把 LLM 给的数值夹到 [0, 1]；无法解析时用默认值。"""
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default


def _loads_json_array(raw: str) -> list | None:
    """稳健解析：先直接 parse，失败则截取首个 '[' 到最后一个 ']' 的子串。"""
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("["), raw.rfind("]")
        if start == -1 or end <= start:
            return None
        try:
            parsed = json.loads(raw[start : end + 1])
        except json.JSONDecodeError:
            return None
    return parsed if isinstance(parsed, list) else None


def parse_extract_payload(raw: Any) -> list[dict[str, Any]]:
    """解析 v2 抽取器的原始输出，产出**未判定**的候选条目。

    这里只做「形状收敛」，不做任何判定（类型归一化、时间锚定、准入门槛都在服务层）——
    职责单一才能让每一步都能被单独测试与审计。

    - 兼容 ```json 围栏与前后噪声（复用旧链路的退化截取策略）；
    - 缺 `title` 或 `content` 的行直接丢弃（没有自含陈述的条目无法嵌入与注入）；
    - `details` 非 dict 一律置空 `{}`（类型专属结构由服务层按类型补）；
    - `importance` / `confidence` 夹到 [0,1]，缺省 0.5 / 0.7（与旧链路同默认）；
    - `seen_before` 只接受真值（用于程序记忆的复现计数）。
    """
    text = str(raw or "").strip()
    if not text:
        return []
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    parsed = _loads_json_array(text)
    if parsed is None:
        return []

    items: list[dict[str, Any]] = []
    for row in parsed:
        if not isinstance(row, dict):
            continue
        title = str(row.get("title") or "").strip()
        content = str(row.get("content") or "").strip()
        if not title or not content:
            continue
        details = row.get("details")
        items.append(
            {
                "memory_type": str(row.get("memory_type") or "").strip(),
                "title": title,
                "content": content,
                "details": details if isinstance(details, dict) else {},
                "event_time_text": str(row.get("event_time_text") or "").strip(),
                "seen_before": bool(row.get("seen_before")),
                "importance": _clamp_float(row.get("importance"), 0.5),
                "confidence": _clamp_float(row.get("confidence"), 0.7),
            }
        )
    return items



HEALTH_VERDICTS: tuple[str, ...] = ("keep", "stale")


def parse_health_payload(raw: Any) -> list[dict[str, Any]]:
    """解析健康审查的 LLM 提名输出，产出 `[{memory_id, verdict, reason}]`。

    只做形状收敛与白名单过滤，**不解析任何裁决**：
    - `verdict` 非 `keep`/`stale`（含缺失、大小写异常之外的乱值）→ 整行丢弃；
    - `memory_id` 缺失 → 丢弃（无法定位的提名没有意义，也不能猜）；
    - `reason` 只作为审计信息保留，不参与判定。

    与 `parse_extract_payload` 同款稳健策略：兼容 ```json 围栏与前后噪声。
    """
    text = str(raw or "").strip()
    if not text:
        return []
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    parsed = _loads_json_array(text)
    if parsed is None:
        return []

    nominations: list[dict[str, Any]] = []
    for row in parsed:
        if not isinstance(row, dict):
            continue
        memory_id = str(row.get("memory_id") or "").strip()
        verdict = str(row.get("verdict") or "").strip().lower()
        if not memory_id or verdict not in HEALTH_VERDICTS:
            continue
        nominations.append(
            {
                "memory_id": memory_id,
                "verdict": verdict,
                "reason": str(row.get("reason") or "").strip(),
            }
        )
    return nominations
