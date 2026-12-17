
from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from app.agent.text_utils import extract_json_object
from app.core.config import get_settings
from app.services.retrieval_service import (
    _logit_to_relevance,
)




_CHARS_PER_TOKEN = 1.3
_PROMPT_MARGIN_CHARS = 6_000


def _derive_evidence_budget() -> int:
    """（上下文窗口 − 生成保留）× chars/token − 非证据余量，下限 12k 防止配置过小把证据压空。"""
    settings = get_settings()
    usable = max(
        settings.llm_context_window_tokens - settings.llm_output_reserve_tokens, 0
    )
    return max(int(usable * _CHARS_PER_TOKEN) - _PROMPT_MARGIN_CHARS, 12_000)





EVIDENCE_COMPRESS_THRESHOLD_CHARS = _derive_evidence_budget()




_HISTORY_BASELINE_CHARS = 4_000

_HISTORY_ADJUSTED_FLOOR_CHARS = 12_000


def effective_total_cap(history_chars: int) -> int:
    """证据全池上限 = 静态预算 − max(0, 实际历史字符 − 历史基线)，下限 12k。

    历史在基线内（≈4k）时与静态预算逐字同值（不变式，有单测守护）；超出部分
    一比一扣减，保证"证据 + 历史"总量不突破生成空间保证线。
    """
    over = max(int(history_chars or 0) - _HISTORY_BASELINE_CHARS, 0)
    return max(EVIDENCE_COMPRESS_THRESHOLD_CHARS - over, _HISTORY_ADJUSTED_FLOOR_CHARS)

RESEARCH_PER_ITEM_CHARS = 2_400
RESEARCH_GROUP_TOP_K = 4



RESEARCH_TOTAL_CHARS = _derive_evidence_budget()




THRESHOLD_PER_ITEM_CHARS = 6_000
THRESHOLD_GROUP_TOP_K = 8
THRESHOLD_TOTAL_CHARS = EVIDENCE_COMPRESS_THRESHOLD_CHARS


GROUP_BUDGET_SHARE = 0.30


_REPRESENTATIVE_MIN_BODY = 200







_MMR_LAMBDA = 0.7
_MMR_FLOOR = 0.1
_DUPLICATE_OVERLAP = 0.8

_NON_SCORED_SUB_ANSWER = 0.85
_NON_SCORED_DEFAULT = 0.4
_KNEE_RATIO = 0.5
_KNEE_ABS_FLOOR = 0.1
_REDUNDANCY_SAMPLE_CHARS = 4_000

GROUP_NONE = "主检索与元数据"


_SUB_QUERY_HEAD_RE = re.compile(r"^\[子问题\s*(\d+)")
_AGG_RESULT_HEAD_RE = re.compile(r"^\[聚合结果(?:｜子问题\s*(\d+))?\]")
_COLLECT_HEAD_RE = re.compile(r"^\[全集收集\s*第\s*(\d+)\s*轮")
_TOOL_HEAD_RE = re.compile(r"^\[([A-Za-z_][A-Za-z0-9_]*)\b")
_HOP_RE = re.compile(r"第\s*(\d+)\s*跳")


@dataclass(eq=False)
class EvidenceItem:
    """一个证据块 = 一次工具调用的输出（正文 + 归属头行）。"""

    raw: str
    head: str
    body: str
    group_id: int | None = None
    tool: str = "unknown"
    hop: int = 1

    @property
    def chars(self) -> int:
        return len(self.raw)

    def as_dict(self, *, text: str | None = None) -> dict[str, Any]:
        """投影为字典；`text` 显式传入时用它替代原始正文（压缩态导出）。"""
        return {
            "group_id": self.group_id,
            "tool": self.tool,
            "hop": self.hop,
            "head": self.head,
            "chars": self.chars,
            "text": self.body if text is None else text,
        }


def parse_evidence_block(raw: str) -> EvidenceItem:
    """把一条证据字符串解析成带归属的 `EvidenceItem`。

    解析是**尽力而为**的：识别不出归属时落到 `group_id=None / tool="unknown"`，
    绝不抛异常——证据池是收尾阶段的辅助设施，不能因为它让整条链路失败。
    头行约定见 chain.py / workflows.py 的证据写入点。
    """
    text = raw or ""
    if "\n" in text:
        head, _, body = text.partition("\n")
    else:
        head, body = text, ""
    head = head.strip()
    group_id: int | None = None
    tool = "unknown"
    hop = 1

    sub_match = _SUB_QUERY_HEAD_RE.match(head)
    collect_match = _COLLECT_HEAD_RE.match(head)
    agg_match = _AGG_RESULT_HEAD_RE.match(head)
    tool_match = _TOOL_HEAD_RE.match(head)

    if sub_match:
        group_id = int(sub_match.group(1))
        tool = "sub_answer" if "子结论" in head else "search_documents"
        hop_match = _HOP_RE.search(head)
        hop = int(hop_match.group(1)) if hop_match else 1
    elif collect_match:
        hop = int(collect_match.group(1))
        tool = "search_documents"
    elif agg_match:
        tool = "aggregate"
        if agg_match.group(1):
            group_id = int(agg_match.group(1))
    elif tool_match:
        tool = tool_match.group(1)
    return EvidenceItem(raw=text, head=head, body=body, group_id=group_id, tool=tool, hop=hop)


def _compress_body(body: str, limit: int, *, keep_tail: bool = False) -> str:
    """把单个证据块正文压到 `limit` 字符以内（含截断提示语）。

    优先在 chunk 边界裁切：正文可解析成含 `results` 数组的 payload 时，逐条保留
    直到接近上限，并把 `truncated / kept / total` 写回元数据——这样保住了 JSON 结构，
    模型看到的是"检索结果被截断"而不是一段被砍断的乱码。
    非检索类证据（库清单 / 聚合表 / 子结论）整段截断并显式标注；`keep_tail=True`
    （子结论）改为**保尾**——子结论的总结句在结尾，从头截会砍掉最有价值的部分。
    注意提示语必须计入 `limit` 内：代表块按公平份额预算收缩时，超出的提示语
    会逐块累积突破全池上限（2026-09-22 修正）。
    """
    if limit <= 0 or len(body) <= limit:
        return body
    payload = extract_json_object(body)
    if isinstance(payload, dict) and isinstance(payload.get("results"), list) and payload["results"]:
        kept: list[Any] = []
        used = 0
        first_rel: float | None = None
        knee_dropped = False
        for item in payload["results"]:
            score = item.get("score") if isinstance(item, dict) else None
            rel = _logit_to_relevance(float(score)) if isinstance(score, (int, float)) else None
            if rel is not None:
                if first_rel is None:
                    first_rel = rel
                elif rel < max(_KNEE_RATIO * first_rel, _KNEE_ABS_FLOOR):
                    knee_dropped = True
                    break
            rendered = json.dumps(item, ensure_ascii=False, default=str)
            if kept and used + len(rendered) > limit:
                break
            kept.append(item)
            used += len(rendered)
        meta = {key: value for key, value in payload.items() if key != "results"}
        meta["results"] = kept
        meta["truncated"] = True
        meta["kept"] = len(kept)
        meta["total"] = len(payload["results"])
        if knee_dropped:
            meta["knee_dropped"] = True
        return json.dumps(meta, ensure_ascii=False, default=str)
    if keep_tail:
        notice = "…（本证据块正文已按研究模式截断，保留结尾）\n"
        return notice + body[-(limit - len(notice)):]
    notice = "\n…（本证据块正文已按研究模式截断）"
    return body[: max(limit - len(notice), 1)] + notice


def _result_dedup_key(result: Any) -> str | None:
    """取结果条目的去重键：triple_id > chunk_id > document_id（与 chain 引用去重同口径）。

    三个 ID 字段全缺的条目返回 None——不参与去重（整条序列化做键会误伤
    "内容相同但来源不同"的合法条目，宁可保守）。
    """
    if not isinstance(result, dict):
        return None
    for id_field in ("triple_id", "chunk_id", "document_id"):
        value = result.get(id_field)
        if value:
            return f"{id_field}:{value}"
    return None


def _block_informative(body: str) -> bool:
    """判定块正文是否携带信息：检索类看 `results` 是否非空，其余看正文是否非空。

    零命中时 search_documents 也返回 JSON（`results` 为空数组），因此该判定可靠；
    占位块不作组代表——"每组保一块"保的必须是信息，不是形式覆盖（2026-09-22）。
    """
    payload = extract_json_object(body)
    if isinstance(payload, dict) and "results" in payload:
        return bool(payload.get("results"))
    return bool((body or "").strip())


def _pick_representative(blocks: list[EvidenceItem]) -> EvidenceItem:
    """选组代表块：写入顺序优先（第 1 跳 → 补跳 → 子结论），跳过零命中占位块。

    跳过零命中占位块，避免占位文案成为该组的"代表"而架空组覆盖。
    整组皆占位（该子问题确实一无所获）时保留首个，让模型看到"检索过但零命中"。
    """
    for item in blocks:
        if _block_informative(item.body):
            return item
    return blocks[0]


def _block_scored_value(item: EvidenceItem) -> float | None:
    """块的价值分（仅检索类）：结果最高校准相关度 = max(sigmoid(logit))。

    返回 None 表示该块没有可校准的真实分数（子结论/库清单/零命中），调用方按
    工具类型给先验或按原位处理——**禁止拿先验冒充分数参与首尾排列**。
    """
    payload = extract_json_object(item.body)
    if not (isinstance(payload, dict) and isinstance(payload.get("results"), list)):
        return None
    scores = [
        r.get("score") for r in payload["results"]
        if isinstance(r, dict) and isinstance(r.get("score"), (int, float))
    ]
    if not scores:
        return None
    return max(_logit_to_relevance(float(s)) for s in scores)


def _block_value(item: EvidenceItem) -> float:
    """全局选择的价值分：检索类用校准分数；无分数块按工具先验（子结论 > 其他）。

    零命中占位块价值 0——在边际收益下限之下自然落选，不占第二遍预算。
    先验依据：子结论是对该子问题证据的模型蒸馏，信息密度最高；库清单/聚合表
    属元数据，价值有限。先验只参与选择，不参与首尾排列（见 `_block_scored_value`）。
    """
    if not _block_informative(item.body):
        return 0.0
    scored = _block_scored_value(item)
    if scored is not None:
        return scored
    if item.tool == "sub_answer":
        return _NON_SCORED_SUB_ANSWER
    return _NON_SCORED_DEFAULT


def _bigrams(text: str) -> frozenset[str]:
    """字符 bigram 集合（采样上界 `_REDUNDANCY_SAMPLE_CHARS`，估重叠不需要全文）。"""
    text = (text or "")[:_REDUNDANCY_SAMPLE_CHARS]
    if len(text) < 2:
        return frozenset({text}) if text else frozenset()
    return frozenset(text[i:i + 2] for i in range(len(text) - 1))


def _redundancy_grams(body: str) -> frozenset[str]:
    """冗余估计只看**内容字段**：检索类取各条目的 `content` 拼接，其余取正文原样。

    直接对序列化 JSON 做 bigram 会把结构骨架（`"chunk_id":` 等键名与括号）也算进
    重叠——两个内容完全不同的 payload 结构相同，短内容时 overlap 被虚高到误触
    近重复硬闸（2026-09-22 实测 0.91）。内容字段才是"信息"的载体。
    """
    payload = extract_json_object(body)
    if isinstance(payload, dict) and isinstance(payload.get("results"), list):
        parts = [
            str(r.get("content") or "") for r in payload["results"] if isinstance(r, dict)
        ]
        return _bigrams("\n".join(parts))
    return _bigrams(body)


def _front_back_order(scored: list[tuple[EvidenceItem, float]]) -> list[EvidenceItem]:
    """首尾放置（对抗 lost-in-the-middle）：最相关放开头，次相关放结尾，其余居中原序。

    只对带真实分数的块排列（`len ≥ 3` 才有"中间"可言）；无分数块（子结论等）
    由调用方按原位排在其后，不冒充分数参与排列。
    """
    if len(scored) < 3:
        return [item for item, _ in scored]
    ranked = sorted(scored, key=lambda pair: -pair[1])
    best, second = ranked[0][0], ranked[1][0]
    best_ids = {id(best), id(second)}
    middle = [item for item, _ in scored if id(item) not in best_ids]
    return [best, *middle, second]


@dataclass
class EvidencePool:
    """证据池：按 `sub_query_id` 分组管理证据块，提供确定性裁剪与渲染。"""

    items: list[EvidenceItem] = field(default_factory=list)

    @classmethod
    def from_blocks(cls, blocks: Iterable[str] | None) -> EvidencePool:
        """由证据字符串列表构造证据池（空串与 None 元素自动跳过）。"""
        return cls(items=[parse_evidence_block(block) for block in (blocks or []) if block])

    def add(self, raw: str) -> None:
        """追加一条证据（空串忽略）。"""
        if raw:
            self.items.append(parse_evidence_block(raw))

    @property
    def total_chars(self) -> int:
        """全部证据块的原始字符数合计。"""
        return sum(item.chars for item in self.items)

    @staticmethod
    def _group(items: list[EvidenceItem]) -> dict[int | None, list[EvidenceItem]]:
        """按归属分组的共享实现：保持首次出现顺序，编号组升序在前、None 组最后。"""
        grouped: dict[int | None, list[EvidenceItem]] = {}
        for item in items:
            grouped.setdefault(item.group_id, []).append(item)
        ordered = sorted(grouped, key=lambda gid: (gid is None, gid or 0))
        return {gid: grouped[gid] for gid in ordered}

    def groups(self) -> dict[int | None, list[EvidenceItem]]:
        """按归属分组，保持首次出现顺序；有编号的组排在无归属组之前。"""
        return self._group(self.items)

    def should_compress(self, *, research: bool, history_chars: int = 0) -> bool:
        """是否需要压缩：研究模式恒压缩；常规模式下仅当证据规模超阈值。

        阈值按实际历史字符数修正（`effective_total_cap`）：历史超出基线的部分
        等额挤占证据预算，此时即使证据绝对量未过静态线也要压缩。
        """
        return bool(research) or self.total_chars > effective_total_cap(history_chars)

    def _deduped_items(self) -> list[EvidenceItem]:
        """跨块去重后的块列表（与 `self.items` 一一同位；只在压缩路径使用）。

        同一 chunk 被多个子问题召回时，预算只该扣一次（2026-09-22 新增）：首现位置
        保留条目，后续命中块的子问题编号以 `supported_by` 字段写回首现条目，后续
        位置剔除（`dedup_removed` 计数随元数据保留，透明可核）。去重键口径见
        `_result_dedup_key`。解析不出 JSON payload 或条目无 ID 字段的块原样保留——
        去重是尽力而为的辅助优化，绝不让整条链路失败。
        """
        cached = getattr(self, "_dedup_cache", None)
        if cached is not None:
            return cached

        n = len(self.items)
        if n < 2:
            self._dedup_cache = list(self.items)
            return self._dedup_cache
        seen: dict[str, tuple[int, int]] = {}
        drop: set[tuple[int, int]] = set()
        supported: dict[tuple[int, int], list[int]] = {}
        for b_idx, item in enumerate(self.items):
            payload = extract_json_object(item.body)
            if not (isinstance(payload, dict) and isinstance(payload.get("results"), list) and payload["results"]):
                continue
            for r_idx, result in enumerate(payload["results"]):
                key = _result_dedup_key(result)
                if key is None:
                    continue
                first = seen.get(key)
                if first is None:
                    seen[key] = (b_idx, r_idx)
                    continue
                drop.add((b_idx, r_idx))
                if item.group_id is not None and first[0] != b_idx:
                    supported.setdefault(first, []).append(item.group_id)
        touched = {b for b, _ in drop} | {b for b, _ in supported}
        if not touched:
            self._dedup_cache = list(self.items)
            return self._dedup_cache
        out: list[EvidenceItem] = []
        for b_idx, item in enumerate(self.items):
            if b_idx not in touched:
                out.append(item)
                continue
            payload = extract_json_object(item.body)
            kept_results: list[Any] = []
            removed = 0
            for r_idx, result in enumerate(payload["results"]):
                if (b_idx, r_idx) in drop:
                    removed += 1
                    continue
                groups_here = supported.get((b_idx, r_idx))
                if groups_here:
                    result = {**result, "supported_by": sorted(set(groups_here))}
                kept_results.append(result)
            meta = {key: value for key, value in payload.items() if key != "results"}
            meta["results"] = kept_results
            if removed:
                kept_ids = {
                    r.get("chunk_id") for r in kept_results if isinstance(r, dict) and r.get("chunk_id")
                }
                citations = payload.get("citations")
                if isinstance(citations, list):
                    filtered = [
                        c for c in citations
                        if not (isinstance(c, dict) and c.get("chunk_id") and c["chunk_id"] not in kept_ids)
                    ]
                    if len(filtered) != len(citations):
                        meta["citations"] = filtered
                meta["dedup_removed"] = removed
            body = json.dumps(meta, ensure_ascii=False, default=str)
            out.append(
                EvidenceItem(raw=item.raw, head=item.head, body=body,
                             group_id=item.group_id, tool=item.tool, hop=item.hop)
            )
        self._dedup_cache = out
        return self._dedup_cache

    def _plan(
        self, *, research: bool, total_cap: int | None = None
    ) -> tuple[list[tuple[EvidenceItem, str]], int, int, int]:
        """计算保留计划。

        返回 `(保留下来的 (块, 压缩后正文) 列表, 单块字符上限, 组内保留块数, 全池字符上限)`。
        `total_cap` 显式传入时用它（历史感知扣减后的上限）；None 时按 research 档静态值。
        三层策略（2026-09-22 重构，替代旧版"首块 + 顺序填充"）：
        1. **跨块去重**：同一 chunk 被多个子问题召回时预算只扣一次（`_deduped_items`）；
        2. **第一遍（组代表，硬保底）**：每组选一个"信息块"（跳过零命中占位）作代表，
           上限取 `min(单块上限, 公平份额)`——组数多时宁可每组薄一点，也不整组丢弃
           （旧版在 ≥5 组时会让后面的子问题整组零证据）；
        3. **第二遍（MMR 边际增益，全局池统一竞争）**：剩余块按
           `λ·价值 − (1−λ)·最大冗余` 贪心选择，价值用跨查询校准的重排分数，
           冗余用 bigram 包含率（max 口径）；受全池上限与单组预算上限
           （`GROUP_BUDGET_SHARE`，组少时放宽到公平份额 1/n）双重约束，
           低于 `_MMR_FLOOR` 的候选（零命中占位、近重复内容）自然落选。
           替代 P0 的轮转填充：预算不再按"组序先到先得"，而按边际收益分配。
           惰性求值（2026-09-28）：增益随已选集增长**单调不增**，故上一轮
           增益可作本轮上界做剪枝——与逐轮全量重扫**逐字等价**（依据与
           实现见第二遍代码内注释）。
        """
        per_item = RESEARCH_PER_ITEM_CHARS if research else THRESHOLD_PER_ITEM_CHARS
        top_k = RESEARCH_GROUP_TOP_K if research else THRESHOLD_GROUP_TOP_K
        total_cap = (total_cap if total_cap is not None else (RESEARCH_TOTAL_CHARS if research else THRESHOLD_TOTAL_CHARS))
        items = self._deduped_items()
        groups = self._group(items)
        ordered = sorted(groups, key=lambda gid: (gid is None, gid or 0))
        n_groups = max(len(ordered), 1)
        capped = {gid: blocks[:top_k] for gid, blocks in groups.items()}
        group_cap = max(total_cap * GROUP_BUDGET_SHARE, total_cap / n_groups)
        kept: list[tuple[EvidenceItem, str]] = []
        used = 0
        per_group_used: dict[int | None, int] = {}
        reps: dict[int | None, EvidenceItem] = {}
        for gid in ordered:
            blocks = capped.get(gid) or []
            if not blocks:
                continue
            item = _pick_representative(blocks)
            reps[gid] = item
            fair = total_cap // n_groups - len(item.head) - 1
            limit = min(per_item, max(_REPRESENTATIVE_MIN_BODY, fair))
            body = _compress_body(item.body, limit, keep_tail=(item.tool == "sub_answer"))
            cost = len(item.head) + len(body) + 1
            if kept and used + cost > total_cap:
                avail = total_cap - used - len(item.head) - 1
                body = (
                    _compress_body(item.body, avail, keep_tail=(item.tool == "sub_answer"))
                    if avail >= _REPRESENTATIVE_MIN_BODY else ""
                )
                cost = len(item.head) + len(body) + 1
            kept.append((item, body))
            used += cost
            per_group_used[gid] = per_group_used.get(gid, 0) + cost
        rest = {gid: [b for b in capped.get(gid, []) if b is not reps.get(gid)] for gid in ordered}

















        candidates = [
            (gid, item, body, cost, _redundancy_grams(body), _block_value(item))
            for gid in ordered
            for item in rest.get(gid, [])
            for body in [_compress_body(item.body, per_item, keep_tail=(item.tool == "sub_answer"))]
            for cost in [len(item.head) + len(body) + 1]
        ]
        selected_grams: list[frozenset[str]] = [
            _redundancy_grams(body) for _, body in kept if body
        ]
        alive = list(range(len(candidates)))
        dead: set[int] = set()
        last_gain: dict[int, float] = {}
        while alive:
            best_idx: int | None = None
            best_gain = float("-inf")
            for idx in alive:
                if idx in dead:
                    continue
                gid, _, _, cost, gram, value = candidates[idx]
                if used + cost > total_cap:
                    dead.add(idx)
                    continue
                if per_group_used.get(gid, 0) + cost > group_cap:
                    dead.add(idx)
                    continue
                upper = last_gain.get(idx)
                if upper is not None and upper <= best_gain:
                    continue
                overlap = 0.0
                if gram:
                    for sel in selected_grams:
                        rate = len(gram & sel) / len(gram)
                        if rate > overlap:
                            overlap = rate
                        if overlap >= _DUPLICATE_OVERLAP:
                            break
                        if _MMR_LAMBDA * value - (1 - _MMR_LAMBDA) * overlap <= best_gain:
                            break
                if overlap >= _DUPLICATE_OVERLAP:
                    dead.add(idx)
                    continue
                gain = _MMR_LAMBDA * value - (1 - _MMR_LAMBDA) * overlap
                last_gain[idx] = gain
                if gain > best_gain:
                    best_idx, best_gain = idx, gain
            if best_idx is None or best_gain <= _MMR_FLOOR:
                break
            alive.remove(best_idx)
            gid, item, body, cost, gram, _ = candidates[best_idx]
            kept.append((item, body))
            used += cost
            per_group_used[gid] = per_group_used.get(gid, 0) + cost
            selected_grams.append(gram)
        return kept, per_item, top_k, total_cap

    def _resolved(
        self, *, research: bool, history_chars: int = 0
    ) -> tuple[list[tuple[EvidenceItem, str]], int, int, int]:
        """统一入口：返回"本次实际会参与合成的保留计划"。不压缩时等价于全量保留。"""
        if not self.should_compress(research=research, history_chars=history_chars):
            return [(item, item.body) for item in self.items], 0, 0, 0
        return self._plan(research=research, total_cap=effective_total_cap(history_chars))

    def render(self, *, research: bool, history_chars: int = 0) -> str:
        """渲染成喂给模型的证据文本。

        未触发压缩时与 `"\\n\\n".join(证据列表)` **逐字一致**（不变式，有单测守护）；
        触发压缩时按组渲染，组标题带"原始 N 块 / 保留 M 块"的透明说明。
        渲染用去重后的分组（与保留计划同一身份空间）；去重不改块数，组标题
        的"原始 N 块"与原始分组一致。
        `history_chars`：合成阶段实际注入的对话历史字符数——超出历史基线的部分
        等额挤占证据全池上限（防"中等证据 + 长历史"组合超窗）。
        """
        if not self.should_compress(research=research, history_chars=history_chars):
            return "\n\n".join(item.raw for item in self.items)
        kept, _, _, _ = self._plan(research=research, total_cap=effective_total_cap(history_chars))
        bodies = {id(item): body for item, body in kept}
        kept_ids = set(bodies)
        lines: list[str] = []
        for gid, blocks in self._group(self._deduped_items()).items():
            title = f"子问题 {gid}" if gid is not None else GROUP_NONE
            kept_in_group = [block for block in blocks if id(block) in kept_ids]
            scored = [
                (block, value) for block in kept_in_group
                for value in [_block_scored_value(block)] if value is not None
            ]
            unscored = [
                block for block in kept_in_group if _block_scored_value(block) is None
            ]
            ordered_blocks = [*_front_back_order(scored), *unscored]
            lines.append(f"### {title}（原始 {len(blocks)} 块，保留 {len(kept_in_group)} 块）")
            for block in ordered_blocks:
                lines.append(block.head)
                lines.append(bodies[id(block)])
                lines.append("")
        return "\n".join(lines).strip()

    def export_items(self) -> list[dict[str, Any]]:
        """导出**未经压缩**的全部证据块（证据导出模式用，面向检索质量评测与人工核查）。"""
        return [item.as_dict() for item in self.items]

    def stats(self, *, research: bool, history_chars: int = 0) -> dict[str, Any]:
        """统计信息：分组数、保留块数、压缩前后字符数与压缩比。

        这些数字是线上抽检"上下文是否膨胀"的直接依据，
        因此随证据池事件落库到 retrieval_trace。
        """
        kept, per_item, top_k, total_cap = self._resolved(research=research, history_chars=history_chars)
        before = self.total_chars
        after = sum(len(item.head) + len(body) + 1 for item, body in kept)
        return {
            "groups": len(self.groups()),
            "items_total": len(self.items),
            "items_kept": len(kept),
            "chars_before": before,
            "chars_after": after,
            "ratio": round(after / before, 3) if before else 1.0,
            "compressed": self.should_compress(research=research, history_chars=history_chars),
            "research": bool(research),
            "per_item_chars": per_item,
            "group_top_k": top_k,
            "total_chars_cap": total_cap,
            "history_chars": int(history_chars or 0),
            "tools": sorted({item.tool for item in self.items}),
        }
