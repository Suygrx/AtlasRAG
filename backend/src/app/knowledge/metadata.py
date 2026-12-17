"""知识库元数据 L0-L3 规则与标注结果规范化。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePath
from typing import Any

RULE_AUTO_THRESHOLD = 0.9
RULE_REVIEW_THRESHOLD = 0.7
LLM_AUTO_THRESHOLD = 0.85
LOW_RISK_LLM_FIELDS = {"keywords", "summary", "difficulty", "topics"}
MANUAL_DOCUMENT_FIELDS = {"authority_level", "permission_level", "review_status", "copyright"}
DOCUMENT_LLM_FIELDS = {
    "keywords",
    "summary",
    "difficulty",
    "topics",
    "audience_hint",
    "date_range_covered",
    "geo_scope",
}
CHUNK_LLM_FIELDS = {"keywords", "summary", "difficulty", "topics", "chunk_type"}

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_YEAR_RE = re.compile(r"(20\d{2}|19\d{2})")
_MATERIAL_RULES = [
    ("mt_archaeological_report", r"(调查|专业|田野).{0,6}(报告|简报)", "archaeological_report", "report", 0.96),
    ("mt_article", r"(学报|期刊|论文|研究集刊)", "article", "article", 0.95),
    ("mt_monograph", r"(专著|专业学集|研究|文集)", "monograph", "monograph", 0.86),
    ("mt_catalog", r"(图录|图版|物品图|目录)", "catalog", "catalog", 0.94),
    ("mt_compilation", r"(资料汇编|汇编|档案|合集)", "compilation", "compilation", 0.93),
]


@dataclass(frozen=True)
class FieldSuggestion:
    """单个字段的来源、置信度与证据。"""

    field: str
    value: Any
    source: str
    confidence: float
    evidence: str
    rule_id: str | None = None

    def provenance(self, *, review_status: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "source": self.source,
            "confidence": self.confidence,
            "evidence": self.evidence,
            "review_status": review_status,
        }
        if self.rule_id:
            payload["rule_id"] = self.rule_id
        return payload


def infer_title(filename: str) -> FieldSuggestion:

    stem = PurePath(filename).stem.strip()
    return FieldSuggestion(
        field="title",
        value=stem[:512] or filename,
        source="rule",
        confidence=0.82,
        evidence=filename,
        rule_id="title_filename_001",
    )


def detect_language(text: str, *, filename: str | None = None) -> FieldSuggestion:
    """基于中文字符占比检测语言，避免把规则推断伪装成系统事实。"""
    sample = text[:20000]
    cjk_count = len(_CJK_RE.findall(sample))
    ratio = cjk_count / max(len(sample), 1)
    if ratio >= 0.2:
        language, confidence, rule_id = "ch", 0.95, "language_cjk_001"
    elif cjk_count:
        language, confidence, rule_id = "ch", 0.74, "language_cjk_002"
    elif sample and all(ord(char) < 128 for char in sample):
        language, confidence, rule_id = "en", 0.82, "language_ascii_001"
    else:
        language, confidence, rule_id = "unknown", 0.4, "language_fallback_001"
    evidence = (filename or sample[:80]).strip() or "空文本"
    return FieldSuggestion("language", language, "rule", confidence, evidence, rule_id)


def infer_document_rules(*, filename: str, text: str = "", file_type: str | None = None) -> list[FieldSuggestion]:
    """生成 L1 文档级规则建议，供服务层按阈值自动采纳或进入审核。"""
    haystack = f"{filename}\n{text[:20000]}".lower()
    suggestions: list[FieldSuggestion] = [infer_title(filename), detect_language(text, filename=filename)]

    matched = next((rule for rule in _MATERIAL_RULES if re.search(rule[1], haystack)), None)
    if matched is not None:
        rule_id, pattern, material_type, doc_type, confidence = matched
        suggestions.append(
            FieldSuggestion("material_type", material_type, "rule", confidence, f"匹配规则 {rule_id}: {pattern}", rule_id)
        )
        suggestions.append(
            FieldSuggestion("doc_type", doc_type, "rule", min(confidence + 0.01, 0.99), f"随 {rule_id} 推断", rule_id)
        )
    else:
        suggestions.append(
            FieldSuggestion("material_type", "unknown", "rule", 0.4, "未命中资料类型词典", "mt_fallback_001")
        )

    suffix = (file_type or PurePath(filename).suffix).lower().lstrip(".")
    if suffix in {"jpg", "jpeg", "png", "tif", "tiff"}:
        scanned = need_ocr = True
        confidence = 0.96
        evidence = f"图片格式 .{suffix}"
        rule_id = "ocr_image_001"
    elif text.strip():
        scanned = need_ocr = False
        confidence = 0.92
        evidence = "已存在可检索文本层或 Markdown 文本"
        rule_id = "ocr_text_001"
    elif suffix == "pdf":
        scanned = need_ocr = True
        confidence = 0.72
        evidence = "PDF 未提供文本预览，需要解析后确认"
        rule_id = "ocr_pdf_001"
    else:
        scanned = need_ocr = False
        confidence = 0.68
        evidence = "未知输入形态，仅保留低置信度建议"
        rule_id = "ocr_fallback_001"
    suggestions.extend(
        [
            FieldSuggestion("is_scanned", scanned, "rule", confidence, evidence, rule_id),
            FieldSuggestion("need_ocr", need_ocr, "rule", confidence, evidence, rule_id),
        ]
    )
    return suggestions


def normalize_llm_annotations(
    raw: dict[str, Any],
    *,
    fields: set[str],
    skip_invalid: bool = False,
) -> dict[str, dict[str, Any]]:
    """强制校验 LLM 输出，所有语义字段都必须带 confidence 与 evidence。"""
    source = raw.get("fields") if isinstance(raw.get("fields"), dict) else raw
    normalized: dict[str, dict[str, Any]] = {}
    for field in fields:
        item = source.get(field)
        if item is None:
            continue
        if not isinstance(item, dict) or "value" not in item:
            raise ValueError(f"LLM 标注字段 {field} 缺少 value")
        value = item.get("value")
        if isinstance(value, str) and not value.strip():
            continue
        try:
            confidence = item.get("confidence")
            evidence = item.get("evidence")
            if not isinstance(confidence, (int, float)) or not 0 <= float(confidence) <= 1:
                raise ValueError(f"LLM 标注字段 {field} confidence 必须在 0-1")
            if not isinstance(evidence, str) or not evidence.strip():
                raise ValueError(f"LLM 标注字段 {field} 缺少 evidence")
        except ValueError:
            if not skip_invalid:
                raise
            continue
        normalized[field] = {
            "value": value,
            "confidence": float(confidence),
            "evidence": evidence.strip(),
            "model": str(item.get("model") or raw.get("model") or "configured_llm"),
        }
    return normalized


def should_auto_accept(field: str, *, source: str, confidence: float) -> bool:
    """按 L1/L2 阈值判断是否可自动写入权威字段。"""
    if source == "rule":
        return confidence >= RULE_AUTO_THRESHOLD
    if source == "llm":
        return field in LOW_RISK_LLM_FIELDS and confidence >= LLM_AUTO_THRESHOLD
    return False
