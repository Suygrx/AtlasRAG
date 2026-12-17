"""知识图谱抽取结果的归一化与稳定 ID 规则。"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Any

ALLOWED_LABELS = {
    "site",
    "culture",
    "phase",
    "feature",
    "relic",
    "artifact",
    "material",
    "person",
    "institution",
    "organization",
    "period",
    "location",
    "identifier",
    "document",
    "evidence",
    "sample",
    "claim",
    "concept",
}
ALLOWED_CLAIM_TYPES = {"fact", "claim", "disputed"}
_NON_NAME_RE = re.compile(r"[\s，。；：、！？（）()\[\]【】<>《》“”\"'`]+")
_RELATION_RE = re.compile(r"[^a-z0-9\u4e00-\u9fff_]+")


def normalize_entity_name(value: str) -> str:
    """生成实体归一键，保留中文名词并消除常见排版差异。"""
    normalized = unicodedata.normalize("NFKC", str(value or "")).strip().lower()
    normalized = _NON_NAME_RE.sub("", normalized)
    return normalized[:512]


def is_valid_entity_name(value: str) -> bool:
    """Filter noisy entity names: pure numbers/symbols, residual HTML, punctuation only."""
    raw = str(value or "").strip()
    if not raw:
        return False
    if "<" in raw or ">" in raw:
        return False
    if re.fullmatch(r"[\d\s,.;:%#@&*+\-_/\\|，。．、；：％·]+", raw):
        return False
    if not normalize_entity_name(raw):
        return False
    return True


def normalize_label(value: str) -> str:
    label = unicodedata.normalize("NFKC", str(value or "concept")).strip().lower()
    return label if label in ALLOWED_LABELS else "concept"


def normalize_relation(value: str) -> str:
    relation = unicodedata.normalize("NFKC", str(value or "")).strip().lower()
    relation = _RELATION_RE.sub("_", relation).strip("_")
    return relation[:128].upper() or "RELATED_TO"


def stable_graph_id(prefix: str, *parts: str, length: int = 24) -> str:
    """按知识库和业务身份生成稳定 ID。"""
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:length]
    return f"{prefix}_{digest}"


def normalize_extraction(raw: dict[str, Any], *, kb_id: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """校验并归一化 LLM 抽取输出，实体和三元组均返回稳定身份。"""
    entities: dict[str, dict[str, Any]] = {}
    for item in raw.get("entities") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or item.get("text") or "").strip()
        if not name or not is_valid_entity_name(name):
            continue
        label = normalize_label(item.get("label"))
        normalized_name = normalize_entity_name(name)
        identity = f"{normalized_name}|{label}"
        entity = entities.setdefault(
            identity,
            {
                "name": name,
                "normalized_name": normalized_name,
                "label": label,
                "attributes": [],
                "aliases": [],
                "confidence": 0.0,
            },
        )
        attributes = item.get("attributes")
        if isinstance(attributes, dict):
            entity["attributes"].append({str(key): value for key, value in attributes.items()})
        elif isinstance(attributes, list):
            entity["attributes"].extend(row for row in attributes if isinstance(row, dict))
        if item.get("alias"):
            aliases = item["alias"] if isinstance(item["alias"], list) else [item["alias"]]
            entity["aliases"].extend(str(alias) for alias in aliases if str(alias).strip())
        confidence = item.get("confidence", 0.0)
        if isinstance(confidence, (int, float)):
            entity["confidence"] = max(float(entity["confidence"]), min(1.0, max(0.0, float(confidence))))
        entity["aliases"] = list(dict.fromkeys(alias for alias in entity["aliases"] if alias != entity["name"]))

    triples: list[dict[str, Any]] = []
    for item in raw.get("triples") or []:
        if not isinstance(item, dict):
            continue
        source_name, item_source_label = _name_and_label(item.get("source"))
        target_name, item_target_label = _name_and_label(item.get("target"))
        if not source_name:
            source_name = str(item.get("source_name") or "").strip()
        if not target_name:
            target_name = str(item.get("target_name") or "").strip()
        relation = normalize_relation(
            item.get("relation") or item.get("relation_type") or item.get("label") or item.get("text")
        )
        if (
            not source_name
            or not target_name
            or not relation
            or not is_valid_entity_name(source_name)
            or not is_valid_entity_name(target_name)
        ):
            continue
        source_label = normalize_label(item.get("source_label") or item_source_label)
        target_label = normalize_label(item.get("target_label") or item_target_label)
        source_key = f"{normalize_entity_name(source_name)}|{source_label}"
        target_key = f"{normalize_entity_name(target_name)}|{target_label}"
        if source_key not in entities:
            entities[source_key] = {
                "name": source_name,
                "normalized_name": normalize_entity_name(source_name),
                "label": source_label,
                "attributes": [],
                "aliases": [],
                "confidence": 0.0,
            }
        if target_key not in entities:
            entities[target_key] = {
                "name": target_name,
                "normalized_name": normalize_entity_name(target_name),
                "label": target_label,
                "attributes": [],
                "aliases": [],
                "confidence": 0.0,
            }
        source = entities[source_key]
        target = entities[target_key]
        claim_type = str(item.get("claim_type") or "claim")
        if claim_type not in ALLOWED_CLAIM_TYPES:
            claim_type = "claim"
        confidence = item.get("confidence", 0.0)
        confidence = min(1.0, max(0.0, float(confidence))) if isinstance(confidence, (int, float)) else 0.0
        evidence = str(item.get("evidence") or "").strip()
        source_id = stable_graph_id("ent", kb_id, source["normalized_name"], source["label"])
        target_id = stable_graph_id("ent", kb_id, target["normalized_name"], target["label"])
        triples.append(
            {
                "source_entity_id": source_id,
                "target_entity_id": target_id,
                "relation_type": relation,
                "content": str(item.get("content") or item.get("text") or f"{source['name']} {relation} {target['name']}").strip(),
                "claim_type": claim_type,
                "confidence": confidence,
                "evidence": evidence,
            }
        )

    for entity in entities.values():
        entity["entity_id"] = stable_graph_id("ent", kb_id, entity["normalized_name"], entity["label"])
        entity.pop("confidence", None)
    return list(entities.values()), triples


def _name_and_label(value: Any) -> tuple[str, str | None]:
    if isinstance(value, dict):
        return str(value.get("name") or value.get("text") or "").strip(), value.get("label")
    return str(value or "").strip(), None
