"""专业词典 CRUD、版本与 CSV 导入服务。"""

from __future__ import annotations

import csv
import io
import json
import unicodedata
from typing import Any

from fastapi import HTTPException, status

from app.models.knowledge import Dictionary, new_prefixed_id
from app.repositories.dictionary import DictionaryRepository

DICT_TYPES = {
    "site",
    "culture",
    "period",
    "phase",
    "feature",
    "relic",
    "artifact",
    "material",
    "person",
    "institution",
    "organization",
    "journal",
    "identifier",
    "other",
}


class DictionaryService:
    """以 dictionary_id 标识词条，更新时生成新版本并停用旧版本。"""

    def __init__(self, session):
        self.session = session
        self.repo = DictionaryRepository(session)

    async def list(self, *, dict_type: str | None = None, keyword: str | None = None, page: int = 1, page_size: int = 20):
        rows, total = await self.repo.list_active(dict_type=dict_type, keyword=keyword, page=page, page_size=page_size)
        return [self.out(row) for row in rows], total

    async def create(
        self,
        *,
        dict_type: str,
        term: str,
        normalized_term: str | None,
        aliases: list[str],
        attributes: dict[str, Any],
        version: int,
        source: str | None,
        created_by: str | None,
    ) -> Dictionary:
        dict_type = self._validate_type(dict_type)
        row = Dictionary(
            dictionary_id=new_prefixed_id("dict"),
            dict_type=dict_type,
            term=term.strip(),
            normalized_term=normalized_term or _normalize(term),
            aliases=aliases,
            attributes=attributes,
            version=version,
            is_active=True,
            source=source,
            created_by=created_by,
        )
        return await self.repo.add(row)

    async def get_latest(self, dictionary_id: str) -> Dictionary:
        row = await self.repo.get_latest(dictionary_id)
        if row is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="词典词条不存在")
        return row

    async def update(
        self,
        dictionary_id: str,
        *,
        term: str | None,
        normalized_term: str | None,
        aliases: list[str] | None,
        attributes: dict[str, Any] | None,
        is_active: bool | None,
        created_by: str | None,
    ) -> Dictionary:
        current = await self.get_latest(dictionary_id)
        if is_active is False:
            current.is_active = False
            return current
        version = current.version + 1
        version_group = (current.attributes or {}).get("version_group") or current.dictionary_id
        next_attributes = dict(current.attributes or {})
        if attributes is not None:
            next_attributes.update(attributes)
        next_attributes["version_group"] = version_group
        row = Dictionary(
            dictionary_id=new_prefixed_id("dict"),
            dict_type=current.dict_type,
            term=(term or current.term).strip(),
            normalized_term=normalized_term or current.normalized_term or _normalize(term or current.term),
            aliases=aliases if aliases is not None else current.aliases,
            attributes=next_attributes,
            version=version,
            is_active=True,
            source=current.source,
            created_by=created_by,
        )
        current.is_active = False
        await self.repo.add(row)
        return row

    async def deactivate(self, dictionary_id: str) -> None:
        row = await self.get_latest(dictionary_id)
        row.is_active = False

    async def versions(self, dictionary_id: str):
        current = await self.get_latest(dictionary_id)
        group = (current.attributes or {}).get("version_group") or current.dictionary_id
        all_rows = await self.repo.list_all()
        rows = [
            row
            for row in all_rows
            if row.dictionary_id == group or (row.attributes or {}).get("version_group") == group
        ]
        if not rows:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="词典词条不存在")
        return [self.out(row) for row in rows]

    async def import_csv(
        self,
        content: str,
        *,
        source: str | None,
        created_by: str | None,
    ) -> int:
        reader = csv.DictReader(io.StringIO(content))
        if not reader.fieldnames:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="CSV 缺少表头")
        count = 0
        for row in reader:
            term = str(row.get("term") or "").strip()
            if not term:
                continue
            aliases = _parse_list(row.get("aliases") or "")
            attributes = _parse_dict(row.get("attributes") or "{}")
            await self.create(
                dict_type=str(row.get("dict_type") or "other"),
                term=term,
                normalized_term=row.get("normalized_term") or None,
                aliases=aliases,
                attributes=attributes,
                version=1,
                source=source or row.get("source") or "csv_import",
                created_by=created_by,
            )
            count += 1
        return count

    def _validate_type(self, value: str) -> str:
        normalized = unicodedata.normalize("NFKC", str(value or "other")).strip().lower()
        if normalized not in DICT_TYPES:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=f"不支持的词典类型: {value}")
        return normalized

    @staticmethod
    def out(row: Dictionary) -> dict[str, Any]:
        return {
            "dictionary_id": row.dictionary_id,
            "dict_type": row.dict_type,
            "term": row.term,
            "normalized_term": row.normalized_term,
            "aliases": row.aliases or [],
            "attributes": row.attributes or {},
            "version": row.version,
            "is_active": row.is_active,
            "source": row.source,
            "created_by": row.created_by,
        }


def _normalize(value: str) -> str:
    return unicodedata.normalize("NFKC", str(value or "")).strip().lower()


def _parse_list(value: str) -> list[str]:
    try:
        parsed = json.loads(value) if value.strip().startswith("[") else [value]
    except json.JSONDecodeError:
        parsed = [value]
    return [str(item).strip() for item in parsed if str(item).strip()]


def _parse_dict(value: str) -> dict[str, Any]:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}
