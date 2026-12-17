"""元数据标注、字段审核、变更日志与回滚服务。"""


from __future__ import annotations


from datetime import UTC, datetime
from typing import Any


from fastapi import HTTPException, status


from sqlalchemy import inspect as sa_inspect


from sqlalchemy.ext.asyncio import AsyncSession


from app.knowledge.metadata import (
    MANUAL_DOCUMENT_FIELDS,
    RULE_REVIEW_THRESHOLD,
    FieldSuggestion,
    infer_document_rules,
    should_auto_accept,
)


from app.models.knowledge import (
    Document,
    KnowledgeChunk,
    KnowledgeFile,
    MetadataChangeLog,
    ReviewTask,
    new_prefixed_id,
)
from app.repositories.metadata import MetadataRepository


DOCUMENT_REVIEW_FIELDS = {
    "title",
    "language",
    "material_type",
    "doc_type",
    "is_scanned",
    "need_ocr",
    "keywords",
    "summary",
    "difficulty",
    "topics",
    "audience_hint",
    "date_range_covered",
    "geo_scope",
    "authority_level",
    "permission_level",
    "review_status",
    "copyright",
}

CHUNK_REVIEW_FIELDS = {
    "keywords",
    "summary",
    "difficulty",
    "topics",
    "chunk_type",
    "review_status",
}

TARGET_MODELS = {"document": Document, "chunk": KnowledgeChunk}

REVERSIBLE_OPERATIONS = {"initialize", "update", "auto_approve", "approve", "review"}


_FIELD_MAX_LENGTH = {
    "title": 512,
    "subtitle": 512,
    "organization": 512,
    "date_range_covered": 255,
    "difficulty": 32,
}


class MetadataService:
    """维护 PostgreSQL 元数据权威源与审核/事件表的原子一致性。"""


    def __init__(self, session: AsyncSession):
        self.session = session
        self.repo = MetadataRepository(session)

    async def manual_update(self, document: Document, fields: dict[str, Any], operator_id: str | None) -> None:
        """普通元数据接口的人工更新入口，逐字段写 provenance 与事件。"""


        provenance = dict(document.metadata_provenance or {})

        for field, value in fields.items():

            if field not in DOCUMENT_REVIEW_FIELDS or field in MANUAL_DOCUMENT_FIELDS:
                raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=f"字段 {field} 必须通过字段审核接口确认")

            _validate_document_value(field, value)
            old_value = getattr(document, field)
            setattr(document, field, value)

            provenance[field] = {
                "source": "manual",
                "confidence": 1.0,
                "evidence": "管理员通过元数据接口确认",
                "review_status": "approved",
                "value": value,
            }
            if operator_id:
                provenance[field]["approved_by"] = operator_id

            provenance[field]["updated_at"] = datetime.now(UTC).isoformat()

            await self._add_change(document, field, old_value, value, "manual", operator_id, "update", provenance)

        document.metadata_provenance = provenance

    def ensure_document_manual_fields(self, document: Document) -> None:
        """文档 approved 前强制校验 L3 字段已人工确认。"""
        _validate_document_manual_fields(document, exclude="")

    async def record_document_review(
        self,
        document: Document,
        review_status: str,
        *,
        review_comment: str | None,
        operator_id: str | None,
    ) -> None:
        """记录对象级人工审核事件，并同步 provenance。"""
        if review_status == "approved":

            self.ensure_document_manual_fields(document)
        old_value = document.review_status
        document.review_status = review_status
        document.review_comment = review_comment
        document.reviewed_at = datetime.now(UTC)
        document.reviewer_id = operator_id
        provenance = dict(document.metadata_provenance or {})

        provenance["review_status"] = {
            "source": "manual",
            "confidence": 1.0,
            "evidence": review_comment or "人工审核",
            "review_status": review_status,
            "value": review_status,
        }
        if operator_id:
            provenance["review_status"]["approved_by"] = operator_id
        document.metadata_provenance = provenance

        await self._add_change(
            document,
            "review_status",
            old_value,
            review_status,
            "manual",
            operator_id,
            "review",
            provenance,
        )

    async def initialize_document(self, document: Document, knowledge_file: KnowledgeFile) -> None:
        """写入 L0 系统事实、L1 规则建议和 L3 必审队列。"""
        provenance = dict(document.metadata_provenance or {})

        system_values = {
            "file_format": knowledge_file.file_type,
            "file_size": knowledge_file.file_size,
            "content_hash": knowledge_file.content_hash,
            "uploader": document.uploader_id,
        }
        for field, value in system_values.items():
            record = {
                "source": "system",
                "confidence": 1.0,
                "evidence": "上传登记系统事实",
                "review_status": "approved",
            }

            old_value = None if field not in provenance else provenance[field].get("value")

            provenance[field] = {**record, "value": value}

            await self._add_change(document, field, old_value, value, "system", None, "initialize")


        suggestions = infer_document_rules(
            filename=knowledge_file.original_filename or knowledge_file.filename,
            text="",
            file_type=knowledge_file.file_type,
        )
        for suggestion in suggestions:
            await self._apply_document_suggestion(document, suggestion, provenance)


        for field in MANUAL_DOCUMENT_FIELDS:
            if provenance.get(field, {}).get("review_status") != "approved":
                await self._queue_review(
                    document,
                    field,

                    {"value": getattr(document, field) if field != "review_status" else "pending"},
                    source="manual",
                    confidence=0.0,
                    evidence="L3 字段必须人工确认",
                )
                provenance[field] = {
                    "source": "manual",
                    "confidence": 0.0,
                    "evidence": "L3 字段必须人工确认",
                    "review_status": "pending",
                }
        document.metadata_provenance = provenance

    async def apply_document_annotations(
        self,
        document: Document,
        knowledge_file: KnowledgeFile,
        markdown: str,
        annotations: dict[str, dict[str, Any]],
    ) -> dict[str, int]:
        """应用 L1 复检与 L2 语义标注，低于阈值只保留建议。"""
        provenance = dict(document.metadata_provenance or {})

        rules = infer_document_rules(
            filename=knowledge_file.original_filename or knowledge_file.filename,
            text=markdown,
            file_type=knowledge_file.file_type,
        )
        applied = queued = 0
        for suggestion in rules:

            result = await self._apply_document_suggestion(document, suggestion, provenance, commit_change=False)

            applied += int(result)

        for field, item in annotations.items():

            if field not in DOCUMENT_REVIEW_FIELDS or field in MANUAL_DOCUMENT_FIELDS:
                continue

            if field == "title":
                continue

            suggestion = FieldSuggestion(
                field=field,
                value=item["value"],
                source="llm",
                confidence=item["confidence"],
                evidence=item["evidence"],
                rule_id=item.get("model"),
            )
            _validate_document_value(field, suggestion.value)

            if should_auto_accept(field, source="llm", confidence=suggestion.confidence):
                old_value = getattr(document, field)
                setattr(document, field, suggestion.value)

                await self._add_change(
                    document, field, old_value, suggestion.value, "llm", None, "auto_approve", provenance
                )

                provenance[field] = {**suggestion.provenance(review_status="approved"), "value": suggestion.value}
                applied += 1
            else:

                await self._queue_review(document, field, {"value": suggestion.value}, "llm", suggestion.confidence, suggestion.evidence)
                provenance[field] = {**suggestion.provenance(review_status="pending"), "value": suggestion.value}
                queued += 1


        for field in MANUAL_DOCUMENT_FIELDS:
            if provenance.get(field, {}).get("review_status") != "approved":
                await self._queue_review(
                    document,
                    field,
                    {"value": getattr(document, field) if field != "review_status" else "pending"},
                    "manual",
                    0.0,
                    "L3 字段必须人工确认",
                )
                provenance[field] = {
                    "source": "manual",
                    "confidence": 0.0,
                    "evidence": "L3 字段必须人工确认",
                    "review_status": "pending",
                }
                queued += 1
        document.metadata_provenance = provenance

        return {"applied": applied, "queued": queued}

    async def apply_chunk_annotations(self, chunk: KnowledgeChunk, annotations: dict[str, dict[str, Any]]) -> dict[str, int]:
        """应用 chunk 级 L2 标注；chunk_type 修正建议始终进入人工审核。"""
        provenance = dict(chunk.metadata_provenance or {})
        applied = queued = 0
        for field, item in annotations.items():
            if field not in CHUNK_REVIEW_FIELDS:
                continue
            suggestion = FieldSuggestion(
                field=field,
                value=item["value"],
                source="llm",
                confidence=item["confidence"],
                evidence=item["evidence"],
                rule_id=item.get("model"),
            )

            if field == "chunk_type":
                _validate_chunk_value(field, suggestion.value)
            elif field in {"keywords", "topics"}:
                _validate_list(field, suggestion.value)
            elif field in {"summary", "difficulty"}:
                _validate_text(field, suggestion.value)

            auto_accept = field != "chunk_type" and should_auto_accept(
                field, source="llm", confidence=suggestion.confidence
            )
            if auto_accept:
                old_value = getattr(chunk, field)
                setattr(chunk, field, suggestion.value)
                await self._add_change(chunk, field, old_value, suggestion.value, "llm", None, "auto_approve", provenance)
                provenance[field] = {**suggestion.provenance(review_status="approved"), "value": suggestion.value}
                applied += 1
            else:
                await self._queue_review(chunk, field, {"value": suggestion.value}, "llm", suggestion.confidence, suggestion.evidence)
                provenance[field] = {**suggestion.provenance(review_status="pending"), "value": suggestion.value}
                queued += 1
        chunk.metadata_provenance = provenance
        return {"applied": applied, "queued": queued}

    async def list_review_queue(
        self,
        *,
        target_type: str | None = None,
        target_id: str | None = None,
        status: str = "pending",
        source: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[ReviewTask], int]:
        return await self.repo.list_review_queue(
            target_type=target_type,
            target_id=target_id,
            status=status,
            source=source,
            page=page,
            page_size=page_size,
        )

    async def list_change_logs(
        self,
        *,
        target_type: str | None = None,
        target_id: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> tuple[list[MetadataChangeLog], int]:
        return await self.repo.list_change_logs(
            target_type=target_type,
            target_id=target_id,
            page=page,
            page_size=page_size,
        )

    async def get_provenance(self, *, target_type: str, target_id: str) -> dict[str, Any]:

        target = await self._get_target(target_type, target_id)
        return {
            "target_type": target_type,
            "target_id": target_id,

            "metadata_provenance": getattr(target, "metadata_provenance", None) or {},
        }

    async def decide_review(
        self,
        review_id: str,
        *,
        decision: str,
        operator_id: str | None,
        comment: str | None = None,
        value: Any = None,
    ) -> ReviewTask:
        """按字段审批建议；approve 才写权威字段。"""

        if decision not in {"approved", "rejected", "needs_revision"}:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="非法审核决策")
        review = await self._get_review(review_id)

        if review.status != "pending":
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="审核项不是待处理状态")
        target = await self._get_target(review.target_type, review.target_id)
        field = review.field
        if field is None:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="审核项缺少字段")

        if review.target_type == "document" and field not in DOCUMENT_REVIEW_FIELDS:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="文档不支持该元数据字段")
        if review.target_type == "chunk" and field not in CHUNK_REVIEW_FIELDS:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="chunk 不支持该元数据字段")


        review.status = decision
        review.reviewer_id = operator_id
        review.comment = comment
        review.reviewed_at = datetime.now(UTC)
        provenance = dict(getattr(target, "metadata_provenance", None) or {})
        old_value = getattr(target, field)
        new_value = old_value
        if decision == "approved":

            suggested = review.suggested_value or {}

            new_value = value if value is not None else suggested.get("value")

            if field in MANUAL_DOCUMENT_FIELDS and new_value is None:
                raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="L3 字段不允许空值")
            if review.target_type == "document":
                _validate_document_value(field, new_value)
                if field == "review_status":

                    _validate_document_manual_fields(target, exclude=field)
            elif review.target_type == "chunk":
                _validate_chunk_value(field, new_value)
            setattr(target, field, new_value)
            if review.target_type == "chunk" and field == "review_status" and new_value == "approved":

                document = await self._get_target("document", target.document_id)
                if document.review_status != "approved" or not target.permission_level:
                    raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="chunk 发布前必须继承已审核文档权限")

                target.rag_enabled = True
                target.kg_enabled = True
            source = "manual"
            confidence = 1.0
            evidence = review.evidence or "人工确认"
        else:

            source = review.source or "manual"
            confidence = review.confidence or 0.0
            evidence = review.evidence or comment or "人工退回"


        provenance[field] = {
            "source": source,
            "confidence": confidence,
            "evidence": evidence,
            "review_status": decision,
            "value": new_value,
        }
        if review.reviewer_id:

            provenance[field]["approved_by" if decision == "approved" else "reviewed_by"] = review.reviewer_id
        provenance[field]["updated_at"] = datetime.now(UTC).isoformat()
        target.metadata_provenance = provenance

        await self._add_change(
            target,
            field,
            old_value,
            new_value,
            source,
            operator_id,
            decision,
        )
        if decision == "approved" and review.target_type == "document":


            from app.services.common_kb_service import notify_common_kb_change

            await notify_common_kb_change(target.kb_id, target.file_id, "review", session=self.session)
        return review

    async def rollback(self, *, change_id: str | None = None, source: str | None, operator_id: str | None) -> int:
        """按单条事件或来源回滚，回滚本身继续写入事件日志。"""
        if change_id:

            logs = [await self._get_change(change_id)]
        elif source:

            logs = await self.repo.list_reversible_changes(source)
        else:

            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="必须提供 change_id 或 source",
            )

        rolled_back = 0
        for change in logs:

            if change is None or change.operation not in REVERSIBLE_OPERATIONS:
                continue
            target = await self._find_target(change.target_type, change.target_id)
            if target is None:
                continue


            if change.field not in target.__table__.columns:
                continue
            old_payload = change.old_value or {}

            old_value = old_payload.get("value") if isinstance(old_payload, dict) else None
            current_value = getattr(target, change.field)
            setattr(target, change.field, old_value)
            provenance = dict(getattr(target, "metadata_provenance", None) or {})
            provenance[change.field] = {
                "source": "rollback",
                "confidence": 1.0,
                "evidence": f"回滚事件 {change.change_id}",
                "review_status": "needs_revision",
                "value": old_value,
            }
            target.metadata_provenance = provenance

            await self._add_change(
                target,
                change.field,
                current_value,
                old_value,
                "rollback",
                operator_id,
                "rollback",
            )
            rolled_back += 1
        return rolled_back

    async def defer_pending_changes(self, *, batch_size: int = 200) -> int:
        """阶段 6-8 前只登记事件状态，不伪造外部投影副作用。"""

        pending = await self.repo.list_pending_changes(batch_size)
        for change in pending:
            change.sync_status = "deferred"
        return len(pending)

    async def _apply_document_suggestion(
        self,
        document: Document,
        suggestion: FieldSuggestion,
        provenance: dict[str, Any],
        *,
        commit_change: bool = True,
    ) -> bool:
        current = getattr(document, suggestion.field)
        auto = should_auto_accept(suggestion.field, source=suggestion.source, confidence=suggestion.confidence)
        changed = False
        if current is None and auto:

            setattr(document, suggestion.field, suggestion.value)
            await self._add_change(
                document, suggestion.field, None, suggestion.value, suggestion.source, None, "auto_approve", provenance
            )
            changed = True
            review_status = "approved"
        elif current == suggestion.value and auto:

            review_status = "approved"
        elif suggestion.confidence >= RULE_REVIEW_THRESHOLD and suggestion.source == "rule":

            await self._queue_review(
                document,
                suggestion.field,
                {"value": suggestion.value, "rule_id": suggestion.rule_id},
                suggestion.source,
                suggestion.confidence,
                suggestion.evidence,
            )
            review_status = "pending"
        else:

            review_status = "suggested"
        provenance[suggestion.field] = {
            **suggestion.provenance(review_status=review_status),
            "value": suggestion.value,
        }
        return changed

    async def _queue_review(
        self,
        target: Document | KnowledgeChunk,
        field: str,
        suggested_value: dict[str, Any],
        source: str,
        confidence: float,
        evidence: str,
    ) -> ReviewTask:

        target_type = "document" if isinstance(target, Document) else "chunk"
        target_id = target.document_id if target_type == "document" else target.chunk_id

        if sa_inspect(target).key is not None:

            await self.repo.supersede_pending_reviews(target_type, target_id, field)

        review = ReviewTask(
            review_id=new_prefixed_id("review"),
            target_type=target_type,
            target_id=target_id,
            field=field,
            suggested_value=suggested_value,
            status="pending",
            source=source,
            confidence=confidence,
            evidence=evidence,
        )
        await self.repo.add(review)
        return review

    async def _add_change(
        self,
        target: Document | KnowledgeChunk,
        field: str,
        old_value: Any,
        new_value: Any,
        source: str,
        operator_id: str | None,
        operation: str,
        provenance: dict[str, Any] | None = None,
    ) -> MetadataChangeLog:
        target_type = "document" if isinstance(target, Document) else "chunk"
        target_id = target.document_id if target_type == "document" else target.chunk_id
        change = MetadataChangeLog(
            change_id=new_prefixed_id("mdchange"),
            target_type=target_type,
            target_id=target_id,
            field=field,
            old_value=_json_value(old_value),
            new_value=_json_value(new_value),
            source=source,
            operator_id=operator_id,
            operation=operation,
            sync_status="pending",
        )
        await self.repo.add(change)
        if provenance is not None:

            provenance.setdefault("_last_change_ids", {})[field] = change.change_id
        return change

    async def _get_review(self, review_id: str) -> ReviewTask:

        review = await self.repo.get_review_by_id(review_id)
        if review is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="审核项不存在")
        return review

    async def _get_change(self, change_id: str) -> MetadataChangeLog:
        change = await self.repo.get_change_by_id(change_id)
        if change is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="变更事件不存在")
        return change

    async def _get_target(self, target_type: str, target_id: str) -> Document | KnowledgeChunk:
        target = await self._find_target(target_type, target_id)
        if target is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="元数据对象不存在")
        return target

    async def _find_target(self, target_type: str, target_id: str) -> Document | KnowledgeChunk | None:

        model = TARGET_MODELS.get(target_type)
        if model is None:
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="不支持的目标类型")

        id_field = Document.document_id if model is Document else KnowledgeChunk.chunk_id
        return await self.repo.get_by_column(model, id_field, target_id)




def _json_value(value: Any) -> dict[str, Any] | None:

    if value is None:
        return None
    return {"value": value}


def _validate_list(field: str, value: Any) -> None:

    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{field} 必须是字符串数组")


def _validate_text(field: str, value: Any) -> None:

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} 必须是非空字符串")

    max_len = _FIELD_MAX_LENGTH.get(field)
    if max_len and len(value) > max_len:
        raise ValueError(f"{field} 长度超出 {max_len} 字符上限")


def _validate_document_value(field: str, value: Any) -> None:

    if field in {"keywords", "topics", "audience_hint", "geo_scope", "author"}:
        _validate_list(field, value)
    elif field in {"title", "summary", "difficulty", "date_range_covered"}:
        _validate_text(field, value)
    elif field in {"is_scanned", "need_ocr"} and not isinstance(value, bool):
        raise ValueError(f"{field} 必须是布尔值")


def _validate_chunk_value(field: str, value: Any) -> None:
    if field in {"keywords", "topics"}:
        _validate_list(field, value)
    elif field in {"summary", "difficulty", "chunk_type"}:
        _validate_text(field, value)
    elif field == "review_status" and value not in {"pending", "approved", "rejected", "needs_revision"}:
        raise ValueError("review_status 非法")


def _validate_document_manual_fields(document: Document, *, exclude: str) -> None:

    missing = [
        field
        for field in ("authority_level", "permission_level", "copyright")

        if field != exclude and (getattr(document, field) is None or (document.metadata_provenance or {}).get(field, {}).get("review_status") != "approved")
    ]
    if missing:

        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"L3 字段未全部人工确认: {', '.join(missing)}",
        )
