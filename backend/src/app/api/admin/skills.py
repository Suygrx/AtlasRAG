"""Skill 超管后台接口（docs/skill-module-design-20261025.md §5.1）。

端点职责分界（v1.3 P1-C，钉死）：
- `publish` = 换版本 + 设状态（target_status 仅 shadow/active；受矩阵约束）；
- `status`  = 只设状态、不动 current_version（降级/停用/归档/恢复链）。

权限：全部 super_admin；写操作审计由 admin router 级 `log_admin_operation` 依赖
统一落 operation_logs（无需在本文件重复记录）。
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from pydantic import AliasChoices, BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.deps import require_roles
from app.db.postgres import get_db
from app.services.skill_admin_service import (
    SkillNotFoundError,
    SkillValidationError,
    SkillVersionConflict,
    SkillAdminService,
)

router = APIRouter(tags=["Skill 管理"])
DatabaseSession = Annotated[AsyncSession, Depends(get_db)]
super_admin_required = Depends(require_roles("super_admin"))


def _http_error(exc: Exception) -> HTTPException:
    """服务层异常 → HTTP 状态码统一映射（404/409/422）。"""
    if isinstance(exc, SkillNotFoundError):
        return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    if isinstance(exc, SkillVersionConflict):
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    if isinstance(exc, SkillValidationError):
        return HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"message": str(exc), "rules": exc.rule_ids},
        )
    raise exc


class SkillCreateRequest(BaseModel):
    skill_key: str = Field(min_length=3, max_length=80, pattern=r"^[a-z0-9][a-z0-9-]*$")
    stage: str
    skill_metadata: dict = Field(
        validation_alias=AliasChoices("metadata", "skill_metadata"),
        serialization_alias="metadata",
    )
    instructions: str = Field(min_length=1)
    skill_type: str = "prompt_block"
    change_note: str | None = Field(default=None, max_length=500)


class SkillPublishRequest(BaseModel):
    version: int = Field(ge=1)
    target_status: str = Field(pattern="^(shadow|active)$")
    confirm: bool


class SkillStatusRequest(BaseModel):
    target_status: str = Field(pattern="^(draft|shadow|active|disabled|archived)$")


class SkillRollbackRequest(BaseModel):
    version: int = Field(ge=1)


class SkillDryRunRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    version: int | None = Field(default=None, ge=1)
    slot: str | None = Field(default=None, pattern="^(tool_intent|query_rewrite)$")


class EmergencyRequest(BaseModel):
    clear: bool = False
    confirm: bool = False
    ttl_seconds: int = Field(default=3600, ge=60, le=86400)


@router.get("/skills", summary="Skill 列表（stage/status 筛选）")
async def list_skills(
    db: DatabaseSession,
    _user: dict = super_admin_required,
    stage: str | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
):
    try:
        items = await SkillAdminService.list_skills(db, stage=stage, status=status_filter)
    except SkillValidationError as exc:
        raise _http_error(exc)
    return {"skills": items}


@router.post("/skills", summary="创建 skill（生成 v1 快照，status=draft）")
async def create_skill(payload: SkillCreateRequest, db: DatabaseSession, user: dict = super_admin_required):
    try:
        skill = await SkillAdminService.create_skill(
            db,
            skill_key=payload.skill_key,
            stage=payload.stage,
            skill_metadata=payload.skill_metadata,
            instructions=payload.instructions,
            skill_type=payload.skill_type,
            change_note=payload.change_note,
            actor=str(user.get("sub") or user.get("username") or ""),
        )
    except (SkillNotFoundError, SkillValidationError, SkillVersionConflict) as exc:
        raise _http_error(exc)
    return {"skill": {"id": skill.id, "skill_key": skill.skill_key, "status": skill.status, "current_version": skill.current_version}}


@router.get("/skills/health", summary="fail-open 计数与哨兵状态（单 worker 视角）")
async def skills_health(_user: dict = super_admin_required):
    return await SkillAdminService.health()


@router.post("/skills/import", summary="导入 skill 文件夹（前端文件夹选择器上传；spec 校验 + 安全审计 + 业务扫描，通过即 active）")
async def import_skill(
    db: DatabaseSession,
    user: dict = super_admin_required,
    files: list[UploadFile] = File(...),
    paths: list[str] = Form(...),
):
    """multipart 上传：`files` 为文件内容，`paths` 为逐项对应的 webkitRelativePath。

    浏览器 `<input type="file" webkitdirectory>` 会带上文件夹前缀（如
    `demo-skill/SKILL.md`），后端物化到临时目录后走统一导入流水线。
    """
    from app.agent.skills.importer import SkillImportError, import_skill_from_files

    if len(files) != len(paths):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail={"message": "files 与 paths 数量不一致", "errors": ["files_paths_mismatch"]})
    payload: list[tuple[str, bytes]] = []
    try:
        for f, p in zip(files, paths):
            payload.append((p, await f.read()))
        report = await import_skill_from_files(db, files=payload, actor=str(user.get("sub") or user.get("username") or ""))
    except SkillImportError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"message": str(exc), "errors": list(exc.errors), "audit": exc.audit_report},
        )
    if not report.ok:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"message": "导入未通过", "errors": report.errors, "warnings": report.warnings, "audit": report.audit},
        )
    return {
        "ok": True,
        "skill_key": report.skill_key,
        "warnings": report.warnings,
        "audit": report.audit,
        "resources": report.resources,
        "skill": report.skill,
    }


@router.get("/skills/{skill_id}", summary="skill 详情 + 版本历史")
async def get_skill(skill_id: int, db: DatabaseSession, _user: dict = super_admin_required):
    try:
        skill = await SkillAdminService.get_skill(db, skill_id)
        versions = await SkillAdminService.list_versions(db, skill_id)
    except SkillNotFoundError as exc:
        raise _http_error(exc)
    return {"skill": SkillAdminService.out_detail(skill, versions)}


@router.post("/skills/{skill_id}/publish", summary="发布：原子移动版本指针 + 设状态")
async def publish_skill(skill_id: int, payload: SkillPublishRequest, db: DatabaseSession, user: dict = super_admin_required):
    try:
        skill = await SkillAdminService.publish_skill(
            db,
            skill_id,
            version=payload.version,
            target_status=payload.target_status,
            confirm=payload.confirm,
            actor=str(user.get("sub") or user.get("username") or ""),
        )
    except (SkillNotFoundError, SkillValidationError, SkillVersionConflict) as exc:
        raise _http_error(exc)
    return {"skill": {"id": skill.id, "status": skill.status, "current_version": skill.current_version}}


@router.post("/skills/{skill_id}/status", summary="只设状态（不动 current_version）")
async def set_skill_status(skill_id: int, payload: SkillStatusRequest, db: DatabaseSession, user: dict = super_admin_required):
    try:
        skill = await SkillAdminService.set_status(
            db,
            skill_id,
            target_status=payload.target_status,
            actor=str(user.get("sub") or user.get("username") or ""),
        )
    except (SkillNotFoundError, SkillValidationError) as exc:
        raise _http_error(exc)
    return {"skill": {"id": skill.id, "status": skill.status, "current_version": skill.current_version}}


@router.post("/skills/{skill_id}/rollback", summary="回滚：移动版本指针（状态沿用）")
async def rollback_skill(skill_id: int, payload: SkillRollbackRequest, db: DatabaseSession, user: dict = super_admin_required):
    try:
        skill = await SkillAdminService.rollback_skill(
            db,
            skill_id,
            version=payload.version,
            actor=str(user.get("sub") or user.get("username") or ""),
        )
    except (SkillNotFoundError, SkillValidationError) as exc:
        raise _http_error(exc)
    return {"skill": {"id": skill.id, "status": skill.status, "current_version": skill.current_version}}


@router.post("/skills/{skill_id}/dry-run", summary="并排渲染 + scanner 扫描（只渲染不调 LLM）")
async def dry_run_skill(skill_id: int, payload: SkillDryRunRequest, db: DatabaseSession, _user: dict = super_admin_required):
    try:
        return await SkillAdminService.dry_run(
            db, skill_id, question=payload.question, version=payload.version, slot=payload.slot
        )
    except (SkillNotFoundError, SkillValidationError) as exc:
        raise _http_error(exc)


@router.post("/skills/{skill_id}/rescan", summary="按当前扫描规则重扫（含全部版本）")
async def rescan_skill(skill_id: int, db: DatabaseSession, _user: dict = super_admin_required):
    try:
        return await SkillAdminService.rescan(db, skill_id)
    except SkillNotFoundError as exc:
        raise _http_error(exc)


@router.post("/skills/{skill_id}/auto-disable", summary="单 skill 自动回退哨兵（Redis，resolver 秒级剔除；解除需 confirm=true）")
async def auto_disable_skill(
    skill_id: int,
    payload: EmergencyRequest,
    db: DatabaseSession,
    user: dict = super_admin_required,
):
    try:
        return await SkillAdminService.auto_disable_skill(
            skill_id,
            clear=payload.clear,
            confirm=payload.confirm,
            ttl_seconds=payload.ttl_seconds,
            actor=str(user.get("sub") or user.get("username") or ""),
        )
    except (SkillNotFoundError, SkillValidationError) as exc:
        raise _http_error(exc)


@router.post("/skills/emergency-disable-all", summary="紧急全量熔断（Redis 哨兵键，秒级生效）")
async def emergency_disable_all(payload: EmergencyRequest, _user: dict = super_admin_required):
    """设置哨兵键（TTL 默认 1h）；解除（clear=true）必须伴随 confirm=true。"""
    try:
        return await SkillAdminService.emergency_disable_all(
            clear=payload.clear, confirm=payload.confirm, ttl_seconds=payload.ttl_seconds
        )
    except SkillValidationError as exc:
        raise _http_error(exc)


@router.delete("/skills/{skill_id}", summary="删除（draft 无发布历史或 archived → 硬删；其余 → 自动转 archived 留档）")
async def delete_skill(skill_id: int, db: DatabaseSession, user: dict = super_admin_required):
    try:
        result = await SkillAdminService.delete_skill(
            db, skill_id, actor=str(user.get("sub") or user.get("username") or "")
        )
    except (SkillNotFoundError, SkillValidationError) as exc:
        raise _http_error(exc)
    return {"deleted": True, "id": skill_id, **result}
