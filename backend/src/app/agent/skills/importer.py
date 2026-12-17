"""Skill 文件夹导入器（新建改为导入；安全校验 + 可用性判定，参考 Tardigrade Skill）。

导入流水线（顺序固定，全部通过才入库）：
1. 可用性判定（spec 校验，对齐 Tardigrade spec.load_skill）：
   - 目录存在且含 SKILL.md；
   - frontmatter 必须 `---` 开头且闭合、YAML mapping；
   - name ∈ ^[a-z0-9]+(-[a-z0-9]+)*$（≤64）、description 非空（≤2048）；
   - name 必须与目录名一致；未知 frontmatter 字段 → warning 不阻断；
2. 安全审计（audit.run_audit，整个文件夹）：任一 CRITICAL → 拒绝；
3. 业务安全扫描（scanner.scan_skill，复用 MEMORY_POISON_PATTERNS /
   fence 伪造 / 占位符红线等单一事实源）——保证导入 skill 与手工创建同标准；
    4. 入库：status=active（导入即可用）、current_version=1、v1 快照、
       metadata 记录 description / 审计摘要 / 来源路径；invalidate 缓存；
       references/** 落库为资源快照（L3，Phase 5）。

目录约定（Agent Skills 规范，与 Tardigrade 一致）：
    <folder>/SKILL.md          —— frontmatter(name/description) + 正文(instructions)
    <folder>/references/*.md   —— 可选；L3 资源层：落库 + 按触发词按需注入
                                  （frontmatter 可选 `triggers: [...]`，其余为正文）
    <folder>/scripts/*.py|sh   —— 可选；仅被审计扫描，问答系统不执行任何脚本
"""

from __future__ import annotations

import logging
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import yaml
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.skills import audit as skill_audit
from app.agent.skills import scanner
from app.agent.skills.resolver import invalidate_local
from app.models.system import SKILL_ACTIVE_LIMIT, AgentSkill, AgentSkillResource, AgentSkillVersion

logger = logging.getLogger(__name__)


NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
NAME_MAX = 64
DESC_MAX = 2048

DESC_MIN_BUSINESS = scanner.DESCRIPTION_MIN_CHARS
DESC_MAX_BUSINESS = scanner.DESCRIPTION_MAX_CHARS

ALLOWED_FRONTMATTER_FIELDS = {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}



MAX_UPLOAD_FILES = 200

MAX_UPLOAD_FILE_BYTES = 512 * 1024


class SkillImportError(ValueError):
    """导入失败（校验/审计/入库冲突）；message 可直接回显给管理员。"""

    def __init__(self, message: str, *, errors: list[str] | None = None, audit_report: dict | None = None):
        super().__init__(message)
        self.errors = errors or [message]
        self.audit_report = audit_report


@dataclass
class ImportReport:
    """导入结果（API 直接序列化返回）。"""

    ok: bool
    skill_key: str = ""
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    audit: dict = field(default_factory=dict)
    skill: dict | None = None
    resources: list[str] = field(default_factory=list)


def parse_frontmatter(text: str) -> tuple[dict, str]:
    """SKILL.md → (frontmatter dict, 正文)。硬违规抛 SpecError 风格的 SkillImportError。"""
    if not text.startswith("---"):
        raise SkillImportError("SKILL.md 必须以 YAML frontmatter（---）开头")
    end = text.find("\n---", 3)
    if end == -1:
        raise SkillImportError("frontmatter 块未闭合（缺少 ---）")
    fm_text = text[3:end].strip("\n")
    body = text[end + 4:]
    try:
        fm = yaml.safe_load(fm_text)
    except yaml.YAMLError as exc:
        raise SkillImportError(f"frontmatter YAML 解析失败: {exc}") from exc
    if not isinstance(fm, dict):
        raise SkillImportError("frontmatter 必须是 YAML mapping")
    return fm, body



VERSION_RE = re.compile(r"^\d+$")


def validate_spec(folder: Path) -> tuple[str, str, list[str]]:
    """可用性判定：返回 (name, instructions, warnings)；硬违规抛 SkillImportError。"""
    skill_md = folder / "SKILL.md"
    if not folder.is_dir():
        raise SkillImportError(f"不是目录: {folder}")
    if not skill_md.is_file():
        raise SkillImportError(f"缺少 SKILL.md: {folder}")
    try:
        text = skill_md.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise SkillImportError(f"SKILL.md 无法读取: {exc}") from exc

    fm, body = parse_frontmatter(text)
    warnings: list[str] = []
    unknown = set(fm) - ALLOWED_FRONTMATTER_FIELDS
    if unknown:
        warnings.append(f"frontmatter 存在非标字段（已忽略）: {', '.join(sorted(map(str, unknown)))}")

    name = str(fm.get("name") or "")
    description = str(fm.get("description") or "")
    if not name:
        raise SkillImportError("frontmatter 缺少 name")
    if not (1 <= len(name) <= NAME_MAX and NAME_RE.match(name)):
        raise SkillImportError(
            "name 只允许小写字母/数字/单连字符（1-64 位，无首尾/连续连字符）"
        )
    if not description.strip():
        raise SkillImportError("frontmatter 缺少 description")
    if len(description) > DESC_MAX:
        raise SkillImportError(f"description 最长 {DESC_MAX} 字符，当前 {len(description)}")
    if name != folder.name:
        raise SkillImportError(f"name '{name}' 必须与目录名 '{folder.name}' 一致")
    if not body.strip():
        raise SkillImportError("SKILL.md 正文为空（instructions 不能为空）")


    metadata = fm.get("metadata")
    if metadata is not None and not isinstance(metadata, dict):
        raise SkillImportError("frontmatter metadata 必须是 YAML mapping")
    version = (metadata or {}).get("version")
    if version is None:
        warnings.append("frontmatter metadata 未声明 version（建议声明正整数版本号，便于导入时识别旧文件夹覆盖）")
    elif isinstance(version, bool) or not (
        (isinstance(version, int) or isinstance(version, str)) and VERSION_RE.match(str(version))
    ):
        raise SkillImportError(f"metadata.version 须为正整数，当前: {version!r}")
    conflicts = (metadata or {}).get("conflicts_with")
    if conflicts is not None and (
        not isinstance(conflicts, list) or not all(isinstance(x, str) and x.strip() for x in conflicts)
    ):
        raise SkillImportError("metadata.conflicts_with 须为非空字符串列表（互斥 skill_key）")
    return name, description, body, warnings





RESOURCE_SUFFIXES = {".md", ".txt", ".json", ".yaml", ".yml"}

MAX_RESOURCES = 20


def _collect_resources(folder: Path, skill_name: str) -> list[dict]:
    """摄取 references/** → [{path, content, triggers}]；任一文件违规即抛错（整包拒绝）。

    资源文件可选 YAML frontmatter（仅认 `triggers` 列表），其余为正文；
    正文逐文件过 scanner（与 SKILL.md 同标准）。
    """
    refs_dir = folder / "references"
    if not refs_dir.is_dir():
        return []
    resources: list[dict] = []
    for f in sorted(refs_dir.rglob("*")):
        if not f.is_file():
            continue
        if f.suffix.lower() not in RESOURCE_SUFFIXES:
            raise SkillImportError(f"references 仅允许文本文件 {sorted(RESOURCE_SUFFIXES)}: {f.name}")
        rel = f.relative_to(folder).as_posix()
        try:
            raw = f.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise SkillImportError(f"资源文件无法读取（须 UTF-8）: {rel}: {exc}") from exc
        if len(raw.encode("utf-8")) > MAX_UPLOAD_FILE_BYTES:
            raise SkillImportError(f"资源文件过大（>{MAX_UPLOAD_FILE_BYTES // 1024}KB）: {rel}")
        triggers: list[str] = []
        content = raw
        if raw.startswith("---"):
            try:
                fm, body = parse_frontmatter(raw)
                t = fm.get("triggers")
                if isinstance(t, list):
                    triggers = [str(x).strip() for x in t if str(x).strip()]
                content = body.lstrip("\n")
            except SkillImportError:
                pass
        verdict = scanner.scan_skill(
            instructions=content,
            skill_metadata={
                "display_name": f"{skill_name}/{rel}",
                "description": f"skill 资源文件审查：{rel}"[:500],
            },
            stage="output",
        )
        if not verdict.passed:
            raise SkillImportError(f"资源文件内容扫描未通过: {rel}: {', '.join(verdict.rule_ids)}")
        resources.append({"path": rel, "content": content, "triggers": triggers})
        if len(resources) > MAX_RESOURCES:
            raise SkillImportError(f"资源文件数量超过上限 {MAX_RESOURCES}")
    return resources


async def import_skill_from_folder(
    db: AsyncSession,
    *,
    folder_path: str,
    actor: str = "",
) -> ImportReport:
    """导入一个 skill 文件夹：spec 校验 → 安全审计 → 业务扫描 → 入库（active）。"""
    folder = Path(folder_path).expanduser()
    report = ImportReport(ok=False, skill_key=folder.name)


    try:
        name, description, body, warnings = validate_spec(folder)
    except SkillImportError as exc:
        report.errors = list(exc.errors)
        return report
    report.skill_key = name
    report.warnings.extend(warnings)


    audit_report = skill_audit.run_audit(folder)
    report.audit = audit_report.to_dict()
    if audit_report.blocked:
        report.errors.append(f"安全审计未通过（存在 CRITICAL 发现）: {audit_report.summary()}")
        return report





    fm, _ = parse_frontmatter((folder / "SKILL.md").read_text(encoding="utf-8"))
    extra_meta = fm.get("metadata") if isinstance(fm.get("metadata"), dict) else {}
    skill_metadata: dict = {
        "display_name": name,
        "description": description,
        "priority": 100,
        **{str(k): v for k, v in extra_meta.items()},
    }
    verdict = scanner.scan_skill(instructions=body, skill_metadata=skill_metadata, stage="output")
    if not verdict.passed:
        report.errors.append(f"内容扫描未通过: {', '.join(verdict.rule_ids)}")
        return report


    try:
        resources = _collect_resources(folder, name)
    except SkillImportError as exc:
        report.errors = list(exc.errors)
        return report
    report.resources = [r["path"] for r in resources]


    active_count = (
        await db.execute(
            select(func.count()).select_from(AgentSkill).where(AgentSkill.stage == "output", AgentSkill.status == "active")
        )
    ).scalar_one()



    stored_metadata = {
        **skill_metadata,
        "source_path": str(folder),
        "imported": True,
        "audit_summary": audit_report.summary(),
    }
    exists = (
        await db.execute(select(AgentSkill).where(AgentSkill.skill_key == name).with_for_update())
    ).scalar_one_or_none()
    if exists is not None:
        max_version = (
            await db.execute(
                select(func.max(AgentSkillVersion.version)).where(AgentSkillVersion.skill_id == exists.id)
            )
        ).scalar_one() or 0

        declared = (extra_meta or {}).get("version")
        if declared is not None and VERSION_RE.match(str(declared)) and int(str(declared)) <= int(max_version):
            report.errors.append(
                f"版本漂移：文件夹声明 version={int(str(declared))}，但 DB 当前已到 v{max_version}"
                "——疑似旧文件夹覆盖，请更新内容并递增 version 后重试"
            )
            return report
        new_version = int(max_version) + 1
        db.add(
            AgentSkillVersion(
                skill_id=exists.id,
                version=new_version,
                skill_metadata=stored_metadata,
                instructions=body,
                change_note=f"重导入（{audit_report.summary()}）",
                created_by=actor,
            )
        )
        for r in resources:
            db.add(
                AgentSkillResource(
                    skill_id=exists.id, version=new_version, path=r["path"], content=r["content"], triggers=r["triggers"]
                )
            )
        exists.skill_metadata = stored_metadata
        exists.instructions = body
        exists.current_version = new_version
        exists.updated_by = actor
        await db.commit()
        invalidate_local(exists.stage)
        await db.refresh(exists)
        logger.info(
            "skill re-imported as new version: id=%s key=%s v%s resources=%s actor=%s",
            exists.id, name, new_version, len(resources), actor,
        )
        report.ok = True
        report.skill = {
            "id": exists.id,
            "skill_key": exists.skill_key,
            "stage": exists.stage,
            "status": exists.status,
            "current_version": exists.current_version,
            "reimport": True,
        }
        return report

    if int(active_count) >= SKILL_ACTIVE_LIMIT:
        report.errors.append(f"output 环节 active 数量已达上限 {SKILL_ACTIVE_LIMIT}，无法导入")
        return report

    skill = AgentSkill(
        skill_key=name,
        stage="output",
        skill_type="prompt_block",
        skill_metadata=stored_metadata,
        instructions=body,
        status="active",
        current_version=1,
        published_at=func.now(),
        created_by=actor,
        updated_by=actor,
    )
    db.add(skill)
    await db.flush()
    db.add(
        AgentSkillVersion(
            skill_id=skill.id,
            version=1,
            skill_metadata=stored_metadata,
            instructions=body,
            change_note=f"导入（{audit_report.summary()}）",
            created_by=actor,
        )
    )
    for r in resources:
        db.add(
            AgentSkillResource(
                skill_id=skill.id, version=1, path=r["path"], content=r["content"], triggers=r["triggers"]
            )
        )
    await db.commit()
    invalidate_local("output")
    await db.refresh(skill)
    logger.info(
        "skill imported: id=%s key=%s resources=%s actor=%s audit=%s",
        skill.id, name, len(resources), actor, audit_report.summary(),
    )

    report.ok = True
    report.skill = {
        "id": skill.id,
        "skill_key": skill.skill_key,
        "stage": skill.stage,
        "status": skill.status,
        "current_version": skill.current_version,
    }
    return report





def _sanitize_relpath(rel: str) -> PurePosixPath:
    """清洗上传相对路径：仅允许 POSIX 相对路径，拒绝绝对/穿越/反斜杠。"""
    raw = str(rel or "").replace("\\", "/").strip().lstrip("/")
    if not raw:
        raise SkillImportError("上传文件缺少相对路径")
    p = PurePosixPath(raw)
    if p.is_absolute() or any(part in ("..", ".") for part in p.parts):
        raise SkillImportError(f"非法上传路径: {raw}")
    if any(part.startswith(".") or ":" in part for part in p.parts[1:]):
        raise SkillImportError(f"非法上传路径: {raw}")
    return p


def _materialize_upload(files: list[tuple[str, bytes]]) -> Path:
    """把上传的 (相对路径, 内容) 列表物化到临时目录；返回临时根目录。

    相对路径首段 = 浏览器所选文件夹名（webkitRelativePath 根），spec 校验要求
    frontmatter name 与其一致。调用方负责 finally 清理。
    """
    if not files:
        raise SkillImportError("未选择任何文件")
    if len(files) > MAX_UPLOAD_FILES:
        raise SkillImportError(f"单次最多上传 {MAX_UPLOAD_FILES} 个文件")

    root_name = PurePosixPath(files[0][0].replace("\\", "/")).parts[0]
    tmp_root = Path(tempfile.mkdtemp(prefix="skill_import_"))
    skill_dir = tmp_root / root_name
    skill_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in files:
        safe = _sanitize_relpath(rel)
        if len(safe.parts) < 2 or safe.parts[0] != root_name:
            raise SkillImportError(f"上传文件不属于所选文件夹: {rel}")
        target = skill_dir.joinpath(*safe.parts[1:])
        if len(content) > MAX_UPLOAD_FILE_BYTES:
            raise SkillImportError(f"文件过大（>{MAX_UPLOAD_FILE_BYTES // 1024}KB）: {rel}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return tmp_root


async def import_skill_from_files(
    db: AsyncSession,
    *,
    files: list[tuple[str, bytes]],
    actor: str = "",
) -> ImportReport:
    """浏览器文件夹选择器导入：上传文件物化到临时目录后走同一条导入流水线。"""
    if not files:
        raise SkillImportError("未选择任何文件")
    tmp_root = _materialize_upload(files)
    try:
        skill_dir = next(tmp_root.iterdir())
        return await import_skill_from_folder(db, folder_path=str(skill_dir), actor=actor)
    finally:
        import shutil

        shutil.rmtree(tmp_root, ignore_errors=True)
