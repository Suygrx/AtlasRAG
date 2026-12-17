"""Skill 模块运行链路（docs/skill-module-design-20261025.md §4）。

- `scanner`：入库内容安全扫描（admin 保存路径）；
- `resolver`：每请求按 stage 解析（缓存/哨兵/截断/fail-open）；
- `renderer`：skill 块渲染（双 nonce/canary、静态块、shadow 采样）。
"""

from app.agent.skills.resolver import ResolvedSkill, SkillBundle, resolve_skills
from app.agent.skills.renderer import (
    RenderedWithSkills,
    append_skills_to_rendered,
    check_canary_leak,
    fingerprint,
    render_with_skills,
)
from app.agent.skills.scanner import ScanVerdict, check_placeholders, scan_skill

__all__ = [
    "ResolvedSkill",
    "SkillBundle",
    "resolve_skills",
    "RenderedWithSkills",
    "append_skills_to_rendered",
    "check_canary_leak",
    "fingerprint",
    "render_with_skills",
    "ScanVerdict",
    "check_placeholders",
    "scan_skill",
]
