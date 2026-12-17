"""Agentic RAG 请求级上下文。

每次 chat 请求构建一次，收敛用户身份、角色与可见知识库，
工具层再基于同一份 context 做二次校验，避免各工具重复解析。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.db.postgres import async_session
from app.services.retrieval_service import (
    ROLE_PERMISSION_LEVELS,
    _user_role,
    list_accessible_knowledge_bases,
)

ALLOWED_AGENT_CODES = ("visitor", "docent", "researcher", "admin")





DEFAULT_USE_GRAPH = True


class AgentContextError(PermissionError):
    """agent_type 与用户角色不匹配。"""


@dataclass
class AgentContext:
    uid: str
    role: str
    agent_code: str
    session_id: str | None
    visible_kb_ids: list[str] = field(default_factory=list)
    user_payload: dict[str, Any] = field(default_factory=dict)
    session_summary: str | None = None

    research_mode: bool = False
    evidence_only: bool = False
    research_denied: str = ""




    intent_confirm_supported: bool = False



    use_graph: bool = DEFAULT_USE_GRAPH


    skills_trace: dict[str, Any] = field(default_factory=dict)

    @classmethod
    async def build(
        cls,
        user: dict[str, Any],
        agent_code: str,
        session_id: str | None = None,
    ) -> AgentContext:
        role = _user_role(user)
        requested = (agent_code or role).strip().lower()
        if requested not in ALLOWED_AGENT_CODES:
            raise AgentContextError(f"不支持的 Agent 类型: {requested}")
        if requested != role and role != "admin":
            raise AgentContextError(f"当前角色 {role} 不允许使用 {requested} Agent")

        async with async_session() as db:

            kb_rows = await list_accessible_knowledge_bases(db, user)
        return cls(
            uid=str(user.get("sub") or user.get("user_id") or user.get("username") or ""),
            role=role,
            agent_code=requested,
            session_id=session_id,
            visible_kb_ids=[row.kb_id for row in kb_rows],
            user_payload=dict(user),
        )

    @property
    def permission_levels(self) -> set[str]:
        return set(ROLE_PERMISSION_LEVELS.get(self.agent_code, ROLE_PERMISSION_LEVELS["visitor"]))

    def can_access_kb(self, kb_id: str | None) -> bool:
        return not kb_id or kb_id in self.visible_kb_ids
