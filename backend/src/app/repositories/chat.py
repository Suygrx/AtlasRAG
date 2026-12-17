"""问答会话持久化 repository。"""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.knowledge import QaMessage, QaSession


def _truncate_by_chars(
    messages: list[dict[str, Any]],
    char_budget: int | None,
) -> list[dict[str, Any]]:
    """按字符预算从最早一侧截断，保留最近、最相关的内容。

    预算耗尽后不再纳入更早的消息；单条消息超预算时仍保留（避免整条丢失）。
    """
    if char_budget is None:
        return messages
    budget, kept = char_budget, []
    for msg in messages:
        budget -= len(msg["content"])
        if budget < 0 and kept:
            break
        kept.append(msg)
    return kept


class ChatRepository:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def get_or_create_session(
        self,
        session_id: str | None,
        user_id: str,
        role: str,
        agent_code: str,
        title: str | None = None,
    ) -> QaSession:
        if session_id:
            existing = (
                await self.db.execute(
                    select(QaSession).where(QaSession.session_id == session_id)
                )
            ).scalar_one_or_none()
            if existing is None:
                raise LookupError(f"会话 {session_id} 不存在")
            if existing.user_id != user_id:
                raise PermissionError("无权访问该会话")
            return existing
        new_session = QaSession(
            session_id=f"qa_{uuid.uuid4().hex[:20]}",
            user_id=user_id,
            title=title or "新对话",
            role=role,
            agent_code=agent_code,
        )
        self.db.add(new_session)
        await self.db.flush()
        return new_session

    async def get_session(
        self,
        session_id: str,
        user_id: str | None = None,
    ) -> QaSession:
        """按 session_id 取会话；可选做归属校验，供摘要任务与内部复用。"""
        existing = (
            await self.db.execute(
                select(QaSession).where(QaSession.session_id == session_id)
            )
        ).scalar_one_or_none()
        if existing is None:
            raise LookupError(f"会话 {session_id} 不存在")
        if user_id is not None and existing.user_id != user_id:
            raise PermissionError("无权访问该会话")
        return existing

    async def get_session_summary(self, session_id: str) -> str | None:
        """返回会话早期历史压缩摘要，未生成时返回 None。"""
        session = await self.get_session(session_id)
        return session.session_summary

    async def update_session_summary(self, session_id: str, summary: str | None) -> None:
        """更新会话摘要（调用方负责 commit）。"""
        session = await self.get_session(session_id)
        session.session_summary = summary
        await self.db.flush()

    async def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        citations: list[dict[str, Any]] | None = None,
        retrieval_trace: dict[str, Any] | None = None,
    ) -> QaMessage:
        message = QaMessage(
            message_id=f"msg_{uuid.uuid4().hex[:24]}",
            session_id=session_id,
            role=role,
            content=content,
            citations=citations,
            retrieval_trace=retrieval_trace,
        )
        self.db.add(message)
        await self.db.flush()
        return message

    async def list_recent_messages(
        self,
        session_id: str,
        limit: int = 20,
        char_budget: int | None = None,
    ) -> list[dict[str, Any]]:
        """取最近消息；超长时按字符预算收紧，避免上下文超窗。

        char_budget 为累计字符预算：从最早一条开始累积，一旦超出预算即停止，
        保证截断发生在更早的内容一侧（保留最近、最相关的内容）。
        """
        rows = (
            (
                await self.db.execute(
                    select(QaMessage)
                    .where(
                        QaMessage.session_id == session_id,
                        QaMessage.role.in_(["user", "assistant"]),
                    )
                    .order_by(QaMessage.created_at.desc())
                    .limit(limit)
                )
            )
            .scalars()
            .all()
        )
        messages = [
            {"role": row.role, "content": row.content}
            for row in reversed(rows)
        ]
        return _truncate_by_chars(messages, char_budget)

    async def list_messages_for_summary(
        self,
        session_id: str,
        *,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """正序返回会话 user/assistant 消息，供会话摘要任务使用。

        `limit` 传入时取**最近** N 条（尾部窗口）——摘要任务按"已有摘要覆盖早期、
        新消息进窗口"的增量语义工作，全量拉取在长会话下既浪费查询又超 LLM 输入预算
        （2026-10-26 上下文压缩）。缺省 None 保持全量（行为与改造前一致）。
        """
        stmt = (
            select(QaMessage)
            .where(
                QaMessage.session_id == session_id,
                QaMessage.role.in_(["user", "assistant"]),
            )
            .order_by(QaMessage.created_at.asc())
        )
        if limit is not None and int(limit) > 0:
            sub = (
                select(QaMessage)
                .where(
                    QaMessage.session_id == session_id,
                    QaMessage.role.in_(["user", "assistant"]),
                )
                .order_by(QaMessage.created_at.desc())
                .limit(int(limit))
            )
            rows = (await self.db.execute(sub)).scalars().all()
            rows = list(reversed(rows))
        else:
            rows = (await self.db.execute(stmt)).scalars().all()
        return [
            {"role": row.role, "content": row.content}
            for row in rows
        ]

    async def list_user_sessions(
        self,
        user_id: str,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """按更新时间倒序返回当前用户的会话列表，并附最近一条提问作为预览。"""
        rows = (
            (
                await self.db.execute(
                    select(QaSession)
                    .where(
                        QaSession.user_id == user_id,
                        QaSession.status == "active",
                    )
                    .order_by(QaSession.updated_at.desc())
                    .limit(limit)
                )
            )
            .scalars()
            .all()
        )
        if not rows:
            return []

        ids = [row.session_id for row in rows]
        latest_rows = (
            (
                await self.db.execute(
                    select(QaMessage)
                    .where(QaMessage.session_id.in_(ids))
                    .order_by(QaMessage.created_at.desc())
                )
            )
            .scalars()
            .all()
        )
        previews: dict[str, str] = {}
        for row in latest_rows:

            if row.role == "user" and row.session_id not in previews:
                previews[row.session_id] = row.content
        for row in latest_rows:

            if row.session_id not in previews:
                previews[row.session_id] = row.content

        return [
            {
                "session_id": row.session_id,
                "title": row.title or "新对话",
                "role": row.role,
                "status": row.status,
                "updated_at": row.updated_at,
                "preview": previews.get(row.session_id, ""),
            }
            for row in rows
        ]

    async def list_messages_with_details(
        self,
        session_id: str,
    ) -> list[dict[str, Any]]:
        """正序返回会话消息，附带引用与检索轨迹，供前端历史回放。"""
        rows = (
            (
                await self.db.execute(
                    select(QaMessage)
                    .where(
                        QaMessage.session_id == session_id,
                        QaMessage.role.in_(["user", "assistant"]),
                    )
                    .order_by(QaMessage.created_at.asc())
                )
            )
            .scalars()
            .all()
        )
        return [
            {
                "message_id": row.message_id,
                "role": row.role,
                "content": row.content,
                "citations": row.citations or [],
                "retrieval_trace": row.retrieval_trace or {},
                "created_at": row.created_at,
            }
            for row in rows
        ]

    async def delete_user_sessions(self, user_id: str) -> int:
        """删除当前用户的全部会话；消息经外键级联一并删除，返回删除的会话数。"""
        result = await self.db.execute(
            delete(QaSession).where(QaSession.user_id == user_id)
        )
        return result.rowcount or 0
