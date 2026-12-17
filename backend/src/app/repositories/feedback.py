"""消息反馈（点赞/点踩）repository：只做 SQL + flush，commit 归调用方。"""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.knowledge import QaMessage, QaSession
from app.models.user import UserFeedback


class FeedbackRepository:
    def __init__(self, db: AsyncSession):
        self.db = db

    async def get_message_with_session(
        self, session_id: str, message_id: str
    ) -> tuple[QaMessage, QaSession] | None:
        """取目标消息及其会话（用于归属校验）；任一不存在返回 None。"""
        message = (
            await self.db.execute(
                select(QaMessage).where(
                    QaMessage.message_id == message_id,
                    QaMessage.session_id == session_id,
                )
            )
        ).scalar_one_or_none()
        if message is None:
            return None
        session = (
            await self.db.execute(
                select(QaSession).where(QaSession.session_id == session_id)
            )
        ).scalar_one_or_none()
        if session is None:
            return None
        return message, session

    async def get_feedback(self, session_id: str, message_id: str, rating: int) -> UserFeedback | None:
        """取同类既有反馈（(message_id, rating) 唯一键），用于幂等覆盖。"""
        return (
            await self.db.execute(
                select(UserFeedback).where(
                    UserFeedback.message_id == message_id,
                    UserFeedback.rating == rating,
                )
            )
        ).scalar_one_or_none()

    async def add_feedback(self, feedback: UserFeedback) -> UserFeedback:
        self.db.add(feedback)
        await self.db.flush()
        return feedback

    async def list_session_feedback(self, session_id: str) -> list[dict[str, Any]]:
        """正序返回会话内全部反馈，供前端回放时恢复按钮状态。"""
        rows = (
            (
                await self.db.execute(
                    select(UserFeedback)
                    .where(UserFeedback.session_id == session_id)
                    .order_by(UserFeedback.created_at.asc())
                )
            )
            .scalars()
            .all()
        )
        return [
            {
                "feedback_id": row.feedback_id,
                "message_id": row.message_id,
                "rating": int(row.rating),
                "reasons": row.reasons or [],
                "comment": row.comment,
                "trace_id": row.trace_id,
                "score_status": row.score_status,
                "created_at": row.created_at,
            }
            for row in rows
        ]
