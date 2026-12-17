"""消息反馈服务：归属校验 + 幂等落库 + Langfuse score 投影。

分层纪律（docs/badcase-backflow-plan-20261001.md §4.3）：
- 事实源是 PG user_feedback 表；Langfuse score 只是投影，可从本表重放；
- 投影 fail-open：未配置/未安装/任何异常只置 score_status=failed + debug 日志，
  绝不影响反馈提交成功；
- (message_id, rating) 唯一键幂等覆盖：重复提交只改 reasons / comment。
"""

from __future__ import annotations

import json
import logging
from typing import Any

from app.models.user import UserFeedback
from app.repositories.feedback import FeedbackRepository

logger = logging.getLogger(__name__)


FEEDBACK_REASON_CODES = frozenset(
    {
        "answer_wrong",
        "citation_broken",
        "off_topic",
        "incomplete",
        "outdated",
        "other",
    }
)

RATING_LIKE = 1
RATING_DISLIKE = -1
_VALID_RATINGS = (RATING_LIKE, RATING_DISLIKE)


class FeedbackError(Exception):
    """反馈提交的业务校验失败（归属不符 / 消息不存在 / 参数非法）。"""

    def __init__(self, message: str, *, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


def _normalize_reasons(raw: Any) -> list[str]:
    """归一化原因码列表：非法码丢弃；点赞一律空列表。"""
    if not isinstance(raw, list):
        return []
    return [str(code) for code in raw if str(code) in FEEDBACK_REASON_CODES]


class FeedbackService:
    def __init__(self, repo: FeedbackRepository):
        self.repo = repo

    async def submit(
        self,
        *,
        session_id: str,
        message_id: str,
        user_id: str,
        rating: int,
        reasons: list[str] | None = None,
        comment: str | None = None,
    ) -> UserFeedback:
        """提交/覆盖一条反馈；返回落库后的行（commit 归调用方）。"""
        if rating not in _VALID_RATINGS:
            raise FeedbackError("rating 必须是 1（点赞）或 -1（点踩）")
        cleaned_reasons = _normalize_reasons(reasons if rating == RATING_DISLIKE else None)
        text = (comment or "").strip()[:2000] or None
        if rating == RATING_DISLIKE and not cleaned_reasons and not text:
            raise FeedbackError("点踩必须至少选择一个原因或填写说明")

        found = await self.repo.get_message_with_session(session_id, message_id)
        if found is None:
            raise FeedbackError("消息不存在或不属于该会话", status_code=404)
        message, _session = found
        if message.role != "assistant":
            raise FeedbackError("只能对回答消息提交反馈", status_code=400)
        if _session.user_id and _session.user_id != user_id:
            raise FeedbackError("无权对他人会话的消息提交反馈", status_code=403)
        trace_id = _extract_trace_id(message.retrieval_trace)

        existing = await self.repo.get_feedback(session_id, message_id, rating)
        if existing is not None:
            existing.user_id = user_id
            existing.reasons = cleaned_reasons or None
            existing.comment = text
            existing.trace_id = trace_id or existing.trace_id
            existing.score_status = "pending"
            await self._project_to_langfuse(existing)
            return existing
        feedback = UserFeedback(
            feedback_id=_new_feedback_id(),
            session_id=session_id,
            message_id=message_id,
            user_id=user_id,
            rating=rating,
            reasons=cleaned_reasons or None,
            comment=text,
            trace_id=trace_id,
            score_status="pending",
        )
        await self.repo.add_feedback(feedback)
        await self._project_to_langfuse(feedback)
        return feedback

    async def _project_to_langfuse(self, feedback: UserFeedback) -> None:
        """把反馈投成 Langfuse trace score（name=user_rating）；fail-open。

        comment 携带「哪个用户标注的 + 反馈信息」，metadata 携带结构化原因码——
        Langfuse UI 上差评原因直接可见，无需回查 PG。
        """
        trace_id = feedback.trace_id
        if not trace_id:
            feedback.score_status = "skipped"
            return
        try:
            from app.core.observability import get_langfuse

            client = get_langfuse()
            if client is None:
                feedback.score_status = "skipped"
                return
            payload_comment = json.dumps(
                {
                    "user_id": feedback.user_id,
                    "rating": int(feedback.rating),
                    "reasons": feedback.reasons or [],
                    "comment": feedback.comment or "",
                    "feedback_id": feedback.feedback_id,
                },
                ensure_ascii=False,
            )
            client.create_score(
                name="user_rating",
                value=float(feedback.rating),
                trace_id=trace_id,
                data_type="NUMERIC",
                comment=payload_comment,
                metadata={
                    "feedback_id": feedback.feedback_id,
                    "session_id": feedback.session_id,
                    "message_id": feedback.message_id,
                    "user_id": feedback.user_id,
                    "reasons": feedback.reasons or [],
                },
            )
            feedback.score_status = "synced"
        except Exception:
            feedback.score_status = "failed"
            logger.debug(
                "langfuse user_rating score failed for feedback %s", feedback.feedback_id, exc_info=True
            )


def _extract_trace_id(retrieval_trace: Any) -> str | None:
    """从 assistant 消息的检索轨迹里取 Langfuse trace 关联键。"""
    if not isinstance(retrieval_trace, dict):
        return None
    value = retrieval_trace.get("langfuse_trace_id")
    return str(value) if value else None


def _new_feedback_id() -> str:
    import uuid

    return f"fb_{uuid.uuid4().hex[:24]}"
