"""顶层 chat 路由：/api/v1/chat、/api/v1/chat/stream 与 /api/v1/chat/resume。"""

from fastapi import APIRouter

from app.api.user.router import (
    chat,
    chat_resume,
    chat_stream,
    get_active_chat_turn,
    list_chat_feedback,
    reattach_chat_turn,
    submit_chat_feedback,
)

router = APIRouter(prefix="/chat", tags=["问答"])

router.add_api_route("/stream", chat_stream, methods=["POST"])
router.add_api_route("/resume", chat_resume, methods=["POST"])
router.add_api_route("", chat, methods=["POST"])


router.add_api_route("/stream/{session_id}/turns/{turn_id}", reattach_chat_turn, methods=["GET"])
router.add_api_route("/sessions/{session_id}/active-turn", get_active_chat_turn, methods=["GET"])

router.add_api_route("/feedback", submit_chat_feedback, methods=["POST"])
router.add_api_route("/feedback", list_chat_feedback, methods=["GET"])
