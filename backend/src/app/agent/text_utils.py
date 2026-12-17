"""Agent 层共享文本工具：LLM 输出解析与历史格式化。

单独成模块的原因：类型分类器（classifier.py）与编排层（chain.py）都要用这两个函数，
而 chain.py 又需要 import classifier —— 若函数留在 chain.py 会形成循环依赖。
"""

from __future__ import annotations

import json
import re
from typing import Any


def extract_json_object(text: str) -> dict[str, Any] | None:
    content = re.sub(r"<think>.*?</think>", "", str(text), flags=re.DOTALL).strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content)
    try:
        parsed = json.loads(content)
        return parsed if isinstance(parsed, dict) else None
    except (ValueError, TypeError):
        match = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group())
            return parsed if isinstance(parsed, dict) else None
        except (ValueError, TypeError):
            return None





HISTORY_PER_MSG_CHARS = 200


def format_history_text(
    chat_history: list[dict] | None,
    limit: int = 6,
    per_msg_chars: int | None = None,
) -> str:
    return "\n".join(
        f"{'用户' if msg.get('role') == 'user' else '助手'}: {_clip_history_content(msg.get('content', ''), cap)}"
        for msg, cap in (
            (msg, (per_msg_chars if per_msg_chars is not None else HISTORY_PER_MSG_CHARS))
            for msg in (chat_history or [])[-limit:]
        )
    )


def _clip_history_content(content: object, cap: int) -> str:
    """按上限截断单条历史内容并显式标注；cap<=0 或未超限时原样返回。"""
    text = str(content or "")
    if cap <= 0 or len(text) <= cap:
        return text
    return text[:cap] + "…（历史消息已截断）"
