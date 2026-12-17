"""LangGraph 子图共享样板（2026-10-10 冗余收敛，审计项 1/2/3）。

四张子图（intake / composite / parallel / aggregate）此前的 `_emit`/`_rec`/
`_single_line` 逐字复制、`_escalate_node` 三份同形——事件协议或逃生门语义一旦
变更需要四处同步。收敛到本模块单源；调用方保留原函数名作薄绑定（各图日志
前缀 / 逃生门默认理由以参数传入，行为与收敛前逐字一致）。

边界：只放「无业务语义」的纯样板。规划、计划消毒等类型分化逻辑仍在各图文件
（`_sanitize_plan` / `_build_plan_llm` / `_initial_state` 形态相近但语义分化，
不属本模块）。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

MAX_TEXT_CHARS = 120


def emit_event(event: dict[str, Any], *, source: str = "graph") -> None:
    """写入 `stream_mode="custom"` 流；非流式调用（如单测 `ainvoke`）时静默跳过。"""
    try:
        from langgraph.config import get_stream_writer

        writer = get_stream_writer()
        if writer is not None:
            writer(event)
    except Exception:
        logger.debug("%s graph event emit failed", source, exc_info=True)


def record_event(
    events: list[dict[str, Any]],
    event: dict[str, Any],
    *,
    source: str = "graph",
) -> dict[str, Any]:
    """追加进事件清单并写入 custom 流，原样返回事件本身。"""
    events.append(event)
    emit_event(event, source=source)
    return event


def make_escalate_node(
    *,
    default_reason: str,
    preserve_existing: bool = False,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """返回逃生门节点：置 `ws.escalate_to_chain` 并回填升级理由，返回 `{"escalate": True}`。

    - `default_reason`：图级兜底理由（composite="综合型全部子问题检索零命中"、
      parallel="并列型未取得可用证据"、aggregate="聚合型未取得可用证据"）；
    - `preserve_existing=True`：保留 `ws.escalation_reason` 已有值——composite 原行为
      （子问题级聚合流水线可能已写入更具体的理由）；其余图为 False（直接回填）。
    """
    def _escalate_node(state: dict[str, Any]) -> dict[str, Any]:
        ws: Any = state["ws"]
        ws.escalate_to_chain = True
        if preserve_existing:
            ws.escalation_reason = (
                ws.escalation_reason
                or state.get("escalation_reason")
                or default_reason
            )
        else:
            ws.escalation_reason = state.get("escalation_reason") or default_reason
        return {"escalate": True}

    return _escalate_node


def single_line(value: Any, limit: int = MAX_TEXT_CHARS) -> str:
    """压平全部空白为单空格并截断到 `limit` 字符（不可信模型输入的通用防线）。"""
    return " ".join(str(value or "").split())[:limit]
