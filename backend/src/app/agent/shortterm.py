"""短期记忆线程化（方案 B 阶段 2）：Checkpointer 线程承载对话上下文。

设计文档：`docs/记忆系统-方案B-LangGraph-BaseStore全量迁移方案.md`（§1.1 / §2-D5）。

**双轨定界**：
- PG chat 消息表仍是**产品侧权威记录**（前端回放/审计/断点重播），不受本改造影响；
- **prompt 上下文来源**逐步切换到 Checkpointer 线程态（`chat:<session_id>`），
  由 `chat_shortterm_source` 配置灰度（`repo`=现状 / `thread`=新链路）。

**与 HITL 复用同一 saver**（`agent/graphs/checkpoint.get_saver()`）：
- 线程 id 命名空间隔离（`chat:` 前缀 vs HITL 的 `session:token`）；
- TTL 拆分：HITL 挂起态 3600s；对话线程走 `chat_thread_ttl_seconds`（缺省 7 天），
  清扫任务按 `chat:` 前缀独立回收（见 checkpoint.purge_expired_chat_threads）。

**fail-open 口径**（全程硬约束 3）：saver 未初始化（本地 ProactorEventLoop、
未装依赖、PG 不可达）或任何读写失败 ⇒ 返回 None/False + WARNING，
调用方回落 chat 表——记忆失败不阻塞对话。
"""

from __future__ import annotations

import logging
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from app.core.config import get_settings

logger = logging.getLogger(__name__)


THREAD_PREFIX = "chat:"


def thread_id_for(session_id: str) -> str:
    """session_id → checkpointer thread_id（一一对应，无哈希）。"""
    return f"{THREAD_PREFIX}{session_id}"


class _ChatThreadState(TypedDict):
    """线程态 schema：messages 走 add_messages 归并语义，summary 整体覆盖。"""

    messages: Annotated[list[Any], add_messages]
    summary: str


async def _tick(state: dict) -> dict:
    """no-op 节点：线程态只经 update_state 写入，节点本身永不执行。"""
    return {}


class ChatThreadStore:
    """对话线程态的读写门面：messages 窗口 + summary，全部走 checkpointer。

    内部用一张最小 StateGraph（单 no-op 节点）承载状态——这是官方
    update_state/aget_state 语义的标准载体；节点本身永不执行。
    """

    def __init__(self, saver: Any | None = None):
        self._saver = saver
        self._graph: Any = None
        self._init_attempted = False



    async def _get_graph(self) -> Any | None:
        if self._graph is not None:
            return self._graph
        saver = self._saver
        if saver is None:
            from app.agent.graphs import checkpoint as checkpoint_mod

            saver = checkpoint_mod.get_saver()
        if saver is None and not self._init_attempted:

            self._init_attempted = True
            try:
                from app.agent.graphs import checkpoint as checkpoint_mod

                saver = await checkpoint_mod.init_checkpoint()
            except Exception as exc:
                logger.warning("chat thread init_checkpoint failed: %s", exc)
        if saver is None:
            return None
        try:
            builder = StateGraph(_ChatThreadState)
            builder.add_node("tick", _tick)
            builder.add_edge(START, "tick")
            builder.add_edge("tick", END)
            self._graph = builder.compile(checkpointer=saver)
            return self._graph
        except Exception as exc:
            logger.warning("chat thread graph build failed: %s", exc)
            return None

    def _config(self, session_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id_for(session_id)}}



    async def append(
        self,
        session_id: str,
        *,
        user_text: str | None = None,
        assistant_text: str | None = None,
        summary: str | None = None,
    ) -> bool:
        """把本轮消息（user / assistant 任意一侧）追加进线程态；summary 提供时覆盖。

        幂等性说明：add_messages 按自动生成 id 追加，重复调用会重复入窗——
        写入点收敛在「消息落库成功之后」各一次（user/assistant 各一处），
        resume 重放路径不得重复调用。
        """
        graph = await self._get_graph()
        if graph is None:
            return False
        values: dict[str, Any] = {}
        messages: list[Any] = []
        if user_text:
            from langchain_core.messages import HumanMessage

            messages.append(HumanMessage(content=user_text))
        if assistant_text:
            from langchain_core.messages import AIMessage

            messages.append(AIMessage(content=assistant_text))
        if messages:
            values["messages"] = messages
        if summary is not None:
            values["summary"] = summary
        if not values:
            return True
        try:
            await graph.aupdate_state(self._config(session_id), values, as_node="tick")
            return True
        except Exception as exc:
            logger.warning("chat thread append failed session=%s: %s", session_id, exc)
            return False



    async def window(self, session_id: str, limit: int = 20) -> list[dict[str, str]] | None:
        """读最近 `limit` 条消息，返回与 `repo.list_recent_messages` 同形的数据。

        不可用/无状态时返回 None（调用方回落 chat 表），而不是空列表——
        None 表示「线程不可信」，空列表表示「确实还没有对话」。
        """
        state = await self._read_state(session_id)
        if state is None:
            return None
        messages = state.get("messages") or []
        window = messages[-int(limit) :] if limit else messages
        out: list[dict[str, str]] = []
        for msg in window:
            role = _role_of(msg)
            content = _content_of(msg)
            if role and content:
                out.append({"role": role, "content": content})
        return out

    async def summary(self, session_id: str) -> str | None:
        state = await self._read_state(session_id)
        if state is None:
            return None
        return str(state.get("summary") or "") or None

    async def _read_state(self, session_id: str) -> dict[str, Any] | None:
        graph = await self._get_graph()
        if graph is None:
            return None
        try:
            snap = await graph.aget_state(self._config(session_id))
        except Exception as exc:
            logger.warning("chat thread read failed session=%s: %s", session_id, exc)
            return None
        values = getattr(snap, "values", None) or {}
        return values if values else None


def _role_of(msg: Any) -> str | None:
    from langchain_core.messages import AIMessage, HumanMessage

    if isinstance(msg, HumanMessage):
        return "user"
    if isinstance(msg, AIMessage):
        return "assistant"
    return None


def _content_of(msg: Any) -> str:
    content = getattr(msg, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [b.get("text", "") for b in content if isinstance(b, dict)]
        return "".join(parts).strip()
    return ""




chat_thread_store = ChatThreadStore()


def shortterm_enabled() -> bool:
    """灰度开关：prompt 上下文是否从线程态读取（默认 repo=现状）。"""
    return str(getattr(get_settings(), "chat_shortterm_source", "repo") or "repo") == "thread"


async def load_chat_history(repo: Any, session_id: str, limit: int = 20) -> list[dict]:
    """按灰度开关取对话历史：thread 优先、repo 兜底、线程缺失时回灌自愈。

    - `repo`：ChatRepository（现状链路，永远可用）；
    - 线程态不可用或为空而 repo 非空 ⇒ **用 repo 回灌线程**（自愈：
      开关切换瞬间/线程被清扫后仍能恢复上下文），并返回 repo 结果；
    - 任何异常都回落 repo——本函数不允许抛错。
    """
    fallback = await repo.list_recent_messages(session_id, limit=limit)
    if not shortterm_enabled():
        return fallback
    try:
        window = await chat_thread_store.window(session_id, limit=limit)
    except Exception as exc:
        logger.warning("short-term thread read error session=%s: %s", session_id, exc)
        return fallback
    if window:
        return window
    if fallback:
        await _seed_thread(session_id, fallback)
    return fallback


async def _seed_thread(session_id: str, history: list[dict[str, str]]) -> None:
    """把 chat 表的近期历史灌进线程态（成对合并，add_messages 自动追加）。"""
    from langchain_core.messages import AIMessage, HumanMessage

    graph = await chat_thread_store._get_graph()
    if graph is None or not history:
        return
    messages: list[Any] = []
    for turn in history:
        role = turn.get("role")
        content = str(turn.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))
    if not messages:
        return
    try:
        await graph.aupdate_state(
            chat_thread_store._config(session_id), {"messages": messages}, as_node="tick"
        )
    except Exception as exc:
        logger.warning("chat thread seed failed session=%s: %s", session_id, exc)


__all__ = [
    "ChatThreadStore",
    "chat_thread_store",
    "load_chat_history",
    "shortterm_enabled",
    "thread_id_for",
    "THREAD_PREFIX",
]
