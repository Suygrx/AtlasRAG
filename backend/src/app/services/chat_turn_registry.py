"""对话回合注册表：把 agent 回合执行与 HTTP 连接解耦（进程内存实现）。

背景：此前 assistant 消息只在 SSE 流正常结束才落库，用户流式中刷新/离开页面会
取消响应生成器——推理随之中断，答案整体丢失，历史回放只剩用户消息。

本模块把"回合执行"搬进后台任务（runner）：runner 把事件逐条追加进缓冲区，
HTTP 连接只是其中一个订阅者。断连后 runner 继续跑完并照常落库；前端任何时候
都能通过 turn_id 重连，从任意序号重播事件（SSE Last-Event-ID 语义），或通过
会话级 active-turn 发现"还有一场直播在进行中"。

约束（部署者必读）：
- 缓冲区是**单进程内存**，要求单 uvicorn worker（本项目 `python serve.py` 模式）；
  多 worker / 多实例部署需换成 Redis pub/sub 或共享存储，本版不支持——
  重连请求打到另一进程会 404（前端按 404 回退历史回放，不会白屏）。
- 已结束回合保留 `finished_retention_seconds` 供重播；运行超 `running_max_seconds`
  视为僵死回收。均为惰性清理（每次访问时顺带执行），不依赖定时器。
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncGenerator
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


TURN_RUNNING = "running"
TURN_DONE = "done"
TURN_PAUSED = "paused"
TURN_FAILED = "failed"


@dataclass
class ChatTurn:
    """单个对话回合的事件缓冲区。

    `events` 下标 i 对应序号 i+1（序号从 1 起，SSE `id:` 行直接使用该序号，
    重连时 `after` / `Last-Event-ID` 语义即"我已收到序号 N，请发 N 之后的事件"）。
    """

    turn_id: str
    session_id: str
    user_id: str
    created_at: float
    events: list[str] = field(default_factory=list)
    status: str = TURN_RUNNING
    finished_at: float | None = None

    task: asyncio.Task | None = None
    condition: asyncio.Condition = field(default_factory=asyncio.Condition)

    @property
    def last_seq(self) -> int:
        return len(self.events)


class ChatTurnRegistry:
    """turn_id → ChatTurn 的进程内注册表（附 uid/session 归属校验与惰性清理）。"""

    def __init__(
        self,
        *,
        running_max_seconds: float = 1800.0,
        finished_retention_seconds: float = 1800.0,
    ) -> None:
        self._turns: dict[str, ChatTurn] = {}
        self.running_max_seconds = running_max_seconds
        self.finished_retention_seconds = finished_retention_seconds



    async def create_turn(self, *, session_id: str, user_id: str) -> ChatTurn:
        self._sweep()
        turn = ChatTurn(
            turn_id=f"turn_{uuid.uuid4().hex[:20]}",
            session_id=session_id,
            user_id=user_id,
            created_at=time.time(),
        )
        self._turns[turn.turn_id] = turn
        return turn

    async def append_event(self, turn: ChatTurn, payload: str) -> int:
        """追加一条 SSE 载荷，返回其序号（同时唤醒所有跟随者）。"""
        async with turn.condition:
            turn.events.append(payload)
            turn.condition.notify_all()
            return len(turn.events)

    async def finish_turn(self, turn: ChatTurn, status: str) -> None:
        """落终态并唤醒跟随者（重复落终态以首次为准——done 之后再来 failed 属异常重入）。"""
        async with turn.condition:
            if turn.status == TURN_RUNNING:
                turn.status = status
                turn.finished_at = time.time()
            turn.condition.notify_all()



    def get_turn(
        self,
        turn_id: str,
        *,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> ChatTurn | None:
        """按 ID 取回合；给了 user_id / session_id 就必须全部匹配（防跨用户/跨会话重播）。"""
        self._sweep()
        turn = self._turns.get(turn_id)
        if turn is None:
            return None
        if user_id is not None and turn.user_id != user_id:
            return None
        if session_id is not None and turn.session_id != session_id:
            return None
        return turn

    def find_active_turn(self, user_id: str, session_id: str) -> ChatTurn | None:
        """发现该会话仍在进行中的回合（重连直播入口）；取最新创建的一个。"""
        self._sweep()
        candidates = [
            turn
            for turn in self._turns.values()
            if turn.user_id == user_id and turn.session_id == session_id and turn.status == TURN_RUNNING
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda turn: turn.created_at)

    def follow(self, turn: ChatTurn, after_seq: int) -> AsyncGenerator[tuple[int, str], None]:
        """从 after_seq 之后跟随事件流：先补历史，再实时跟随，回合终态且补完即止。"""
        return _follow(turn, after_seq)



    def _sweep(self) -> None:
        now = time.time()
        expired = [
            turn_id
            for turn_id, turn in self._turns.items()
            if (turn.status == TURN_RUNNING and now - turn.created_at > self.running_max_seconds)
            or (
                turn.status != TURN_RUNNING
                and turn.finished_at is not None
                and now - turn.finished_at > self.finished_retention_seconds
            )
        ]
        for turn_id in expired:
            self._turns.pop(turn_id, None)
            logger.info("chat turn %s expired and evicted", turn_id)


async def _follow(
    turn: ChatTurn,
    after_seq: int,
) -> AsyncGenerator[tuple[int, str], None]:
    """跟随实现：锁内等待新事件，锁外产出（yield 绝不持锁，避免阻塞写入方）。"""
    cursor = max(0, int(after_seq))
    while True:
        async with turn.condition:
            while cursor >= len(turn.events) and turn.status == TURN_RUNNING:
                await turn.condition.wait()
            pending = list(turn.events[cursor:])
        for offset, payload in enumerate(pending):
            yield cursor + 1 + offset, payload
        cursor += len(pending)
        if turn.status != TURN_RUNNING and cursor >= len(turn.events):
            return


chat_turn_registry = ChatTurnRegistry()
