"""Windows 事件循环兼容层：让 uvicorn 用 `SelectorEventLoop` 而不是 `ProactorEventLoop`。

## 为什么必须有这个模块

HITL（混合意图确认）的挂起态存在 Postgres 里，用的是 `langgraph.checkpoint.postgres.aio`
→ `psycopg` 的**异步**连接池。而 psycopg 的异步模式在 Windows 上**不支持
`ProactorEventLoop`**：

    Psycopg cannot use the 'ProactorEventLoop' to run in async mode.

偏偏 uvicorn 在 Windows 上、且**不带 `--reload`** 时，默认工厂就是 `ProactorEventLoop`
（见 `uvicorn/loops/asyncio.py`：`if sys.platform == "win32" and not use_subprocess:
return asyncio.ProactorEventLoop`）。两者相遇的结果是：`init_checkpoint()`
在建池阶段 10 秒超时，被 `except` 吞掉后返回 None → `checkpoint_enabled()` 恒为 False
→ **确认功能永不挂起**，且只有一条 WARNING（在无日志配置的环境里还看不见）。

一句话：**「Windows + 无 --reload + 开 HITL」这个组合下，功能 100% 静默失效。**

（反直觉之处：带 `--reload` 反而能工作，因为那条路径 `use_subprocess=True` 会走
`SelectorEventLoop`。所以"开发时好好的、部署后不弹卡片"是这个 bug 的典型症状。）

## 用法

    # 推荐：用 backend/serve.py（它已内置本工厂）
    python serve.py

    # 或者显式指定（uvicorn 0.30+ 支持 --loop 传自定义工厂的导入路径）
    python -m uvicorn app.main:app --port 8080 \
        --loop app.core.event_loop:selector_loop_factory

## 为什么是"事件循环"而不是"改 psycopg"

psycopg 的 `AsyncConnection` 依赖 `add_reader/add_writer`，这是
`SelectorEventLoop` 的能力，Windows 的 `ProactorEventLoop` 用 IOCP 实现、不提供它们。
换成同步 saver 也不可行：LangGraph 的异步执行器要求 checkpointer 实现异步接口
（`aget_tuple` 等），同步 `PostgresSaver` 不满足。所以只能让循环换掉。

**副作用评估**：`SelectorEventLoop` 在 Windows 上不支持 `asyncio` 子进程
（`create_subprocess_exec` 会失败）。本仓库不含任何 asyncio 子进程调用
（外部工具如 MinerU/embedding 均走 HTTP），因此切换是安全的。
"""

from __future__ import annotations

import asyncio
import selectors
import sys


def selector_loop_factory(use_subprocess: bool = False) -> asyncio.AbstractEventLoop:
    """uvicorn 的 loop 工厂：一律返回 Selector 循环。

    参数 `use_subprocess` 只为兼容 uvicorn 对"标准工厂"的调用约定
    （`loop_factory(use_subprocess=...)`）；自定义工厂路径下 uvicorn 直接把它交给
    `asyncio.run(loop_factory=...)`，此时会无参调用。两种情况都覆盖。
    """
    if sys.platform == "win32":


        return asyncio.SelectorEventLoop(selectors.SelectSelector())

    return asyncio.new_event_loop()


def running_loop_supports_async_psycopg() -> bool:
    """当前事件循环能否承载 psycopg 异步连接（供启动自检与日志使用）。

    必须在有运行中循环时调用；无循环时返回 False（此时更要先看启动方式）。
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return False
    proactor_cls = getattr(asyncio, "ProactorEventLoop", None)
    if proactor_cls is None:
        return True
    return not isinstance(loop, proactor_cls)
