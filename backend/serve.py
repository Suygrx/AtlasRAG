
"""后端启动入口（推荐）：把「事件循环兼容」固化进启动方式。

## 为什么不能直接 `python -m uvicorn app.main:app`

uvicorn 在 **Windows + 不带 `--reload`** 时固定使用 `ProactorEventLoop`
（`uvicorn/loops/asyncio.py`）。而 HITL 的挂起态走 `psycopg` **异步**连接池，
psycopg 明确拒绝该循环：

    Psycopg cannot use the 'ProactorEventLoop' to run in async mode.

后果不是报错崩掉，而是 `init_checkpoint()` 超时被吞 → 返回 None →
**确认功能永不挂起**（静默失效，只在日志里留一条 WARNING）。

本脚本把 `--loop app.core.event_loop:selector_loop_factory` 设为默认值，
让"正确的启动方式"成为唯一入口，不依赖记忆。详见 `src/app/core/event_loop.py`。

## 用法

    cd backend
    python serve.py                  # 127.0.0.1:8080（与 README 一致）
    python serve.py --port 9000
    python serve.py --reload         # 开发热重载（此时 uvicorn 用子进程，同样安全）
    python serve.py --host 0.0.0.0

非 Windows 平台同样可用（工厂返回默认 Selector 循环）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn


_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


LOOP_FACTORY = "app.core.event_loop:selector_loop_factory"


def main() -> None:
    parser = argparse.ArgumentParser(description="启动AtlasRAG后端（Selector 事件循环）")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    parser.add_argument("--port", type=int, default=8080, help="监听端口（默认 8080）")
    parser.add_argument("--reload", action="store_true", help="开发热重载")
    parser.add_argument(
        "--log-level",
        default="info",
        choices=["critical", "error", "warning", "info", "debug", "trace"],
        help="uvicorn 日志级别（默认 info）",
    )
    args = parser.parse_args()

    print(
        f"[serve] host={args.host} port={args.port} reload={args.reload} "
        f"loop=SelectorEventLoop（HITL 检查点必需）",
        flush=True,
    )
    uvicorn.run(
        "app.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level=args.log_level,
        loop=LOOP_FACTORY,
    )


if __name__ == "__main__":
    main()
