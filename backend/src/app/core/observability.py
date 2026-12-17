"""Langfuse 可观测性封装。

- 未配置 LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY：自动禁用，装饰器为空操作；
- 未安装 langfuse 包：自动降级为空操作，不影响现有功能。

版本与内核（2026-09-27 核对 pyproject 与已装包 langfuse==4.14.4）：
- SDK 锁 `>=4.0.0,<5.0.0`（OpenTelemetry 内核，需 v3+ 自托管服务端）；
- 历史约束留档：2026-09-15 排障时自托管服务端曾为 langfuse/langfuse:2（v2.95），
  当时 SDK 锁 <3.0；后服务端升级 v4、SDK 回到 4.x。v2 的 decorators 加载链保留
  仅作降级兜底，勿用 hasattr(langfuse, "init") 判 v2——v2.60 顶层已无 init；
- pydantic Settings 只把 .env 值装进对象、不写入环境变量，因此必须在这里显式
  同步 os.environ，否则装饰器静默丢事件。

当前插桩面（勿在模块头夸大）：两个入口 trace 根（agent.run / agent.stream，
见 chain.py）+ 工作流事件级 event 观测（trace_workflow_event，生成器体内逐事件
调用）。检索 / LLM / embedding / rerank 尚无独立 span。

v4 关键 API 变更（相对 v3，写代码前先查本注释）：
- 已删除 update_current_trace；user_id / session_id 关联用 propagate_attributes
  （进入时把属性写到当前活跃 span，并向上下文内新建的子 span 传播）；
- 事件级即时观测用 client.start_observation(name=..., as_type="event", input=...).end()；
- @observe 装饰的异步生成器由 _ContextPreservedAsyncGeneratorWrapper 包装，
  每次 __anext__ 在保留的 OTel 上下文中执行——生成器体内创建的 span 会正确
  嵌套在根观测之下；但 contextvars 的修改不跨 __anext__ 持久化，因此
  propagate_attributes 必须在"单次迭代内部"完成进 出，不能横跨 yield 持有。

配置后调用 get_langfuse() 建立全局单例，被 @observe 装饰的调用会实时上报
trace / span 到 Langfuse。
"""

from __future__ import annotations

import inspect
import json
import logging
import os
from collections.abc import Callable, Iterable
from functools import lru_cache
from typing import Any, TypeVar

from app.core.config import get_settings

logger = logging.getLogger(__name__)

F = TypeVar("F", bound=Callable[..., Any])

_observe_impl: Callable[..., Callable[[F], F]] | None = None
_PROPAGATE_UNAVAILABLE = object()
_propagate_impl: Callable[..., Any] | None | object = None



_EVENT_PAYLOAD_MAX_CHARS = 8000
_ATTR_MAX_CHARS = 200


def _noop_decorator(*_args: Any, **_kwargs: Any) -> Callable[[F], F]:
    def _passthrough(func: F) -> F:
        return func

    return _passthrough


def _load_observe_impl() -> Callable[..., Callable[[F], F]]:
    """返回 langfuse.observe（v3/v4 顶层），或 v2 的 langfuse.decorators.observe，或空操作。"""
    global _observe_impl
    if _observe_impl is not None:
        return _observe_impl
    settings = get_settings()
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        _observe_impl = _noop_decorator
        return _observe_impl
    try:
        from langfuse import observe as _real_observe
    except ImportError:
        try:
            from langfuse.decorators import observe as _real_observe
        except ImportError:
            _observe_impl = _noop_decorator
            return _observe_impl
    _observe_impl = _real_observe
    return _observe_impl


def observe(*args: Any, **kwargs: Any) -> Callable[[F], F]:
    """langfuse @observe 的降级封装：未安装/未配置时为空操作。"""
    return _load_observe_impl()(*args, **kwargs)


def observe_stream(
    name: str,
    transform_to_string: Callable[[Iterable[Any]], str] | None = None,
) -> Callable[[F], F]:
    """流式（生成器）入口专用装饰器。

    langfuse v3/v4 的 @observe 原生支持生成器：迭代结束后把 yield 项合并为
    output，传 transform_to_string 可自定义合并方式（如从事件流提取最终答案）。
    v2 的 observe 不支持 transform_to_string / capture_output 参数（传了会
    TypeError，且发生在 import 期会导致启动崩溃），故先探测签名再决定是否传。
    v2 下生成器由装饰器自身包装（output 为 yield 项列表），功能等价、形态略糙。
    """
    real = _load_observe_impl()
    if real is _noop_decorator:
        return real()
    try:
        supported = "transform_to_string" in inspect.signature(real).parameters
    except (TypeError, ValueError):
        supported = False
    if transform_to_string is not None and supported:
        return real(name=name, capture_output=True, transform_to_string=transform_to_string)
    return real(name=name)


@lru_cache
def get_langfuse() -> Any:
    """初始化 Langfuse 全局客户端并返回；未配置或未安装时返回 None。

    两个关键点（缺一会导致配了 key 仍无 trace）：
    1. 必须把凭据同步进进程环境变量——v2 的 LangfuseSingleton 与 v3/v4 的
       get_client() 都从 LANGFUSE_* 环境变量读取，pydantic Settings 不会替你导出；
    2. @observe 装饰器内部经各自的全局单例上报，单独构造 Langfuse(...) 实例
       对装饰器无效。

    版本分派（勿用 hasattr(langfuse, "init") 判 v2——v2.60 顶层已无 init）：
    - v3/v4：langfuse.get_client()；
    - v2.27+：langfuse.utils.langfuse_singleton.LangfuseSingleton（@observe 同款单例）；
    - 更老 v2：直接构造 Langfuse(...)（仅供本模块 flush 用，装饰器仍走自己的单例）。
    """
    settings = get_settings()
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return None
    try:
        import langfuse
    except ImportError:
        return None
    os.environ.setdefault("LANGFUSE_PUBLIC_KEY", settings.langfuse_public_key)
    os.environ.setdefault("LANGFUSE_SECRET_KEY", settings.langfuse_secret_key)
    os.environ.setdefault("LANGFUSE_HOST", settings.langfuse_host)
    get_client = getattr(langfuse, "get_client", None)
    if callable(get_client):
        return get_client()
    try:
        from langfuse.utils.langfuse_singleton import LangfuseSingleton

        return LangfuseSingleton().get()
    except ImportError:
        from langfuse import Langfuse

        return Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )


def _load_propagate_impl() -> Callable[..., Any] | None:
    """返回 langfuse.propagate_attributes（v4 顶层 API），不可用时返回 None。

    v3 没有 propagate_attributes（update_current_trace 在 v4 已删除），因此
    会话/用户关联在 v2/v3 下视为不可用——与其写错版本的分支，不如显式不插桩。
    """
    global _propagate_impl
    if _propagate_impl is _PROPAGATE_UNAVAILABLE:
        return None
    if _propagate_impl is not None:
        return _propagate_impl
    try:
        from langfuse import propagate_attributes as _real_propagate
    except ImportError:
        _propagate_impl = _PROPAGATE_UNAVAILABLE
        return None
    _propagate_impl = _real_propagate
    return _propagate_impl


def _ascii_attr(value: str) -> str:
    """规范化 Langfuse 轨迹属性：US-ASCII、≤200 字符（超限值会被服务端丢弃并告警）。"""
    text = str(value or "").strip()[:_ATTR_MAX_CHARS]
    return text.encode("ascii", "ignore").decode("ascii")


def _event_payload(event: Any) -> dict[str, Any]:
    """把工作流事件整理成 Langfuse 可序列化的 payload，超限截断保形。"""
    event_type = str(event.get("type") or "") if isinstance(event, dict) else ""
    try:
        text = json.dumps(event, ensure_ascii=False, default=str)
    except Exception:
        return {"type": event_type, "payload_note": "not serializable"}
    if len(text) > _EVENT_PAYLOAD_MAX_CHARS:
        return {
            "type": event_type,
            "payload_truncated": True,
            "total_chars": len(text),
            "preview": text[:_EVENT_PAYLOAD_MAX_CHARS],
        }
    try:
        return dict(json.loads(text))
    except Exception:
        return {"type": event_type, "payload_note": "roundtrip failed"}


def update_trace_attributes(*, user_id: str = "", session_id: str = "") -> None:
    """把 user_id / session_id 关联到当前活跃的 trace 根（@observe 入口 span）。

    必须在 @observe / @observe_stream 装饰的函数体内调用（此刻根 span 是活跃
    观测）。v4 已删除 update_current_trace，等价做法是 propagate_attributes——
    进入上下文时会先把属性写到当前活跃 span（即根）。幂等：多次调用无副作用。
    fail-open：未配置/未安装/任何异常一律静默降级为空操作，仅留 debug 日志。
    """
    if not (user_id or session_id):
        return
    if get_langfuse() is None:
        return
    propagate = _load_propagate_impl()
    if propagate is None:
        return
    try:
        with propagate(
            user_id=_ascii_attr(user_id) or None,
            session_id=_ascii_attr(session_id) or None,
        ):
            pass
    except Exception:
        logger.debug("langfuse update_trace_attributes failed", exc_info=True)


def set_trace_metadata(metadata: dict[str, Any]) -> None:
    """把结构化 metadata 合并到当前活跃 trace 根（Skill 挂载留痕等）。

    与 update_trace_attributes 同通道（propagate_attributes 的 metadata 参数）。
    幂等：每次调用整体覆盖同名键。fail-open：未配置/未安装/任何异常 → 空操作。
    """
    if not metadata:
        return
    if get_langfuse() is None:
        return
    propagate = _load_propagate_impl()
    if propagate is None:
        return
    safe: dict[str, Any] = {}
    for key, value in metadata.items():
        if isinstance(value, str):
            safe[str(key)] = _ascii_attr(value) or "empty"
        else:
            try:
                compact = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            except Exception:
                compact = "not_serializable"
            safe[str(key)] = compact[:_ATTR_MAX_CHARS]
    try:
        with propagate(metadata=safe):
            pass
    except Exception:
        logger.debug("langfuse set_trace_metadata failed", exc_info=True)


def current_trace_id() -> str:
    """返回当前活跃 trace 的 id（@observe 装饰的生成器体内调用）；不可用返回空串。

    用途：把 trace 关联键写进 done 事件 → retrieval_trace.langfuse_trace_id，
    用户反馈（点赞/点踩）凭它把 score 投影回原 trace。fail-open：未配置/未安装/
    任何异常一律返回空串，不影响主流程。
    """
    try:
        client = get_langfuse()
        if client is None:
            return ""
        return str(client.get_current_trace_id() or "")
    except Exception:
        logger.debug("langfuse current_trace_id failed", exc_info=True)
        return ""


def trace_workflow_event(event: Any, *, user_id: str = "", session_id: str = "") -> None:
    """把一个工作流事件作为 event 型观测挂到当前 trace（逐事件调用，即时完结）。

    设计约束（三条铁律与自建 trace 表方案同源）：
    1. **delta 不落**：逐 token 流一次回答数百条，落了 Langfuse 时间线就没法看；
    2. **fail-open**：未配置/未安装/任何异常 → 空操作 + debug 日志，绝不影响主流程；
    3. **同步轻量**：事件在本轮迭代内创建并立即 end()，不横跨 yield 持有上下文
       （@observe 的包装器每次 __anext__ 用独立 task 恢复上下文，contextvars
       修改不跨迭代持久化——横跨持有的 propagate_attributes 必然失配）。

    在 propagate_attributes 上下文内创建：事件 span 自动带 user/session 属性，
    同时幂等地把属性补写到根 span（补偿"纯 delta 流从未触发 bootstrap"的场景）。
    """
    event_type = str(event.get("type") or "") if isinstance(event, dict) else ""
    if not event_type or event_type == "delta":
        return
    client = get_langfuse()
    if client is None:
        return
    propagate = _load_propagate_impl()
    payload = _event_payload(event)
    try:
        if propagate is not None and (user_id or session_id):
            with propagate(
                user_id=_ascii_attr(user_id) or None,
                session_id=_ascii_attr(session_id) or None,
            ):
                client.start_observation(
                    name=f"event.{event_type}", as_type="event", input=payload
                ).end()
        else:
            client.start_observation(
                name=f"event.{event_type}", as_type="event", input=payload
            ).end()
    except Exception:
        logger.debug("langfuse trace_workflow_event failed for %s", event_type, exc_info=True)
