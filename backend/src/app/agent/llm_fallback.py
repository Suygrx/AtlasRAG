"""模型降级调用：候选池 + 请求级黑名单 + 总预算重试（2026-09-21）。

解决的问题：此前每个 LLM 调用点都只绑定"当前配置的模型"，该模型挂掉时只能整段
落规则兜底（或对合成阶段直接抛错），链路质量断崖式下降。本模块把"一次 LLM 调用"
升级为"在候选池内按顺序尝试，直到拿到结果或预算耗尽"。

三条不变式（改动时必须一并满足）：

1. **调用方语义不变**。降级只负责"多试几个模型"，不改变调用点的成败语义：
   候选耗尽时抛 `ModelUnavailableError`，由调用方决定落规则兜底还是输出不可用文案。
   仅一个候选、只允许一次尝试时（降级关闭档）**原样抛出原始异常**，保证
   `except asyncio.TimeoutError` 这类既有分支与日志分级逐字不变。
2. **请求级传播**。某个 `(端点, 模型)` 在本请求内被判死即记入 ContextVar 黑名单，
   同一请求的下游阶段不再重复踩它（需求："上游把不可用模型传递给下游"）。
   黑名单**不跨请求缓存**——上一分钟挂掉的模型下一分钟可能已恢复，
   跨请求缓存会把偶发抖动放大成持续的容量损失。
3. **总预算优先**。本次调用的所有尝试共享一个墙钟预算（默认 30s），
   预算耗尽立刻停手，不再发起任何尝试（既不重试、也不换模型）。
   代价是"模型挂起"这一种故障形态下可能只来得及试 1~2 个候选；
   但"端点已死"（连接拒绝/模型不存在/鉴权失败）会秒级失败，候选池照样能跑完。

与测试的关系：既有用例把 `chain/classifier/intent_gate.get_langchain_llm` 桩成
无参/仅 temperature 的可调用对象，并断言"模型失败 → 规则兜底"。因此本模块
① 构造首个候选时**走调用方模块的 builder**（保持 monkeypatch 面有效）；
② 只在必要时才向 builder 传可选参数（`model` / `module` / `timeout`）；
③ 单测默认通过 `LLM_FALLBACK_ENABLED=false` 关闭降级（见 tests/conftest.py）。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Callable
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from app.core.config import get_settings

logger = logging.getLogger(__name__)


MODEL_UNAVAILABLE_MESSAGE = "对不起，当前服务器模型不可用，请联系管理员"



_MIN_ATTEMPT_SECONDS = 1.0


REASON_CANDIDATES_EXHAUSTED = "candidates_exhausted"
REASON_BUDGET_EXHAUSTED = "budget_exhausted"


class ModelUnavailableError(RuntimeError):
    """本阶段拿不到任何可用模型的输出（≠模型返回了内容但内容不合法）。"""

    def __init__(self, *, stage: str, attempts: int, errors: list[str], reason: str = REASON_CANDIDATES_EXHAUSTED) -> None:
        detail = errors[-1] if errors else "no candidate available"
        super().__init__(
            f"stage {stage!r}: all model candidates unavailable after {attempts} attempt(s) "
            f"({reason}); last error: {detail}"
        )
        self.stage = stage
        self.attempts = attempts
        self.errors = list(errors)
        self.reason = reason







_unavailable: ContextVar[set[tuple[str, str]] | None] = ContextVar("unavailable_models", default=None)


def _bucket() -> set[tuple[str, str]]:
    """返回当前上下文黑名单集合；首次访问时创建。

    刻意不用可变对象作 ContextVar 默认值：默认值在所有上下文间共享，
    就地修改会跨请求泄漏（一个请求判死的模型会让后续请求全部跳过它）。
    """
    current = _unavailable.get()
    if current is None:
        current = set()
        _unavailable.set(current)
    return current


def init_unavailable_models_runtime() -> object:
    """建立一个全新的空黑名单，返回 token 供请求结束时复位（与模型覆盖同构）。"""
    return _unavailable.set(set())


def reset_unavailable_models_runtime(token: object) -> None:
    """恢复设置前的状态（配合 init_unavailable_models_runtime 的返回值）。"""
    _unavailable.reset(token)


def unavailable_models() -> set[tuple[str, str]]:
    """返回当前请求已判定不可用的 (端点, 模型) 集合。"""
    return set(_unavailable.get() or ())


def is_model_unavailable(base_url: str, spec: str) -> bool:
    """当前请求内该 (端点, 模型) 是否已判定不可用。"""
    return (str(base_url), str(spec)) in _bucket()


def mark_model_unavailable(base_url: str, spec: str, *, stage: str, error: str = "") -> None:
    """把 (端点, 模型) 记入请求级黑名单；首次记录时打一条 WARNING。"""
    key = (str(base_url), str(spec))
    bucket = _bucket()
    if key in bucket:
        return
    bucket.add(key)
    logger.warning(
        "model fallback: model marked unavailable for this request | stage=%s | model=%s | endpoint=%s | error=%s",
        stage, spec, base_url, error or "-",
    )







@dataclass(frozen=True)
class ModelCandidate:
    """候选模型：模型名 + 端点 + 密钥。

    `primary=True` 表示它是"覆盖链当前指向的目标"（管理员配置/部署默认），
    构造时必须走调用方模块的 builder，以保证覆盖链、分级与单测 monkeypatch
    三条既有语义全部生效。
    """

    spec: str
    base_url: str
    api_key: str | None = None
    label: str = ""
    key: str | None = None
    primary: bool = False

    @property
    def identity(self) -> tuple[str, str]:
        return (self.base_url, self.spec)


def registry_llm_candidates() -> list[ModelCandidate]:
    """返回注册表中 `model_type == "llm"` 的模型（顺序即注册表声明顺序）。"""
    from app.services.model_registry import get_registry

    return [
        ModelCandidate(spec=entry.spec, base_url=entry.base_url, api_key=entry.api_key, label=entry.display_name, key=entry.key)
        for entry in get_registry().values()
        if entry.model_type == "llm"
    ]


def build_candidates(primary: ModelCandidate) -> list[ModelCandidate]:
    """候选顺序：配置的目标优先，其后是注册表内其余文本模型。

    去重按 (端点, 模型)；已判定不可用的候选（含 primary 本身）一律跳过——
    "下游不再使用该模型"这条要求同样适用于配置的目标，否则下游会再次踩死同一个端点。
    """
    candidates: list[ModelCandidate] = []
    seen: set[tuple[str, str]] = set()
    for item in [primary, *registry_llm_candidates()]:
        if item.identity in seen:
            continue
        seen.add(item.identity)
        if is_model_unavailable(*item.identity):
            logger.info(
                "model fallback: skipping candidate marked unavailable | model=%s | endpoint=%s",
                item.spec, item.base_url,
            )
            continue
        candidates.append(item)
    return candidates


def _primary_candidate(*, module: str | None, model: str | None) -> ModelCandidate:
    """解析覆盖链当前目标为候选对象（与 get_langchain_llm 同一套解析）。"""
    from app.agent.llm import resolve_target_descriptor

    spec, base_url, api_key, source = resolve_target_descriptor(model, module)
    return ModelCandidate(spec=spec, base_url=base_url, api_key=api_key, label=f"{spec} ({source})", primary=True)







def _resolve_attempt_timeout(per_attempt: float | None, remaining: float | None) -> float | None:
    """解析单次尝试的超时（秒），返回 None 表示不加 `wait_for` 包装。

    口径与 `get_langchain_llm` 的 timeout 参数一致：≤0 表示**不限时**；
    但"不限时"仍会被剩余总预算兜住（None 表示连预算也不限）。
    """
    base = float(get_settings().llm_timeout_seconds) if per_attempt is None else float(per_attempt)
    if base <= 0:
        return remaining
    return base if remaining is None else min(base, remaining)


def _remaining(deadline: float | None) -> float | None:
    return None if deadline is None else deadline - time.monotonic()


def _can_attempt(deadline: float | None) -> bool:
    """"预算耗尽"的唯一定义：剩余时间已不足以发起一次有意义的尝试。"""
    remaining = _remaining(deadline)
    return remaining is None or remaining > _MIN_ATTEMPT_SECONDS


def _retryable(exc: BaseException) -> bool:
    """4xx（408/429 除外）属确定性失败：重试同一模型无意义，省下预算换候选。"""
    status = getattr(exc, "status_code", None)
    if not isinstance(status, int):
        return True
    return status in (408, 429) or status >= 500


def _short(exc: BaseException) -> str:
    text = str(exc).strip().replace("\n", " ")
    return f"{type(exc).__name__}: {text[:300]}" if text else type(exc).__name__


def _build_llm(
    candidate: ModelCandidate,
    *,
    builder: Callable[..., Any],
    module: str | None,
    model: str | None,
    temperature: float,
    builder_timeout: float | None,
    bind_json: tuple[str, dict] | None,
) -> Any:
    """构造单个候选的调用对象。

    首个候选走 builder：覆盖链/分级/monkeypatch 三条语义由此原样保留。
    其余候选必须绕过覆盖链（`get_langchain_llm_unbound`）——否则 builder 会再次
    解析回那个刚被判死的目标，降级变成原地打转。
    可选参数只在非空时才转发：既有测试桩的签名是 `(temperature=0.1)`，
    多传一个 `model=None` 就会 TypeError。
    """
    from app.agent import llm as llm_mod

    if candidate.primary:
        kwargs: dict[str, Any] = {"temperature": temperature}
        if model:
            kwargs["model"] = model
        if module:
            kwargs["module"] = module
        if builder_timeout is not None:
            kwargs["timeout"] = builder_timeout
        llm: Any = builder(**kwargs)
    else:
        llm = llm_mod.get_langchain_llm_unbound(
            candidate.spec, candidate.base_url, candidate.api_key,
            temperature=temperature, timeout=builder_timeout,
        )
    if bind_json is not None:
        schema_name, schema = bind_json
        llm = llm_mod.bind_structured_json(llm, schema_name=schema_name, schema=schema)
    return llm


def _plan(*, module: str | None, model: str | None) -> tuple[list[ModelCandidate], int]:
    """构造候选池与"每候选尝试次数"；降级关闭时退化为单候选单次尝试。"""
    settings = get_settings()
    primary = _primary_candidate(module=module, model=model)
    if not bool(getattr(settings, "llm_fallback_enabled", True)):
        return [primary], 1
    attempts = max(1, int(getattr(settings, "llm_fallback_attempts_per_model", 2)))
    return build_candidates(primary), attempts


def _budget(total_budget: float | None) -> float | None:
    """返回墙钟预算（秒）；None=用配置值，≤0=不限预算。"""
    settings = get_settings()
    raw = float(getattr(settings, "llm_fallback_total_budget_seconds", 30.0)) if total_budget is None else float(total_budget)
    return None if raw <= 0 else raw


def _should_propagate_exception(candidates: list[ModelCandidate], attempts_per_model: int) -> bool:
    """只有一个候选且只允许一次尝试时，降级等价于直通，原样抛出原始异常。

    保留该分支的理由：调用方对 `asyncio.TimeoutError`（WARNING）与普通异常（DEBUG）
    的日志分级不同，也保留 `except asyncio.TimeoutError` 这类专门分支的语义。
    """
    return len(candidates) <= 1 and attempts_per_model <= 1


async def ainvoke_with_fallback(
    messages: Any,
    *,
    builder: Callable[..., Any],
    stage: str,
    module: str | None = None,
    model: str | None = None,
    temperature: float = 0.1,
    per_attempt_timeout: float | None = None,
    builder_timeout: float | None = None,
    total_budget: float | None = None,
    bind_json: tuple[str, dict] | None = None,
) -> Any:
    """在候选池内依次尝试非流式调用，返回首个成功的响应。

    候选顺序：配置目标 → 注册表其余文本模型；每个候选最多尝试
    `llm_fallback_attempts_per_model` 次（默认 2 = 首次 + 重试 1 次），
    遇到确定性错误（4xx）不再重试该候选，直接换下一个。
    预算耗尽或候选用尽时抛 `ModelUnavailableError`。
    """
    candidates, attempts_per_model = _plan(module=module, model=model)
    budget = _budget(total_budget)
    deadline = None if budget is None else time.monotonic() + budget
    errors: list[str] = []
    attempts = 0
    for index, candidate in enumerate(candidates):
        last_exc: BaseException | None = None
        for attempt in range(attempts_per_model):
            if not _can_attempt(deadline):
                break
            remaining = _remaining(deadline)
            timeout = _resolve_attempt_timeout(per_attempt_timeout, remaining)
            attempts += 1
            try:
                llm = _build_llm(
                    candidate, builder=builder, module=module, model=model,
                    temperature=temperature, builder_timeout=builder_timeout, bind_json=bind_json,
                )
                if timeout is None:
                    return await llm.ainvoke(messages)
                return await asyncio.wait_for(llm.ainvoke(messages), timeout=timeout)
            except Exception as exc:
                last_exc = exc
                errors.append(f"{candidate.spec}@{candidate.base_url} attempt {attempt + 1}: {_short(exc)}")
                logger.warning(
                    "model fallback: attempt failed | stage=%s | model=%s | endpoint=%s | attempt=%d/%d "
                    "| timeout=%s | error=%s",
                    stage, candidate.spec, candidate.base_url, attempt + 1, attempts_per_model,
                    "unlimited" if timeout is None else f"{timeout:.1f}s", _short(exc),
                )
                if not _retryable(exc):
                    logger.warning(
                        "model fallback: non-retryable error, skipping retry | model=%s | error=%s",
                        candidate.spec, _short(exc),
                    )
                    break
        if last_exc is None:
            break
        mark_model_unavailable(candidate.base_url, candidate.spec, stage=stage, error=_short(last_exc))
        if _should_propagate_exception(candidates, attempts_per_model):
            raise last_exc
        if index + 1 < len(candidates) and _can_attempt(deadline):
            logger.warning(
                "model fallback: degrading to another model | stage=%s | from=%s | to=%s | attempts=%d",
                stage, candidate.spec, candidates[index + 1].spec, attempts,
            )
    if not _can_attempt(deadline):
        logger.warning(
            "model fallback: budget exhausted | stage=%s | budget=%.1fs | attempts=%d | candidates=%d",
            stage, budget or 0.0, attempts, len(candidates),
        )
        raise ModelUnavailableError(stage=stage, attempts=attempts, errors=errors, reason=REASON_BUDGET_EXHAUSTED)
    raise ModelUnavailableError(stage=stage, attempts=attempts, errors=errors)


async def astream_with_fallback(
    messages: Any,
    *,
    builder: Callable[..., Any],
    stage: str,
    module: str | None = None,
    model: str | None = None,
    temperature: float = 0.1,
    builder_timeout: float | None = None,
    first_chunk_timeout: float | None = None,
    total_budget: float | None = None,
) -> AsyncIterator[Any]:
    """流式调用：**只在首块到达之前**允许换候选。

    首块一到即锁定该候选，其后所有块直通；中途断流按"截断"原样抛出，不再换候选——
    后半段重试必然重发已推送给用户的内容（答案会重复），而且长答案的"不限时"语义
    必须保留给正文主体（只对首块设界，防端点挂起把请求拖死）。

    候选耗尽且一个字都没产出时抛 `ModelUnavailableError`（调用方据此输出固定文案）。
    """
    candidates, attempts_per_model = _plan(module=module, model=model)
    budget = _budget(total_budget)
    deadline = None if budget is None else time.monotonic() + budget
    errors: list[str] = []
    attempts = 0
    for index, candidate in enumerate(candidates):
        last_exc: BaseException | None = None
        for attempt in range(attempts_per_model):
            if not _can_attempt(deadline):
                break
            remaining = _remaining(deadline)
            open_timeout = _resolve_attempt_timeout(first_chunk_timeout, remaining)
            attempts += 1
            stream: Any = None
            try:
                llm = _build_llm(
                    candidate, builder=builder, module=module, model=model,
                    temperature=temperature, builder_timeout=builder_timeout, bind_json=None,
                )
                stream = llm.astream(messages)
                if open_timeout is None:
                    first = await anext(stream)
                else:
                    first = await asyncio.wait_for(anext(stream), timeout=open_timeout)
            except StopAsyncIteration:
                logger.warning("model fallback: empty stream | stage=%s | model=%s", stage, candidate.spec)
                return
            except Exception as exc:
                last_exc = exc
                errors.append(f"{candidate.spec}@{candidate.base_url} attempt {attempt + 1}: {_short(exc)}")
                logger.warning(
                    "model fallback: stream open failed | stage=%s | model=%s | endpoint=%s | attempt=%d/%d "
                    "| timeout=%s | error=%s",
                    stage, candidate.spec, candidate.base_url, attempt + 1, attempts_per_model,
                    "unlimited" if open_timeout is None else f"{open_timeout:.1f}s", _short(exc),
                )
                if stream is not None:
                    await _aclose_quietly(stream)
                if not _retryable(exc):
                    break
                continue
            yield first
            async for chunk in stream:
                yield chunk
            return
        if last_exc is None:
            break
        mark_model_unavailable(candidate.base_url, candidate.spec, stage=stage, error=_short(last_exc))
        if _should_propagate_exception(candidates, attempts_per_model):
            raise last_exc
        if index + 1 < len(candidates) and _can_attempt(deadline):
            logger.warning(
                "model fallback: degrading to another model | stage=%s | from=%s | to=%s | attempts=%d",
                stage, candidate.spec, candidates[index + 1].spec, attempts,
            )
    if not _can_attempt(deadline):
        logger.warning(
            "model fallback: budget exhausted | stage=%s | budget=%.1fs | attempts=%d | candidates=%d",
            stage, budget or 0.0, attempts, len(candidates),
        )
        raise ModelUnavailableError(stage=stage, attempts=attempts, errors=errors, reason=REASON_BUDGET_EXHAUSTED)
    raise ModelUnavailableError(stage=stage, attempts=attempts, errors=errors)


async def _aclose_quietly(stream: Any) -> None:
    """关闭被放弃的流；关闭本身失败不影响降级流程（连接会由 SDK 回收）。"""
    aclose = getattr(stream, "aclose", None)
    if aclose is None:
        return
    try:
        await aclose()
    except Exception:
        logger.debug("model fallback: stream close failed (ignored)", exc_info=True)


__all__ = [
    "MODEL_UNAVAILABLE_MESSAGE",
    "ModelCandidate",
    "ModelUnavailableError",
    "ainvoke_with_fallback",
    "astream_with_fallback",
    "build_candidates",
    "init_unavailable_models_runtime",
    "is_model_unavailable",
    "mark_model_unavailable",
    "registry_llm_candidates",
    "reset_unavailable_models_runtime",
    "unavailable_models",
]
