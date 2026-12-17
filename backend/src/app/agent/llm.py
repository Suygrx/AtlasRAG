"""LLM 配置 - LangChain agent 使用的模型实例。"""

from contextvars import ContextVar

from langchain_core.runnables import Runnable
from langchain_openai import (
    ChatOpenAI,
)

from app.core.config import get_settings
from app.core.llm_thinking import (
    thinking_payload,
)

settings = get_settings()


TIER_SMALL = "small"
TIER_LARGE = "large"



_NO_TIMEOUT_SENTINEL: float = 24 * 3600





_chat_model_override: ContextVar[dict | None] = ContextVar("chat_model_override", default=None)





MODULE_INTENT_GATE = "intent_gate"
MODULE_CLASSIFIER = "classifier"
MODULE_FINAL_ANSWER = "final_answer"
MODULE_REFLECTION = "reflection"
MODULE_QUERY_REWRITE = "query_rewrite"
MODULE_CONTEXT_RESOLVE = "context_resolve"
MODULE_QUALITY_GATE = "quality_gate"
MODULE_LIGHT_GATE = "light_gate"
MODULE_AUTONOMOUS = "autonomous"
MODULE_PLANNER = "planner"
MODULE_MEMORY = "memory"
MODULE_HISTORY_REQUIREMENTS = "history_requirements"
MODULE_MODEL_NAMES: dict[str, str] = {
    MODULE_INTENT_GATE: "检索分类模型",
    MODULE_CLASSIFIER: "问题分类模型",
    MODULE_FINAL_ANSWER: "输出模型",
    MODULE_REFLECTION: "答案复审模型",
    MODULE_QUERY_REWRITE: "检索改写模型",
    MODULE_CONTEXT_RESOLVE: "指代补全模型",
    MODULE_QUALITY_GATE: "质量门控模型",
    MODULE_LIGHT_GATE: "相关性轻门控模型",
    MODULE_AUTONOMOUS: "元对话分支模型",
    MODULE_PLANNER: "规划与抽取模型",
    MODULE_MEMORY: "记忆与摘要模型",
    MODULE_HISTORY_REQUIREMENTS: "用户要求抽取模型",
}

_module_models: ContextVar[dict[str, dict] | None] = ContextVar("module_models", default=None)


def set_module_models_runtime(configs: dict[str, dict]) -> object:
    """在当前请求上下文内启用按模块的模型覆盖（未配置的模块不在 configs 中）。"""
    return _module_models.set(configs)


def reset_module_models_runtime(token: object) -> None:
    """请求结束后恢复模块级模型覆盖（配合 set_module_models_runtime 的返回值）。"""
    _module_models.reset(token)


def set_chat_model_runtime(config: dict) -> object:
    """在当前请求上下文内启用管理员配置的对话模型。"""
    return _chat_model_override.set(config)


def reset_chat_model_runtime(token: object) -> None:
    """请求结束后恢复对话模型覆盖（配合 set_chat_model_runtime 的返回值）。"""
    _chat_model_override.reset(token)


def resolve_tier_model(tier: str = TIER_SMALL) -> str | None:
    """把模型层级解析成具体模型名；返回 None 表示"未配置分级"。

    降级链：large → small → llm_model（单模型）。返回 None 时调用方应走
    不带 model 参数的默认构造，保持与改造前完全一致的单模型行为。
    """
    if tier == TIER_LARGE:
        return settings.llm_model_large or settings.llm_model_small or None
    return settings.llm_model_small or None


def _construct_chat_llm(
    model_name: str,
    base_url: str,
    api_key: str | None,
    *,
    temperature: float,
    timeout: float | None,
    streaming: bool = True,
) -> ChatOpenAI:
    """构造逻辑的唯一实现（2026-09-21 抽出，供模型降级候选复用）。

    抽出的原因：降级需要按"候选模型 + 其所属端点"构造实例，而 get_langchain_llm
    的入参语义是"由覆盖链决定用哪个模型"——降级恰恰要绕过覆盖链。两处若各写一份
    构造逻辑，max_tokens / thinking / 超时哨兵这些端点相关细节必然漂移。
    """
    thinking = thinking_payload(base_url)
    resolved_timeout = timeout if timeout is not None else settings.llm_timeout_seconds
    if resolved_timeout <= 0:
        resolved_timeout = _NO_TIMEOUT_SENTINEL



    max_tokens = settings.llm_deepseek_max_tokens if "deepseek" in base_url.lower() else None
    return ChatOpenAI(
        model=model_name,
        openai_api_base=base_url,
        openai_api_key=api_key or settings.llm_api_key,
        temperature=temperature,
        streaming=streaming,
        timeout=resolved_timeout,
        max_tokens=max_tokens,


        extra_body=thinking,
    )


def get_langchain_llm_unbound(
    spec: str,
    base_url: str,
    api_key: str | None = None,
    *,
    temperature: float = 0.1,
    timeout: float | None = None,
    streaming: bool = True,
) -> ChatOpenAI:
    """按显式规格构造，**不经过**模块/对话覆盖链。

    降级场景专用：候选模型是"项目里另一个可用的文本模型"，它不属于当前
    模块覆盖或对话覆盖所指的模型，因此必须绕过覆盖链直接构造。
    """
    return _construct_chat_llm(
        spec, base_url, api_key,
        temperature=temperature, timeout=timeout, streaming=streaming,
    )


def resolve_target_descriptor(
    model: str | None = None,
    module: str | None = None,
) -> tuple[str, str, str | None, str]:
    """与 `get_langchain_llm` **同一套**优先级解析，只解析、不构造。

    返回 `(spec, base_url, api_key, source)`，source ∈ module / chat / default。
    两个用途：① 降级日志说明"本来该用哪个模型"；② 把"配置的目标"置于候选池首位。
    与 get_langchain_llm 共用同一实现，杜绝"构造的是 A、日志说的是 B"的漂移。
    """
    module_cfgs = _module_models.get()
    module_override = module_cfgs.get(module) if (module and module_cfgs) else None
    override = module_override or _chat_model_override.get()
    if override:
        return (
            str(override.get("spec") or settings.llm_model),
            str(override.get("base_url") or settings.llm_base_url),
            override.get("api_key") or settings.llm_api_key,
            "module" if module_override else "chat",
        )
    return (
        str(model or settings.llm_model),
        str(settings.llm_base_url),
        settings.llm_api_key,
        "default",
    )


def get_langchain_llm(
    temperature: float = 0.1,
    timeout: float | None = None,
    model: str | None = None,
    module: str | None = None,
) -> ChatOpenAI:
    """获取 LangChain agent 使用的 LLM 实例。

    timeout 默认取 settings.llm_timeout_seconds；传 None 表示使用该配置值；
    传 0（或负数）表示**不限时**（最终合成阶段专用）——OpenAI SDK 在 request_timeout=None
    时会退回 600 秒默认，因此用 24 小时大值等效绕开。
    不设置超时（None/0）时 OpenAI 客户端默认 600 秒，慢速端点会让链路无限等待。

    模型选择优先级（2026-09-14 起支持按模块指定，解析实现见 resolve_target_descriptor）：
    1. 模块级覆盖（管理员对检索分类/问题分类/输出单独指定的模型）；
    2. 请求级对话模型覆盖（管理员选定的"对话模型"，全链路统一）；
    3. 部署级 small/large 分级（调用方经 resolve_tier_model 传 model 参数）；
    4. 全局默认 llm_model（单模型行为，与改造前逐字一致）。

    排查"分级/覆盖为何不生效"时，按此优先级逐层确认。
    """
    model_name, base_url, api_key, _source = resolve_target_descriptor(model, module)
    return _construct_chat_llm(
        model_name, base_url, api_key,
        temperature=temperature, timeout=timeout, streaming=True,
    )


def _llm_endpoint(llm: ChatOpenAI) -> str:
    """返回 LLM 实例的端点地址；读不到属性时回退全局配置。"""
    return str(getattr(llm, "openai_api_base", "") or settings.llm_base_url)


def bind_structured_json(llm: ChatOpenAI, *, schema_name: str, schema: dict) -> Runnable:
    """给 LLM 绑定 JSON 结构化输出约束，按端点能力自适应选择 response_format。

    - DeepSeek 云端不支持 response_format=json_schema（400 invalid_request_error：
      "This response_format type is unavailable now"），降级为 json_object 模式
      （DeepSeek 要求提示词中含 "json" 字样——各门控/分类提示词模板已写明）；
    - 其余端点（本地 Ollama 等）保持 json_schema 严格约束不变，行为逐字一致。
    解析侧统一走 extract_json_object + Pydantic 归一化，两种模式对下游无差别。
    端点判定基于 LLM 实例实际指向的地址（对话模型覆盖激活时可能是本地端点），
    而非全局 llm_base_url。
    """
    if "deepseek" in _llm_endpoint(llm).lower():
        return llm.bind(response_format={"type": "json_object"})
    return llm.bind(
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "schema": schema,
                "strict": True,
            },
        }
    )
