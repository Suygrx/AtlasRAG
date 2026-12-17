"""LLM 请求参数注入工具：思考型模型的 thinking 开关（按端点自适应）。

两族思考型端点，契约字段不同：

1. DeepSeek V4 系（2026-09-12 切换 DeepSeek API 实测）：**默认开启思考**——
   不传 thinking 参数时回复先产出 reasoning_content，流式场景下 300 token 的
   max_tokens 会被思考全部耗尽、正文为空。注入 ``thinking: {"type": "disabled"}``。
2. 本地 vLLM Qwen3-32B（2026-10-26 上线）：Qwen3 默认开思考，输出先带
   ``<think>...</think>``，agent 链路的 JSON 契约（门控/分类/抽取）会被思考
   文本污染。vLLM OpenAI 兼容接口的关闭方式是请求体顶层传
   ``chat_template_kwargs: {"enable_thinking": false}``（受部署开关
   llm_qwen3_thinking_enabled 控制，默认关）。

其余端点（本地 Ollama 等）不认识上述字段，为保持行为逐字不变，返回 None
由调用方跳过注入。
"""

from __future__ import annotations

from typing import Any

from app.core.config import get_settings


def _is_deepseek_endpoint(base_url: str | None) -> bool:
    return bool(base_url) and "deepseek" in str(base_url).lower()


def _is_vllm_qwen3_endpoint(base_url: str | None) -> bool:
    """与 Settings.llm_vllm_base_url 精确比对（去尾斜杠小写），不靠命名猜测。

    覆盖激活时 base_url 来自"对话管理"配置的注册表条目，其值即该设置项。
    """
    normalized = str(base_url or "").rstrip("/").lower()
    if not normalized:
        return False
    return normalized == str(get_settings().llm_vllm_base_url).rstrip("/").lower()


def thinking_payload(
    base_url: str | None = None,
    enabled: bool | None = None,
) -> dict[str, Any] | None:
    """返回思考开关字段字典；非思考型端点返回 None（调用方不注入，行为不变）。

    用法（请求体构造处）::

        field = thinking_payload(self.base_url)
        if field:
            request.update(field)
    """
    settings = get_settings()
    url = base_url if base_url is not None else settings.llm_base_url
    if _is_deepseek_endpoint(url):
        use_thinking = (
            settings.llm_thinking_enabled if enabled is None else enabled
        )
        return {"thinking": {"type": "enabled" if use_thinking else "disabled"}}
    if _is_vllm_qwen3_endpoint(url):
        use_thinking = (
            settings.llm_qwen3_thinking_enabled if enabled is None else enabled
        )
        return {"chat_template_kwargs": {"enable_thinking": use_thinking}}
    return None
