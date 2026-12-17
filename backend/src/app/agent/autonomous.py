"""非检索分支：元对话自主 function-calling 小循环（autonomous 分支）。

职责：接管 L0 门控判"无需检索"的问题（问候/身份/资料范围/会话记忆/越界闲聊），
让模型自主决定调不调工具、调哪个、还是直接回答——不再硬绑 list_kbs 或静态 FAQ。

设计要点（docs/agent-intent-gate-plan.md 修订三 4.3）：
1. 工具面最小集：list_kbs（必备）+ search_documents（初期即挂载，对称容错用——
   承接问被误判 no 时模型可自救检索）。检索绕过分类器/workflow/预算/证据池，
   由三重兜底约束：≤3 轮硬上限、收尾登记 known_ids 且引用强制生效、
   search_documents 服务端 visible_kb_ids 权限过滤。
2. 收尾两档：未取证且答案为纯静态元话术 → fast（前缀拼接，零额外合成调用）；
   已取证或依赖上下文 → synthesis（交回 chain 的 `_stream_synthesis` 统一合成）。
3. 手写 ≤3 轮循环（不用 create_react_agent）：与主循环的手写工具分发惯例一致，
   便于精确控轮次、超时与事件流形状。
4. 异常隔离：分支内部吞掉所有异常，最坏返回空答案（chain 退化为直接合成路径）。

依赖方向：与 workflows 相同——顶层 `import chain as chain_mod` 并以属性访问
工具执行与消毒函数（运行期查找，测试 monkeypatch 才生效）；chain 在函数内
延迟 import 本模块，避免模块级循环依赖。
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncGenerator
from typing import Any

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from pydantic import BaseModel, Field


from app.agent import chain as chain_mod
from app.agent.llm import (
    MODULE_AUTONOMOUS,
    TIER_SMALL,
    get_langchain_llm,
    resolve_tier_model,
)
from app.agent.text_utils import format_history_text
from app.agent.tools import get_agent_tools
from app.core.config import get_settings
from app.prompts import AUTONOMOUS_META
from app.prompts.fencing import new_nonce, wrap_data_block
from app.prompts.registry import PROMPT_REGISTRY

logger = logging.getLogger(__name__)

MAX_AUTONOMOUS_ROUNDS = 3
AUTONOMOUS_TOOL_NAMES: tuple[str, ...] = ("list_kbs", "search_documents")
_TOOL_OUTPUT_CLIP = 2000


class AutonomousResult(BaseModel):
    """分支产出：答案文本 + 是否取证 + 证据/引用/可信 ID（供 chain 收尾衔接）。"""

    answer_text: str = ""
    used_retrieval: bool = False
    evidence: list[str] = Field(default_factory=list)
    citations: list[dict] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    steps: list[dict] = Field(default_factory=list)
    finish_path: str = "fast"
    rounds_used: int = 0

    def payload(self) -> dict[str, Any]:
        return {
            "answer_text": self.answer_text,
            "used_retrieval": self.used_retrieval,
            "evidence": list(self.evidence),
            "citations": list(self.citations),
            "evidence_ids": list(self.evidence_ids),
            "steps": list(self.steps),
            "finish_path": self.finish_path,
            "rounds_used": self.rounds_used,
        }


def _build_autonomous_llm():
    model = resolve_tier_model(TIER_SMALL)
    return (
        get_langchain_llm(temperature=0.0, model=model, module=MODULE_AUTONOMOUS)
        if model
        else get_langchain_llm(temperature=0.0, module=MODULE_AUTONOMOUS)
    )


def _pick_autonomous_tools(context: Any) -> dict[str, Any]:
    """只保留 list_kbs 与 search_documents；任一缺失不影响另一个（工具面允许退化）。"""
    available = get_agent_tools(context)
    return {
        tool.name: tool
        for tool in available
        if tool.name in AUTONOMOUS_TOOL_NAMES
    }


async def run_non_retrieval_branch(
    *,
    clauses: list[str],
    message: str,
    context: Any,
    chat_history: list[dict] | None,
    resolved_question: str | None = None,
    memories: list[str] | None = None,
) -> AsyncGenerator[dict[str, Any], None]:
    """元对话自主分支：模型自主决定调工具或直接回答。

    事件流：tool_start / tool_end（形状与主链路一致，收集后统一 yield）→
    autonomous_result（最终结果负载）。异常隔离：内部吞掉所有异常；即使超时/
    模型失败也保证产出 autonomous_result，chain 侧据 answer_text 是否为空退化。

    **语境注入（2026-09-20 修复）**：`clauses` 是门控从原句切出的片段，按铺满校验
    它们必然逐字取自原句，因此**可能不含主语、含裸指代**（"你怎么看它的用途"）。
    历史 `message` 参数只用于兜底、不进提示词，导致模型只能在零主语语境下猜测指代
    （实测把"它"绑成了系统提示里最显著的另一实体）。现在把 `message`（原句，无损）
    与 `resolved_question`（跨轮消解参考）作为语境资料块注入提示词，并要求模型
    **只回答待答子句**。

    **长期记忆贯通（2026-10-10 修复）**：此前分支只看 `chat_history`——新会话里
    "我是谁"这类身份类问题在空历史上作答，恒定输出"不知道"，且 fast 收尾不经过
    合成器，长期记忆从未进入该路径。现在把 `memories` 作为资料块注入提示词，
    与主链路合成器同源同格式（gateway.retrieve 的格式化行）。
    """
    clauses_text = "\n".join(f"- {clause}" for clause in clauses) or message
    result = AutonomousResult()
    events: list[dict[str, Any]] = []
    evidence_ids: set[str] = set()
    started = time.monotonic()
    deadline = started + float(get_settings().autonomous_timeout_seconds)
    try:
        tools = _pick_autonomous_tools(context)
        nonce = new_nonce()
        resolved_text = (resolved_question or "").strip() or "（与完整问题相同）"
        memories_text = "\n".join(f"- {item}" for item in (memories or []) if item)
        system_content = PROMPT_REGISTRY.render(
            AUTONOMOUS_META.name,
            question=wrap_data_block("question", message, nonce),
            resolved_question=wrap_data_block("resolved_question", resolved_text, nonce),



            history=wrap_data_block("history", format_history_text(chat_history, limit=40) or "（无）", nonce),
            user_memories=wrap_data_block("user_memories", memories_text or "（无）", nonce),
            clauses=wrap_data_block("clauses", clauses_text, nonce),
        )
        messages: list[Any] = [SystemMessage(content=system_content)]
        messages.append(HumanMessage(content=clauses_text))
        llm = _build_autonomous_llm()
        tool_names_available = [name for name in AUTONOMOUS_TOOL_NAMES if name in tools]
        bound = llm.bind_tools([tools[name] for name in tool_names_available]) if tool_names_available else llm
        for round_no in range(1, MAX_AUTONOMOUS_ROUNDS + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.info("autonomous branch deadline exceeded at round %s", round_no)
                break
            response = await asyncio.wait_for(
                bound.ainvoke(messages),
                timeout=remaining,
            )
            result.rounds_used = round_no
            tool_calls = list(getattr(response, "tool_calls", None) or [])
            if not tool_calls:
                result.answer_text = str(response.content or "").strip()
                break
            messages.append(response)
            for call in tool_calls:
                name = str(call.get("name") or "")
                args = dict(call.get("args") or {})
                call_id = str(call.get("id") or f"call_{round_no}_{name}")
                if name not in tools:
                    messages.append(ToolMessage(
                        content=f"工具 {name} 不可用；只能使用 list_kbs 或 search_documents。",
                        tool_call_id=call_id,
                    ))
                    continue
                events.append({"type": "tool_start", "tool": name, "input": args})
                tool_started = time.monotonic()
                try:
                    if name == "search_documents":
                        fallback_query = clauses_text if len(clauses_text) <= 200 else message
                        tool_input = chain_mod._sanitize_tool_input(name, args, fallback_query)
                        outcome = await chain_mod._invoke_agent_tool(name, tools, tool_input)
                        output, payload = outcome["output"], outcome["payload"]
                        result.used_retrieval = True
                        chain_mod._collect_payload_ids(payload, evidence_ids)
                        if isinstance(payload.get("citations"), list):
                            result.citations.extend(payload["citations"])
                        result.evidence.append(
                            f"[{name} {json.dumps(tool_input, ensure_ascii=False, default=str)}]\n{output}"
                        )
                    else:
                        tool_input = {}
                        output = str(await tools[name].ainvoke({}))
                        payload = chain_mod._extract_json_object(output) or {}
                    duration_ms = int((time.monotonic() - tool_started) * 1000)
                    hit_count = chain_mod._hit_count_from_payload(payload)
                    result.steps.append({
                        "tool": name,
                        "input": tool_input,
                        "duration_ms": duration_ms,
                        "hit_count": hit_count,
                        "summary": str(output)[:2000],
                    })
                    events.append(
                        {
                            "type": "tool_end",
                            "tool": name,
                            "input": tool_input,
                            "duration_ms": duration_ms,
                            "hit_count": hit_count,
                            "summary": str(output)[:300],
                            "result": chain_mod._tool_result_summary(name, payload),
                        }
                    )
                    messages.append(ToolMessage(
                        content=str(output)[:_TOOL_OUTPUT_CLIP],
                        tool_call_id=call_id,
                    ))
                except Exception as exc:
                    logger.warning("autonomous tool %s failed: %s", name, exc)
                    messages.append(ToolMessage(
                        content=f"工具调用失败：{exc}",
                        tool_call_id=call_id,
                    ))
        if not result.answer_text and result.rounds_used >= MAX_AUTONOMOUS_ROUNDS:
            remaining = deadline - time.monotonic()
            if remaining > 0:
                final_llm = _build_autonomous_llm()
                response = await asyncio.wait_for(
                    final_llm.ainvoke([
                        *messages,
                        HumanMessage(content="请基于以上信息直接回答，不要再调用任何工具。"),
                    ]),
                    timeout=remaining,
                )
                result.answer_text = str(response.content or "").strip()
    except Exception as exc:
        logger.warning("autonomous branch degraded: %s", exc)
    result.evidence_ids = sorted(evidence_ids)
    result.finish_path = "synthesis" if result.used_retrieval else "fast"
    for event in events:
        yield event
    yield {
        "type": "autonomous_result",
        "result": result.payload(),
        "duration_ms": int((time.monotonic() - started) * 1000),
    }
