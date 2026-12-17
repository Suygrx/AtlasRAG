"""阶段/工具事件的中文标签（单一事实源）。

背景（docs/多轮对话与需求升级失效审计-20260913.md §3.2 / P2-C2）：
`tool_start`/`tool_end` 事件的 `tool` 字段是英文阶段名（如 `light_gate`），
此前中文标签硬编码在前端 `ChatPage.tsx` 的 `toolLabels`——每新增一个阶段，
前端漏配就原样吐一次英文。改为后端在 SSE 序列化点统一下发 `label` 字段，
前端只做兜底回退（历史消息里没有 label 时仍可用旧表）。

注意：本表与前端 `toolLabels` 保持同值；新增阶段时**只改这里**。
"""

from __future__ import annotations

STAGE_LABELS: dict[str, str] = {

    "intent_gate": "问题检索路由",
    "planner": "问题分类路由",
    "classification": "问题分类路由",
    "workflow": "复杂工作流",
    "query_rewrite": "查询改写",
    "quality_gate": "质量门控",
    "light_gate": "相关性轻门控",
    "agenda_advance": "推进检索组",
    "evidence_export": "导出证据",
    "final_answer": "生成回答",
    "sub_query_plan": "子问题分解",
    "sub_query": "子问题取证",
    "evidence_aggregate": "证据聚合",
    "evidence_pool": "证据池",

    "reflection": "答案复核",

    "list_kbs": "列出知识库",
    "search_documents": "检索文献",
    "open_document": "翻阅原文",
    "find_in_document": "精确定位",
    "search_files": "搜索文件",
    "graph_query": "查询图谱",
    "image_search": "搜索图片",
}
