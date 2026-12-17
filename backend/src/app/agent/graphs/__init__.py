"""LangGraph 版工作流子包。

每个子模块实现一种复杂工作流，对外契约与 `app.agent.workflows` 中的 async 生成器
**逐项对齐**（事件形状 + WorkflowState 写回），因此 chain 的调度分支可以按开关
替换执行器，而 SSE 契约与前端渲染不受影响。

为避免导入顺序耦合，本包不在 `__init__` 中预导入子模块——请显式导入，例如：

    from app.agent.graphs.aggregate import run_aggregate_graph
"""
