"""兼容别名：图谱持久化实现已迁入仓储层。

阶段二仓储抽离（docs/repository-extraction-phase2.md）：`GraphPersistenceService`
整体迁至 `app.repositories.graph_persistence.GraphPersistenceRepository`。
本模块仅保留旧导入路径（含既有测试引用），不再承载实现。
"""

from app.repositories.graph_persistence import GraphPersistenceRepository


GraphPersistenceService = GraphPersistenceRepository

__all__ = ["GraphPersistenceRepository", "GraphPersistenceService"]
