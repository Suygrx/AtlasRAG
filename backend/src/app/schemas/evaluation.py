"""评估模块 Pydantic Schema。"""

from typing import Any

from pydantic import BaseModel, Field


class EvaluationDatasetCreate(BaseModel):
    """创建评估数据集请求。"""

    kb_id: str = Field(min_length=1, max_length=80)
    name: str = Field(min_length=1, max_length=255)
    description: str | None = Field(default=None, max_length=2000)


class EvaluationDatasetUpdate(BaseModel):
    """更新评估数据集请求。"""

    name: str | None = Field(default=None, min_length=1, max_length=255)
    description: str | None = Field(default=None, max_length=2000)


class BenchmarkGenerateRequest(BaseModel):
    """ragas TestsetGenerator 自动出题请求。"""


    testset_size: int = Field(default=10, ge=5, le=50)


    max_chunks: int = Field(default=60, ge=10, le=300)

    num_personas: int = Field(default=3, ge=1, le=10)


class EvaluationRunCreate(BaseModel):
    """创建检索/问答评估运行请求。"""

    name: str = Field(min_length=1, max_length=255)
    dataset_id: str = Field(min_length=1, max_length=80)
    retrieval_config: dict[str, Any] = Field(default_factory=dict)
