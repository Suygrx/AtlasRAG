"""complete knowledge metadata tables

Revision ID: 20260817_0002
Revises: 20260810_0001
Create Date: 2026-08-17
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

from app.models.knowledge import (
    Dictionary,
    DocumentPage,
    DocumentTable,
    EvaluationDataset,
    EvaluationDatasetItem,
    EvaluationRun,
    EvaluationRunItem,
    HeadingSchema,
    KnowledgeGraphEntity,
    KnowledgeGraphEntityMention,
    KnowledgeGraphEvidence,
    KnowledgeGraphTriple,
    KnowledgeGraphTripleMention,
    KnowledgeImage,
    MarkdownOutput,
    OperationLog,
    QaMessage,
    QaSession,
)

revision: str = "20260817_0002"
down_revision: str | None = "20260810_0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


DOCUMENT_COLUMNS = [
    sa.Column("document_version", sa.Integer(), server_default=sa.text("1"), nullable=False, comment="文档元数据版本，解析重跑时递增"),
    sa.Column("subtitle", sa.String(length=512), nullable=True),
    sa.Column("publication_date", sa.Date(), nullable=True, comment="公开发表日期，用于排序与时间过滤"),
    sa.Column("audience_hint", postgresql.JSONB(), nullable=True, comment="建议受众，仅作提示，不作为权限边界"),
    sa.Column("date_range_covered", sa.String(length=255), nullable=True, comment="文献覆盖年代范围，高风险字段需人工确认"),
    sa.Column("geo_scope", postgresql.JSONB(), nullable=True),
    sa.Column("related_document_ids", postgresql.JSONB(), nullable=True),
    sa.Column("uploader_id", sa.String(length=64), nullable=True),
    sa.Column("ocr_engine", sa.String(length=64), nullable=True, comment="实际使用的 OCR 引擎，用于处理结果审计"),
    sa.Column("parse_engine", sa.String(length=64), nullable=True, comment="实际使用的解析引擎，用于处理结果审计"),
    sa.Column("contains_table", sa.Boolean(), server_default=sa.text("false"), nullable=False),
    sa.Column("contains_image", sa.Boolean(), server_default=sa.text("false"), nullable=False),
    sa.Column("table_count", sa.Integer(), server_default=sa.text("0"), nullable=False),
    sa.Column("image_count", sa.Integer(), server_default=sa.text("0"), nullable=False),
    sa.Column("heading_schema_path", sa.String(length=1024), nullable=True),
    sa.Column("raw_markdown_path", sa.String(length=1024), nullable=True),
    sa.Column("fixed_markdown_path", sa.String(length=1024), nullable=True),
    sa.Column("qc_report_path", sa.String(length=1024), nullable=True),
    sa.Column("copyright", sa.Text(), nullable=True, comment="展示与传播合规说明，必须人工确认"),
]

CHUNK_COLUMNS = [
    sa.Column("content_length", sa.Integer(), nullable=True, comment="字符长度，用于配额与分块质量统计"),
    sa.Column("token_count", sa.Integer(), nullable=True, comment="模型 token 数，由分块或 embedding 阶段回填"),
    sa.Column("start_char_pos", sa.Integer(), nullable=True),
    sa.Column("end_char_pos", sa.Integer(), nullable=True),
    sa.Column("source_position", postgresql.JSONB(), nullable=True, comment="原始 Markdown 行列定位，用于原文回溯"),
    sa.Column("source_text_hash", sa.String(length=128), nullable=True),
    sa.Column("doc_type", sa.String(length=64), nullable=True),
    sa.Column("difficulty", sa.String(length=32), nullable=True),
    sa.Column("summary", sa.Text(), nullable=True),
    sa.Column("related_table_ids", postgresql.JSONB(), nullable=True),
    sa.Column("related_image_ids", postgresql.JSONB(), nullable=True),
    sa.Column("graph_structure_indexed", sa.Boolean(), server_default=sa.text("false"), nullable=False),
    sa.Column("graph_indexed", sa.Boolean(), server_default=sa.text("false"), nullable=False),
    sa.Column("ent_ids", postgresql.JSONB(), nullable=True),
    sa.Column("tags", postgresql.JSONB(), nullable=True),
]

NEW_TABLES = [
    DocumentPage.__table__,
    HeadingSchema.__table__,
    MarkdownOutput.__table__,
    DocumentTable.__table__,
    KnowledgeImage.__table__,
    KnowledgeGraphEntity.__table__,
    KnowledgeGraphEntityMention.__table__,
    KnowledgeGraphTriple.__table__,
    KnowledgeGraphTripleMention.__table__,
    KnowledgeGraphEvidence.__table__,
    EvaluationDataset.__table__,
    EvaluationDatasetItem.__table__,
    EvaluationRun.__table__,
    EvaluationRunItem.__table__,
    Dictionary.__table__,
    QaSession.__table__,
    QaMessage.__table__,
    OperationLog.__table__,
]


def _existing_columns(table_name: str) -> set[str]:
    inspector = sa.inspect(op.get_bind())
    return {column["name"] for column in inspector.get_columns(table_name)}


def _add_missing_columns(table_name: str, columns: list[sa.Column]) -> None:
    existing = _existing_columns(table_name)
    for column in columns:
        if column.name not in existing:
            op.add_column(table_name, column.copy())


def _drop_existing_columns(table_name: str, columns: list[sa.Column]) -> None:
    existing = _existing_columns(table_name)
    for column in reversed(columns):
        if column.name in existing:
            op.drop_column(table_name, column.name)


def upgrade() -> None:
    """补齐知识库元数据表和增量字段。

    0001 迁移通过 ORM 元数据建表；全新库执行到本版本时，documents/chunks
    可能已包含目标字段，因此先检查再追加。新增非空字段均带安全默认值，
    避免 ACCESS EXCLUSIVE 锁长时间等待历史行回填。
    """
    _add_missing_columns("documents", DOCUMENT_COLUMNS)
    _add_missing_columns("knowledge_chunks", CHUNK_COLUMNS)
    bind = op.get_bind()
    for table in NEW_TABLES:
        table.create(bind=bind, checkfirst=True)


def downgrade() -> None:
    """删除本版本新增表和字段。

    该回滚会丢弃页面、图谱、评估、问答与审计数据，且无法恢复；只用于
    开发环境或明确确认可丢失派生/业务记录的发布回退。
    """
    bind = op.get_bind()
    for table in reversed(NEW_TABLES):
        table.drop(bind=bind, checkfirst=True)
    _drop_existing_columns("knowledge_chunks", CHUNK_COLUMNS)
    _drop_existing_columns("documents", DOCUMENT_COLUMNS)
