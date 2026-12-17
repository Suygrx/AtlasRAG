"""知识库 Markdown 分块逻辑。

本模块提供可单测、无外部依赖的分块器，用于把解析后的 Markdown 规范化为稳定 chunk，
并保留标题路径、页码、原文位置与表格边界等召回所需元数据。
"""



from __future__ import annotations


import re

from collections.abc import Iterable

from dataclasses import dataclass, field

from pathlib import PurePath

from typing import Any


_TABLE_CHUNK_MAX_CHARS = 1800

_TABLE_CHUNK_HARD_MAX_CHARS = 4096





_PAGE_MARKER_RE = re.compile(r"<!--\s*page\s*:\s*(\d+)\s*-->", re.IGNORECASE)



_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")

_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")



_TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*$")



_IMAGE_RE = re.compile(r"^\s*!\[([^\]]*)\]\(([^)]+)\)\s*$")


_FOOTNOTE_RE = re.compile(r"^\s*(?:\[\^\w+\]|#{1,6}\s+注(?:释|释)?)\s*", re.IGNORECASE)


_TOC_RE = re.compile(r".{2,}(?:\.|…){2,}\s*\d+\s*$")



_ARCHAEOLOGICAL_IDENTIFIER_RE = re.compile(r"\b(?:ZK-\d+|\d{4}[ⅤV][A-Z]?\d+|[A-Z]{1,4}\d{2,})\b", re.IGNORECASE)



_QA_NUMBERED_RE = re.compile(r"^\s*(?P<number>\d{1,4})\s*[:.、．]\s*(?P<question>.+?)\s*$")


_QA_LABEL_RE = re.compile(r"^\s*(?:问题|问|Q)\s*(?P<number>\d{1,4})?\s*[:：.、]\s*(?P<question>.+?)\s*$", re.IGNORECASE)


_QA_NON_QUESTION_HEADINGS = {"参考文献", "参考资料", "前言", "序言", "目录"}

_QA_ANSWER_LABEL_RE = re.compile(r"^\s*(?:答案|答|A)\s*[:：]\s*")


_QA_CHILD_TARGET_CHARS = 2400
_QA_CHILD_HARD_MAX_CHARS = 3600
_QA_PARENT_HARD_MAX_CHARS = 8192




@dataclass(frozen=True)
class ChunkingConfig:
    """分块参数。

    `max_chars` 是常规合并目标；`hard_max_chars` 是保护 embedding 输入的最终上限。
    二者分离可以让正文常规保持在目标长度内，同时给表格、编号等不可切断证据保留
    少量弹性空间。
    """


    preset_id: str = "book"

    material_type: str | None = None
    chunk_token_num: int = 512
    overlapped_percent: int = 15
    max_heading_depth: int = 6
    delimiter: str | None = None
    qa_separator: str | None = None
    max_chars: int | None = None
    hard_max_chars: int | None = None
    table_group_rows: int = 20
    strategy: str = "flat"
    enable_parent_child: bool | None = None
    display_name: str = ""
    description: str = ""
    parent_context_max_chars: int | None = None
    parent_context_hard_max_chars: int | None = None
    retrieval_context_max_chars: int | None = None
    retrieval_context_hard_max_chars: int | None = None




_CHUNKING_PRESETS: dict[str, ChunkingConfig] = {

    "general": ChunkingConfig(
        preset_id="general",
        chunk_token_num=512,
        overlapped_percent=15,
        max_heading_depth=6,
        max_chars=600,
        hard_max_chars=900,
        display_name="通用文档",
        description="适合结构相对普通、没有强章节或条目特征的资料。",
    ),
    "qa": ChunkingConfig(
        preset_id="qa",
        chunk_token_num=256,
        overlapped_percent=5,
        max_heading_depth=4,
        max_chars=256,
        hard_max_chars=512,
        delimiter="\n\n",
        display_name="问答文档",
        description="适合 FAQ、访谈记录等按问答块阅读的资料。",
    ),
    "book": ChunkingConfig(
        preset_id="book",
        chunk_token_num=512,
        overlapped_percent=15,
        max_heading_depth=6,
        max_chars=600,
        hard_max_chars=800,
        display_name="图书/报告",
        description="适合专著、专业报告等依赖章节层级的资料。",
    ),
    "laws": ChunkingConfig(
        preset_id="laws",
        chunk_token_num=768,
        overlapped_percent=12,
        max_heading_depth=6,
        max_chars=700,
        hard_max_chars=1000,
        display_name="法规条文",
        description="适合条款密集、需要保留较长条文上下文的资料。",
    ),
    "semantic": ChunkingConfig(
        preset_id="semantic",
        chunk_token_num=384,
        overlapped_percent=18,
        max_heading_depth=5,
        max_chars=500,
        hard_max_chars=700,
        display_name="学术论文",
        description="适合论文等论证密集、需要较小召回粒度的资料。",
    ),
    "separator": ChunkingConfig(
        preset_id="separator",
        chunk_token_num=640,
        overlapped_percent=8,
        max_heading_depth=4,
        max_chars=600,
        hard_max_chars=800,
        delimiter="\n\n",
        display_name="结构化条目",
        description="适合年鉴、目录、表格和清单等条目边界明确的资料。",
    ),
    "parent_child": ChunkingConfig(
        preset_id="parent_child",
        chunk_token_num=384,
        overlapped_percent=10,
        max_heading_depth=6,
        max_chars=420,
        hard_max_chars=640,
        parent_context_max_chars=1600,
        parent_context_hard_max_chars=2200,
        strategy="parent_child",
        enable_parent_child=True,
        display_name="父子分块（兼容预设）",
        description="子块用于召回与重排，命中后返回章节级父上下文，适合上下文依赖强的专著与报告。",
    ),
}



_MATERIAL_PRESET_ROUTING = {
    "archaeological_report": "book",
    "excavation_report": "book",
    "academic_paper": "semantic",
    "monograph": "book",
    "news": "general",
    "exhibition": "general",
    "book": "book",
    "literature": "general",
    "paper": "semantic",
    "report": "book",
    "yearbook": "separator",
    "image": "general",
    "table": "separator",
    "other": "general",
}



_MATERIAL_LENGTH_OVERRIDES = {
    "archaeological_report": {"max_chars": 600, "hard_max_chars": 800},
    "excavation_report": {"max_chars": 600, "hard_max_chars": 800},
    "academic_paper": {"max_chars": 500, "hard_max_chars": 700},
    "monograph": {"max_chars": 600, "hard_max_chars": 800},
    "news": {"max_chars": 500, "hard_max_chars": 700},
    "paper": {"max_chars": 500, "hard_max_chars": 700},
    "yearbook": {"max_chars": 500, "hard_max_chars": 700},
    "table": {"max_chars": 1200, "hard_max_chars": 1800},
    "image": {"max_chars": 300, "hard_max_chars": 500},
}


_MATERIAL_OVERLAP_OVERRIDES = {
    "news": 5,
    "yearbook": 0,
    "table": 0,
    "image": 0,
}


_LEGACY_PRESET_MAPPING = {
    "paper": "semantic",
    "manual": "general",
    "catalog": "separator",
    "faq": "qa",
    "image_text": "general",
}


def list_chunk_presets() -> list[dict[str, Any]]:
    """返回内置分块预设，供管理端展示与参数校验。"""


    return [
        {
            "preset_id": preset_id,
            "chunk_token_num": config.chunk_token_num,
            "overlapped_percent": config.overlapped_percent,
            "max_heading_depth": config.max_heading_depth,
            "delimiter": config.delimiter,
            "qa_separator": config.qa_separator,
            "material_type": config.material_type,
            "max_chars": config.max_chars,
            "hard_max_chars": config.hard_max_chars,
            "table_group_rows": config.table_group_rows,
            "strategy": config.strategy,


            "enable_parent_child": config.strategy == "parent_child",

            "display_name": config.display_name or preset_id,
            "description": config.description,
            "parent_context_max_chars": config.parent_context_max_chars,
            "parent_context_hard_max_chars": config.parent_context_hard_max_chars,
            "retrieval_context_max_chars": config.retrieval_context_max_chars,
            "retrieval_context_hard_max_chars": config.retrieval_context_hard_max_chars,
        }

        for preset_id, config in _CHUNKING_PRESETS.items()
    ]


def validate_chunks(
    chunks: list[MarkdownChunk],
    *,
    config: ChunkingConfig | None = None,
    markdown_length: int | None = None,
) -> dict[str, Any]:
    """入库前质量门禁，先拦截位置、页码、表格边界和长度异常。"""
    errors: list[str] = []
    warnings: list[str] = []

    previous_char_start: int | None = None


    hard_limit = config.hard_max_chars if config and config.hard_max_chars else None


    table_hard_limit = max(hard_limit or 0, _TABLE_CHUNK_HARD_MAX_CHARS)


    for index, chunk in enumerate(chunks):
        label = f"chunk[{index}]"
        if not chunk.content.strip():
            errors.append(f"{label}: content 为空")
        if not chunk.page_numbers:
            errors.append(f"{label}: 缺少页码")
        if not chunk.title_path:
            warnings.append(f"{label}: 缺少标题路径")

        if chunk.char_start is not None and chunk.char_end is not None:
            if chunk.char_end < chunk.char_start:
                errors.append(f"{label}: 原文位置倒置")

            if markdown_length is not None and not (0 <= chunk.char_start <= chunk.char_end <= markdown_length):
                errors.append(f"{label}: 原文位置越界")

            if previous_char_start is not None and chunk.char_start < previous_char_start:
                errors.append(f"{label}: 原文位置乱序")
            previous_char_start = chunk.char_start

        effective_hard_limit = table_hard_limit if chunk.chunk_type in {"table", "table_row_group"} else hard_limit
        if effective_hard_limit is not None and len(chunk.content) > effective_hard_limit:
            errors.append(f"{label}: 超过硬上限 {effective_hard_limit}")

        if config.strategy in {"parent_child", "qa_structure"}:
            if chunk.context_index is None:
                errors.append(f"{label}: 分块缺少父上下文编号")

            if not (chunk.context_content or "").strip():
                errors.append(f"{label}: 分块缺少父上下文内容")
            parent_limit = config.parent_context_hard_max_chars
            if parent_limit is not None and len(chunk.context_content or "") > parent_limit:
                errors.append(f"{label}: 父上下文超过硬上限 {parent_limit}")

        if chunk.chunk_type in {"table", "table_row_group"}:
            if chunk.table_row_start is None or chunk.table_row_end is None:
                errors.append(f"{label}: 表格 chunk 缺少数据行范围")
            elif chunk.table_row_start < 1 or chunk.table_row_end < chunk.table_row_start:
                errors.append(f"{label}: 表格数据行范围无效")
            if chunk.table_row_count is None or chunk.table_row_count < 1:
                errors.append(f"{label}: 表格 chunk 缺少总行数")


    return {
        "passed": not errors,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors[:100],
        "warnings": warnings[:100],
        "chunk_count": len(chunks),
    }

def resolve_chunking_config(
    request_params: dict[str, Any] | None = None,
    file_params: dict[str, Any] | None = None,
    kb_params: dict[str, Any] | None = None,
    material_type: str | None = None,
) -> ChunkingConfig:
    """按请求、文件、知识库、资料类型和默认值解析最终分块配置。

    请求中显式选择的 preset 优先；未显式选择时根据资料类型路由到结构化策略。
    这样专业报告默认走章节边界，论文走摘要/参考文献友好的较小块，年鉴和表格
    优先保留条目或表格边界，而不是让调用方记住每个资料类型该选哪个 preset。
    """

    layers = [
        _flatten_chunk_params(kb_params),
        _flatten_chunk_params(file_params),
        _flatten_chunk_params(request_params),
    ]
    merged: dict[str, Any] = {}

    for layer in layers:
        merged.update(layer)

    authoritative_material = _normalize_material_type(material_type)
    if authoritative_material:

        merged["material_type"] = authoritative_material
    else:



        material_values = [
            layer.get("material_type")
            for layer in reversed(layers)
            if layer.get("material_type") not in {None, ""}
        ]
        if material_values:
            merged["material_type"] = material_values[0]




    kb_layer = layers[0]
    file_layer = layers[1]
    request_layer = layers[2]

    kb_strategy = _normalize_chunk_strategy(kb_layer.get("chunk_strategy"))
    file_strategy = _normalize_chunk_strategy(file_layer.get("chunk_strategy"))
    request_strategy = _normalize_chunk_strategy(request_layer.get("chunk_strategy"))
    strategy = request_strategy or file_strategy or kb_strategy
    if strategy is None:


        strategy = (
            "parent_child"
            if kb_layer.get("chunk_preset_id") == "parent_child"
            or file_layer.get("chunk_preset_id") == "parent_child"
            else "structured"
        )

    purpose_id: str | None = None

    for layer in reversed(layers):

        candidate = layer.get("chunk_preset_id") or layer.get("preset_id")
        if not candidate:
            continue
        if candidate == "parent_child":
            continue
        if layer is kb_layer and candidate == "separator":
            continue
        purpose_id = str(candidate)
        break


    merged.pop("preset_id", None)
    merged.pop("chunk_preset_id", None)
    if purpose_id is not None:
        merged["chunk_preset_id"] = purpose_id
    elif not _has_explicit_preset(layers[1]) and not _has_explicit_preset(layers[2]):

        routed_material = _normalize_material_type(merged.get("material_type"))
        if routed_material in _MATERIAL_PRESET_ROUTING:
            merged["chunk_preset_id"] = _MATERIAL_PRESET_ROUTING[routed_material]
    merged["chunk_strategy"] = strategy
    merged["enable_parent_child"] = strategy == "parent_child"
    return get_chunking_config(merged)


def get_chunking_config(params: dict[str, Any] | None = None) -> ChunkingConfig:
    """根据已展平的分块参数生成配置，历史预设自动映射到目标契约。"""
    params = _flatten_chunk_params(params)

    if _normalize_chunk_strategy(params.get("chunk_strategy")) == "qa_structure":
        return ChunkingConfig(
            preset_id="qa_structure",
            chunk_token_num=_QA_CHILD_TARGET_CHARS,
            overlapped_percent=0,
            max_heading_depth=6,
            max_chars=_QA_CHILD_TARGET_CHARS,
            hard_max_chars=_QA_CHILD_HARD_MAX_CHARS,
            strategy="qa_structure",
            enable_parent_child=True,
            display_name="QA结构分块",
            description="按问答标题或编号识别边界；规则不足时使用 LLM 判断边界，问题和答案共享父上下文。",
            parent_context_max_chars=_QA_PARENT_HARD_MAX_CHARS,
            parent_context_hard_max_chars=_QA_PARENT_HARD_MAX_CHARS,
        )
    material_type = _normalize_material_type(params.get("material_type"))



    preset_id = str(params.get("preset_id") or params.get("chunk_preset_id") or "book")
    if not params.get("preset_id") and not params.get("chunk_preset_id"):

        preset_id = _MATERIAL_PRESET_ROUTING.get(material_type or "", preset_id)

    preset_id = _LEGACY_PRESET_MAPPING.get(preset_id, preset_id)
    if preset_id not in _CHUNKING_PRESETS:
        preset_id = "book"
    base = _CHUNKING_PRESETS[preset_id]


    length_override = _MATERIAL_LENGTH_OVERRIDES.get(material_type, {})
    overlap_override = _MATERIAL_OVERLAP_OVERRIDES.get(material_type)
    delimiter = params.get("delimiter")
    qa_separator = params.get("qa_separator")

    enable_parent_child = _optional_bool(params.get("enable_parent_child"))

    parent_enabled = base.strategy == "parent_child" if enable_parent_child is None else enable_parent_child
    configured_strategy = _normalize_chunk_strategy(params.get("chunk_strategy"))

    strategy = "parent_child" if parent_enabled else (
        "context_retrieval" if configured_strategy == "context_retrieval" else "flat"
    )
    context_strategy = strategy == "context_retrieval"
    return ChunkingConfig(
        preset_id=preset_id,
        material_type=material_type,


        chunk_token_num=_positive_int(params.get("chunk_token_num"), base.chunk_token_num),
        overlapped_percent=_bounded_int(
            params.get("overlapped_percent"),

            base.overlapped_percent if overlap_override is None else overlap_override,
            minimum=0,
            maximum=50,
        ),
        max_heading_depth=_bounded_int(params.get("max_heading_depth"), base.max_heading_depth, minimum=1, maximum=6),

        delimiter=delimiter if isinstance(delimiter, str) and delimiter else base.delimiter,
        qa_separator=qa_separator if isinstance(qa_separator, str) and qa_separator else base.qa_separator,
        max_chars=_positive_int(
            params.get("max_chars"),


            int(length_override.get("max_chars", base.max_chars or 600)),
        ),
        hard_max_chars=_positive_int(
            params.get("hard_max_chars"),
            int(length_override.get("hard_max_chars", base.hard_max_chars or 800)),
        ),
        table_group_rows=_bounded_int(
            params.get("table_group_rows"), base.table_group_rows, minimum=1, maximum=50
        ),
        strategy=strategy,
        enable_parent_child=parent_enabled,
        display_name=base.display_name,
        description=base.description,

        parent_context_max_chars=(
            _bounded_int(
                params.get("parent_context_max_chars"),
                1600,
                minimum=320,
                maximum=8192,
            )
            if parent_enabled
            else None
        ),
        parent_context_hard_max_chars=(
            _bounded_int(
                params.get("parent_context_hard_max_chars"),
                2200,
                minimum=480,
                maximum=12288,
            )
            if parent_enabled
            else None
        ),

        retrieval_context_max_chars=(
            _bounded_int(
                params.get("retrieval_context_max_chars"),
                240,
                minimum=80,
                maximum=2048,
            )
            if context_strategy
            else None
        ),
        retrieval_context_hard_max_chars=(
            _bounded_int(
                params.get("retrieval_context_hard_max_chars"),
                400,
                minimum=120,
                maximum=4096,
            )
            if context_strategy
            else None
        ),
    )



@dataclass
class MarkdownChunk:
    """分块输出。"""

    content: str
    section_title: str | None = None


    title_path: list[str] = field(default_factory=list)
    page_numbers: list[int] = field(default_factory=list)
    page_start: int | None = None
    page_end: int | None = None
    chunk_type: str = "body"
    line_start: int | None = None
    line_end: int | None = None
    char_start: int | None = None
    char_end: int | None = None
    overlap_chars: int = 0
    table_row_start: int | None = None
    table_row_end: int | None = None
    table_row_count: int | None = None
    context_index: int | None = None
    context_content: str | None = None
    context_title_path: list[str] = field(default_factory=list)
    context_page_numbers: list[int] = field(default_factory=list)
    context_char_start: int | None = None
    context_char_end: int | None = None
    rag_eligible: bool = True
    gate_reason: str | None = None



@dataclass(frozen=True)
class QAStructureBoundary:
    """QA 对在原始 Markdown 中的 1-based 行边界。"""

    question_start_line: int
    question_end_line: int
    answer_start_line: int
    answer_end_line: int


@dataclass(frozen=True)
class QAStructureParseResult:
    """QA 结构解析结果；LLM 只允许补充行边界，不提供正文。"""

    parser: str
    confidence: float
    boundaries: tuple[QAStructureBoundary, ...]
    model: str | None = None
    prompt_version: int | None = None
    boundary_hash: str = ""


class QAStructureParseError(ValueError):
    """QA 结构分块无法得到可用且不重叠的问答边界。"""



def parse_qa_structure(markdown: str) -> QAStructureParseResult:
    """优先用确定性标题/编号规则识别 QA 边界。"""
    boundaries: list[QAStructureBoundary] = []
    parser = ""
    confidence = 0.0



    result = (
        _parse_heading_qa_boundaries(markdown)
        or _parse_numbered_qa_boundaries(markdown, use_label=False)
        or _parse_numbered_qa_boundaries(markdown, use_label=True)
    )
    if result is not None:

        parser, confidence, boundaries = result

    if len(boundaries) < 2:

        raise QAStructureParseError("未识别出至少 2 个完整的问答边界")
    result = QAStructureParseResult(
        parser=parser,
        confidence=confidence,

        boundaries=tuple(boundaries),
        boundary_hash=_qa_boundary_hash(boundaries),
    )

    _validate_qa_boundaries(result.boundaries, line_count=len(markdown.splitlines()))
    return result


def build_llm_qa_structure_result(
    markdown: str,
    boundaries: list[QAStructureBoundary] | tuple[QAStructureBoundary, ...],
    *,
    model: str,
    prompt_version: int,
    confidence: float,
) -> QAStructureParseResult:
    """把经过校验的 LLM 行边界包装为 QA 解析结果。"""
    result = QAStructureParseResult(
        parser="llm",
        confidence=confidence,
        boundaries=tuple(boundaries),
        model=model,
        prompt_version=prompt_version,
        boundary_hash=_qa_boundary_hash(boundaries),
    )

    _validate_qa_boundaries(result.boundaries, line_count=len(markdown.splitlines()))
    return result


def chunk_qa_structure(markdown: str, parse_result: QAStructureParseResult) -> list[MarkdownChunk]:
    """每个 QA 对是一个父上下文；长答案拆子块时始终携带原问题。"""
    lines = markdown.splitlines()
    if not lines:
        return []

    _validate_qa_boundaries(parse_result.boundaries, line_count=len(lines))
    chunks: list[MarkdownChunk] = []


    for context_index, boundary in enumerate(parse_result.boundaries):


        question_lines = lines[boundary.question_start_line - 1 : boundary.question_end_line]
        answer_lines = lines[boundary.answer_start_line - 1 : boundary.answer_end_line]

        question = _clean_qa_question("\n".join(question_lines).strip())
        answer_parts: list[str] = []
        first_answer_line = True
        for line in answer_lines:
            if _PAGE_MARKER_RE.match(line.strip()):
                continue

            answer_parts.append(_clean_qa_answer_line(line, first=first_answer_line))
            if line.strip():

                first_answer_line = False

        answer = re.sub(r"\n{3,}", "\n\n", "\n".join(answer_parts)).strip()
        if not question or not answer:
            raise QAStructureParseError("QA 边界内问题或答案为空")


        chapter_title = _qa_chapter_title(lines, boundary.question_start_line)

        title_path = ([chapter_title] if chapter_title else []) + [question[:512]]

        complete_context = f"问：{question}\n\n答：{answer}"
        if len(complete_context) > _QA_PARENT_HARD_MAX_CHARS:

            raise QAStructureParseError(f"第 {context_index + 1} 个问答对超过 {_QA_PARENT_HARD_MAX_CHARS} 字符")

        pages = _qa_page_numbers(markdown, boundary)
        context_positions = _qa_boundary_positions(markdown, boundary)
        line_spans = _qa_line_spans(markdown)


        raw_answer_records = [
            (
                lines[line_number - 1],
                line_number,
                line_spans[line_number - 1][0],
                line_spans[line_number - 1][1],
            )
            for line_number in range(boundary.answer_start_line, boundary.answer_end_line + 1)
            if not _PAGE_MARKER_RE.match(lines[line_number - 1].strip())
        ]
        answer_records: list[tuple[str, int, int, int]] = []
        seen_answer_text = False
        for record in raw_answer_records:
            if not record[0].strip():
                answer_records.append(record)
                continue

            answer_records.append(_clean_qa_answer_record(record, first=not seen_answer_text))
            seen_answer_text = True


        segments = _qa_answer_segments(answer_records, question_prefix_length=len(f"问：{question}\n\n答："))

        for segment_index, (segment_text, line_start, line_end, char_start, char_end) in enumerate(segments):
            content = f"问：{question}\n\n答：{segment_text}"
            chunks.append(
                MarkdownChunk(
                    content=content,
                    section_title=question[:512],
                    title_path=list(title_path),
                    page_numbers=list(pages),
                    page_start=pages[0] if pages else None,
                    page_end=pages[-1] if pages else None,
                    chunk_type="qa",


                    line_start=boundary.question_start_line if segment_index == 0 else line_start,
                    line_end=line_end,
                    char_start=context_positions[0] if segment_index == 0 else char_start,
                    char_end=char_end,
                    overlap_chars=0,
                    context_index=context_index,
                    context_content=complete_context,
                    context_title_path=list(title_path),
                    context_page_numbers=list(pages),
                    context_char_start=context_positions[0],
                    context_char_end=context_positions[1],
                )
            )
    return chunks


def _parse_heading_qa_boundaries(markdown: str) -> tuple[str, float, list[QAStructureBoundary]] | None:
    lines = markdown.splitlines()
    candidates: list[tuple[int, int, str, int]] = []
    for index, line in enumerate(lines, start=1):
        match = _HEADING_RE.match(line)
        if match is None:
            continue
        level, title = len(match.group(1)), match.group(2).strip()
        if level == 1:
            continue
        if level != 2 or title.lower() in _QA_NON_QUESTION_HEADINGS:
            continue
        candidates.append((index, index, title, len(candidates)))

    if len(candidates) < 2:
        return None
    boundaries: list[QAStructureBoundary] = []
    for position, (start, end, _title, _order) in enumerate(candidates):
        next_start = candidates[position + 1][0] - 1 if position + 1 < len(candidates) else len(lines)
        answer_start, answer_end = _qa_answer_range(
            lines,
            end + 1,
            _qa_stop_line(lines, end + 1, next_start),
        )
        if answer_start is None:
            continue
        boundaries.append(
            QAStructureBoundary(
                question_start_line=start,
                question_end_line=end,
                answer_start_line=answer_start,
                answer_end_line=answer_end,
            )
        )
    if len(boundaries) < 2:
        return None
    return "rule_heading", 0.98, boundaries


def _parse_numbered_qa_boundaries(
    markdown: str,
    *,
    use_label: bool,
) -> tuple[str, float, list[QAStructureBoundary]] | None:
    lines = markdown.splitlines()
    records: list[tuple[int, int, int]] = []
    for index, line in enumerate(lines, start=1):
        heading = _HEADING_RE.match(line)
        candidate = line
        if heading is not None:
            if len(heading.group(1)) == 1:
                continue
            candidate = heading.group(2)
        match = _QA_LABEL_RE.match(candidate) if use_label else _QA_NUMBERED_RE.match(candidate)
        if match is None:
            continue
        number_text = match.groupdict().get("number")
        number = int(number_text) if number_text and str(number_text).isdigit() else None
        if use_label and not number_text and len(records) >= 2:

            continue
        records.append((index, number if number is not None else len(records) + 1, 0))

    if len(records) < 2:
        return None
    numbers = [record[1] for record in records]
    unique_numbers = set(numbers)
    if len(unique_numbers) != len(numbers):
        return None
    if min(numbers) > 2 or max(numbers) - min(numbers) + 1 != len(numbers):
        return None

    boundaries: list[QAStructureBoundary] = []
    for position, (start, _number, _kind) in enumerate(records):
        next_start = records[position + 1][0] - 1 if position + 1 < len(records) else len(lines)
        answer_start, answer_end = _qa_answer_range(
            lines,
            start + 1,
            _qa_stop_line(lines, start + 1, next_start),
        )
        if answer_start is None:
            continue
        boundaries.append(
            QAStructureBoundary(
                question_start_line=start,
                question_end_line=start,
                answer_start_line=answer_start,
                answer_end_line=answer_end,
            )
        )
    if len(boundaries) < 2:
        return None
    return ("rule_label" if use_label else "rule_numbered"), (0.94 if use_label else 0.96), boundaries


def _qa_answer_range(lines: list[str], start: int, end: int) -> tuple[int | None, int | None]:
    answer_start: int | None = None
    answer_end: int | None = None
    for index in range(max(1, start), min(len(lines), end) + 1):
        if not lines[index - 1].strip():
            continue
        answer_start = answer_start if answer_start is not None else index
        answer_end = index
    return answer_start, answer_end


def _qa_stop_line(lines: list[str], start: int, end: int) -> int:
    """答案在下一个问题前的章节标题或终止标题处结束。"""
    for index in range(max(1, start), min(len(lines), end) + 1):
        match = _HEADING_RE.match(lines[index - 1])
        if match is not None:
            return index - 1
    return end


def _clean_qa_question(question: str) -> str:
    heading = _HEADING_RE.match(question)
    if heading is not None:
        question = heading.group(2).strip()
    label = _QA_LABEL_RE.match(question)
    if label is not None:
        return label.group("question").strip()
    numbered = _QA_NUMBERED_RE.match(question)
    if numbered is not None:
        return numbered.group("question").strip()
    return question


def _clean_qa_answer_line(line: str, *, first: bool) -> str:
    if first:
        return _QA_ANSWER_LABEL_RE.sub("", line, count=1)
    return line


def _clean_qa_answer_record(
    record: tuple[str, int, int, int],
    *,
    first: bool,
) -> tuple[str, int, int, int]:
    text, line_number, char_start, char_end = record
    if not first:
        return record
    match = _QA_ANSWER_LABEL_RE.match(text)
    if match is None:
        return record
    return (text[match.end() :], line_number, char_start + match.end(), char_end)


def _qa_chapter_title(lines: list[str], question_line: int) -> str:
    chapter = ""
    for index in range(1, min(len(lines), question_line - 1) + 1):
        match = _HEADING_RE.match(lines[index - 1])
        if match is not None and len(match.group(1)) == 1:
            chapter = match.group(2).strip()
    return chapter


def _qa_page_numbers(markdown: str, boundary: QAStructureBoundary) -> list[int]:
    pages: list[int] = []
    for line_number, line in enumerate(markdown.splitlines(keepends=True), start=1):
        match = _PAGE_MARKER_RE.match(line.strip())
        if match is not None:
            page = int(match.group(1))
            if boundary.question_start_line <= line_number <= boundary.answer_end_line:
                pages.append(page)
    return sorted(dict.fromkeys(pages)) or [1]


def _qa_boundary_positions(markdown: str, boundary: QAStructureBoundary) -> tuple[int, int]:
    starts: list[int] = []
    offset = 0
    for line_number, line in enumerate(markdown.splitlines(keepends=True), start=1):
        line_end = offset + len(line.rstrip("\r\n"))
        if boundary.question_start_line <= line_number <= boundary.answer_end_line:
            if boundary.question_start_line == line_number:
                starts.append(offset)
            if boundary.answer_end_line == line_number:
                return starts[0], line_end
        offset += len(line)
    raise QAStructureParseError("QA 行边界越界")


def _qa_line_spans(markdown: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    offset = 0
    for line in markdown.splitlines(keepends=True):
        spans.append((offset, offset + len(line.rstrip("\r\n"))))
        offset += len(line)
    return spans


def _qa_answer_segments(
    records: list[tuple[str, int, int, int]],
    *,
    question_prefix_length: int,
) -> list[tuple[str, int, int, int, int]]:
    """按段落合并答案行；每个片段保留原始行号和字符位置。"""
    if not records:
        raise QAStructureParseError("QA 答案为空")
    target = max(240, _QA_CHILD_TARGET_CHARS - question_prefix_length)
    hard_limit = max(320, _QA_CHILD_HARD_MAX_CHARS - question_prefix_length)
    if question_prefix_length >= _QA_CHILD_HARD_MAX_CHARS - 160:
        raise QAStructureParseError("QA 问题过长，无法生成带完整问题的子块")
    target = min(target, hard_limit)
    units: list[tuple[str, int, int, int, int]] = []
    for text, line_number, char_start, char_end in records:
        if len(text) <= target:
            units.append((text, line_number, line_number, char_start, char_end))
            continue
        units.extend(_split_long_qa_line(text, line_number, char_start, target=target))

    segments: list[tuple[str, int, int, int, int]] = []
    current: list[tuple[str, int, int, int, int]] = []
    current_length = 0
    for unit in units:
        projected = current_length + len(unit[0]) + (1 if current else 0)
        if current and projected > target:
            segments.append(_pack_qa_segment(current))
            current = []
            current_length = 0
        current.append(unit)
        current_length += len(unit[0]) + (1 if len(current) > 1 else 0)
    if current:
        segments.append(_pack_qa_segment(current))
    return segments


def _pack_qa_segment(
    units: list[tuple[str, int, int, int, int]],
) -> tuple[str, int, int, int, int]:
    text = "\n".join(unit[0] for unit in units)
    if len(text) > _QA_CHILD_HARD_MAX_CHARS:
        raise QAStructureParseError("QA 子块超过硬上限")
    return (text, units[0][1], units[-1][2], units[0][3], units[-1][4])


def _split_long_qa_line(
    text: str,
    line_number: int,
    char_start: int,
    *,
    target: int,
) -> list[tuple[str, int, int, int, int]]:
    pieces: list[tuple[str, int, int, int, int]] = []
    start = 0
    while start < len(text):
        end = min(start + target, len(text))
        if end < len(text):
            window = text[start:end]
            for punctuation in reversed("。！？；!?;"):
                position = window.rfind(punctuation)
                if position >= target // 2:
                    end = start + position + len(punctuation)
                    break
        segment = text[start:end].strip()
        if segment:
            pieces.append((segment, line_number, line_number, char_start + start, char_start + end))
        start = end
    return pieces


def _validate_qa_boundaries(
    boundaries: tuple[QAStructureBoundary, ...] | list[QAStructureBoundary],
    *,
    line_count: int,
) -> None:
    if len(boundaries) < 2:
        raise QAStructureParseError("QA 结构分块至少需要 2 个问答对")
    previous_answer_end = 0
    for boundary in boundaries:
        values = (
            boundary.question_start_line,
            boundary.question_end_line,
            boundary.answer_start_line,
            boundary.answer_end_line,
        )
        if any(not 1 <= value <= line_count for value in values):
            raise QAStructureParseError("QA 行边界越界")
        if not boundary.question_start_line <= boundary.question_end_line < boundary.answer_start_line <= boundary.answer_end_line:
            raise QAStructureParseError("QA 行边界倒置或重叠")
        if boundary.question_start_line <= previous_answer_end:
            raise QAStructureParseError("QA 边界与上一个问答对重叠")
        previous_answer_end = boundary.answer_end_line


def _qa_boundary_hash(boundaries: Iterable[QAStructureBoundary]) -> str:
    import hashlib

    payload = "\n".join(
        f"{item.question_start_line}:{item.question_end_line}:{item.answer_start_line}:{item.answer_end_line}"
        for item in boundaries
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class _Block:
    kind: str
    text: str
    title: str | None = None
    heading_level: int | None = None
    page_numbers: list[int] = field(default_factory=list)
    line_start: int = 0
    line_end: int = 0
    char_start: int = 0
    char_end: int = 0
    table_row_start: int | None = None
    table_row_end: int | None = None
    table_row_count: int | None = None


def chunk_markdown(markdown: str, config: ChunkingConfig | None = None) -> list[MarkdownChunk]:
    """将 Markdown 拆分为稳定 chunk。

    标题是一级章节硬边界；表格与图注独立成块；普通正文按语义边界二次切分，
    连续正文切分时按配置携带 overlap，便于召回阶段保留跨块语境。
    """
    config = config or ChunkingConfig()
    blocks = _blocks_with_separator(markdown, config)
    if not blocks:
        return []
    marker_pages = [(match.start(), int(match.group(1))) for match in _PAGE_MARKER_RE.finditer(markdown)]
    if not marker_pages:


        for block in blocks:
            if not block.page_numbers:
                block.page_numbers = [1]
    else:



        for block in blocks:
            if block.page_numbers:
                continue
            previous = [page for position, page in marker_pages if position <= block.char_start]
            if previous:
                block.page_numbers = [previous[-1]]
            else:
                block.page_numbers = [marker_pages[0][1]]

    max_chars = _effective_target_chars(config)
    hard_max_chars = max(config.hard_max_chars or 800, max_chars)

    overlap_chars = min(
        max_chars * config.overlapped_percent // 100,
        max(0, hard_max_chars - max_chars),
    )
    chunks: list[MarkdownChunk] = []
    current_parts: list[_Block] = []
    current_title_path: list[str] = []
    current_section_title: str | None = None
    current_pages: list[int] = []
    pending_overlap = ""

    def flush(*, carry_overlap: bool) -> None:
        nonlocal current_parts, current_pages, pending_overlap
        if not current_parts:
            return
        source_blocks = current_parts
        source_content = "\n\n".join(part.text.strip() for part in source_blocks if part.text.strip())
        content = f"{pending_overlap}\n\n{source_content}".strip() if pending_overlap else source_content
        if content:
            pages = sorted(dict.fromkeys(current_pages))
            chunks.append(
                MarkdownChunk(
                    content=content,
                    section_title=current_section_title,
                    title_path=list(current_title_path),
                    page_numbers=pages,
                    page_start=pages[0] if pages else None,
                    page_end=pages[-1] if pages else None,
                    chunk_type=_chunk_type(source_content, current_title_path, source_blocks[0].kind),
                    line_start=source_blocks[0].line_start,
                    line_end=source_blocks[-1].line_end,
                    char_start=source_blocks[0].char_start,
                    char_end=source_blocks[-1].char_end,
                    overlap_chars=len(pending_overlap),
                    table_row_start=source_blocks[0].table_row_start,
                    table_row_end=source_blocks[-1].table_row_end,
                    table_row_count=source_blocks[0].table_row_count,
                )
            )
        pending_overlap = _overlap_text(source_content, overlap_chars) if carry_overlap else ""
        current_parts = []
        current_pages = []

    for block in blocks:
        if block.kind == "heading":
            flush(carry_overlap=False)
            current_title_path = _update_title_path(
                current_title_path, block.title or "", block.heading_level or 1, config.max_heading_depth
            )
            current_section_title = block.title
            continue

        if block.kind == "page":
            current_pages = list(dict.fromkeys(current_pages + block.page_numbers))
            continue

        if block.kind in {"table", "image"}:
            flush(carry_overlap=False)
            pages = list(dict.fromkeys(block.page_numbers + current_pages))
            table_blocks = [block]
            if block.kind == "table":
                table_blocks = _split_table_block(
                    block,
                    max(max_chars, _TABLE_CHUNK_MAX_CHARS),
                    config.table_group_rows,
                )
            chunks.append(
                MarkdownChunk(
                    content=table_blocks[0].text.strip(),
                    section_title=current_section_title,
                    title_path=list(current_title_path),
                    page_numbers=pages,
                    page_start=pages[0] if pages else None,
                    page_end=pages[-1] if pages else None,
                    chunk_type="table" if block.kind == "table" else "figure_caption",
                    line_start=table_blocks[0].line_start,
                    line_end=table_blocks[0].line_end,
                    char_start=table_blocks[0].char_start,
                    char_end=table_blocks[0].char_end,
                    table_row_start=table_blocks[0].table_row_start,
                    table_row_end=table_blocks[0].table_row_end,
                    table_row_count=table_blocks[0].table_row_count,
                )
            )
            for table_block in table_blocks[1:]:
                chunks.append(
                    MarkdownChunk(
                        content=table_block.text.strip(),
                        section_title=current_section_title,
                        title_path=list(current_title_path),
                        page_numbers=pages,
                        page_start=pages[0] if pages else None,
                        page_end=pages[-1] if pages else None,
                        chunk_type="table_row_group",
                        line_start=table_block.line_start,
                        line_end=table_block.line_end,
                        char_start=table_block.char_start,
                        char_end=table_block.char_end,
                        table_row_start=table_block.table_row_start,
                        table_row_end=table_block.table_row_end,
                        table_row_count=table_block.table_row_count,
                    )
                )
            current_pages = []
            continue

        pieces = (
            [block]
            if len(block.text) <= max_chars
            else _split_long_block(block, max_chars, hard_max_chars, overlap_chars)
        )
        for piece in pieces:
            projected = (
                sum(len(part.text) for part in current_parts)
                + len(piece.text)
                + ((len(current_parts) + 1) * 2)
            )
            if current_parts and projected > max_chars:
                flush(carry_overlap=True)
            current_parts.append(piece)
            if piece.page_numbers:
                current_pages = list(dict.fromkeys(current_pages + piece.page_numbers))

    flush(carry_overlap=False)
    chunks = _merge_short_body_chunks(chunks, max_chars)
    _mark_special_chunks(chunks)
    if config.strategy == "parent_child":
        _attach_parent_contexts(chunks, config)
    return chunks


def _merge_short_body_chunks(chunks: list[MarkdownChunk], max_chars: int) -> list[MarkdownChunk]:
    """Merge tiny body fragments before indexing while preserving section scope."""
    merged: list[MarkdownChunk] = []
    for chunk in chunks:
        previous = merged[-1] if merged else None
        short_pair = len(previous.content) < 80 if previous else False
        short_pair = short_pair or len(chunk.content) < 80
        compatible = (
            previous is not None
            and previous.chunk_type == "body"
            and chunk.chunk_type == "body"
            and previous.title_path == chunk.title_path
            and previous.overlap_chars == 0
            and chunk.overlap_chars == 0
            and len(previous.content) + len(chunk.content) + 2 <= max_chars
        )
        if short_pair and compatible:
            previous.content = f"{previous.content}\n\n{chunk.content}"
            previous.page_numbers = sorted(set(previous.page_numbers) | set(chunk.page_numbers))
            previous.page_start = previous.page_numbers[0] if previous.page_numbers else None
            previous.page_end = previous.page_numbers[-1] if previous.page_numbers else None
            previous.line_end = chunk.line_end
            previous.char_end = chunk.char_end
            continue
        merged.append(chunk)
    return merged


def _mark_special_chunks(chunks: list[MarkdownChunk]) -> None:
    """Mark low-information structures as ineligible without deleting evidence."""
    for chunk in chunks:
        reason = _special_chunk_gate_reason(chunk)
        chunk.rag_eligible = reason is None
        chunk.gate_reason = reason


def _special_chunk_gate_reason(chunk: MarkdownChunk) -> str | None:
    content = chunk.content.strip()
    if chunk.chunk_type in {"table", "table_row_group"}:
        data_rows = [line for line in content.splitlines()[2:] if line.strip()]
        if not data_rows:
            return "table_without_data_rows"
        if chunk.table_row_start is None or chunk.table_row_end is None or not chunk.table_row_count:
            return "table_metadata_incomplete"
        return None

    if chunk.chunk_type == "figure_caption":
        image_match = _IMAGE_RE.match(content)
        if image_match is None:
            return "invalid_image_reference"
        caption = image_match.group(1).strip()
        image_stem = PurePath(image_match.group(2)).stem
        if not caption or caption in {image_stem, "image", "图", "图片"}:
            return "image_without_caption"
        return None

    plain_text = re.sub(r"<!--\s*page:\s*\d+\s*-->|!\[[^\]]*\]\([^)]*\)|[#>*_`|-]", " ", content)
    plain_text = re.sub(r"\s+", "", plain_text)
    if len(plain_text) < 20 and not _ARCHAEOLOGICAL_IDENTIFIER_RE.search(content):
        return "low_information_chunk"
    return None


def _attach_parent_contexts(chunks: list[MarkdownChunk], config: ChunkingConfig) -> None:
    """为检索子块聚合章节级父上下文，不改变子块边界和审核对象。"""
    target_chars = config.parent_context_max_chars or 1600
    hard_chars = max(config.parent_context_hard_max_chars or target_chars, target_chars)
    groups: list[list[MarkdownChunk]] = []
    current: list[MarkdownChunk] = []
    current_boundary: str | None = None
    current_length = 0
    current_title_path: list[str] | None = None
    current_part_count = 0

    def flush() -> None:
        nonlocal current, current_length, current_title_path, current_part_count
        if current:
            groups.append(current)
        current = []
        current_length = 0
        current_title_path = None
        current_part_count = 0

    def candidate_parts_for(chunk: MarkdownChunk) -> list[str]:
        parts = [chunk.content.strip()]
        if chunk.title_path and chunk.title_path != current_title_path:
            parts.insert(0, " / ".join(chunk.title_path))
        return parts

    for chunk in chunks:
        boundary = chunk.title_path[0] if chunk.title_path else ""
        candidate_parts = candidate_parts_for(chunk)
        separator_count = max(0, current_part_count + len(candidate_parts) - 1)
        projected = current_length + sum(len(part) for part in candidate_parts) + separator_count * 2
        if current and boundary != current_boundary:
            flush()
            candidate_parts = candidate_parts_for(chunk)
            separator_count = max(0, len(candidate_parts) - 1)
            projected = sum(len(part) for part in candidate_parts) + separator_count * 2
        if current and projected > target_chars:
            flush()
            candidate_parts = candidate_parts_for(chunk)
            separator_count = max(0, len(candidate_parts) - 1)
            projected = sum(len(part) for part in candidate_parts) + separator_count * 2
        if current and projected > hard_chars:
            flush()
            candidate_parts = candidate_parts_for(chunk)
            separator_count = max(0, len(candidate_parts) - 1)
            projected = sum(len(part) for part in candidate_parts) + separator_count * 2
        current.append(chunk)
        current_length = projected
        current_part_count += len(candidate_parts)
        current_title_path = list(chunk.title_path)
        current_boundary = boundary
    flush()

    for context_index, group in enumerate(groups):
        pages = sorted({page for chunk in group for page in chunk.page_numbers})
        positions = [(chunk.char_start, chunk.char_end) for chunk in group if chunk.char_start is not None and chunk.char_end is not None]
        context_content = _parent_context_text(group, hard_limit=hard_chars)
        for chunk in group:
            chunk.context_index = context_index
            chunk.context_content = context_content
            chunk.context_title_path = list(group[0].title_path)
            chunk.context_page_numbers = pages
            chunk.context_char_start = min(position[0] for position in positions) if positions else None
            chunk.context_char_end = max(position[1] for position in positions) if positions else None


def _parent_context_text(group: list[MarkdownChunk], *, hard_limit: int | None = None) -> str:
    parts: list[str] = []
    previous_path: list[str] = []
    for chunk in group:
        if chunk.title_path != previous_path and chunk.title_path:
            parts.append(" / ".join(chunk.title_path))
            previous_path = list(chunk.title_path)
        parts.append(chunk.content.strip())
    content = "\n\n".join(part for part in parts if part)
    if hard_limit is None or len(content) <= hard_limit:
        return content

    content = "\n\n".join(chunk.content.strip() for chunk in group if chunk.content.strip())
    return content[:hard_limit]


def _blocks_with_separator(markdown: str, config: ChunkingConfig) -> list[_Block]:
    separator = config.qa_separator or config.delimiter
    if not separator:
        return list(_parse_blocks(markdown))



    page_markers = [(match.start(), int(match.group(1))) for match in _PAGE_MARKER_RE.finditer(markdown)]

    def context_pages(block: _Block) -> list[int]:
        if block.page_numbers or not page_markers:
            return list(block.page_numbers)
        previous = [marker for marker in page_markers if marker[0] <= block.char_start]
        following = [marker for marker in page_markers if marker[0] >= block.char_end]
        if block.kind == "heading" and previous and following:
            previous_distance = block.char_start - previous[-1][0]
            following_distance = following[0][0] - block.char_end
            return [following[0][1] if following_distance < previous_distance else previous[-1][1]]
        if previous:
            return [previous[-1][1]]
        if following:
            return [following[0][1]]
        return []

    blocks: list[_Block] = []
    char_offset = 0
    line_offset = 0
    for segment in re.split(re.escape(separator), markdown):
        for block in _parse_blocks(segment):
            moved = _Block(
                **{
                    **block.__dict__,
                    "line_start": block.line_start + line_offset,
                    "line_end": block.line_end + line_offset,
                    "char_start": block.char_start + char_offset,
                    "char_end": block.char_end + char_offset,
                }
            )
            moved.page_numbers = context_pages(moved)
            blocks.append(moved)
        char_offset += len(segment) + len(separator)
        line_offset += segment.count("\n")
    return blocks


def _flatten_chunk_params(params: dict[str, Any] | None) -> dict[str, Any]:
    """兼容知识库嵌套配置与请求直传参数两种形态。"""
    params = params or {}
    nested = params.get("chunk_parser_config") if isinstance(params.get("chunk_parser_config"), dict) else {}
    preset_id = params.get("chunk_preset_id") or nested.get("chunk_preset_id") or params.get("preset_id") or nested.get("preset_id")
    flattened = {**nested, **params, "chunk_preset_id": preset_id}
    return {key: value for key, value in flattened.items() if value is not None}


def _has_explicit_preset(params: dict[str, Any] | None) -> bool:
    """判断配置层是否显式给出 preset，避免资料类型路由覆盖人工选择。"""
    params = params or {}
    return params.get("chunk_preset_id") is not None or params.get("preset_id") is not None


def _normalize_chunk_strategy(value: Any) -> str | None:
    if value is None or str(value).strip() == "":
        return None
    normalized = str(value).strip().lower()
    if normalized in {"structured", "flat"}:
        return "structured"
    if normalized in {"parent_child", "parent-child"}:
        return "parent_child"
    if normalized in {"context_retrieval", "context-retrieval", "retrieval_context"}:
        return "context_retrieval"
    if normalized in {"qa_structure", "qa-structure", "structure_qa"}:
        return "qa_structure"
    raise ValueError("chunk_strategy 必须是 structured、parent_child、context_retrieval 或 qa_structure")


def _normalize_material_type(value: Any) -> str | None:
    if value is None or str(value).strip() == "":
        return None
    return str(value).strip().lower()



def _optional_bool(value: Any) -> bool | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
    if isinstance(value, (int, float)) and value in {0, 1}:
        return bool(value)
    raise ValueError("enable_parent_child 必须是布尔值")


def _effective_target_chars(config: ChunkingConfig) -> int:
    """取资料类型目标长度和 token 预算的较小值，并保留单元测试的小值入口。"""
    configured = config.max_chars or 600
    token_budget = max(240, int(config.chunk_token_num or configured))
    return max(160, min(configured, token_budget))


def _split_long_block(
    block: _Block,
    max_chars: int,
    hard_max_chars: int | None = None,
    overlap_chars: int = 0,
) -> list[_Block]:
    """按段落、换行和句读递归切分超长正文，最后才使用硬边界。"""
    pieces: list[_Block] = []
    start = 0
    hard_limit = max(max_chars, hard_max_chars or max_chars)

    hard_slice_limit = max(max_chars, hard_limit - overlap_chars - 2)

    def emit(end: int) -> None:
        nonlocal start
        text = block.text[start:end].strip()
        if text:
            prefix = block.text[:start]
            pieces.append(
                _Block(
                    kind=block.kind,
                    text=text,
                    page_numbers=list(block.page_numbers),
                    line_start=block.line_start + prefix.count("\n"),
                    line_end=block.line_start + block.text[:end].count("\n"),
                    char_start=block.char_start + start,
                    char_end=block.char_start + end,
                )
            )
        start = end

    for index, char in enumerate(block.text):
        distance = index - start + 1
        if distance >= hard_slice_limit or (distance >= max_chars and char in "\n。！？；!?;"):
            emit(index + 1)
    while len(block.text) - start > max_chars:
        emit(min(start + hard_slice_limit, len(block.text)))
    if start < len(block.text):
        emit(len(block.text))
    return pieces or [block]


def _split_table_block(block: _Block, max_chars: int, group_rows: int) -> list[_Block]:
    """把大表切成带表头的行组，避免整表超长后丢失结构。

    行组内容重复原表表头和分隔行，`table_row_start/end` 指向原 Markdown 的数据行
    （1 起始），供结构化 JSON 回填和表格证据引用使用。
    """
    lines = block.text.splitlines()
    if len(lines) < 3 or not all(line.strip().startswith("|") for line in lines[:3]):
        return [block]

    header = [lines[0], lines[1]]
    data_rows = lines[2:]
    row_count = len(data_rows)
    if len(block.text) <= max_chars and row_count <= group_rows:
        return [
            _block_with_table_rows(
                block,
                text=block.text,
                table_row_start=1,
                table_row_end=row_count,
                table_row_count=row_count,
            )
        ]

    groups: list[_Block] = []
    current_lines: list[str] = []
    current_start = 1

    def emit_group(last_row: bool) -> None:
        nonlocal current_lines, current_start
        if not current_lines:
            return
        text = "\n".join([*header, *current_lines])
        offset = sum(len(line) + 1 for line in data_rows[: current_start - 1])
        group_char_start = block.char_start + sum(len(line) + 1 for line in lines[:2]) + offset
        group_char_end = group_char_start + sum(len(line) + 1 for line in current_lines)
        group_line_start = block.line_start + 2 + current_start - 1
        group_line_end = group_line_start + len(current_lines) - 1
        groups.append(
            _Block(
                kind="table",
                text=text,
                title=block.title,
                heading_level=block.heading_level,
                page_numbers=list(block.page_numbers),
                line_start=group_line_start,
                line_end=group_line_end,
                char_start=group_char_start,
                char_end=min(group_char_end, block.char_end),
                table_row_start=current_start,
                table_row_end=current_start + len(current_lines) - 1,
                table_row_count=row_count,
            )
        )
        current_lines = []
        current_start = last_row + 1

    for index, row in enumerate(data_rows, start=1):
        current_lines.append(row)
        projected = len("\n".join([*header, *current_lines]))
        if len(current_lines) >= group_rows or projected >= max_chars:
            emit_group(index)
    emit_group(row_count)
    return groups or [block]


def _block_with_table_rows(
    block: _Block,
    *,
    text: str,
    table_row_start: int,
    table_row_end: int,
    table_row_count: int,
) -> _Block:
    return _Block(
        kind=block.kind,
        text=text,
        title=block.title,
        heading_level=block.heading_level,
        page_numbers=list(block.page_numbers),
        line_start=block.line_start,
        line_end=block.line_end,
        char_start=block.char_start,
        char_end=block.char_end,
        table_row_start=table_row_start,
        table_row_end=table_row_end,
        table_row_count=table_row_count,
    )


def _overlap_text(text: str, overlap_chars: int) -> str:
    if overlap_chars <= 0 or not text:
        return ""
    candidate = text[-overlap_chars:]
    for separator in ("\n", "。", "；", ";", " "):
        position = candidate.find(separator)
        if position >= 0 and len(candidate) - position - len(separator) > 20:
            candidate = candidate[position + len(separator) :]
            break
    return candidate.strip()


def _chunk_type(content: str, title_path: list[str], block_kind: str) -> str:
    if block_kind == "table":
        return "table"
    if block_kind == "image":
        return "figure_caption"
    joined_path = " ".join(title_path).lower()
    if _TOC_RE.search(content) and ("目录" in joined_path or "目次" in joined_path):
        return "toc"
    if "摘要" in joined_path or "abstract" in joined_path:
        return "abstract"
    if "参考" in joined_path and "文献" in joined_path:
        return "reference"
    if _FOOTNOTE_RE.match(content):
        return "footnote"
    return "body"


def _positive_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


def _bounded_int(value: Any, default: int, *, minimum: int, maximum: int) -> int:
    parsed = _positive_int(value, default)
    return min(max(parsed, minimum), maximum)


def _parse_blocks(markdown: str) -> Iterable[_Block]:
    lines = markdown.splitlines(keepends=True)
    current_lines: list[str] = []
    text_page_numbers: list[int] = []
    current_kind = "text"
    current_table_lines: list[str] = []
    block_line_start: int | None = None
    block_line_end = 0
    block_char_start: int | None = None
    block_char_end = 0
    table_line_start: int | None = None
    table_line_end = 0
    table_char_start: int | None = None
    table_char_end = 0
    table_page_numbers: list[int] = []
    offset = 0
    active_pages: list[int] = []

    def emit_text() -> _Block | None:
        nonlocal current_lines, text_page_numbers, block_line_start, block_line_end
        nonlocal block_char_start, block_char_end
        text = "".join(current_lines).strip()
        line_start, line_end = block_line_start, block_line_end
        char_start, char_end = block_char_start, block_char_end
        pages = list(text_page_numbers)
        current_lines = []
        text_page_numbers = []
        block_line_start = None
        block_char_start = None
        if not text:
            return None
        return _Block(
            kind=current_kind,
            text=text,
            page_numbers=list(dict.fromkeys(pages)),
            line_start=line_start or 1,
            line_end=max(line_start or 1, line_end),
            char_start=char_start or 0,
            char_end=char_end or 0,
        )

    def emit_table() -> _Block | None:
        nonlocal current_table_lines, table_page_numbers
        nonlocal table_line_start, table_line_end, table_char_start, table_char_end
        text = "".join(current_table_lines).strip()
        line_start, line_end = table_line_start, table_line_end
        char_start, char_end = table_char_start, table_char_end
        pages = list(table_page_numbers)
        current_table_lines = []
        table_page_numbers = []
        table_line_start = None
        table_char_start = None
        if not text:
            return None
        return _Block(
            kind="table",
            text=text,
            page_numbers=list(dict.fromkeys(pages)),
            line_start=line_start or 1,
            line_end=max(line_start or 1, line_end),
            char_start=char_start or 0,
            char_end=char_end or 0,
        )

    for line_number, raw_line in enumerate(lines, start=1):
        line_offset = offset
        offset += len(raw_line)
        page_match = _PAGE_MARKER_RE.search(raw_line)
        if page_match:
            emitted = emit_text()
            if emitted is not None:
                yield emitted
            active_pages = [int(page_match.group(1))]
            yield _Block(
                kind="page",
                text=raw_line.strip(),
                page_numbers=list(active_pages),
                line_start=line_number,
                line_end=line_number,
                char_start=line_offset,
                char_end=offset,
            )
            continue

        if raw_line.strip():
            if block_line_start is None:
                block_line_start = line_number
                block_char_start = line_offset
            block_line_end = line_number
            block_char_end = offset

        heading_match = _HEADING_RE.match(raw_line)
        if heading_match:
            emitted = emit_table()
            if emitted is not None:
                yield emitted
            emitted = emit_text()
            if emitted is not None:
                yield emitted
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            yield _Block(
                kind="heading",
                text=raw_line.strip(),
                title=title,
                heading_level=level,
                page_numbers=list(dict.fromkeys(active_pages)),
                line_start=line_number,
                line_end=line_number,
                char_start=line_offset,
                char_end=offset,
            )
            continue

        image_match = _IMAGE_RE.match(raw_line)
        if image_match:
            emitted = emit_table()
            if emitted is not None:
                yield emitted
            emitted = emit_text()
            if emitted is not None:
                yield emitted
            caption = image_match.group(1) or PurePath(image_match.group(2)).stem
            yield _Block(
                kind="image",
                text=raw_line.strip(),
                title=caption,
                page_numbers=list(dict.fromkeys(active_pages)),
                line_start=line_number,
                line_end=line_number,
                char_start=line_offset,
                char_end=offset,
            )
            continue

        if _is_table_line(raw_line):
            emitted = emit_text()
            if emitted is not None:
                yield emitted
            if not current_table_lines:

                table_line_start = line_number
                table_char_start = line_offset
            table_page_numbers = list(dict.fromkeys(table_page_numbers + active_pages))
            table_line_end = line_number
            table_char_end = offset
            current_table_lines.append(raw_line)
            current_kind = "table"
            continue

        if current_table_lines and not raw_line.strip():
            emitted = emit_table()
            if emitted is not None:
                yield emitted
            current_kind = "text"
            continue

        if current_table_lines:
            current_table_lines.append(raw_line)
            continue

        if not raw_line.strip():
            emitted = emit_text()
            if emitted is not None:
                yield emitted
            continue

        current_lines.append(raw_line)
        current_kind = "text"
        text_page_numbers = list(dict.fromkeys(text_page_numbers + active_pages))

    emitted = emit_table()
    if emitted is not None:
        yield emitted
    emitted = emit_text()
    if emitted is not None:
        yield emitted


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    return bool(_TABLE_ROW_RE.match(stripped) or _TABLE_SEPARATOR_RE.match(stripped))


def _update_title_path(path: list[str], title: str, level: int, max_depth: int) -> list[str]:
    cleaned = [item for item in path if item]
    if level <= 1:
        cleaned = [title]
    else:
        cleaned = cleaned[: max(level - 1, 0)]
        cleaned.append(title)
    return cleaned[:max_depth]
