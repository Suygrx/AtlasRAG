"""文档解析流水线的纯函数层。

该模块不访问数据库和对象存储，负责 Markdown 页面、标题结构、清洗与质检的
确定性转换；Celery 任务负责读取对象、写 PostgreSQL 和维护步骤状态。
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from app.knowledge.html_tables import normalize_html_tables

PAGE_MARKER_RE = re.compile(r"<!--\s*page\s*:\s*(\d+)\s*-->", re.IGNORECASE)
MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
PRINTED_PAGE_RE = re.compile(r"^\s*(?:[-—–]\s*)?(?:第\s*(\d+)\s*页|(\d+))(?:\s*[-—–])?\s*$")
TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*$")
IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
HTML_IMAGE_RE = re.compile(r"<img\b[^>]*?\bsrc=[\"']?([^\"'\s>]+)[\"']?[^>]*>", re.IGNORECASE)

CHINESE_HEADING_RULES = [
    (re.compile(r"^第[一二三四五六七八九十百\d]+[章编]\s*\S+"), 1, 0.86),
    (re.compile(r"^第[一二三四五六七八九十百\d]+节\s*\S+"), 2, 0.84),
    (re.compile(r"^[一二三四五六七八九十]+\、\s*\S+"), 3, 0.78),
    (re.compile(r"^[（(][一二三四五六七八九十]+[)）]\s*\S+"), 4, 0.76),
    (re.compile(r"^\d+[.、]\s*\S+"), 5, 0.68),
]


@dataclass
class PageRecord:
    """Markdown 中可追溯的页面切片。"""

    source_page_index: int
    page_number: int | None
    text: str
    has_page_number: bool = False
    has_table: bool = False
    has_image: bool = False
    chinese_ratio: float | None = None
    noise_ratio: float | None = None
    quality_score: int | None = None

    @property
    def page_offset(self) -> int | None:
        if self.page_number is None:
            return None
        return self.page_number - self.source_page_index


@dataclass
class HeadingRecord:
    """标题结构记录，与 heading_schemas 表字段保持一致。"""

    level: int
    title: str
    page: int | None
    source: str
    confidence: float
    normalized_title: str
    line_number: int
    matched_md_line: int | None = None
    fix_status: str = "pending"


@dataclass
class TableRecord:
    """Markdown 表格的结构化摘要。"""

    table_number: str | None
    table_title: str | None
    page_start: int | None
    page_end: int | None
    markdown_table: str
    column_names: list[str]
    row_count: int
    column_count: int
    empty_cell_ratio: float
    has_header: bool


@dataclass
class ImageRecord:
    """Markdown 图片引用记录。"""

    image_path: str
    caption: str | None
    page: int | None


@dataclass
class QualityReport:
    """文档、页面与结构质检结果。"""

    score: int
    status: str
    checks: dict[str, Any] = field(default_factory=dict)
    page_scores: list[dict[str, Any]] = field(default_factory=list)


def normalize_title(title: str) -> str:
    """归一化标题，用于 PDF outline、目录规则和正文规则合并。"""
    normalized = unicodedata.normalize("NFKC", title)
    return re.sub(r"\s+", "", normalized).strip()


def split_pages(markdown: str) -> list[PageRecord]:
    """按 page marker 切分 Markdown；无 marker 时作为单物理页处理。"""
    markdown = normalize_html_tables(markdown)
    marker_positions = [(match.start(), int(match.group(1))) for match in PAGE_MARKER_RE.finditer(markdown)]
    if not marker_positions:
        text = PAGE_MARKER_RE.sub("", markdown).strip()
        record = PageRecord(source_page_index=1, page_number=None, text=text)
        _fill_page_statistics(record)
        return [record]

    records = []
    for index, (position, printed_page) in enumerate(marker_positions):
        start = position
        end = marker_positions[index + 1][0] if index + 1 < len(marker_positions) else len(markdown)
        segment = markdown[start:end]
        text = PAGE_MARKER_RE.sub("", segment, count=1).strip()
        page_number, has_page_number = _detect_printed_page(text, fallback=printed_page)
        record = PageRecord(
            source_page_index=index + 1,
            page_number=page_number,
            text=text,
            has_page_number=has_page_number,
        )
        _fill_page_statistics(record)
        records.append(record)
    return records


def extract_headings(markdown: str) -> list[HeadingRecord]:
    """从 Markdown 标题与中文标题规则生成 heading schema。"""
    headings: list[HeadingRecord] = []
    current_page: int | None = None
    for line_number, line in enumerate(markdown.splitlines(), start=1):
        marker = PAGE_MARKER_RE.search(line)
        if marker:
            current_page = int(marker.group(1))
            continue
        markdown_heading = MARKDOWN_HEADING_RE.match(line)
        if markdown_heading:
            title = markdown_heading.group(2).strip()
            headings.append(
                HeadingRecord(
                    level=len(markdown_heading.group(1)),
                    title=title,
                    page=current_page,
                    source="body_rule",
                    confidence=0.9,
                    normalized_title=normalize_title(title),
                    line_number=line_number,
                )
            )
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith(("|", "![")):
            continue
        for pattern, level, confidence in CHINESE_HEADING_RULES:
            if pattern.match(stripped):
                headings.append(
                    HeadingRecord(
                        level=level,
                        title=stripped,
                        page=current_page,
                        source="body_rule",
                        confidence=confidence,
                        normalized_title=normalize_title(stripped),
                        line_number=line_number,
                    )
                )
                break
    return _remove_duplicate_headings(headings)


def fix_headings(markdown: str, headings: list[HeadingRecord]) -> str:
    """按 heading schema 重写 Markdown 标题层级。"""
    by_line = {heading.line_number: heading for heading in headings}
    output: list[str] = []
    for line_number, line in enumerate(markdown.splitlines(), start=1):
        heading = by_line.get(line_number)
        if heading is None:
            output.append(line)
            continue
        title = re.sub(r"^#{1,6}\s+", "", line).strip() if MARKDOWN_HEADING_RE.match(line) else line.strip()
        output.append(f"{'#' * heading.level} {title}")
        heading.matched_md_line = line_number
        heading.fix_status = "matched"
    return "\n".join(output)


def clean_markdown(markdown: str) -> str:
    """清理页眉页脚、页码行、目录碎片和 OCR 断行，保留结构证据。"""
    markdown = normalize_html_tables(markdown)
    pages = split_pages(markdown)
    body_lines = [line for page in pages for line in page.text.splitlines() if line.strip()]
    line_counts: dict[str, int] = {}

    for line in body_lines:
        key = line.strip()
        if _may_be_repeated_decoration(key):
            line_counts[key] = line_counts.get(key, 0) + 1
    repeated_threshold = max(2, (len(pages) + 1) // 2)
    repeated_lines = {line for line, count in line_counts.items() if count >= repeated_threshold}

    output_parts: list[str] = []
    for page in pages:
        kept_paragraph: list[str] = []
        kept_lines: list[str] = []
        for line in page.text.splitlines():
            stripped = line.strip()
            if not stripped:
                _flush_joined_paragraph(kept_paragraph, kept_lines)
                previous = next((item for item in reversed(kept_lines) if item.strip()), None)
                if previous and previous.strip().startswith("|"):
                    kept_lines.append("")
                continue
            if stripped in repeated_lines or PRINTED_PAGE_RE.match(stripped) or _is_toc_fragment(stripped):
                continue
            if _is_structural_line(stripped):
                _flush_joined_paragraph(kept_paragraph, kept_lines)
                previous = next((item for item in reversed(kept_lines) if item.strip()), None)
                current_is_table = stripped.startswith("|")
                previous_is_table = bool(previous and previous.strip().startswith("|"))
                if previous and current_is_table != previous_is_table:
                    kept_lines.append("")
                kept_lines.append(line)
                continue
            if kept_paragraph and not _ends_sentence(kept_paragraph[-1]):
                kept_paragraph[-1] = f"{kept_paragraph[-1]}{stripped}"
            else:
                kept_paragraph.append(stripped)
        _flush_joined_paragraph(kept_paragraph, kept_lines)
        page_text = "\n".join(kept_lines).strip()
        if page_text:
            output_parts.append(f"<!-- page:{page.page_number or page.source_page_index} -->\n\n{page_text}")
    return "\n\n".join(output_parts).strip()


def _may_be_repeated_decoration(line: str) -> bool:
    return (
        len(line) <= 80
        and not line.startswith(("|", "![", "<img"))
        and not MARKDOWN_HEADING_RE.match(line)
        and not any(pattern.match(line) for pattern, _level, _confidence in CHINESE_HEADING_RULES)
    )


def extract_tables(markdown: str) -> list[TableRecord]:
    """提取 Markdown 表格的结构化摘要，表格保持完整块。"""
    markdown = normalize_html_tables(markdown)
    pages = split_pages(markdown)
    records: list[TableRecord] = []
    current_page: int | None = None
    table_number = 0
    for page in pages:
        current_page = page.page_number or page.source_page_index
        lines = page.text.splitlines()
        index = 0
        while index < len(lines):
            if not lines[index].lstrip().startswith("|") or index + 1 >= len(lines) or not TABLE_SEPARATOR_RE.match(lines[index + 1]):
                index += 1
                continue
            table_lines = [lines[index], lines[index + 1]]
            cursor = index + 2
            while cursor < len(lines) and lines[cursor].lstrip().startswith("|"):
                table_lines.append(lines[cursor])
                cursor += 1
            records.append(_build_table_record(table_lines, current_page, table_number + 1))
            table_number += 1
            index = cursor
    return records


def extract_images(markdown: str) -> list[ImageRecord]:
    """提取 Markdown 图片对象地址、图注和页码。"""
    records = []
    current_page = None
    for line in markdown.splitlines():
        marker = PAGE_MARKER_RE.search(line)
        if marker:
            current_page = int(marker.group(1))
        for match in IMAGE_RE.finditer(line):
            records.append(ImageRecord(image_path=match.group(2), caption=match.group(1) or None, page=current_page))
        for match in HTML_IMAGE_RE.finditer(line):
            records.append(ImageRecord(image_path=match.group(1), caption=None, page=current_page))
    return records


def quality_check(
    markdown: str,
    headings: list[HeadingRecord],
    pages: list[PageRecord] | None = None,
    tables: list[TableRecord] | None = None,
) -> QualityReport:
    """输出文档级 0-100 质检分与异常定位。

    质检只做确定性检测；需要人工或 LLM 复核的字段由后续审核队列处理。
    """
    pages = pages if pages is not None else split_pages(markdown)
    tables = tables if tables is not None else extract_tables(markdown)
    checks: dict[str, Any] = {
        "chinese_ratio": _overall_chinese_ratio(pages),
        "noise_ratio": _overall_noise_ratio(pages),
        "page_continuity": _page_continuity(pages),
        "heading_level_jumps": _heading_level_jumps(headings),
        "table_consistency": _table_consistency(tables),
        "archaeological identifiers": _archaeological_identifier_count(markdown),
    }

    score = 100
    score -= _deficiency_penalty(checks["chinese_ratio"], good_above=0.5)
    score -= _ratio_penalty(checks["noise_ratio"], good_below=0.03)
    score -= 0 if checks["page_continuity"]["status"] == "pass" else 12
    score -= min(15, checks["heading_level_jumps"] * 4)
    score -= 0 if checks["table_consistency"]["status"] == "pass" else 8
    if checks["archaeological identifiers"] == 0:
        score -= 3
    score = max(0, min(100, score))
    status = "excellent" if score >= 90 else "usable" if score >= 75 else "suspicious" if score >= 55 else "poor" if score >= 30 else "failed"
    return QualityReport(
        score=score,
        status=status,
        checks=checks,
        page_scores=[{"source_page_index": page.source_page_index, "score": page.quality_score or 0} for page in pages],
    )


def _fill_page_statistics(record: PageRecord) -> None:
    text = record.text
    record.has_table = "|" in text
    record.has_image = bool(IMAGE_RE.search(text))
    record.chinese_ratio = _chinese_ratio(text)
    record.noise_ratio = _noise_ratio(text)
    score = 100
    score -= _deficiency_penalty(record.chinese_ratio, good_above=0.5)
    score -= _ratio_penalty(record.noise_ratio, good_below=0.03)
    if not record.has_page_number:
        score -= 5
    record.quality_score = max(0, min(100, score))


def _detect_printed_page(text: str, *, fallback: int) -> tuple[int | None, bool]:
    for line in text.splitlines()[:3] + text.splitlines()[-3:]:
        match = PRINTED_PAGE_RE.match(line)
        if match:
            value = match.group(1) or match.group(2)
            return int(value), True
    return fallback, False


def _remove_duplicate_headings(headings: list[HeadingRecord]) -> list[HeadingRecord]:
    result = []
    seen = set()
    for heading in headings:
        key = (heading.normalized_title, heading.level)
        if key in seen:
            continue
        seen.add(key)
        result.append(heading)
    return result


def _is_structural_line(line: str) -> bool:
    return bool(
        MARKDOWN_HEADING_RE.match(line)
        or PAGE_MARKER_RE.search(line)
        or line.startswith(("|", "!", "-", "*", ">"))
        or CHINESE_HEADING_RULES[0][0].match(line)
        or CHINESE_HEADING_RULES[1][0].match(line)
    )


def _is_toc_fragment(line: str) -> bool:
    return bool(re.search(r".{2,}(?:\.|…){2,}\s*\d+\s*$", line))


def _ends_sentence(line: str) -> bool:
    return line.rstrip().endswith(("。", "！", "？", "；", "：", ".", "!", "?", ";", ":"))


def _flush_joined_paragraph(paragraph: list[str], output: list[str]) -> None:
    if paragraph:
        output.append("".join(paragraph))
        paragraph.clear()


def _build_table_record(lines: list[str], page: int, number: int) -> TableRecord:
    header = [cell.strip() for cell in lines[0].strip().strip("|").split("|")]
    data_rows = lines[2:]
    all_cells = [cell.strip() for row in data_rows for cell in row.strip().strip("|").split("|")]
    empty_count = sum(1 for cell in all_cells if not cell)
    denominator = len(all_cells) or 1
    return TableRecord(
        table_number=f"table-{number}",
        table_title=None,
        page_start=page,
        page_end=page,
        markdown_table="\n".join(lines),
        column_names=header,
        row_count=len(data_rows),
        column_count=len(header),
        empty_cell_ratio=round(empty_count / denominator, 4),
        has_header=bool(header),
    )


def _chinese_ratio(text: str) -> float:
    chars = [char for char in text if not char.isspace()]
    if not chars:
        return 0.0
    chinese = sum(1 for char in chars if "\u4e00" <= char <= "\u9fff")
    return round(chinese / len(chars), 4)


def _noise_ratio(text: str) -> float:
    chars = [char for char in text if not char.isspace()]
    if not chars:
        return 0.0
    noise = sum(1 for char in chars if char in "\ufffd\u0000\u0001\u0002\u0003")
    return round(noise / len(chars), 4)


def _overall_chinese_ratio(pages: list[PageRecord]) -> float:
    return round(sum(page.chinese_ratio or 0 for page in pages) / len(pages), 4) if pages else 0.0


def _overall_noise_ratio(pages: list[PageRecord]) -> float:
    return round(sum(page.noise_ratio or 0 for page in pages) / len(pages), 4) if pages else 0.0


def _ratio_penalty(value: float, *, good_below: float) -> int:
    if value <= good_below:
        return 0
    return min(30, int((value - good_below) * 100))


def _deficiency_penalty(value: float, *, good_above: float) -> int:
    if value >= good_above:
        return 0
    return min(30, int((good_above - value) * 100))


def _page_continuity(pages: list[PageRecord]) -> dict[str, Any]:
    source_indexes = [page.source_page_index for page in pages]
    expected = list(range(1, len(pages) + 1))
    missing_page_numbers = [page.source_page_index for page in pages if page.page_number is None]
    status = "pass" if source_indexes == expected and not missing_page_numbers else "warning"
    return {"status": status, "source_indexes": source_indexes, "missing_page_numbers": missing_page_numbers}


def _heading_level_jumps(headings: list[HeadingRecord]) -> int:
    jumps = 0
    previous = 0
    for heading in headings:
        if previous and heading.level - previous > 1:
            jumps += 1
        previous = heading.level
    return jumps


def _table_consistency(tables: list[TableRecord]) -> dict[str, Any]:
    invalid = [
        index + 1
        for index, table in enumerate(tables)
        if table.column_count == 0 or any(len(row.split("|")) - 2 != table.column_count for row in table.markdown_table.splitlines()[2:])
    ]
    return {"status": "pass" if not invalid else "warning", "invalid_tables": invalid}


def _archaeological_identifier_count(text: str) -> int:
    patterns = [
        r"ZK-\d+",
        r"\d{4}[ⅤV][A-Z]?\d+",
        r"\b[A-Z]+\d+\b",
    ]
    return sum(len(re.findall(pattern, text, flags=re.IGNORECASE)) for pattern in patterns)
