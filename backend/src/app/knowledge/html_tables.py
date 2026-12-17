"""Convert MinerU HTML tables into Markdown tables.

MinerU emits HTML for tables containing merged cells because Markdown tables
cannot represent rowspan/colspan. The retrieval pipeline expects pipe tables,
so this module expands merged cells into a rectangular grid before publishing
a document to chunking and indexing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from html import unescape
from html.parser import HTMLParser

_TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table>", re.IGNORECASE | re.DOTALL)
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*$")
_MAX_SPAN = 500


@dataclass
class _Cell:
    text: str
    rowspan: int
    colspan: int
    is_header: bool = False


class _TableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[_Cell]] = []
        self._current_cell: _Cell | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = {key.lower(): value for key, value in attrs}
        if tag.lower() == "tr":
            self._finish_cell()
            self.rows.append([])
        elif tag.lower() in {"td", "th"}:
            self._finish_cell()
            self._current_cell = _Cell(
                text="",
                rowspan=_span(attributes.get("rowspan")),
                colspan=_span(attributes.get("colspan")),
                is_header=tag.lower() == "th",
            )
        elif tag.lower() == "img" and self._current_cell is not None:
            alt = _clean_text(attributes.get("alt") or "")
            self._current_cell.text += f"[图:{alt}]" if alt else "[图]"
        elif tag.lower() == "br" and self._current_cell is not None:
            self._current_cell.text += " "

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in {"td", "th"} or tag == "tr":
            self._finish_cell()

    def handle_data(self, data: str) -> None:
        if self._current_cell is not None:
            self._current_cell.text += data

    def close(self) -> None:
        super().close()
        self._finish_cell()

    def _finish_cell(self) -> None:
        if self._current_cell is None:
            return
        if not self.rows:
            self.rows.append([])
        self.rows[-1].append(
            _Cell(
                text=_clean_text(self._current_cell.text),
                rowspan=self._current_cell.rowspan,
                colspan=self._current_cell.colspan,
                is_header=self._current_cell.is_header,
            )
        )
        self._current_cell = None


def normalize_html_tables(markdown: str) -> str:
    """Normalize HTML and separator-less OCR tables for retrieval chunking."""
    markdown = _TABLE_RE.sub(
        lambda match: f"\n\n{html_table_to_markdown(match.group(0))}\n\n",
        markdown,
    )
    return _normalize_pipe_tables(markdown)


def _normalize_pipe_tables(markdown: str) -> str:
    lines = _merge_adjacent_header_only_tables(markdown.splitlines())
    output: list[str] = []
    index = 0
    while index < len(lines):
        if not _TABLE_ROW_RE.match(lines[index]):
            output.append(lines[index])
            index += 1
            continue

        start = index
        while index < len(lines) and _TABLE_ROW_RE.match(lines[index]):
            index += 1
        table_lines = lines[start:index]
        if not any(_TABLE_SEPARATOR_RE.match(line) for line in table_lines[1:]):
            column_count = max((_pipe_column_count(line) for line in table_lines), default=1)
            output.extend([_markdown_row([f"列{number + 1}" for number in range(column_count)]), _separator_row(column_count)])
        output.extend(table_lines)
    return "\n".join(output).strip("\r\n") + "\n" if output else ""


def _merge_adjacent_header_only_tables(lines: list[str]) -> list[str]:
    """Rejoin MinerU tables that were split between header and data rows."""
    output: list[str] = []
    index = 0
    while index < len(lines):
        if not _TABLE_ROW_RE.match(lines[index]):
            output.append(lines[index])
            index += 1
            continue

        start = index
        while index < len(lines) and _TABLE_ROW_RE.match(lines[index]):
            index += 1
        table_lines = lines[start:index]
        next_start = _next_pipe_table_start(lines, index)
        if next_start is not None:
            next_index = next_start
            while next_index < len(lines) and _TABLE_ROW_RE.match(lines[next_index]):
                next_index += 1
            next_table = lines[next_start:next_index]
            merged = _merge_header_and_data_tables(table_lines, next_table)
            if merged is not None:
                output.extend(merged)
                index = next_index
                continue
        output.extend(table_lines)
    return output


def _next_pipe_table_start(lines: list[str], index: int) -> int | None:
    cursor = index
    while cursor < len(lines) and not lines[cursor].strip():
        cursor += 1
    return cursor if cursor < len(lines) and _TABLE_ROW_RE.match(lines[cursor]) else None


def _merge_header_and_data_tables(header_table: list[str], data_table: list[str]) -> list[str] | None:
    if len(data_table) > 1 and _TABLE_SEPARATOR_RE.match(data_table[1]):
        if not _is_generic_header(data_table[0]):
            return None
        data_rows = data_table[2:]
    else:
        data_rows = data_table
    if not data_rows:
        return None

    if len(header_table) == 1:
        header_count = _pipe_column_count(header_table[0])
        header = None
    elif len(header_table) == 2 and _TABLE_SEPARATOR_RE.match(header_table[1]):
        header_count = _pipe_column_count(header_table[0])
        header = _pipe_cells(header_table[0])
    else:
        return None
    data_count = max((_pipe_column_count(line) for line in data_rows), default=0)
    if data_count not in {header_count, header_count + 1}:
        return None

    if header is None:
        header = [f"列{number + 1}" for number in range(data_count)]
    if data_count == header_count + 1:

        header.insert(1, "")
    return [_markdown_row(header), _separator_row(data_count), *data_rows]


def _is_generic_header(line: str) -> bool:
    return all(re.fullmatch(r"列\d+", cell) for cell in _pipe_cells(line))


def _pipe_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def html_table_to_markdown(table_html: str) -> str:
    parser = _TableParser()
    parser.feed(table_html)
    parser.close()
    source_rows = [row for row in parser.rows if row]
    if not source_rows:
        return ""

    grid: dict[int, dict[int, str]] = {}
    for row_index, row in enumerate(source_rows):
        column_index = 0
        for cell in row:
            while column_index in grid.setdefault(row_index, {}):
                column_index += 1
            for row_offset in range(cell.rowspan):
                for column_offset in range(cell.colspan):
                    grid.setdefault(row_index + row_offset, {})[column_index + column_offset] = cell.text
            column_index += cell.colspan

    row_count = len(grid)
    column_count = max((len(columns) for columns in grid.values()), default=0)
    if row_count == 0 or column_count == 0:
        return ""


    while column_count > 1 and all(not grid[row].get(column_count - 1) for row in range(row_count)):
        column_count -= 1

    first_row = source_rows[0]
    use_first_row_as_header = all(cell.is_header for cell in first_row) or _looks_like_header(first_row)
    data_start = 1 if use_first_row_as_header else 0
    if use_first_row_as_header:
        header_values = [grid[0].get(column, "") or f"列{column + 1}" for column in range(column_count)]
    else:
        header_values = [f"列{column + 1}" for column in range(column_count)]

    lines = [_markdown_row(header_values)]
    lines.append("|" + "|".join(["---"] * column_count) + "|")
    lines.extend(
        _markdown_row([grid[row].get(column, "") for column in range(column_count)])
        for row in range(data_start, row_count)
    )
    return "\n".join(lines)


def _span(value: str | None) -> int:
    try:
        parsed = int(str(value or "1"))
    except ValueError:
        return 1
    return min(max(parsed, 1), _MAX_SPAN)


def _clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", unescape(value)).strip()


def _markdown_row(values: list[str]) -> str:
    return "|" + "|".join(value.replace("|", "｜") for value in values) + "|"


def _separator_row(column_count: int) -> str:
    return "|" + "|".join(["---"] * column_count) + "|"


def _pipe_column_count(line: str) -> int:
    return max(len(line.strip().strip("|").split("|")), 1)


def _looks_like_header(row: list[_Cell]) -> bool:
    """Distinguish label rows from merged data rows in MinerU td-only tables."""
    return len(row) >= 2 and all(
        cell.rowspan == 1
        and cell.colspan == 1
        and len(cell.text) <= 30
        and not re.search(r"\d", cell.text)
        for cell in row
    )
