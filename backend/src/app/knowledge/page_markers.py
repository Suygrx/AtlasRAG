"""Inject physical page boundaries into MinerU Markdown.

MinerU's content-list sidecar keeps block order and the zero-based physical
page index.  The flattened Markdown loses that boundary, so page markers are
restored before the Markdown enters heading extraction and chunking.
"""

from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import PurePath
from typing import Any

_PAGE_MARKER_RE = re.compile(r"<!--\s*page\s*:\s*(\d+)\s*-->", re.IGNORECASE)
_ZERO_BASED_PAGE_KEYS = {"page_idx", "page_index"}
_ONE_BASED_PAGE_KEYS = {"page_no", "page_number"}
_DIRECT_TEXT_KEYS = ("text", "content", "table_body", "html", "markdown")
_CAPTION_KEYS = ("table_caption", "table_footnote", "img_caption", "img_footnote", "caption")
_MARKDOWN_NOISE_RE = re.compile(r"[\s#*>`_\[\](){}|<!/-]+")


def inject_page_markers(markdown: str, content_list: list[Any] | None) -> str:
    """Restore page markers from ordered content-list blocks.

    Matching is deliberately conservative: blocks are consumed in order, and a
    page boundary is emitted only when a block can be located in the remaining
    Markdown.  Existing markers are treated as authoritative and left intact.
    """
    if not content_list or _PAGE_MARKER_RE.search(markdown):
        return markdown

    lines = markdown.splitlines(keepends=True)
    anchors = _ordered_anchors(content_list)
    if not anchors:
        return markdown

    cursor = 0
    current_page: int | None = None
    boundary_lines: dict[int, int] = {}
    for page, text in anchors:
        line_index = _find_line(lines, text, cursor)
        if line_index is None:
            continue
        cursor = line_index + 1
        if current_page != page:
            boundary_lines[page] = line_index
            current_page = page

    if not boundary_lines:
        return markdown

    output: list[str] = []
    insertions = {line_index: page for page, line_index in boundary_lines.items()}
    for line_index, line in enumerate(lines):
        page = insertions.pop(line_index, None)
        if page is not None:
            output.append(f"<!-- page:{page} -->\n\n")
        output.append(line)
    for line_index in sorted(insertions):
        output.append(f"\n<!-- page:{insertions[line_index]} -->\n")
    return "".join(output).strip() + "\n"


def _ordered_anchors(content_list: list[Any]) -> list[tuple[int, str]]:
    anchors: list[tuple[int, str]] = []

    def visit(value: Any, inherited_page: int | None = None) -> None:
        if isinstance(value, list):
            for child in value:
                visit(child, inherited_page)
            return
        if not isinstance(value, dict):
            return

        page = _block_page(value, inherited_page)
        for key in _DIRECT_TEXT_KEYS:
            text = value.get(key)
            if isinstance(text, str) and text.strip():
                anchors.append((page, text))
        for key in _CAPTION_KEYS:
            caption = value.get(key)
            if isinstance(caption, str) and caption.strip():
                anchors.append((page, caption))
            elif isinstance(caption, list):
                for item in caption:
                    if isinstance(item, str) and item.strip():
                        anchors.append((page, item))
        image_path = value.get("img_path") or value.get("image_path")
        if isinstance(image_path, str) and image_path.strip():
            anchors.append((page, PurePath(image_path.replace("\\", "/")).name))

        for child in value.values():
            if isinstance(child, (dict, list)):
                visit(child, page)

    if content_list and isinstance(content_list[0], dict) and set(content_list[0]) <= {"pages", "items", "content_list"}:
        for key in ("pages", "items", "content_list"):
            visit(content_list[0].get(key))
    else:
        visit(content_list)

    return [(page, text) for page, text in anchors if page is not None and _normalize(text)]


def _block_page(block: dict[str, Any], inherited_page: int | None) -> int | None:
    page = inherited_page
    for key, value in block.items():
        if key in _ZERO_BASED_PAGE_KEYS and isinstance(value, int) and value >= 0:
            return value + 1
        if key in _ONE_BASED_PAGE_KEYS and isinstance(value, int) and value >= 1:
            return value
    return page


def _find_line(lines: list[str], anchor: str, start: int) -> int | None:
    normalized_anchor = _normalize(anchor)
    if len(normalized_anchor) < 2:
        return None
    for index in range(max(0, start), len(lines)):
        normalized_line = _normalize(lines[index])
        if not normalized_line:
            continue
        if normalized_anchor == normalized_line:
            return index
        if len(normalized_anchor) >= 8 and normalized_anchor in normalized_line:
            return index
        if len(normalized_line) >= 8 and normalized_line in normalized_anchor:
            return index
        minimum = min(len(normalized_anchor), len(normalized_line))
        if minimum >= 10 and SequenceMatcher(None, normalized_anchor, normalized_line).ratio() >= 0.82:
            return index
    return None


def _normalize(value: str) -> str:
    value = unicodedata.normalize("NFKC", value)
    return _MARKDOWN_NOISE_RE.sub("", value).lower()
