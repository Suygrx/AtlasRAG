"""Small render layer that keeps prompt contracts close to their metadata."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from string import Formatter
from typing import Any


class PromptRenderError(ValueError):
    """Raised when caller arguments do not match the template contract."""


@dataclass(frozen=True)
class PromptTemplate:
    """An immutable prompt contract used through the central registry."""

    name: str
    template: str
    version: int
    description: str = ""

    @property
    def placeholders(self) -> frozenset[str]:
        fields = {
            field_name
            for _, field_name, _, _ in Formatter().parse(self.template)
            if field_name
        }
        return frozenset(fields)

    def render(self, **values: Any) -> str:
        expected = set(self.placeholders)
        provided = set(values)
        missing = expected - provided
        extra = provided - expected
        if missing or extra:
            details = []
            if missing:
                details.append(f"missing={sorted(missing)}")
            if extra:
                details.append(f"extra={sorted(extra)}")
            raise PromptRenderError(
                f"prompt {self.name!r} arguments mismatch: {', '.join(details)}"
            )
        return self.template.format(**values)


class PromptRegistry:
    """Named prompt access with argument validation."""

    def __init__(self, templates: Iterable[PromptTemplate] = ()):
        self._templates: dict[str, PromptTemplate] = {}
        for template in templates:
            self.register(template)

    def register(self, template: PromptTemplate) -> PromptTemplate:
        if template.name in self._templates:
            raise ValueError(f"duplicate prompt: {template.name}")
        self._templates[template.name] = template
        return template

    def get(self, name: str) -> PromptTemplate:
        try:
            return self._templates[name]
        except KeyError as exc:
            raise KeyError(f"unknown prompt: {name}") from exc

    def render(self, name: str, **values: Any) -> str:
        return self.get(name).render(**values)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._templates))
