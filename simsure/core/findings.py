"""`Finding`: one gate's result (pass/fail, headline value, where, detail)."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class Finding:
    """A single diagnostic result: did it pass, the headline number, and where."""

    name: str
    passed: bool
    value: float
    step: int | None = None       # first offending step (or argmax), if applicable
    time: float | None = None
    detail: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None or k in ("step",)}
