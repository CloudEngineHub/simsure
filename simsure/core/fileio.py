"""Atomic file writes: `open(path, "w")` truncates first, so a crash or a full disk
mid-write leaves an empty file. These write `<path>.tmp` and `os.replace` it over."""
from __future__ import annotations

import json
import os
from pathlib import Path


def atomic_write(path: str | Path, text: str) -> None:
    """Write ``text`` to ``path`` (parents created); readers see the old file or the new."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_json(path: str | Path, obj) -> None:
    """:func:`atomic_write` of ``obj`` as the records' JSON (indent 1, ``default=str``)."""
    atomic_write(path, json.dumps(obj, indent=1, default=str))
