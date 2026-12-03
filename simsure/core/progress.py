"""One short line on stderr as each long step of a single-asset command starts
(`simsure refine`, `refine-urdf`, `finalize`, `verify --engine newton`: minutes with no
other output).

Off unless a command turns it on (:func:`enable`, with the asset id it prints); `--quiet`
keeps it off. Batch runs (`simsure run`) and library calls never print it. stdout is
untouched: scripts parse it.
"""
from __future__ import annotations

import sys
import time

_label: str | None = None
_t0 = 0.0


def enable(label: str | None) -> None:
    """Print steps as `[<label> m:ss] ...` from now on; None turns it off."""
    global _label, _t0
    _label, _t0 = label, time.time()


def step(what: str) -> None:
    """`[<label> 1:05] <what>` on stderr, when enabled."""
    if _label is not None:
        s = int(time.time() - _t0)
        print(f"[{_label} {s // 60}:{s % 60:02d}] {what}", file=sys.stderr, flush=True)
