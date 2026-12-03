"""One short line on stderr as each long step of a single-asset command starts
(`simsure refine`, `refine-urdf`, `finalize`: minutes with no other output).

Off unless a command turns it on (:func:`enable`); `--quiet` keeps it off. Batch runs
(`simsure run`) and library calls never print it. stdout is untouched: scripts parse it.
"""
from __future__ import annotations

import sys
import time

_on = False
_t0 = 0.0


def enable(on: bool = True) -> None:
    global _on, _t0
    _on, _t0 = on, time.time()


def step(oid: str, what: str) -> None:
    """`[<oid> 1:05] <what>` on stderr, when enabled."""
    if _on:
        s = int(time.time() - _t0)
        print(f"[{oid} {s // 60}:{s % 60:02d}] {what}", file=sys.stderr, flush=True)
