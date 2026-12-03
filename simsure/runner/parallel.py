"""Run one object per subprocess, because a worker that dies must cost one object.

A `multiprocessing.Pool` cannot survive a worker dying: when a worker is killed abruptly
(a segfault in CoACD, EGL or MuJoCo, or the OOM killer) the Pool spawns a replacement and
the task that died never produces a result, so `imap` waits forever.
`ProcessPoolExecutor` detects the death but fails the whole pool (`BrokenProcessPool`).
With a subprocess per object a crash is a non-zero exit to record and a hang is a timeout
to kill. The interpreter start (~0.2 s) is noise against objects that take minutes, and
a fresh interpreter uses no more memory than a forked Pool worker.

Memory grows superlinearly with the hull count of the worst object, so bound the
concurrency (`--workers 1` with a wider array) rather than paying the tail on every task.
The OOM-killed ids are not a population to size memory from: the cgroup is shared by
parent and children, so the kernel kills whichever process allocates next, not the one
responsible.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence

#: A crashed child's exit code is negative (the signal). -11 is SIGSEGV, -9 SIGKILL
#: (usually the OOM killer), -6 SIGABRT. These are the three ways a C extension takes the
#: interpreter down without raising an exception.
_SIGNALS = {-11: "SIGSEGV", -9: "SIGKILL (OOM killer?)", -6: "SIGABRT",
            -7: "SIGBUS", -4: "SIGILL", -8: "SIGFPE"}


class Budget(BaseException):
    """An object used up its wall-clock budget. A BaseException, so no `except Exception`
    on the way up (a gate's own guard, a per-arm guard) swallows it: the one-shot alarm
    would not fire again."""


@contextlib.contextmanager
def wall_clock(seconds: int) -> Iterator[None]:
    """Raise :class:`Budget` in the block after ``seconds`` (SIGALRM). Off the main
    thread, or without SIGALRM, there is no budget: the parent's kill timer is then the
    only guard."""
    import signal

    def _blown(signum, frame):
        raise Budget(f"exceeded the {seconds}s per-object budget")

    try:
        signal.signal(signal.SIGALRM, _blown)
        signal.alarm(int(seconds))
    except (ValueError, AttributeError):
        pass
    try:
        yield
    finally:
        try:
            signal.alarm(0)
        except (ValueError, AttributeError):
            pass


def _describe(code: int, stderr: str) -> str:
    how = _SIGNALS.get(code, f"exit {code}")
    tail = stderr.strip().splitlines()[-3:]
    return f"worker died ({how})" + (f": {' / '.join(tail)}" if tail else "")


def run_objects(
    oids: Sequence[str],
    *,
    module: str,
    argv_for: Callable[[str, str], list[str]],
    workers: int,
    timeout_s: float | None,
    fallback: Callable[[str, str], dict],
    env: dict | None = None,
) -> Iterable[dict]:
    """Yield one record per oid, in completion order. Never raises for one object.

    `argv_for(oid, result_path)` returns the CLI that makes the child write its record
    as JSON to `result_path`. `fallback(oid, why)` builds the record for an object
    whose child died or timed out, so a crash is DATA (a row saying what happened)
    rather than a gap that a later reader would have to notice on its own.
    """
    e = dict(os.environ)
    e.update(env or {})
    # The child is one object; the thread pool is the parallelism. Without this each
    # child sizes its own BLAS pool to the NODE's core count, not to our cgroup.
    e.setdefault("OMP_NUM_THREADS", "1")
    e.setdefault("MKL_NUM_THREADS", "1")

    def _one(oid: str) -> dict:
        # The prefix is cosmetic (it makes /tmp readable while a run is live), so it
        # must not be able to fail. An Artiverse id is `<category>/<source>/<id>`, and
        # a path separator in `oid[:8]` would make mkdtemp raise FileNotFoundError.
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", oid)[:16] or "obj"
        td = tempfile.mkdtemp(prefix=f"obj-{safe}-")
        dst = os.path.join(td, "result.json")
        try:
            try:
                r = subprocess.run([sys.executable, "-W", "ignore", "-m", module,
                                    *argv_for(oid, dst)],
                                   timeout=timeout_s, capture_output=True, env=e)
            except subprocess.TimeoutExpired:
                return fallback(oid, f"timeout: worker exceeded {timeout_s:g}s and was killed")
            if r.returncode != 0 and not os.path.exists(dst):
                return fallback(oid, _describe(r.returncode,
                                               r.stderr.decode(errors="replace")))
            if not os.path.exists(dst):
                return fallback(oid, "worker wrote no result")
            try:
                return json.loads(Path(dst).read_text())
            except Exception as exc:                                 # noqa: BLE001
                return fallback(oid, f"unreadable result ({type(exc).__name__})")
        finally:
            import shutil
            shutil.rmtree(td, ignore_errors=True)

    if workers <= 1:
        for oid in oids:
            yield _one(oid)
        return
    # Threads, not processes: each thread only waits on a subprocess, so the GIL is
    # never the constraint and a dead child is an exit code rather than a lost task.
    with ThreadPoolExecutor(workers) as pool:
        yield from pool.map(_one, oids)
