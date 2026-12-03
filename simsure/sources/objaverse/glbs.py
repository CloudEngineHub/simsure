"""Fetch Objaverse GLBs from the original dataset (HF `allenai/objaverse`), one HTTPS GET
per uid, into the flat GLB cache `[sources.objaverse] glb_cache` (`<uid>.glb`).

Nothing is re-hosted: the uid -> repo path index (`object-paths.json.gz`) and every GLB
come from the dataset repo. The user's own HF token (``HF_TOKEN`` or the hub login) is
sent for the higher rate limit; without one the requests are anonymous.

`simsure fetch objaverse_art|objaverse_rigid --ids F` drives `fetch`.
"""
from __future__ import annotations

import concurrent.futures as cf
import gzip
import json
import os
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

from simsure.sources import _roots


def glb_cache() -> Path:
    """`[sources.objaverse] glb_cache`, else
    `<cache root>/objaverse_glbs`."""
    return Path(_roots.get("objaverse", "glb_cache", _roots.cache_root() / "objaverse_glbs"))


def object_paths() -> Path:
    """Where the uid -> repo path index is kept (downloaded on first use)."""
    return glb_cache() / "object-paths.json.gz"


BASE = "https://huggingface.co/datasets/allenai/objaverse/resolve/main/"
#: HF serves the default urllib agent a redirect loop often enough to matter
UA = {"User-Agent": "curl/8"}
GLTF_MAGIC = b"glTF"

#: Backoff for HTTP 429. Parallel anonymous workers get about half their requests
#: refused with "429 Too Many Requests" while the uids are fine. A 429 is the server
#: asking for time, so it is retried after `Retry-After` (or an exponential wait)
#: instead of being recorded as a failed object.
MAX_429_TRIES = 8


def _auth_headers() -> dict[str, str]:
    """The user's own HF token, sent only to huggingface.co, for the higher
    authenticated rate limit. Absent token -> anonymous."""
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        try:
            from huggingface_hub import get_token
            tok = get_token()
        except Exception:                     # noqa: BLE001 -- no hub lib, no token
            tok = None
    return {**UA, "Authorization": f"Bearer {tok}"} if tok else dict(UA)


_HEADERS: dict[str, str] | None = None


def load_index(p: Path | None = None) -> dict[str, str]:
    p = Path(p) if p is not None else object_paths()
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(BASE + "object-paths.json.gz", headers=UA)
        tmp = p.with_name(p.name + ".part")
        with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as fh:
            fh.write(r.read())
        os.replace(tmp, p)
    with gzip.open(p) as fh:
        return json.load(fh)


def fetch_one(uid: str, rel: str, cache: Path | None = None,
              timeout: int = 120) -> dict:
    """One GLB, atomically. Returns a record; never raises."""
    cache = Path(cache) if cache is not None else glb_cache()
    dst = cache / f"{uid}.glb"
    if dst.exists() and dst.stat().st_size > 0:
        return {"uid": uid, "status": "already_present", "bytes": dst.stat().st_size}
    tmp = cache / f"{uid}.glb.part"
    t0 = time.time()
    global _HEADERS
    if _HEADERS is None:
        _HEADERS = _auth_headers()
    blob = None
    for attempt in range(MAX_429_TRIES):
        try:
            req = urllib.request.Request(BASE + rel, headers=_HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                blob = r.read()
            break
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == MAX_429_TRIES - 1:
                return {"uid": uid, "status": "http_error",
                        "err": f"{type(e).__name__}: {e}", "tries": attempt + 1}
            try:
                wait = float(e.headers.get("Retry-After") or 0)
            except (TypeError, ValueError):
                wait = 0.0
            # jitter so 32 workers refused together do not all return together
            time.sleep(max(wait, min(60.0, 2.0 ** attempt)) + random.random())
        except (urllib.error.URLError, OSError) as e:
            return {"uid": uid, "status": "http_error", "err": f"{type(e).__name__}: {e}"}
    if not blob.startswith(GLTF_MAGIC):
        # a 404 page, an LFS pointer, or a truncated body. None of these may reach the
        # cache: they convert and gate and then report a defect about Objaverse.
        return {"uid": uid, "status": "not_a_glb", "bytes": len(blob),
                "head": blob[:40].decode("utf-8", "replace")}
    try:
        tmp.write_bytes(blob)
        os.replace(tmp, dst)
    except OSError as e:
        tmp.unlink(missing_ok=True)
        return {"uid": uid, "status": "write_error", "err": str(e)}
    return {"uid": uid, "status": "fetched", "bytes": len(blob),
            "secs": round(time.time() - t0, 1)}



def fetch(uids: list[str], cache: Path | None = None, workers: int = 8) -> dict:
    """Download every uid missing from ``cache``. Returns ``{"by_status", "records"}``."""
    cache = Path(cache) if cache is not None else glb_cache()
    cache.mkdir(parents=True, exist_ok=True)
    idx = load_index(object_paths())
    recs = [{"uid": u, "status": "not_in_index"} for u in uids if u not in idx]
    todo = [u for u in uids if u in idx]
    with cf.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for f in cf.as_completed([ex.submit(fetch_one, u, idx[u], cache) for u in todo]):
            recs.append(f.result())
    by: dict[str, int] = {}
    for r in recs:
        by[r["status"]] = by.get(r["status"], 0) + 1
    return {"by_status": by, "records": recs}
