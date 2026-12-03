"""Read PhysXVerse off HuggingFace without downloading all 113 GB.

The release is three 40 GiB *byte splits* of a single zip (``merge.sh`` cats them),
not independent shards -- so there is no small piece to grab. But HF serves HTTP
range requests, so we treat the parts as one virtual file, let :mod:`zipfile` read
the central directory (~41 MB), and pull only the entries we want.

Entries of a kind are stored contiguously, so :func:`bulk_read_prefix` fetches one
byte span and unpacks locally: all 8,722 finaljson = 8.2 MB, all URDFs = 5.3 MB.
"""

from __future__ import annotations

import io
import json
import struct
import zipfile
import zlib
from pathlib import Path

from simsure.sources import staging


REPO = "PhysX-Omni/PhysXVerse"
PARTS = [
    ("PhysXVerse.zip.part_aa", 42949672960),
    ("PhysXVerse.zip.part_ab", 42949672960),
    ("PhysXVerse.zip.part_ac", 26700422724),
]
TOTAL = sum(size for _, size in PARTS)
ROOT = "physxverse"

#: If the three split parts are already on disk, read them instead of the network: a
#: corpus run touches all 8,722 objects, which over HTTP is tens of thousands of range
#: requests.
#: `[sources.physxverse] parts`; default
#: `<cache root>/parts/physxverse`.
def local_parts_dir() -> Path:
    from simsure.sources import _roots
    return Path(_roots.get("physxverse", "parts", _roots.cache_root() / "parts" / "physxverse"))


def local_parts_available(d: Path | None = None) -> bool:
    d = Path(d) if d is not None else local_parts_dir()
    return all((d / name).exists() and (d / name).stat().st_size == size
               for name, size in PARTS)


#: Shared cache of *raw* staged objects — the URDF, finaljson and per-part OBJ/MTL/PNG
#: exactly as the archive stores them. Nothing converted lives here.
#:
#: The archive is immutable and addressed by object id, so the extraction (~98 zip
#: entries per object) is pure: cache it once, read it many times.
#:
#: `[sources.physxverse] cache`; "off" disables it and
#: stages per run. Default `<cache root>/raw/physxverse`.

#: bump to invalidate every cached PhysXVerse stage
STAGE_VERSION = 1


def raw_cache_dir() -> Path | None:
    """Where staged raw objects are kept, or None when caching is off. PhysX-Mobility has
    its own (`physxmobility.fetch`): the two releases share an id space only by accident."""
    from simsure.sources import _roots
    return _roots.raw_cache("physxverse")


def is_staged(oid: str, root: Path | None = None) -> bool:
    """Whether the shared cache already holds a complete stage of `oid`."""
    root = root if root is not None else raw_cache_dir()
    return root is not None and staging.marker_ok(Path(root) / oid, oid, STAGE_VERSION)


def stage_object(oid: str, fallback_root: Path) -> Path:
    """The directory to pass as ``src_root``; ``<returned>/<oid>`` is the object."""
    return staging.stage_into(oid, fallback_root, cache_root=raw_cache_dir(),
                              fetch_fn=fetch_object, version=STAGE_VERSION)


class RemoteSplitZip(io.RawIOBase):
    """Seekable read-only view over the concatenation of the HF split parts.

    Implements ``readinto`` (not ``read``): ``BufferedReader`` dispatches through
    it, and a plain ``read`` override leaves ``RawIOBase.readinto`` raising
    ``NotImplementedError``. Wrap in ``BufferedReader`` -- ``BufferedRandom``
    rejects a non-writable stream.
    """

    def __init__(self) -> None:
        import requests
        from huggingface_hub import get_token

        self._pos = 0
        self._session = requests.Session()
        token = get_token()
        if token:
            self._session.headers["Authorization"] = f"Bearer {token}"
        self._urls = [
            f"https://huggingface.co/datasets/{REPO}/resolve/main/{name}"
            for name, _ in PARTS
        ]
        self.bytes_fetched = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self._pos = offset
        elif whence == 1:
            self._pos += offset
        else:
            self._pos = TOTAL + offset
        return self._pos

    def fetch(self, start: int, end: int) -> bytes:
        """Bytes [start, end] in whole-archive coordinates, spanning parts."""
        chunks = []
        base = 0
        for (_, size), url in zip(PARTS, self._urls):
            lo, hi = base, base + size - 1
            if start <= hi and end >= lo:
                first, last = max(start, lo) - base, min(end, hi) - base
                resp = self._session.get(
                    url, headers={"Range": f"bytes={first}-{last}"}, timeout=300
                )
                resp.raise_for_status()
                chunks.append(resp.content)
                self.bytes_fetched += len(resp.content)
            base += size
        return b"".join(chunks)

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = TOTAL - self._pos
        size = min(size, TOTAL - self._pos)
        if size <= 0:
            return b""
        data = self.fetch(self._pos, self._pos + size - 1)
        self._pos += len(data)
        return data

    def readall(self) -> bytes:
        return self.read(-1)

    def readinto(self, buf) -> int:
        data = self.read(len(buf))
        buf[: len(data)] = data
        return len(data)


class LocalSplitZip(io.RawIOBase):
    """The same virtual file, read from the split parts on local disk.

    Byte-identical to :class:`RemoteSplitZip` in whole-archive coordinates, so every
    caller below works against either without knowing which it has.
    """

    def __init__(self, parts_dir: Path | None = None) -> None:
        self._pos = 0
        d = Path(parts_dir) if parts_dir else local_parts_dir()
        self._files = [open(d / name, "rb") for name, _ in PARTS]
        self.bytes_fetched = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self._pos = offset if whence == 0 else (
            self._pos + offset if whence == 1 else TOTAL + offset)
        return self._pos

    def fetch(self, start: int, end: int) -> bytes:
        """Bytes [start, end] in whole-archive coordinates, spanning parts."""
        chunks, base = [], 0
        for (_, size), fh in zip(PARTS, self._files):
            lo, hi = base, base + size - 1
            if start <= hi and end >= lo:
                first, last = max(start, lo) - base, min(end, hi) - base
                fh.seek(first)
                blob = fh.read(last - first + 1)
                chunks.append(blob)
                self.bytes_fetched += len(blob)
            base += size
        return b"".join(chunks)

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = TOTAL - self._pos
        size = min(size, TOTAL - self._pos)
        if size <= 0:
            return b""
        data = self.fetch(self._pos, self._pos + size - 1)
        self._pos += len(data)
        return data

    def readall(self) -> bytes:
        return self.read(-1)

    def readinto(self, buf) -> int:
        data = self.read(len(buf))
        buf[: len(data)] = data
        return len(data)

    def close(self) -> None:
        for fh in self._files:
            fh.close()
        super().close()


def open_archive(prefer_local: bool = True):
    """(ZipFile, raw) over the archive — local parts if we have them, else HTTP."""
    raw = LocalSplitZip() if (prefer_local and local_parts_available()) else RemoteSplitZip()
    return zipfile.ZipFile(io.BufferedReader(raw, buffer_size=1 << 20)), raw


def _unpack(blob: bytes, base: int, info: zipfile.ZipInfo) -> bytes:
    """Decode one entry out of an already-fetched span starting at ``base``."""
    start = info.header_offset - base
    name_len, extra_len = struct.unpack("<HH", blob[start + 26 : start + 30])
    head = start + 30 + name_len + extra_len
    data = blob[head : head + info.compress_size]
    if info.compress_type != zipfile.ZIP_STORED:
        data = zlib.decompress(data, -15)
    return data


def bulk_read_prefix(prefix: str, suffix: str = "") -> dict[str, bytes]:
    """All entries under ``prefix`` in one range request (they are contiguous)."""
    zf, raw = open_archive()
    infos = [
        i
        for i in zf.infolist()
        if i.filename.startswith(prefix) and i.filename.endswith(suffix) and not i.is_dir()
    ]
    if not infos:
        return {}
    lo = min(i.header_offset for i in infos)
    hi = max(i.header_offset + len(i.filename) + i.compress_size + 256 for i in infos)
    blob = raw.fetch(lo, hi - 1)
    return {i.filename: _unpack(blob, lo, i) for i in infos}


def load_index() -> tuple[dict[str, dict], dict[str, str]]:
    """(finaljson by object id, URDF text by object id) -- ~14 MB of traffic."""
    raw_json = bulk_read_prefix(f"{ROOT}/finaljson/", ".json")
    raw_urdf = bulk_read_prefix(f"{ROOT}/urdf/", ".urdf")
    meta = {Path(k).stem: json.loads(v) for k, v in raw_json.items()}
    urdf = {Path(k).stem: v.decode() for k, v in raw_urdf.items()}
    return meta, urdf


def fetch_object(oid: str, out_dir: Path) -> Path:
    """Download one object's URDF + per-part OBJ/MTL/texture into ``out_dir/oid``."""
    dest = out_dir / oid
    dest.mkdir(parents=True, exist_ok=True)
    zf, raw = open_archive()
    wanted = [
        i
        for i in zf.infolist()
        if not i.is_dir()
        and (
            i.filename.startswith(f"{ROOT}/partobj/{oid}/")
            or i.filename in (f"{ROOT}/urdf/{oid}.urdf", f"{ROOT}/finaljson/{oid}.json")
        )
    ]
    for info in wanted:
        rel = info.filename.split(f"/{oid}/", 1)[-1].split("/")[-1] if "partobj" in info.filename else Path(info.filename).name
        if "partobj" in info.filename:
            part = info.filename.split(f"/partobj/{oid}/")[1].split("/")[0]
            target = dest / "partobj" / part / rel
        else:
            target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(zf.read(info))

    # A stage that extracted nothing usable must fail, not return a directory the
    # caller will trip over later: under concurrency this can return having written no
    # finaljson, and the missing file would surface inside the converter, attributed to
    # the wrong arm. `dynamic_run.run_one` wraps this call and records a `stage:` error.
    meta = dest / f"{oid}.json"
    if not meta.exists():
        raise FileNotFoundError(
            f"{oid}: staged {len(wanted)} archive entries but no {oid}.json — the "
            f"archive index may be incomplete, or a concurrent fetch raced this one")
    return dest
