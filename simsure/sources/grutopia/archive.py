"""Read the GRScenes zips without downloading them.

The release is two archives on HuggingFace (`InternRobotics/GRScenes`, public, no
token): `commercial_scenes.zip` (23.8 GB, one part) and `home_scenes` (51.5 GB, a
**PKWARE split archive**: `.z01` + `.z02` + `.zip`, 20 GiB per part with the central
directory on the last one). Together they are 75 GB on the wire and ~128 GB unpacked,
and the part of them we want (the 1,977 articulated objects) is 25 GB.

So we never download either. HF serves range requests, the central directory is
24 + 36 MB, and every object is four contiguous entries under
`models/object/articulated/<category>/<oid>/`. `simsure fetch grutopia` (the catalog
build) pays the two CD reads once; after that any object is two range requests.

**stdlib `zipfile` cannot read the home archive.** It self-corrects a *prepended-data*
offset (`concat = eocd_pos - size_cd - offset_cd`), which happens to land on the right
value for the last disk and is then added to **every** entry's header offset. So the
80 % of entries living on `.z01` / `.z02` are read at an offset 40 GiB too high. A
split archive is not a concatenation with a prefix; the entry's `disk` field is part of
its address. Hence the central directory is parsed here, keeping `disk` per entry, and
an absolute offset is `disk * PART_SIZE + local_header_offset`.

ZIP64 is mandatory at this size and both archives use it: the fixed central-directory
header carries `0xFFFFFFFF` sentinels and the real size/offset/disk sit in the `0x0001`
extra field. Reading the fixed field alone yields offset 4,294,967,295 for everything,
which decodes as garbage rather than failing. :func:`_zip64_extra` is what makes the
addresses real.
"""
from __future__ import annotations

import io
import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

REPO = "InternRobotics/GRScenes"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main/scenes/GRScenes-100/"

#: `zip -s` split size. Both non-final parts are exactly this, and an entry's absolute
#: offset is `disk * PART_SIZE + header_offset`.
PART_SIZE = 20 * 1024**3

#: archive -> the parts in disk order, with their exact sizes (checked on a local
#: mirror, and what makes a truncated download detectable rather than silent).
ARCHIVES: dict[str, list[tuple[str, int]]] = {
    "home": [
        ("home_scenes.z01", 21474836480),
        ("home_scenes.z02", 21474836480),
        ("home_scenes.zip", 7999812294),
    ],
    "commercial": [
        ("commercial_scenes.zip", 23792807959),
    ],
}

#: The unzip root inside each archive (`home_scenes.zip` unpacks to `home_scenes/`).
ROOTS = {"home": "home_scenes", "commercial": "commercial_scenes"}

U32, U16 = 0xFFFFFFFF, 0xFFFF


@dataclass(frozen=True)
class Entry:
    """One central-directory record, with the address stdlib zipfile gets wrong."""
    name: str
    csize: int
    usize: int
    disk: int
    off: int
    method: int

    @property
    def abs_off(self) -> int:
        """Local-header offset in whole-archive coordinates."""
        return self.disk * PART_SIZE + self.off


# --------------------------------------------------------------------------- #
# byte sources
# --------------------------------------------------------------------------- #
class _Source:
    """A read-only span reader over an archive's parts, in whole-archive coords."""

    def __init__(self, archive: str) -> None:
        self.archive = archive
        self.parts = ARCHIVES[archive]
        self.total = sum(sz for _, sz in self.parts)
        self.bytes_fetched = 0

    def read(self, start: int, n: int) -> bytes:
        chunks, base = [], 0
        end = start + n - 1
        for i, (name, size) in enumerate(self.parts):
            lo, hi = base, base + size - 1
            if start <= hi and end >= lo:
                first, last = max(start, lo) - base, min(end, hi) - base
                blob = self._part_read(i, name, first, last)
                chunks.append(blob)
                self.bytes_fetched += len(blob)
            base += size
        return b"".join(chunks)

    def _part_read(self, i: int, name: str, first: int, last: int) -> bytes:
        raise NotImplementedError


class RemoteArchive(_Source):
    """Range requests against HuggingFace."""

    def __init__(self, archive: str) -> None:
        super().__init__(archive)
        import requests
        self._s = requests.Session()
        try:                                   # public dataset; a token is optional
            from huggingface_hub import get_token
            tok = get_token()
            if tok:
                self._s.headers["Authorization"] = f"Bearer {tok}"
        except Exception:                                            # noqa: BLE001
            pass

    #: HuggingFace answers a burst of range requests with 429, so honour Retry-After,
    #: else back off by doubling.
    RETRIES_429 = 8

    def _part_read(self, i: int, name: str, first: int, last: int) -> bytes:
        import time
        for k in range(self.RETRIES_429 + 1):
            r = self._s.get(BASE + name, headers={"Range": f"bytes={first}-{last}"},
                            timeout=600)
            if r.status_code != 429 or k == self.RETRIES_429:
                break
            ra = r.headers.get("Retry-After", "")
            time.sleep(min(float(ra) if ra.isdigit() else 2.0 * 2 ** k, 300.0))
        r.raise_for_status()
        return r.content


class LocalArchive(_Source):
    """The same coordinates, read from a downloaded mirror of the parts."""

    def __init__(self, archive: str, parts_dir: Path) -> None:
        super().__init__(archive)
        self.dir = Path(parts_dir)
        self._fh: dict[int, io.BufferedReader] = {}

    def _part_read(self, i: int, name: str, first: int, last: int) -> bytes:
        fh = self._fh.get(i)
        if fh is None:
            fh = self._fh[i] = open(self.dir / name, "rb")
        fh.seek(first)
        return fh.read(last - first + 1)

    def close(self) -> None:
        for fh in self._fh.values():
            fh.close()
        self._fh.clear()


def parts_dir() -> Path:
    """Where a downloaded mirror of the zip parts lives: `[sources.grutopia] parts`,
    default `<cache root>/grscenes`."""
    from simsure.sources import _roots
    return Path(_roots.get("grutopia", "parts", _roots.cache_root() / "grscenes"))


def parts_available(archive: str, d: Path | None = None) -> bool:
    d = Path(d) if d is not None else parts_dir()
    return all((d / n).exists() and (d / n).stat().st_size == sz
               for n, sz in ARCHIVES[archive])


def open_source(archive: str, prefer_local: bool = True) -> _Source:
    """A byte source for `archive`: the local mirror when complete, else HTTP."""
    if prefer_local and parts_available(archive):
        return LocalArchive(archive, parts_dir())
    return RemoteArchive(archive)


# --------------------------------------------------------------------------- #
# central directory
# --------------------------------------------------------------------------- #
def _zip64_extra(extra: bytes, usz: int, csz: int, off: int, disk: int):
    """Pull back the fields ZIP64 moved into the 0x0001 extra field.

    Order is fixed and each field is present only if its fixed-header counterpart
    held the sentinel. So this must be read positionally, conditionally, in this
    order. Reading all four unconditionally is the classic way to get a plausible
    wrong offset.
    """
    p = 0
    while p + 4 <= len(extra):
        hid, hsz = struct.unpack_from("<HH", extra, p)
        body, p = extra[p + 4:p + 4 + hsz], p + 4 + hsz
        if hid != 0x0001:
            continue
        q = 0
        if usz == U32:
            usz, q = struct.unpack_from("<Q", body, q)[0], q + 8
        if csz == U32:
            csz, q = struct.unpack_from("<Q", body, q)[0], q + 8
        if off == U32:
            off, q = struct.unpack_from("<Q", body, q)[0], q + 8
        if disk == U16 and q + 4 <= len(body):
            disk = struct.unpack_from("<I", body, q)[0]
        break
    return usz, csz, off, disk


def _eocd(src: _Source) -> tuple[int, int, int, int]:
    """(cd_disk, cd_offset, cd_size, n_entries), following the ZIP64 locator."""
    tail = src.read(max(0, src.total - 1_000_000), min(1_000_000, src.total))
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise ValueError("no end-of-central-directory record")
    _nd, cddisk, _nt, ntot, cdsize, cdoff, _c = struct.unpack_from("<HHHHIIH", tail, i + 4)
    j = tail.rfind(b"PK\x06\x07")
    if j >= 0:
        # The locator's offset is disk-relative like every other zip offset, and its
        # disk field is the one that says which. Reading it as absolute lands 40 GiB
        # early on the home archive, finds no `PK\x06\x06`, and silently leaves the
        # 16-bit sentinels in place, which then parses as an empty archive.
        z64disk, z64off, _n = struct.unpack_from("<IQI", tail, j + 4)
        h = src.read(z64disk * PART_SIZE + z64off, 56)
        if h[:4] == b"PK\x06\x06":
            (_sz, _a, _b, _nd, cddisk, _nt, ntot, cdsize, cdoff) = \
                struct.unpack_from("<QHHIIQQQQ", h, 4)
    return cddisk, cdoff, cdsize, ntot


def read_central_directory(archive: str, prefer_local: bool = True) -> list[Entry]:
    """Every entry in `archive`, addressed correctly across split parts."""
    src = open_source(archive, prefer_local)
    cddisk, cdoff, cdsize, ntot = _eocd(src)
    buf = src.read(cddisk * PART_SIZE + cdoff, cdsize)
    out, p = [], 0
    while p + 46 <= len(buf) and buf[p:p + 4] == b"PK\x01\x02":
        (_s, _vmb, _vne, _f, meth, _mt, _md, _crc, csz, usz,
         nlen, elen, clen, dstart, _ia, _ea, lho) = struct.unpack_from(
            "<IHHHHHHIIIHHHHHII", buf, p)
        name = buf[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        extra = buf[p + 46 + nlen:p + 46 + nlen + elen]
        usz, csz, lho, dstart = _zip64_extra(extra, usz, csz, lho, dstart)
        out.append(Entry(name, csz, usz, dstart, lho, meth))
        p += 46 + nlen + elen + clen
    if len(out) != ntot:
        raise ValueError(f"{archive}: parsed {len(out)} entries, EOCD claims {ntot}")
    return out


def extract(archive: str, entry: Entry, dest: Path, src: _Source | None = None) -> int:
    """Write one entry to `dest`. Returns bytes written.

    Two range requests: the local header and the payload. The local header's
    name/extra lengths are the only way to find where the data starts (the central
    directory's copies can differ).
    """
    src = src or open_source(archive)
    hdr = src.read(entry.abs_off, 30)
    if hdr[:4] != b"PK\x03\x04":
        raise ValueError(f"{entry.name}: bad local header {hdr[:4]!r} "
                         f"at disk {entry.disk} off {entry.off}")
    nlen, elen = struct.unpack_from("<HH", hdr, 26)
    raw = src.read(entry.abs_off + 30 + nlen + elen, entry.csize)
    blob = raw if entry.method == 0 else zlib.decompressobj(-15).decompress(raw)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes(blob)                       # write-then-replace: a failed write must not truncate
    os.replace(tmp, dest)
    return len(blob)
