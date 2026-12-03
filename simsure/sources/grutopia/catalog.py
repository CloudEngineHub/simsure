"""The GRScenes object library as a flat list of objects, built from the two zips.

GRScenes is released as scenes, and is described as a scene dataset. But the scenes
are symlink farms over a **shared per-object asset library**, and that library is what
SimSure needs:

    <root>/models/<object|layout>/<articulated|others>/<category>/<oid>/
        instance.usd     the object: Xform groups of meshes + PhysicsJoints
        metadata.json    material/texture references only (no physics)
        Materials/       -> a symlink to the archive-wide Materials dir

So no scene has to be opened and no prim has to be extracted from one: an object is
already an object, and `oid` is a content hash, which is also how the same wardrobe
appearing in nine scenes is stored once.

:func:`build` reads both central directories (~60 MB of range requests) and writes
`catalog.json`: one row per object with its archive, bucket, category, id, entry size
and the four entry addresses. Everything downstream addresses objects through this.

    simsure fetch grutopia                          # builds the catalog
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from simsure.sources.grutopia import archive as ar

# The full catalog: ~86K rows with four entry addresses each is ~25 MB, regenerable from
# the two central directories in about a minute, so it lives in the cache, not in the
# repo. Path: `[sources.grutopia] catalog`, default `<cache root>/grscenes/catalog.json`.

#: `simsure stage grutopia <key> --out D` writes the staged objects' rows here, in `D`, so
#: `simsure refine grutopia <key> --stage-dir D` needs no full catalog
STAGED_CATALOG = "catalog.json"

#: An object id that is the MD5 of the empty string. GRScenes uses it as the id for
#: every object whose geometry was never exported (all in `layout/articulated`, all zero
#: meshes). They are catalogued and flagged, not dropped, because "the release has N
#: empty records" is a finding.
EMPTY_MD5 = "d41d8cd98f00b204e9800998ecf8427e"


@dataclass(frozen=True)
class Obj:
    archive: str          # home | commercial
    kind: str             # object | layout
    artic: str            # articulated | others
    category: str
    oid: str
    usd_bytes: int
    entries: dict         # filename -> [disk, offset, csize, usize, method]

    @property
    def key(self) -> str:
        """Stable id across the two archives (`oid` alone collides between them)."""
        return f"{self.archive[0]}_{self.oid}"

    @property
    def is_empty(self) -> bool:
        return self.oid == EMPTY_MD5


def _rows(archive: str) -> list[Obj]:
    ents = ar.read_central_directory(archive)
    byobj: dict[tuple, dict] = defaultdict(dict)
    for e in ents:
        p = e.name.split("/")
        # <root>/models/<kind>/<artic>/<category>/<oid>/<file>
        if len(p) == 7 and p[1] == "models" and p[6]:
            byobj[(p[2], p[3], p[4], p[5])][p[6]] = e
    out = []
    for (kind, artic, cat, oid), files in byobj.items():
        usd = files.get("instance.usd")
        if usd is None:
            continue                     # not an object record
        out.append(Obj(
            archive=archive, kind=kind, artic=artic, category=cat, oid=oid,
            usd_bytes=usd.usize,
            entries={n: [e.disk, e.off, e.csize, e.usize, e.method]
                     for n, e in files.items()},
        ))
    return out


def build(dest: Path | None = None) -> list[Obj]:
    if dest is None:
        from simsure.sources import _roots
        dest = Path(_roots.get("grutopia", "catalog",
                               _roots.cache_root() / "grscenes" / "catalog.json"))
    rows: list[Obj] = []
    for a in ("home", "commercial"):
        r = _rows(a)
        print(f"{a}: {len(r):,} objects")
        rows += r
    dest.write_text(json.dumps([asdict(o) for o in rows]))
    print(f"wrote {dest}  ({len(rows):,} objects, {dest.stat().st_size/1e6:.1f} MB)")
    return rows


def load(path: Path | None = None) -> list[Obj]:
    from simsure.sources import _roots
    p = Path(path or _roots.get("grutopia", "catalog",
                                _roots.cache_root() / "grscenes" / "catalog.json"))
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: build it with `simsure fetch grutopia`")
    return [Obj(**r) for r in json.loads(p.read_text())]


def find(key: str, path: Path | None = None) -> Obj:
    """The catalog row whose key or oid is ``key``."""
    o = next((x for x in load(path) if key in (x.key, x.oid)), None)
    if o is None:
        raise KeyError(f"grutopia {key}: not in the catalog (simsure fetch grutopia)")
    return o


def add_rows(dest: Path, rows: list[Obj]) -> None:
    """Merge ``rows`` into the catalog file ``dest`` (by key; temp + rename)."""
    dest = Path(dest)
    have = {o.key: o for o in load(dest)} if dest.is_file() else {}
    have.update((o.key, o) for o in rows)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_text(json.dumps([asdict(o) for o in sorted(have.values(), key=lambda o: o.key)]))
    os.replace(tmp, dest)


def population(rows: list[Obj] | None = None, *, kind: str = "object",
               artic: str = "articulated", drop_empty: bool = True) -> list[Obj]:
    """The full population of one tier (`runner.grutopia_run` without a sample).
    Defaults to the 1,977 articulated objects."""
    rows = rows if rows is not None else load()
    out = [o for o in rows if o.kind == kind and o.artic == artic]
    if drop_empty:
        out = [o for o in out if not o.is_empty]
    return sorted(out, key=lambda o: o.key)

