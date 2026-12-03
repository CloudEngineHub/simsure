"""`simsure fetch <source>`: download a source's files from where the source itself hosts
them. Nothing is re-hosted by SimSure: every URL below is the original dataset's.

| source | origin | per object? |
|---|---|---|
| physxverse | HF `PhysX-Omni/PhysXVerse` (3 byte splits of one zip) | yes: HTTP range reads |
| physxmobility | HF `Caoza/PhysX-Mobility` (`PhysX-Mobility.zip`, 0.9 GB) | no: one zip |
| uniphys | HF `breezexian/UniPhys-40K` (one zip per object) | yes |
| artiverse | HF `3dlg-hcvc/artiverse` (gated: request access, then log in) | no: tar.gz chunks |
| grutopia | HF `InternRobotics/GRScenes` | yes: HTTP range reads |
| simready | HF `nvidia/simready-assets` | yes: per package dir |
| palatial | HF `PalatialSim/palatial-nv-asset-library` | yes: per package dir |
| objaverse_art / objaverse_rigid | HF `allenai/objaverse` (GLBs) | yes |

Tokens: the user's own Hugging Face login (`huggingface-cli login` or ``HF_TOKEN``); a
gated source (Artiverse) also needs its access request approved on its HF page.
"""
from __future__ import annotations

import json
import os
import shutil
import tarfile
from pathlib import Path

from simsure.sources import _roots

PHYSXMOBILITY_REPO = "Caoza/PhysX-Mobility"
PHYSXMOBILITY_ZIP = "PhysX-Mobility.zip"
ARTIVERSE_REPO = "3dlg-hcvc/artiverse"
ARTIVERSE_MANIFEST = "dataset_chunks/manifest.json"
SIMREADY_REPO = "nvidia/simready-assets"
PALATIAL_REPO = "PalatialSim/palatial-nv-asset-library"
#: the Palatial revision SimSure-100K was built from
PALATIAL_REVISION = "154e2d76"


def _hf_file(repo: str, filename: str, dest: Path, revision: str | None = None) -> Path:
    """One file of a HF dataset repo into ``dest`` (keeps the repo-relative path)."""
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset",
                                local_dir=str(dest), revision=revision))


def _log(msg: str) -> None:
    print(msg, flush=True)


# ------------------------------------------------------------------------------ physxverse
def physxverse(ids: list[str] | None, out: Path | None) -> dict:
    """``ids``: stage each object (range reads) into the raw cache, or into ``out``.
    No ids: download the three split parts (113 GB) into `[sources.physxverse] parts`
    (or ``out``), which later stages read instead of the network."""
    from simsure.sources.physxverse import fetch as F
    if ids:
        return _stage_each("physxverse", ids, out)
    d = Path(out) if out is not None else F.local_parts_dir()
    for name, size in F.PARTS:
        if (d / name).is_file() and (d / name).stat().st_size == size:
            continue
        _log(f"downloading {name} ({size / 1e9:.1f} GB) -> {d}")
        _hf_file(F.REPO, name, d)
    return {"parts_dir": str(d), "complete": F.local_parts_available(d)}


# --------------------------------------------------------------------------- physxmobility
def physxmobility(ids: list[str] | None, out: Path | None) -> dict:
    """Download `PhysX-Mobility.zip` to `[sources.physxmobility] archive` (or into
    ``out``); with ``ids`` also stage them from it."""
    from simsure.sources.physxmobility import fetch as F
    dst = (Path(out) / PHYSXMOBILITY_ZIP) if out is not None else F.archive_path()
    if not dst.is_file():
        _log(f"downloading {PHYSXMOBILITY_ZIP} -> {dst}")
        got = _hf_file(PHYSXMOBILITY_REPO, PHYSXMOBILITY_ZIP, dst.parent)
        if got != dst:
            os.replace(got, dst)
    rec: dict = {"archive": str(dst)}
    if ids:
        from simsure import config
        with config.overrides({"sources.physxmobility.archive": dst}):
            rec.update(_stage_each("physxmobility", ids, out))
    return rec


# -------------------------------------------------------------------------------- uniphys
def uniphys(ids: list[str] | None, out: Path | None) -> dict:
    """Stage each object (one zip download each) into the raw cache, or into ``out``.
    No ids = all 40,014 objects (~320 GB of downloads)."""
    from simsure.sources.uniphys import fetch as F
    return _stage_each("uniphys", ids if ids else F.all_ids(), out)


# ------------------------------------------------------------------------------ artiverse
def artiverse(ids: list[str] | None, out: Path | None, *, keep_archives: bool = False) -> dict:
    """Download the tar.gz chunks that hold ``ids`` (all chunks without ids) and extract
    those objects (`data/<category>/<source>/<id>/`) into `[sources.artiverse] root` (or
    ``out``). The repo is gated: request access on its HF page and log in first."""
    root = Path(out) if out is not None else Path(
        _roots.get("artiverse", "root", _roots.cache_root() / "artiverse"))
    dl = _roots.cache_root() / "downloads" / "artiverse"
    man_p = _hf_file(ARTIVERSE_REPO, ARTIVERSE_MANIFEST, dl)
    man = json.loads(man_p.read_text())
    root.mkdir(parents=True, exist_ok=True)
    shutil.copy2(man_p, root / "manifest.json")
    want = {f"{man.get('data_dir', 'data')}/{i}" for i in ids} if ids else None
    extracted, missing = 0, set(want or ())
    for ch in man["chunks"]:
        roots = set(ch.get("roots") or ())
        if want is not None and not (roots & want):
            continue
        _log(f"downloading {ch['archive']} ({ch['archive_bytes'] / 1e9:.1f} GB)")
        tgz = _hf_file(ARTIVERSE_REPO, f"dataset_chunks/{ch['archive']}", dl)
        with tarfile.open(tgz, "r:gz") as tf:
            for m in tf:
                top = "/".join(m.name.split("/")[:4])
                if want is not None and top not in want:
                    continue
                tf.extract(m, root, filter="data")
                extracted += 1
        missing -= roots
        if not keep_archives:
            Path(tgz).unlink(missing_ok=True)
    return {"root": str(root), "files": extracted,
            "missing": sorted(x.split("/", 1)[1] for x in missing)}


# ------------------------------------------------------------------------------- grutopia
def grutopia(ids: list[str] | None, out: Path | None) -> dict:
    """No ids: build the catalog (two central-directory reads). ``ids`` (catalog keys or
    oids): stage each object by range reads into `[sources.grutopia] stage_cache` (or
    ``out``)."""
    from simsure.sources.grutopia import catalog as cat
    if not ids:
        rows = cat.build()
        return {"catalog_rows": len(rows)}
    return _stage_each("grutopia", ids, out)


# ------------------------------------------------------------------------ simready / palatial
def _packages(repo: str, ids: list[str] | None, dst: Path, patterns, revision=None) -> dict:
    from huggingface_hub import snapshot_download
    allow = None if not ids else [p for i in ids for p in patterns(i)]
    _log(f"downloading {repo} ({'all' if allow is None else len(ids)} packages) -> {dst}")
    snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(dst),
                      allow_patterns=allow, revision=revision)
    return {"root": str(dst)}


def simready(ids: list[str] | None, out: Path | None) -> dict:
    """Package dirs `<id>/...` of `nvidia/simready-assets` into `[sources.simready] root`."""
    dst = Path(out) if out is not None else Path(
        _roots.get("simready", "root", _roots.cache_root() / "simready"))
    return _packages(SIMREADY_REPO, ids, dst, lambda i: [f"{i}/*"])


def palatial(ids: list[str] | None, out: Path | None) -> dict:
    """Package dirs (`batch<k>/<id> <name>/...`) of the Palatial NV library, at the
    revision SimSure-100K used, into `[sources.palatial] root`."""
    dst = Path(out) if out is not None else Path(
        _roots.get("palatial", "root", _roots.cache_root() / "palatial"))
    return _packages(PALATIAL_REPO, ids, dst, lambda i: [f"*/{i} *", f"*/{i}/*"],
                     revision=PALATIAL_REVISION)


# ------------------------------------------------------------------------------ objaverse
def objaverse_art(ids: list[str] | None, out: Path | None) -> dict:
    """GLBs of ``ids`` (default: every object of the joint export) from `allenai/objaverse`
    into `[sources.objaverse] glb_cache` (or ``out``)."""
    from simsure.sources.objaverse import art, glbs
    return glbs.fetch(list(ids) if ids else art.all_ids(), cache=out)


def objaverse_rigid(ids: list[str] | None, out: Path | None) -> dict:
    """GLBs of ``ids`` from `allenai/objaverse` (only needed to re-emit a rigid package)."""
    from simsure.sources.objaverse import glbs
    if not ids:
        raise ValueError("objaverse_rigid: pass --ids (no id registry for rigid objects)")
    return glbs.fetch(list(ids), cache=out)


# ---------------------------------------------------------------------------------- shared
def _stage_each(source: str, ids: list[str], out: Path | None) -> dict:
    """Stage every id through the source registry (`base.stage`); one failure is recorded
    and the rest go on."""
    from simsure.sources import base
    ok, failed = [], {}
    for oid in ids:
        try:
            base.stage(source, oid, out, copy=out is not None)
            ok.append(oid)
        except Exception as e:                                       # noqa: BLE001
            failed[oid] = f"{type(e).__name__}: {e}"[:300]
            _log(f"{oid}: {failed[oid]}")
    return {"staged": len(ok), "failed": failed}


FETCHERS = {
    "physxverse": physxverse, "physxmobility": physxmobility, "uniphys": uniphys,
    "artiverse": artiverse, "grutopia": grutopia, "simready": simready,
    "palatial": palatial, "objaverse_art": objaverse_art, "objaverse_rigid": objaverse_rigid,
}
