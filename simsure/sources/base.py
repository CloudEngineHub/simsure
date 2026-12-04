"""The source registry: every source SimSure reads, and the seam between it and the runners.

:data:`SPECS` holds one :class:`SourceSpec` per source: the release its converter and
records run under, its asset prefix, how it stages, whether its models carry the friction
stamp and whether it declares joints. Code that asks "which sources ..." reads it, and code
that does something per source reads a field or calls a hook of the spec (`stage_one`,
`stage_rebuild`, `priors_at_root`, `catalog`, `rigid`) rather than comparing names.

The corpus runners (`runner.static_run`, `runner.dynamic_run`) stage, convert in every
arm, gate and record. A :class:`Dataset` names the per-source part of that (staging and
the converter). So a new source is a registry entry rather than a forked runner, and the
same arm on two sources asks the same question of different data.

The release a process runs over (`[run] source`) is set with :func:`activated`, a config
override that ranks above the user's `simsure.toml`.
"""
from __future__ import annotations

import contextlib
import dataclasses
import importlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Callable, Iterator

from simsure import config as _config
from simsure.sources.staging import copy_tree


@dataclass(frozen=True)
class Dataset:
    """How to enumerate, stage and convert one corpus.

    ``stage`` returns the directory the converter should read. A dataset already
    extracted on disk returns that path unchanged and copies nothing.
    """

    #: the runner name records carry as `source` (PhysX-Mobility rides `physxverse`)
    name: str
    #: ``(oid, arm, out_root, src_root) -> Converter``
    converter_for: Callable
    #: ``(oid, dst) -> Path``: the dir holding the raw model
    stage: Callable
    #: ``(oid) -> bool``: is the raw model already local?
    is_staged: Callable
    #: ``(limit: int | None) -> list[str]``: the default object list
    ids: Callable


def _staged_dataset(spec: "SourceSpec", name: str | None = None,
                    fetch: ModuleType | None = None) -> Dataset:
    """A source whose stager (default `spec.stager`) writes the staged contract
    `refine.convert` reads. Each call runs with the spec's release active: the stagers
    pick their archive and cache roots from it."""
    fetch = fetch or spec.stager()

    def active(fn):
        def call(*a):
            with activated(spec.name):
                return fn(*a)
        return call

    @active
    def ids(limit=None):
        # The default population is the whole release; anything narrower is asked for by
        # name, or a partial run gets reported as the dataset.
        got = list(fetch.all_ids()) if hasattr(fetch, "all_ids") else list(fetch.load_index())
        return got[:limit] if limit else got

    # `fetch.<fn>` resolves at call time, so `monkeypatch.setattr(fetch, ...)` reaches it
    return Dataset(
        name=name or spec.name,
        converter_for=spec.converter_for,
        stage=active(lambda oid, dst: fetch.stage_object(oid, dst)),
        is_staged=active(lambda oid: fetch.is_staged(oid)),
        ids=ids,
    )


def _physxverse(spec: "SourceSpec") -> Dataset:
    """PhysXVerse and PhysX-Mobility (its own stager) run as one corpus: PhysX-Mobility
    records carry `physxverse`."""
    return _staged_dataset(spec, name="physxverse")


def _generic_urdf(spec: "SourceSpec") -> Dataset:
    """A user's URDF: no registry. `refine-urdf` stages it (`generic_urdf.to_source`) and
    hands the runners this dataset through `staged_at`."""
    def stage(oid: str, dst: Path) -> Path:
        raise ValueError("generic_urdf: stage a URDF with `simsure refine-urdf`")

    return Dataset(name=spec.name, converter_for=spec.converter_for, stage=stage,
                   is_staged=lambda oid: False, ids=lambda limit=None: [])


def _artiverse(spec: "SourceSpec") -> Dataset:
    from simsure.sources.artiverse import converter as ladder

    def stage(oid: str, dst: Path) -> Path:
        """No-op: the extraction is already on disk. Returns the dataset root; the
        converter resolves `<root>/data/<oid>` itself."""
        return ladder.DATA_ROOT

    def is_staged(oid: str) -> bool:
        return (ladder.DATA_ROOT / "data" / oid).is_dir()

    def ids(limit=None):
        got = ladder.roots()
        return got[:limit] if limit else got

    return Dataset(name="artiverse", converter_for=spec.converter_for, stage=stage,
                   is_staged=is_staged, ids=ids)


def _physx_converter(spec: "SourceSpec", oid, arm, out_root, src_root):
    """The PhysXVerse converter, naming and recording the asset as ``spec``'s release.
    `convert.converter_for` is looked up per call, so a test's monkeypatch reaches it."""
    from simsure.refine.convert import build as CB
    rel = SPECS[spec.release]
    return CB.converter_for(oid, arm, out_root, src_root=src_root, release=rel.name,
                                 prefix=rel.prefix)


def _own_converter(spec: "SourceSpec", oid, arm, out_root, src_root):
    """The PhysXVerse converter, naming and recording the asset as ``spec`` itself
    (a user's URDF is not a PhysXVerse asset)."""
    from simsure.refine.convert import build as CB
    return CB.converter_for(oid, arm, out_root, src_root=src_root, release=spec.name,
                            prefix=spec.prefix)


def _artiverse_converter(spec: "SourceSpec", oid, arm, out_root, src_root):
    from simsure.sources.artiverse import converter as ladder
    return ladder.converter_for(oid, arm, out_root, src_root=src_root)


def _module(name: str) -> Callable[[], ModuleType]:
    return lambda: importlib.import_module(name)


def _hook(module: str, fn: str) -> Callable:
    """``(spec, *args) -> module.fn(*args)``: a per-source hook that lives in the source's
    own module, imported and looked up per call (a test's monkeypatch reaches it)."""
    return lambda _spec, *a: getattr(importlib.import_module(module), fn)(*a)


def _stage_family(spec: "SourceSpec", oid: str, out: Path | None, copy: bool) -> Path:
    """`simsure stage` of a staged release: its :class:`Dataset` stages `<out>/<oid>/`."""
    ds = get(spec.name)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        root = Path(ds.stage(oid, out if out is not None else Path(tmp)))
        if out is None and root == Path(tmp):
            raise ValueError(f"{spec.name}: the raw cache is off; give --out")
        if copy and out is not None and root.resolve() != out.resolve():
            return copy_tree(root / oid, out / oid)
        return root / oid


def _stage_nothing(spec: "SourceSpec", oid: str, out: Path | None, copy: bool) -> Path:
    raise ValueError(f"{spec.name}: nothing to stage; pass the model.xml to `simsure verify`")


def _stage_rebuild_dataset(spec: "SourceSpec", oid: str, scratch: Path) -> tuple:
    """(src_root, oid) of a range rebuild: the source's :class:`Dataset` stages it."""
    return get(spec.name).stage(oid, scratch / "src"), oid


@dataclass(frozen=True)
class SourceSpec:
    """One source: what the runners, the refiner and the export need to know about it."""

    name: str
    #: the release its converter and records run under: `[run] source` while it runs and
    #: the converter's `source` field. A release names itself.
    release: str = "physxverse"
    #: asset-name prefix the converter gives a release's models (`px_`, `pxm_`)
    prefix: str | None = None
    #: staged by its :class:`Dataset` into `<root>/<oid>/` (the PhysX staged contract)
    family: bool = False
    #: its release models carry the per-material friction stamp (`refine.friction`).
    #: Objaverse rigid bakes mu into its own converter, so the stamp cannot recover it.
    stamped: bool = False
    #: its converter declares the joints the export maps (`dataset.corpus`)
    jointed: bool = False
    #: the module that stages one raw object of a release (`stage_object`, `is_staged`,
    #: `raw_cache_dir`, `load_index`)
    stager: Callable[[], ModuleType] | None = None
    #: builds the runner :class:`Dataset`, for sources the corpus runners read
    dataset: Callable[["SourceSpec"], Dataset] | None = None
    #: ``(spec, oid, arm, out_root, src_root) -> Converter``
    converter: Callable = _physx_converter
    #: the release a range rebuild (`refine.finalize`) converts under. The released Objaverse-art
    #: models were rebuilt under PhysXVerse (`px_` names, `source: physxverse`), and a
    #: rebuild reproduces them.
    rebuild_release: str | None = None
    #: reads its prior files from `[sources.<name>] prior_root/<oid>/` whenever a
    #: converter asks, never beside the staged object (Artiverse: a read-only release tree)
    priors_at_root: bool = False
    #: objects are catalog keys, staged by oid; one record (`record.json`) nests both
    #: tiers, written by the source's own corpus runner (GRUtopia: `runner.grutopia_run`)
    catalog: bool = False
    #: the record field that names an object (`simsure export`)
    key_field: str = "object_id"
    #: built as a rigid package (`refine.rigid_package`): one build runs both tiers; no
    #: joints and no finalize step (Objaverse rigid)
    rigid: bool = False
    #: ``(spec, oid, out, copy) -> Path``: `simsure stage` of one object (:func:`stage`)
    stage_one: Callable = _stage_nothing
    #: ``(spec, oid, scratch) -> (src_root, oid)``: the range rebuild's staging
    stage_rebuild: Callable = _stage_rebuild_dataset
    #: ``(spec, oid) -> bool``: is the raw object already local? None: its
    #: :class:`Dataset`'s (:func:`is_staged`)
    staged_check: Callable | None = None
    #: what `simsure stage --out <dir>` writes for one object, relative to ``<dir>``
    #: (``{id}`` = the asset id): `refine --stage-dir` / `finalize --stage-dir` check
    #: these exist before any work (:func:`stage_dir_problem`)
    staged_layout: tuple[str, ...] = ("{id}/{id}.json",)
    #: ``(spec, oid, stage_dir) -> (paths, layout)``: the files to check when they depend on
    #: more than the id (GRUtopia: the key's oid comes from a catalog). None: use
    #: :attr:`staged_layout`
    staged_paths: Callable | None = None

    def converter_for(self, oid: str, arm: str, out_root: Path, src_root: Path | None = None):
        """``(oid, arm, out_root, src_root) -> Converter`` of this source."""
        return self.converter(self, oid, arm, out_root, src_root)

    def rebuild_converter_for(self, oid: str, arm: str, out_root: Path,
                              src_root: Path | None = None):
        """:meth:`converter_for` under :attr:`rebuild_release` (the range rebuild)."""
        s = dataclasses.replace(self, release=self.rebuild_release or self.release)
        return s.converter_for(oid, arm, out_root, src_root)


def _release(name: str, prefix: str, stager: str, **kw) -> SourceSpec:
    return SourceSpec(name, release=name, prefix=prefix, family=True, stamped=True,
                      jointed=True, stager=_module(stager), dataset=kw.pop("dataset", _staged_dataset),
                      stage_one=_stage_family, **kw)


#: every source `simsure` knows, in CLI order
SPECS: dict[str, SourceSpec] = {s.name: s for s in (
    _release("physxverse", "px", "simsure.sources.physxverse.fetch", dataset=_physxverse),
    _release("physxmobility", "pxm", "simsure.sources.physxmobility.fetch",
             dataset=_physxverse),
    _release("uniphys", "up", "simsure.sources.uniphys.fetch"),
    SourceSpec("artiverse", stamped=True, jointed=True, dataset=_artiverse,
               converter=_artiverse_converter, priors_at_root=True,
               stage_one=_hook("simsure.sources.artiverse", "stage_out"),
               staged_layout=("data/{id}/",)),
    # the key is looked up in catalog.json, which names the staged `<oid>/`
    SourceSpec("grutopia", stamped=True, catalog=True, key_field="key",
               staged_paths=_hook("simsure.sources.grutopia.fetch", "staged_paths"),
               stage_one=_hook("simsure.sources.grutopia.fetch", "stage_out"),
               stage_rebuild=_hook("simsure.sources.grutopia.fetch", "stage_rebuild"),
               staged_check=_hook("simsure.sources.grutopia.fetch", "is_staged")),
    # SimReady and Palatial share one package layout and adapter; `simready.paths` picks
    # the package root from the active release.
    _release("simready", "sr", "simsure.sources.simready.fetch"),
    _release("palatial", "pal", "simsure.sources.simready.fetch"),
    # the Objaverse articulable wave, rebuilt from the joint export by `objaverse.art`
    _release("objaverse_art", "ova", "simsure.sources.objaverse.art",
             rebuild_release="physxverse"),
    SourceSpec("objaverse_rigid", rigid=True,
               stage_one=_hook("simsure.sources.objaverse.rigid", "stage_out"),
               staged_layout=("work/{id}/pkg_rigid/model.urdf",)),
    SourceSpec("generic_urdf", prefix="urdf", stamped=True, dataset=_generic_urdf,
               converter=_own_converter,
               stage_one=_hook("simsure.sources.generic_urdf.to_source", "stage_out")),
    SourceSpec("generic_mjcf"),
)}
#: the releases: sources with their own `[run] source`, asset prefix and stager
RELEASES = tuple(n for n, s in SPECS.items() if s.release == n)
#: the default source and release
DEFAULT = "physxverse"
#: sources the corpus runners read (a :class:`Dataset`)
NAMES = tuple(n for n, s in SPECS.items() if s.dataset is not None)


def spec(name: str) -> SourceSpec:
    if name not in SPECS:
        raise ValueError(f"unknown source {name!r}; known: {', '.join(SPECS)}")
    return SPECS[name]


@contextlib.contextmanager
def activated(source: str) -> Iterator[SourceSpec]:
    """Run the block over ``source``'s release (`[run] source`, set above the TOML file
    with `config.overrides`)."""
    s = spec(source)
    with _config.overrides({"run.source": s.release}):
        yield s


_DATASETS: dict[str, Dataset] = {}


def get(name: "str | Dataset | None" = None) -> Dataset:
    """The source's runner :class:`Dataset`, built once per process (the builders import
    heavy modules). A :class:`Dataset` passes through: a caller that staged the object
    itself (`staged_at`) hands the runners that one."""
    if isinstance(name, Dataset):
        return name
    s = spec(name or DEFAULT)
    if s.dataset is None:
        raise ValueError(f"{s.name}: no corpus runner; known: {', '.join(NAMES)}")
    if s.name not in _DATASETS:
        _DATASETS[s.name] = s.dataset(s)
    return _DATASETS[s.name]


def staged_at(ds: Dataset, root: Path) -> Dataset:
    """``ds`` reading an already staged ``<root>/<oid>/`` (`--stage-dir`)."""
    root = Path(root)
    return dataclasses.replace(ds, stage=lambda _oid, _dst: root, is_staged=lambda _oid: True)


# ----------------------------------------------------------------------------- build
def stage_for_rebuild(row: dict, scratch: Path):
    """(src_root, oid, converter_for) of a range rebuild: the source's own staging
    (:attr:`SourceSpec.stage_rebuild`) and its :meth:`SourceSpec.rebuild_converter_for`."""
    s = spec(row["source"])
    root, oid = s.stage_rebuild(s, row["id"], Path(scratch))
    return root, oid, s.rebuild_converter_for


def is_staged(source: str, oid: str) -> bool:
    """Is ``oid`` of ``source`` already in its local stage cache? Run it under the
    source's release (:func:`activated`)."""
    s = spec(source)
    if s.staged_check is not None:
        return s.staged_check(s, oid)
    return get(s.name).is_staged(oid)


def stage_dir_problem(source: str, stage_dir: Path, oid: str) -> str | None:
    """Why ``stage_dir`` is not a stage root holding ``oid`` (:attr:`SourceSpec.staged_layout`
    missing), or None. A wrong dir (e.g. the asset dir instead of its parent) would
    otherwise reach the converter and come out as a `does_not_load` verdict."""
    s = spec(source)
    if s.staged_paths is not None:
        want, layout = s.staged_paths(s, oid, Path(stage_dir))
    else:
        want = [p.format(id=oid) for p in s.staged_layout]
        layout = " and ".join(f"<stage-dir>/{p.format(id='<id>')}" for p in s.staged_layout)
    missing = [w for w in want if not (Path(stage_dir) / w).exists()]
    if not missing:
        return None
    return (f"{Path(stage_dir) / missing[0]} not found; --stage-dir is the dir `simsure stage "
            f"--out` wrote, laid out as {layout}")


# ------------------------------------------------------------------- the CLI registry
def stage(source: str, oid: str, out: Path | None, *, copy: bool = True) -> Path:
    """Stage one object of ``source``; returns the dir holding it.

    With ``copy`` and ``out`` the object lands under ``out`` in the layout `simsure refine
    --stage-dir out` reads: `<out>/<oid>/` (PhysX family, SimReady, Objaverse art,
    GRUtopia: the oid, plus its row in `<out>/catalog.json`), `<out>/data/<oid>/`
    (Artiverse, read in place from its root), `<out>/work/<uid>/` +
    `<out>/intake/routes.json` (Objaverse rigid). Without ``out`` the object only lands in
    the source's own cache. Each source's :attr:`SourceSpec.stage_one`."""
    s = spec(source)
    return s.stage_one(s, oid, Path(out) if out is not None else None, copy)


def fetch(source: str, ids: list[str] | None = None, out: Path | None = None) -> dict:
    """Download ``source`` (or its ``ids``) from where the source itself hosts it
    (`sources.download`; nothing is re-hosted). Returns a small report."""
    from simsure.sources import download
    if source not in download.FETCHERS:
        raise ValueError(f"{source}: nothing to fetch (bring your own files)")
    return download.FETCHERS[source](list(ids) if ids else None,
                                     Path(out) if out is not None else None)
