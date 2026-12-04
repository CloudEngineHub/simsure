"""Run configuration: paths, caches, refine knobs, run budgets, `[v8]` rule switches, source roots.

`load()` builds a `Config` from three layers, highest first:

1. run-time choices the CLI and runners make for this process (`overrides`): the source of
   the asset being refined, its `--stage-dir`, where kept models go;
2. a TOML file (`load(path)`, else `$SIMSURE_CONFIG`, else
   `$XDG_CONFIG_HOME/simsure/simsure.toml` when it exists);
3. `SIMSURE_<SECTION>_<KEY>` environment variables (`paths.results` -> `SIMSURE_PATHS_RESULTS`,
   `sources.grutopia.catalog` -> `SIMSURE_SOURCES_GRUTOPIA_CATALOG`).

Defaults are the release values. No default points at a cluster path: paths default to
None (the caller decides) or to the user cache dir (`~/.cache/simsure`).

`configs/simsure.example.toml` documents every key. This module imports the standard
library only.
"""
from __future__ import annotations

import contextlib
import dataclasses
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping

ENV_PREFIX = "SIMSURE_"
CONFIG_ENV = "SIMSURE_CONFIG"

#: interior classes of the cabinet-interior check (`[v8] interior_classes`)
INTERIOR_CLASSES = ("fused", "handle_only", "panel_no_box", "front_only", "no_interior")
#: interior repair kinds that may be released (`[v8] repairs`)
REPAIR_KINDS = ("split", "reseg")
#: lid modes; same values as `simsure.core.profiles.LID_MODES` (this module imports the
#: standard library only)
LID_MODES = ("joint", "detached")
#: source names `[sources.<name>]` accepts
SOURCES = ("physxverse", "physxmobility", "uniphys", "artiverse", "grutopia", "simready",
           "palatial", "objaverse")

_OFF_WORDS = ("0", "off", "false", "none", "no")
_TRUE_WORDS = ("1", "true", "yes", "on")
_FALSE_WORDS = ("0", "false", "no", "off")


class ConfigError(ValueError):
    """A bad config file, key or value."""


class _Off:
    """The value of a cache dir that is switched off (`"off"` in TOML or env)."""

    _inst: "_Off | None" = None

    def __new__(cls):
        if cls._inst is None:
            cls._inst = super().__new__(cls)
        return cls._inst

    def __repr__(self) -> str:
        return "OFF"

    def __bool__(self) -> bool:
        return False

    def __reduce__(self):
        return (_Off, ())


#: a switched-off cache dir (see `resolve_dir`)
OFF = _Off()


def resolve_dir(value: "Path | _Off | None", default: "Path | None") -> "Path | None":
    """The dir a cache field means: OFF -> None (no cache), None -> ``default``, else the path."""
    if value is OFF:
        return None
    return default if value is None else value


def _default_cache_root() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "simsure"


def _opt(default: Any = None, *, kind: str, choices: tuple = (), factory=None, doc: str = "",
         off_zero: bool = False, internal: bool = False):
    """A config key. ``kind``: path, path_off, str, bool, int, float, strset.

    ``off_zero``: a number that reads "off"/"false"/"none" as 0 and, from the environment,
    an unparsable value as the default. ``internal``: set by the code through
    :func:`overrides` only; a TOML file that sets it is refused, its `SIMSURE_*` variable
    is not read, and it is not a user key (:func:`keys` with ``internal=False``)."""
    md = {"kind": kind, "choices": choices, "doc": doc, "off_zero": off_zero,
          "internal": internal}
    if factory is not None:
        return field(default_factory=factory, metadata=md)
    return field(default=default, metadata=md)


def _section(cls):
    """A nested TOML table."""
    return field(default_factory=cls, metadata={"section": True})


# ---------------------------------------------------------------------------- sections


@dataclass(frozen=True)
class Paths:
    """`[paths]`: where results and exports go."""

    results: Path | None = _opt(kind="path", doc="root of per-run results (records, models)")
    export: Path | None = _opt(kind="path", doc="dataset export root (`simsure export`)")
    scratch: Path | None = _opt(kind="path", doc="export scratch dir")


@dataclass(frozen=True)
class PriorsConfig:
    """`[priors]`: VLM prior files."""

    overlay_root: Path | None = _opt(kind="path", doc="dir of per-asset prior overlays read before the asset's own priors/")


@dataclass(frozen=True)
class CacheConfig:
    """`[cache]`: CoACD hull cache."""

    root: Path = _opt(kind="path", factory=_default_cache_root, doc="user cache root")
    hulls: "Path | _Off | None" = _opt(kind="path_off", doc='hull cache dir; None = <root>/hulls, "off" = no disk cache')
    readonly: bool = _opt(False, kind="bool", doc="read hull cache hits, never store misses")
    write: Path | None = _opt(kind="path", doc="second-tier hull cache: new entries go here, read first")
    coacd_memo: int = _opt(256, kind="int", off_zero=True,
                           doc="in-memory CoACD memo entries (0/off = the default 256)")

    def hull_dir(self) -> Path | None:
        """The hull cache dir, or None when the disk cache is off."""
        return resolve_dir(self.hulls, self.root / "hulls")


@dataclass(frozen=True)
class RefineConfig:
    """`[refine]`: converter knobs. Defaults = release values."""

    friction_scale: float = _opt(1.0, kind="float", doc="multiplier on both joint-friction terms")
    joint_noslip: bool = _opt(True, kind="bool", doc="write noslip_iterations = 10 when the joint-friction repair runs")
    rest_clear: bool = _opt(True, kind="bool", doc="carve leaf-carcass hulls that overlap at rest")
    lid_mode: str = _opt("joint", kind="str", choices=LID_MODES, doc="lid model: joint or detached")
    coacd_budget_s: float = _opt(60.0, kind="float", off_zero=True, doc="CoACD subprocess timeout before the GSD fallback")


@dataclass(frozen=True)
class Budgets:
    """`[run.budgets]`: wall-clock budgets in seconds."""

    convert_s: int = _opt(3600, kind="int", doc="per-object budget for arms that run CoACD")
    object_s: int = _opt(300, kind="int", doc="per-object budget for the other arms")
    dyn_s: int | None = _opt(kind="int", doc="dynamic-tier budget; None = max(900, 225 * n_arms)")
    #: same default as `simsure.core.thresholds.PERJOINT_SWEEP_BUDGET_S`
    perjoint_s: float = _opt(600.0, kind="float", doc="per-joint sweep budget")

    def dyn_budget_s(self, n_arms: int) -> int:
        """The dynamic budget for ``n_arms`` arms: `dyn_s` when set, else 225 s per arm
        with a 900 s floor."""
        return self.dyn_s if self.dyn_s is not None else max(900, 225 * int(n_arms))


@dataclass(frozen=True)
class RunConfig:
    """`[run]`: run-level settings."""

    source: str | None = _opt(kind="str", internal=True,
                              doc="the release the running command reads; set from its <source> "
                                  "argument (`sources.base.activated`)")
    keep_models: Path | None = _opt(kind="path", doc="keep every built model under this dir")
    code_sha: str | None = _opt(kind="str", doc="code sha recorded in records; None = package version + VCS sha")
    budgets: Budgets = _section(Budgets)


@dataclass(frozen=True)
class V8Config:
    """`[v8]`: rule switches of the final release pass. Defaults = the release values."""

    d5_sources: tuple[str, ...] = _opt(("uniphys",), kind="strset",
                                       doc="sources whose VLM-flagged joints are welded (D5)")
    interior_classes: tuple[str, ...] = _opt(INTERIOR_CLASSES, kind="strset", choices=INTERIOR_CLASSES,
                                             doc="interior classes routed to weld or repair")
    d5_lid_exempt: bool = _opt(False, kind="bool", doc="exempt flagged lids that pass the detached-lid test from D5")
    repairs: tuple[str, ...] = _opt((), kind="strset", choices=REPAIR_KINDS,
                                    doc="interior repairs that may be released (split, reseg)")
    lids_unflagged_only: bool = _opt(True, kind="bool", doc="detach only lids the VLM review did not flag")
    keep_released_regressed: bool = _opt(True, kind="bool", doc="an asset our steps regressed keeps its released model")
    one_timeout_s: int = _opt(10800, kind="int", doc="the final steps' share of one asset's release budget")

    def record(self) -> dict:
        """The switches as recorded per result (`config`)."""
        return {"d5_sources": sorted(self.d5_sources), "interior_classes": sorted(self.interior_classes),
                "d5_lid_exempt": self.d5_lid_exempt, "keep_released_regressed": self.keep_released_regressed,
                "repairs": sorted(self.repairs), "lids_unflagged_only": self.lids_unflagged_only}


@dataclass(frozen=True)
class SourceRoot:
    """`[sources.<name>]`: where one source's inputs live. Each source uses a subset."""

    root: Path | None = _opt(kind="path", doc="dataset root (artiverse, simready, palatial; objaverse: the unpacked export)")
    parts: Path | None = _opt(kind="path", doc="parts dir (physxverse, grutopia)")
    cache: "Path | _Off | None" = _opt(kind="path_off", doc='raw download/stage cache; "off" = stage per run')
    stage_cache: "Path | _Off | None" = _opt(kind="path_off", doc='staged-object cache (grutopia); "off" = none')
    catalog: Path | None = _opt(kind="path", doc="catalog file (grutopia)")
    work: Path | None = _opt(kind="path", doc="scratch work dir (grutopia, objaverse)")
    results: Path | None = _opt(kind="path", doc="per-source results root (grutopia)")
    prior_root: Path | None = _opt(kind="path", doc="per-source prior dir (artiverse)")
    archive: Path | None = _opt(kind="path", doc="source archive file (physxmobility zip)")
    glb_cache: Path | None = _opt(kind="path", doc="GLB cache (objaverse)")
    keep_zips: bool = _opt(False, kind="bool", doc="keep downloaded zips (uniphys)")


@dataclass(frozen=True)
class SourceRoots:
    """`[sources]`: one `SourceRoot` per source."""

    physxverse: SourceRoot = _section(SourceRoot)
    physxmobility: SourceRoot = _section(SourceRoot)
    uniphys: SourceRoot = _section(SourceRoot)
    artiverse: SourceRoot = _section(SourceRoot)
    grutopia: SourceRoot = _section(SourceRoot)
    simready: SourceRoot = _section(SourceRoot)
    palatial: SourceRoot = _section(SourceRoot)
    objaverse: SourceRoot = _section(SourceRoot)

    def get(self, name: str) -> SourceRoot:
        if name not in SOURCES:
            raise ConfigError(f"unknown source {name!r}; known: {', '.join(SOURCES)}")
        return getattr(self, name)


@dataclass(frozen=True)
class Config:
    """The whole configuration. Build it with `load()`."""

    paths: Paths = _section(Paths)
    priors: PriorsConfig = _section(PriorsConfig)
    cache: CacheConfig = _section(CacheConfig)
    refine: RefineConfig = _section(RefineConfig)
    run: RunConfig = _section(RunConfig)
    v8: V8Config = _section(V8Config)
    sources: SourceRoots = _section(SourceRoots)

    def as_dict(self) -> dict:
        """JSON-ready dict (paths as str, OFF as "off")."""
        return _to_plain(self)


def env_name(key: str) -> str:
    """The `SIMSURE_*` variable of a dotted key."""
    return ENV_PREFIX + key.replace(".", "_").upper()


# ---------------------------------------------------------------------------- overrides

_overrides: dict[str, Any] = {}


@contextlib.contextmanager
def overrides(values: Mapping[str, Any]) -> Iterator[None]:
    """Set dotted keys for this process while the block runs; they rank above the TOML file.

    The CLI and runners pass run-time choices this way (the source being refined, its
    `--stage-dir`, where kept models go), so a key the user also has in `simsure.toml`
    cannot shadow them. Child processes do not inherit them: runners pass what a child
    needs on its command line."""
    known = set(keys())
    bad = sorted(set(values) - known)
    if bad:
        raise ConfigError(f"unknown config key(s) {bad}")
    saved = dict(_overrides)
    _overrides.update(values)
    try:
        yield
    finally:
        _overrides.clear()
        _overrides.update(saved)


def _with_overrides(data: dict) -> dict:
    """The TOML table with the active overrides written over it."""
    if not _overrides:
        return data
    out = _deep_copy(data)
    for key, val in _overrides.items():
        *path, leaf = key.split(".")
        t = out
        for k in path:
            t = t.setdefault(k, {})
        t[leaf] = str(val) if isinstance(val, os.PathLike) else val
    return out


def _deep_copy(d: Mapping) -> dict:
    return {k: _deep_copy(v) if isinstance(v, Mapping) else v for k, v in d.items()}


# ---------------------------------------------------------------------------- parsing


def _parse(key: str, f: dataclasses.Field, raw: Any, *, from_env: bool) -> Any:
    kind = f.metadata["kind"]
    choices = f.metadata["choices"]
    if f.metadata.get("off_zero") and kind in ("int", "float"):
        if isinstance(raw, str) and raw.strip().lower() in ("off", "false", "none"):
            return 0
        if from_env:
            try:
                return int(raw) if kind == "int" else float(raw)
            except (TypeError, ValueError):
                return f.default
    try:
        if kind in ("path", "path_off"):
            if kind == "path_off" and (raw is False or (isinstance(raw, str)
                                                         and raw.strip().lower() in _OFF_WORDS + ("",))):
                return OFF
            if not isinstance(raw, (str, os.PathLike)):
                raise TypeError("expected a path string")
            return Path(os.path.expandvars(str(raw))).expanduser()
        if kind == "str":
            if not isinstance(raw, str):
                raise TypeError("expected a string")
            val = raw.strip()
        elif kind == "bool":
            if isinstance(raw, bool):
                return raw
            if not isinstance(raw, str):
                raise TypeError("expected true/false")
            w = raw.strip().lower()
            if w in _TRUE_WORDS:
                return True
            if w in _FALSE_WORDS:
                return False
            raise ValueError(f"expected one of {_TRUE_WORDS + _FALSE_WORDS}")
        elif kind == "int":
            if isinstance(raw, bool) or not isinstance(raw, (int, str)):
                raise TypeError("expected an integer")
            return int(raw)
        elif kind == "float":
            if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
                raise TypeError("expected a number")
            return float(raw)
        elif kind == "strset":
            if isinstance(raw, str):
                items = [x.strip() for x in raw.split(",")]
            elif isinstance(raw, (list, tuple)) and all(isinstance(x, str) for x in raw):
                items = [x.strip() for x in raw]
            else:
                raise TypeError("expected a list of strings (or a comma string)")
            val = tuple(dict.fromkeys(x for x in items if x))
            bad = [x for x in val if choices and x not in choices]
            if bad:
                raise ValueError(f"unknown {bad}; known: {list(choices)}")
            return val
        else:  # pragma: no cover - a programming error in this module
            raise AssertionError(kind)
    except (TypeError, ValueError) as e:
        src = env_name(key) if from_env else key
        raise ConfigError(f"{src}={raw!r}: {e}") from None
    if choices and val not in choices:
        raise ConfigError(f"{key}={val!r}: expected one of {list(choices)}")
    return val


def _env_value(key: str, env: Mapping[str, str]) -> tuple[str | None, str | None]:
    """(variable name, raw) from `SIMSURE_*`; (None, None) when unset. `_build` treats
    an empty value as unset, except for off-able cache dirs (where "" means off) and
    string sets."""
    name = env_name(key)
    if name in env:
        return name, env[name]
    return None, None


def _build(cls, table: Mapping[str, Any], prefix: str, env: Mapping[str, str]):
    if not isinstance(table, Mapping):
        raise ConfigError(f"[{prefix}] must be a table")
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(table) - names)
    if unknown:
        where = f"[{prefix}]" if prefix else "top level"
        raise ConfigError(f"unknown key(s) {unknown} in {where}; known: {sorted(names)}")
    kw = {}
    for f in dataclasses.fields(cls):
        key = f"{prefix}.{f.name}" if prefix else f.name
        if f.metadata.get("section"):
            kw[f.name] = _build(_section_type(cls, f), table.get(f.name, {}), key, env)
            continue
        if f.name in table:
            kw[f.name] = _parse(key, f, table[f.name], from_env=False)
            continue
        if f.metadata.get("internal"):              # set through `overrides` only
            continue
        name, raw = _env_value(key, env)
        if name is None or (raw.strip() == "" and f.metadata["kind"] not in ("path_off", "strset")):
            continue
        kw[f.name] = _parse(key, f, raw, from_env=True)
    return cls(**kw)


def _section_type(cls, f: dataclasses.Field):
    return f.default_factory  # `_section(T)` stores T as the factory


def default_path(env: Mapping[str, str] | None = None) -> Path | None:
    """The config file `load()` reads when no path is given, or None."""
    env = os.environ if env is None else env
    if env.get(CONFIG_ENV):
        return Path(env[CONFIG_ENV]).expanduser()
    base = Path(env.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    p = base / "simsure" / "simsure.toml"
    return p if p.is_file() else None


def load(path: str | os.PathLike | None = None, *, env: Mapping[str, str] | None = None) -> Config:
    """Read the config: overrides > TOML file > `SIMSURE_*` env > defaults."""
    env = os.environ if env is None else env
    p = Path(path).expanduser() if path is not None else default_path(env)
    data: dict = {}
    if p is not None:
        try:
            with open(p, "rb") as fh:
                data = tomllib.load(fh)
        except FileNotFoundError:
            raise ConfigError(f"config file not found: {p}") from None
        except tomllib.TOMLDecodeError as e:
            raise ConfigError(f"{p}: {e}") from None
        for key in sorted(set(keys()) - set(keys(internal=False))):
            *sec, leaf = key.split(".")
            t = data
            for k in sec:
                t = t.get(k) if isinstance(t, Mapping) else None
            if isinstance(t, Mapping) and leaf in t:
                raise ConfigError(f"{p}: [{'.'.join(sec)}] {leaf} is not a config key; each "
                                  "command sets it from its <source> argument")
    return _build(Config, _with_overrides(data), "", env)


def keys(cls=Config, prefix: str = "", *, internal: bool = True) -> list[str]:
    """Every dotted config key, in declaration order; ``internal=False``: the user keys
    only (no key the code sets itself, `_opt(internal=True)`)."""
    out = []
    for f in dataclasses.fields(cls):
        key = f"{prefix}.{f.name}" if prefix else f.name
        if f.metadata.get("section"):
            out += keys(_section_type(cls, f), key, internal=internal)
        elif internal or not f.metadata.get("internal"):
            out.append(key)
    return out


def _to_plain(x: Any) -> Any:
    if dataclasses.is_dataclass(x):
        return {f.name: _to_plain(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if x is OFF:
        return "off"
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, tuple):
        return list(x)
    return x
