"""Per-source roots from the config (`[sources.<name>]`).

Read from `simsure.toml` or `SIMSURE_SOURCES_<NAME>_<KEY>`. A cache with no setting lives
under the user cache root (`[cache] root`).
"""
from __future__ import annotations

from pathlib import Path

from simsure import config as _config


def cfg() -> _config.Config:
    return _config.load()


def cache_root() -> Path:
    """`[cache] root` (default ~/.cache/simsure)."""
    return Path(cfg().cache.root)


def raw_cache(source: str, sub: str | None = None) -> Path | None:
    """A source's staged-object cache (`[sources.<source>] cache`): the configured dir,
    None when set to "off", else `<cache root>/raw/<sub or source>`."""
    return _config.resolve_dir(cfg().sources.get(source).cache,
                               cache_root() / "raw" / (sub or source))


def stage_cache(source: str) -> Path | None:
    """`[sources.<source>] stage_cache` (GRUtopia): dir, None when "off", else
    `<cache root>/stage/<source>`."""
    return _config.resolve_dir(cfg().sources.get(source).stage_cache,
                               cache_root() / "stage" / source)


def get(source: str, key: str, default: Path | None = None):
    """One `[sources.<source>]` value, else ``default``."""
    v = getattr(cfg().sources.get(source), key)
    return default if v is None else v
