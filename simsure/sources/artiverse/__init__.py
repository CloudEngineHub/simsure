"""Artiverse: where the extracted release and its per-object priors live."""
from __future__ import annotations

from pathlib import Path

from simsure import config as _config


def root() -> Path:
    """Root of the extracted Artiverse release (`[sources.artiverse] root`). Read-only."""
    cfg = _config.load()
    return Path(cfg.sources.artiverse.root or Path(cfg.cache.root) / "artiverse")


def prior_root() -> Path | None:
    """Where per-object priors live (`<root>/<oid>/object_prior.json`, ...), or None.

    The release tree is shared and read-only, so priors are written beside it. Unset
    means no prior root: the converter falls back to the release dir and the category
    table."""
    v = _config.load().sources.artiverse.prior_root
    return Path(v) if v else None


def stage_out(oid: str, out: Path | None, copy: bool) -> Path:
    """`simsure stage artiverse`: the extraction is read in place; with ``copy`` and
    ``out``, a copy at `<out>/data/<oid>/`."""
    from simsure.sources.staging import copy_tree
    src = root() / "data" / oid
    if not src.is_dir():
        raise FileNotFoundError(f"artiverse {oid}: not under {src.parent} "
                                "(simsure fetch artiverse --ids ...)")
    return copy_tree(src, out / "data" / oid) if copy and out is not None else src
