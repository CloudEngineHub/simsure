"""The prior overlay: per-object prior dirs kept apart from the raw assets.

`<root>/<store>/<oid>/` holds `views.png`, `<oid>.json` and the prior records; a converter
reads it in place of its raw dir whenever it holds an answer (`Converter.prior_dir`).
`<store>` is the raw dir's parent name. The root is `[priors] overlay_root` in
simsure.toml (`SIMSURE_PRIORS_OVERLAY_ROOT`); unset,
empty, `none` or `0` = no overlay.
"""
from __future__ import annotations

from pathlib import Path

from simsure import config as _config

PRIOR_ANSWER_FILES = ("object_prior.json", "object_grounding.json")


def prior_overlay_root() -> Path | None:
    """The prior overlay root, or ``None`` when turned off."""
    v = _config.load().priors.overlay_root
    if v is None or str(v).strip().lower() in ("", "none", "0"):
        return None
    return Path(v)


def prior_overlay_dir(store: str, oid: str) -> Path | None:
    """``<overlay>/<store>/<oid>/`` when it holds a prior answer, else ``None``."""
    root = prior_overlay_root()
    if root is None or not store or not oid:
        return None
    d = Path(root) / store / oid
    try:
        return d if any((d / f).is_file() for f in PRIOR_ANSWER_FILES) else None
    except OSError:
        return None
