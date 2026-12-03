"""Pure accessors of an `object_prior` record that the engine-free gates need (M5).
Kept here, and re-exported by :mod:`simsure.priors.reader`, so `core.static_pure`
does not import the priors layer.
"""
from __future__ import annotations


# --------------------------------------------------------------------------- #
# accessors — every one of them has a default, because every block may be absent
# --------------------------------------------------------------------------- #
def _block(prior: dict | None, name: str) -> dict:
    # `isinstance`, not `or {}`: a record that is a list answers `.get` with an
    # AttributeError, and every accessor here promises a default instead.
    if not isinstance(prior, dict):
        return {}
    got = prior.get(name)
    return got if isinstance(got, dict) else {}


def size_of(prior: dict | None) -> dict:
    """``{"height_m":…, "width_m":…, "depth_m":…}`` for whatever survived. Empty = none."""
    b = _block(prior, "size")
    return {k: b[k] for k in ("height_m", "width_m", "depth_m") if k in b}
