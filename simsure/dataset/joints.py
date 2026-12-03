"""Per-joint gate breakdown for `asset.json` `joints[].gates`."""
from __future__ import annotations

from simsure.core import criteria


def joint_gates(dyn: dict | None) -> dict | None:
    """The per-joint breakdown of `verified`, from a dynamic record."""
    if not isinstance(dyn, dict):
        return None
    from simsure.core.readings import a6b_opens
    a6b, a8b = dyn.get("A6b_joint_dof"), dyn.get("A8b_free_dof")
    st = criteria.dynamic_status(dyn)
    # Which way it opened, from the drive that passed: `primary` = toward the farther
    # limit from the settled rest, `reversed` = the other side of an asset authored
    # mid-range. The writer signs `range_canonical` with it; rest-vs-range alone would
    # get every `reversed` opening wrong.
    drive = None
    if a6b_opens(a6b) and isinstance(a6b, dict):
        drive = a6b
    elif isinstance(a8b, dict) and a8b.get("articulates_free_dof"):
        drive = a8b
    open_drive = ({"gate": "A6b" if drive is a6b else "A8b",
                   "direction": drive.get("direction"), "q_rest": drive.get("q_rest")}
                  if drive and drive.get("direction") in ("primary", "reversed")
                  and drive.get("q_rest") is not None else None)
    return {"articulates": st["articulates"] if st else None,
            "A6b_welded": a6b.get("verdict") if isinstance(a6b, dict) else None,
            "A6b_opens": a6b_opens(a6b),
            "A8b_free": a8b.get("articulates_free_dof") if isinstance(a8b, dict) else None,
            "A8b_k_open": a8b.get("k_open") if isinstance(a8b, dict) else None,
            "open_drive": open_drive}
