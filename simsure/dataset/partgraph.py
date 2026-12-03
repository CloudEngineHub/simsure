"""`link_map`: which URDF link each MuJoCo body belongs to.

**A link is not a body.** A MuJoCo body with no joint is *welded* to its parent: a rigid
offset inside the same kinematic unit, not a unit of its own. The converter leans on
that: every articulated leaf is emitted as
``<body L pos=P><joint pos="0 0 0"/><body L_m pos=Q>{every geom, all the mass}</body></body>``
and the chained DOFs above the driven one as jointless ``dof<i>_*`` bodies. So `link_map`
folds each jointless body into its nearest jointed ancestor. Exporters must group by link:
grouping by body gives every articulated URDF a second root holding all the geometry.
`dataset.v1` groups bodies into links with it.
"""
from __future__ import annotations


def link_map(bodies: list[dict], joints: list[dict]) -> dict[str, str]:
    """body name -> the LINK (kinematic unit) it belongs to.

    ``bodies``: ``{"name", "parent"}`` rows (``parent`` None for a root); ``joints``:
    ``{"child"}`` rows, one per non-free joint. A body with no joint is welded to its
    parent, so it is geometry inside the parent's link, not a link of its own. Root bodies
    and jointed bodies are links; everything else folds upward.
    """
    jointed = {j["child"] for j in joints}
    parent = {b["name"]: b.get("parent") for b in bodies}
    out: dict[str, str] = {}
    for name in parent:
        chain = []
        cur = name
        while cur is not None and cur not in out:
            # `parent not in parent` covers a parent outside this graph (the world body),
            # which is a root by any reading.
            if parent.get(cur) is None or parent[cur] not in parent or cur in jointed:
                out[cur] = cur
                break
            chain.append(cur)
            cur = parent[cur]
        top = out.get(cur, cur)
        for c in chain:
            out[c] = top
    return out
