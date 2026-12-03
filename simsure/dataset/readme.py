"""The README written inside an export, generated from its `release.json` so its
counts cannot drift from the data. The file list names what `simsure export` writes.
"""
from __future__ import annotations


def _multi_joint_md(m: dict) -> str:
    st = ", ".join(f"{v:,} {k}" for k, v in sorted(m["status"].items(), key=lambda kv: -kv[1]))
    return (f"**{m['objects_built']:,} objects include every joint** "
            f"({m['joints_shipped']:,} joints, {m['joints_verified']:,} verified; "
            f"{m['all_joints_verified']:,} objects with all of them verified). Each joint "
            f"is gated with the others locked, on the released geometry; with all joints "
            f"free the object settles in {m['all_free_settles']:,} (recorded, not gated). "
            f"`verdict` still judges one joint per object (`j_target`). Every other object "
            f"keeps its single-joint model (multi-joint status per object in "
            f"`index.jsonl`: {st}).")


def readme(s: dict) -> str:
    n = s["objects"]
    L = [f"# {s['source']}: sim-verified dataset, release `{s['release']}` (format v1)", "",
         f"**{s.get('verified_counted', s['accepted']):,} of {n:,} objects are verified**"
         + (": " + ", ".join(f"{s['ship_tiers'].get(k, 0):,} {k}" for k in
                             ("verified_articulated", "verified_rigid")) if s.get("ship_tiers") else "")
         + ". Every evaluated object is included, whatever its verdict: filter on `tier`.", ""]
    fb = (s.get("ship_tiers") or {}).get("verified_rigid_fallback", 0)
    if fb:
        L += [f"{fb:,} more are included with `tier` `verified` but `ship_tier` "
              f"`verified_rigid_fallback`: "
              "declared articulated, every joint failed and was welded (tag `joints_failed`). "
              "They are NOT counted as verified.", ""]
    for c in s.get("caveats") or []:
        L.append(f"> **{c['title']}** {c['text']}")
        L.append(">")
    if s.get("caveats"):
        L[-1] = ""
    L += ["## Start here", "", "```bash",
          "jq -c 'select(.tier==\"verified\")' index.jsonl | head   # one row per object",
          "jq . objects/<source>/<id>/asset.json                    # everything about one",
          "```", "",
          "## One object", "", "```",
          f"asset.json          schema {s.get('schema', '2.x')}: object text, frame, parts, links, joints, verdict",
          "model.urdf          STANDARD URDF: link frames at the joints, meshes in the object frame",
          "gate_input.json     sidecar for `simsure refine-urdf` (re-gate from the URDF)",
          "urdf_gaps.json      what the MJCF has that URDF cannot say (contact excludes, ...)",
          "parts/p<i>.obj+mtl  one textured mesh per part: the material unit",
          "links/<l>.obj+mtl   the parts of one link in one mesh: the kinematic unit",
          "hulls/<l>_<k>.obj   the collision hulls the gates ran with",
          "textures/           the images (shared by parts/ and links/)",
          "sim/fixed_main/     the MJCF the verdict describes, verbatim",
          "priors/             the VLM prior files the refiner read + the VLM joint flags",
          "images/             renders of sim/fixed_main in its stable pose, qpos0 (--render)",
          "```", "",
          "**The object frame** (every mesh, pivot and axis): the stable pose, **+Z up**, "
          "metres, origin at the AABB centre of the visual geometry, at the default "
          "articulation. X/Y are the AABB axes, not width/depth. `frame.T_object_from_mjcf` "
          "maps `sim/fixed_main` into it; `frame.source_fit` maps the source's own files into "
          "it (fitted on the source meshes; `max_residual_mm` says how well). No training "
          "normalization is applied: scale to your pipeline's frame yourself.", "",
          "**Joints** are a list with one row per joint the source declares *and* per joint "
          "we built. Built rows carry `axis_obj`/`pivot_obj` (object frame), "
          "`origin_in_parent` (standard URDF), the MJCF range, `range_canonical` (rest = 0, "
          "+ = opening) with `to_source` to map back, and `verified` (true / false / null = "
          "not measured) with `gates` breaking it down. `source` holds the source's own "
          "label for the same joint in the same frame. Declared-but-not-built joints have "
          "`built: false`, `verified: null`, and only `source`.", "",
          "## Tiers", "", "| tier | n |", "|---|---|"]
    L += [f"| `{k}` | {v:,} |" for k, v in sorted(s["tiers"].items(), key=lambda kv: -kv[1])]
    L += ["", "Headline reason for everything not verified (exclusive, sums):", "",
          "| reason | n |", "|---|---|"]
    L += [f"| `{k}` | {v:,} |" for k, v in s["failure_headlines"].items()]
    L += ["", f"`excused` ({s['excused']:,} objects): gates the object's profile does not "
          "apply (wall-mounted objects are not asked to stand on a floor). Not required, and "
          "listed per object in `verdict.excused`.", "",
          "## Joints", "",
          f"{s['joints']['built']:,} built, {s['joints']['verified']:,} verified, "
          f"{s['joints']['declared_by_source']:,} declared by the source. "
          + (_multi_joint_md(s["multi_joint"]) if s.get("multi_joint") else
             "Today at most one joint per object is driven and verified; the others are "
             "listed, unmeasured."),
          "", "## Checks", "",
          f"Every object was re-read after writing and compared with its MJCF (part meshes, "
          f"URDF placement, joints, mass, textures): "
          f"**{s['objects_with_check_problems']:,} objects with a problem, "
          f"{s['errors']:,} that failed to write.**", ""]
    return "\n".join(L) + "\n"
