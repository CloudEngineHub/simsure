"""The staged objects the converter tests build, shipped with the repo.

`SRC` holds each object in the staged layout every source writes (`<oid>/<oid>.json`,
`<oid>/<oid>.urdf`, `<oid>/partobj/<label>/{<label>.obj,atlas.png}`). All are CC0 or
CC BY; credits and licences are in `tests/fixtures/NOTICE.md`.

`d592ce42cbb14362b7a13308f9da2a5c` has no constant: it is the one object whose parts
carry two distinct atlases, which `test_textures` finds by scanning.
"""
from __future__ import annotations

from pathlib import Path

SRC = Path(__file__).resolve().parent / "fixtures" / "staged"

#: the object a test builds when any textured, articulated asset will do (CC0)
ANY = "015e1461452a4b4aa79048cd192c52e7"
#: hinge door whose leaf carries a handle-named part -> exercises the `handle_bar` contract
CABINET = "UP_00003230"
#: exactly one movable joint, a prismatic drawer -> the slide branch of `joint_spec`
DESK = "c2b22722e149416bacf7420a59cb472b"
#: four movable groups (one hinge, three drawers): one driven, three welded into the carcass
WARDROBE = "33e60e9c177f46a08790bf1c6fd77511"
#: the one object CoACD is paid for in the contract tests: two parts, each with a declared
#: density (so the mass oracle prices it as the converter does), 0.26 m of drawer travel
COACD_ASSET = "UP_00002282"
