"""Synthetic converted-asset fixture shared by the pipeline gate tests.

Writes a minimal but *contract-complete* asset dir (model.xml + convert_info.json):
a floor-standing carcass box with a front door on a vertical hinge and a
protruding handle_bar — the same shape every converter emits, so joint_sweep /
settle_test / force_probe run on it unmodified.
"""
from __future__ import annotations

import json
from pathlib import Path

TOY_XML = """
<mujoco model="toy_cabinet">
  <compiler angle="radian"/>
  <option timestep="0.005"/>
  <worldbody>
    <body name="base" pos="0 0 0">
      <geom name="carcass" type="box" size="0.25 0.22 0.4" pos="0 0 0.4"
            rgba="0.6 0.5 0.4 1" mass="20"/>
      <body name="door" pos="0.25 -0.22 0.4">
        <!-- vertical hinge at the door's right edge; +q swings the free edge OUT
             (axis -z: clockwise seen from above), like a converted outward door -->
        <joint name="door_hinge" type="hinge" axis="0 0 -1" range="0 1.6"
               damping="1.0" frictionloss="{FRICTIONLOSS}"/>
        <geom name="leaf" type="box" size="0.015 0.22 0.4" pos="0.015 0.22 0"
              rgba="0.7 0.6 0.5 1" mass="4"/>
        <geom name="handle_bar" type="capsule" fromto="0.06 0.40 -0.06 0.06 0.40 0.06"
              size="0.012" rgba="0.2 0.2 0.2 1" mass="0.1"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

INFO = {
    "name": "toy_cabinet",
    "source": "synthetic-test",
    "target_joint": "door_hinge",
    "target_body": "door",
    "handle_body": "door",
    "handle_geom": "handle_bar",
    "handle_source": "synthetic",
}


# Same cabinet, but the door leaf stops CLEARANCE above the carcass bottom — a real
# plinth. The plain toy's leaf runs the full height, so once the base is un-welded and
# the asset stands on a floor the door DRAGS on the ground and friction pins it shut.
# That is honest physics (and exactly the A8 failure), but it makes the plain toy
# useless as a fixture for "does the free-base probe let a good asset open".
FREE_TOY_XML = """
<mujoco model="toy_free_cabinet">
  <compiler angle="radian"/>
  <option timestep="0.005"/>
  <worldbody>
    <body name="base" pos="0 0 0">
      <geom name="carcass" type="box" size="0.25 0.22 0.4" pos="0 0 0.4"
            rgba="0.6 0.5 0.4 1" mass="20"/>
      <body name="door" pos="0.25 -0.22 0.4">
        <joint name="door_hinge" type="hinge" axis="0 0 -1" range="0 1.6"
               damping="1.0" frictionloss="0.1"/>
        <geom name="leaf" type="box" size="0.015 0.22 {HALF_H}" pos="0.015 0.22 {LEAF_Z}"
              rgba="0.7 0.6 0.5 1" mass="4"/>
        <geom name="handle_bar" type="capsule" fromto="0.06 0.40 -0.06 0.06 0.40 0.06"
              size="0.012" rgba="0.2 0.2 0.2 1" mass="0.1"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

#: narrow footprint, most of the mass on a wide slab up high — stands up on its own but
#: a modest shove tips it. The G6 fixture.
TOPHEAVY_XML = """
<mujoco model="topheavy">
  <compiler angle="radian"/>
  <option timestep="0.005"/>
  <worldbody>
    <body name="base" pos="0 0 0">
      <geom name="stem" type="box" size="0.05 0.05 0.6" pos="0 0 0.6"
            rgba="0.5 0.5 0.5 1" mass="1"/>
      <geom name="head" type="box" size="0.28 0.28 0.06" pos="0 0 1.26"
            rgba="0.8 0.3 0.3 1" mass="40"/>
    </body>
  </worldbody>
</mujoco>
"""


def make_freestanding_toy(tmp_path: Path, clearance: float = 0.10) -> Path:
    """The toy cabinet with a plinth: the door clears the floor by ``clearance``."""
    half_h = (0.8 - clearance) / 2.0
    d = Path(tmp_path) / "toy_free_cabinet"
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.xml").write_text(
        FREE_TOY_XML.replace("{HALF_H}", f"{half_h:g}")
                    .replace("{LEAF_Z}", f"{clearance / 2.0:g}"))
    (d / "convert_info.json").write_text(
        json.dumps({**INFO, "name": "toy_free_cabinet"}, indent=1))
    return d


def make_topheavy_asset(tmp_path: Path) -> Path:
    """A rigid prop that stands but topples: no joints, so G6 only."""
    d = Path(tmp_path) / "topheavy"
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.xml").write_text(TOPHEAVY_XML)
    (d / "convert_info.json").write_text(json.dumps({"name": "topheavy"}, indent=1))
    return d


def make_toy_asset(tmp_path: Path, frictionloss: float = 0.1) -> Path:
    d = Path(tmp_path) / "toy_cabinet"
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.xml").write_text(TOY_XML.replace("{FRICTIONLOSS}", str(frictionloss)))
    (d / "convert_info.json").write_text(json.dumps(INFO, indent=1))
    return d


def write_asset(tmp_path: Path, name: str, xml: str, info: dict | None = None) -> Path:
    """Write an arbitrary MJCF as a converted-asset dir. Used by the static-gate
    tests to plant one specific defect per fixture."""
    d = Path(tmp_path) / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.xml").write_text(xml)
    (d / "convert_info.json").write_text(json.dumps(info if info is not None else INFO,
                                                   indent=1))
    return d
