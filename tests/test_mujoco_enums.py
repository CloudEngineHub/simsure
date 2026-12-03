"""MuJoCo enum checks must hold on every MuJoCo version."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

mujoco = pytest.importorskip("mujoco")

ROOT = Path(__file__).resolve().parents[1]

XML = """<mujoco><worldbody>
 <body name="base"><freejoint name="free"/><geom type="box" size=".1 .1 .1"/>
  <body name="door"><joint name="h" type="hinge" range="0 1.5"/><geom type="box" size=".01 .1 .1"/></body>
  <body name="drawer"><joint name="s" type="slide" range="0 .3"/><geom type="box" size=".05 .05 .02"/></body>
  <body name="knob"><joint name="b" type="ball"/><geom type="sphere" size=".01"/></body>
 </body></worldbody></mujoco>"""


def test_remaining_joints_finds_hinges_and_slides(tmp_path):
    from simsure.refine.lids.detached import _remaining_joints
    xml = tmp_path / "model.xml"
    xml.write_text(XML)
    assert _remaining_joints(xml) == ["h", "s"]


def _uses_enum(node: ast.AST) -> bool:
    return any(isinstance(n, ast.Attribute) and n.attr.startswith("mj")
               and "mjt" in ast.unparse(n) for n in ast.walk(node))


def test_no_enum_membership_on_a_raw_model_value():
    """`x in (mujoco.mjtJoint.A, ...)` only with `x` already an int."""
    bad = []
    for p in sorted((ROOT / "simsure").rglob("*.py")):
        for n in ast.walk(ast.parse(p.read_text())):
            if not isinstance(n, ast.Compare):
                continue
            for op, right in zip(n.ops, n.comparators):
                if (isinstance(op, (ast.In, ast.NotIn)) and _uses_enum(right)
                        and isinstance(n.left, ast.Subscript)):
                    bad.append(f"{p.relative_to(ROOT)}:{n.lineno}: {ast.unparse(n)}")
    assert not bad, "wrap the model value in int():\n" + "\n".join(bad)
