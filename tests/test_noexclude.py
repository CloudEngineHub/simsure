"""`properties.write_noexclude` — the file G2/A4 must sweep."""
from __future__ import annotations

import xml.etree.ElementTree as ET

from simsure.refine import properties as props_mod

# two boxes deliberately overlapping by 20 mm, with the pair excluded — i.e. the
# defect G2 exists to catch, hidden behind the exclude that makes the asset usable.
_OVERLAPPING = """<mujoco model="t">
  <worldbody>
    <body name="base">
      <geom name="b" type="box" size="0.1 0.1 0.1" group="3"/>
      <body name="leaf" pos="0.18 0 0">
        <joint name="j_target" type="hinge" axis="0 0 1" range="0 1.5" limited="true"/>
        <geom name="l" type="box" size="0.1 0.1 0.1" group="3"/>
      </body>
    </body>
  </worldbody>
  <contact><exclude body1="base" body2="leaf"/></contact>
</mujoco>
"""

_NO_CONTACT = _OVERLAPPING.replace(
    "  <contact><exclude body1=\"base\" body2=\"leaf\"/></contact>\n", "")


def _write(tmp_path, xml):
    (tmp_path / "model.xml").write_text(xml)
    return tmp_path


def test_the_variant_is_the_model_minus_its_excludes_and_nothing_else(tmp_path):
    """Every `<exclude>` goes, and an emptied `<contact>` element does not get left behind."""
    d = _write(tmp_path, _OVERLAPPING)
    out = props_mod.write_noexclude(d)
    assert out is not None and out.name == "model_noexclude.xml"
    root = ET.parse(out).getroot()
    assert root.findall(".//exclude") == [], "an exclude survived into the variant"
    assert root.findall("contact") == [], "an emptied <contact> was left behind"

    assert len(ET.parse(d / "model.xml").getroot().findall(".//exclude")) == 1

    d2 = tmp_path / "clean"
    d2.mkdir()
    (d2 / "model.xml").write_text(_NO_CONTACT)
    assert props_mod.write_noexclude(d2) is None
    assert not (d2 / "model_noexclude.xml").exists()


def test_the_two_models_disagree_about_penetration(tmp_path):
    """The point of the whole exercise: the gate can now fail."""
    import mujoco

    from simsure.sim import a3_settle

    d = _write(tmp_path, _OVERLAPPING)
    out = props_mod.write_noexclude(d)

    def deepest(path):
        m = mujoco.MjModel.from_xml_path(str(path))
        r = a3_settle._sweep(m, mujoco.MjData(m))
        return r["max_penetration_mm"] if isinstance(r, dict) else 0.0

    excluded = deepest(d / "model.xml")
    variant = deepest(out)
    assert excluded == 0.0, "the excluded model should be blind to the overlap"
    assert variant > 1.0, (
        f"the variant must SEE the 20 mm overlap; got {variant} mm — if this is 0.0 "
        "the gate is still vacuous and the fix achieved nothing")
