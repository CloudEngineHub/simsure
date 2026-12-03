"""`friction_stamp.stamp_xml`: every geom with a friction attribute gets its part's
friction-rung attribute (static = on the root body; handle_bar = convert_info's handle part);
geoms without one are untouched."""
from simsure.refine.friction import friction_map, stamp_xml

XML = """<mujoco><worldbody>
<body name="base"><geom name="p0_c0" friction="1.0 0.02 0.001" solref="0.02 1"/>
<geom name="p0_vis" type="mesh"/>
<body name="leaf"><geom name="p1_gsd3_s1" friction="1.0 0.02 0.001"/>
<geom name="handle_bar_s2" friction="1.0 0.02 0.001" priority="1"/>
<geom name="handle_col_1_4" friction="1.0 0.02 0.001"/></body></body>
</worldbody></mujoco>"""


class Conv:
    part_meta = {"0": {"name": "Frame"}, "1": {"name": "Knob"}}

    def __init__(self):
        self.calls = []

    def _friction_attr(self, p, static, is_handle):
        self.calls.append((p, static, is_handle))
        return f' friction="{0.1 * (p + 1):g} 0.02 0.001" priority="1"'


def test_stamp_maps_parts_static_and_handles():
    c = Conv()
    out, st = stamp_xml(XML, c, {"handle_part_names": ["Knob"]})
    f = friction_map(out)
    assert f["p0_c0"] == ("0.1 0.02 0.001", "1")
    assert f["p1_gsd3_s1"] == ("0.2 0.02 0.001", "1")
    assert f["handle_bar_s2"] == ("0.2 0.02 0.001", "1")
    assert f["p0_vis"] == (None, None)
    assert sorted(c.calls) == [(0, True, False), (1, False, False), (1, False, True), (1, False, True)]
    assert st == {"geoms": 4, "changed": 4, "no_part": 0}
    assert 'solref="0.02 1"' in out and out.count("priority=") == 4


def test_handle_bar_without_known_part_is_left_alone():
    out, st = stamp_xml(XML, Conv(), {})
    assert friction_map(out)["handle_bar_s2"] == ("1.0 0.02 0.001", "1")
    assert st["no_part"] == 1


def test_resize_lifts_the_floor_cap_where_frictionloss_floor_reads_it(tmp_path, monkeypatch):
    """`resize(cap=False)` must uncap the floor inside `convert.mjcf_edit` (the name's home
    after the convert split) and restore it after."""
    from simsure.refine import friction as FS
    from simsure.refine.convert import build, mjcf_edit as ME
    cap0 = ME.FRICTIONLOSS_FLOOR_MAX_N
    seen = {}

    def fake(self, xml):
        seen["cap"] = ME.FRICTIONLOSS_FLOOR_MAX_N
        seen["floor"] = ME.frictionloss_floor(1e9, 1.0)
        return xml
    monkeypatch.setattr(build.Converter, "_joint_resistance", fake)
    (tmp_path / "model.xml").write_text("<mujoco/>")
    FS.resize(tmp_path, cap=False)
    assert seen["cap"] == float("inf") and seen["floor"][1] is False
    assert ME.FRICTIONLOSS_FLOOR_MAX_N == cap0
    FS.resize(tmp_path, cap=True)
    assert seen["cap"] == cap0 and seen["floor"][1] is True
