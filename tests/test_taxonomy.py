"""The category -> stratum classifier."""
from __future__ import annotations

import pytest

from simsure.core import taxonomy as T

needs_wn = pytest.mark.skipif(not T.wordnet_available(),
                              reason="WordNet corpus not installed")


# --- the anchor table and what it decides --------------------------------------
# One row per case the classifier must get right. `domain` is pinned as well as
# `stratum`, because a category can land in a plausible stratum via the wrong domain.
STRATA = [
    # (category, stratum, domain, what it pins)
    ("Cabinet", "furniture-like", "storage", "the plain case"),
    ("Refrigerator", "furniture-like", "appliance", "the plain case"),
    ("Office Furniture", "furniture-like", "furniture", "furniture by word AND anchor"),
    # the object-root filter: `microwave.n.01` is electromagnetic radiation
    ("Microwave Oven", "furniture-like", "appliance", "object-root filter"),
    # `Sanitary Ware` reaches no anchor; the parenthetical does
    ("Sanitary Ware (Toilet)", "furniture-like", "sanitary", "parenthetical answers"),
    # neither a container nor a piece of kitchenware is furniture-like: no carcass,
    # no door. Gating A3 on them would charge a bottle cap or a mug lid turning under
    # gravity as a defect.
    ("Container", "mechanism", "containers", "the gin bottle, 0 hops, full confidence"),
    ("Storage Container", "mechanism", "containers", "a storage WORD is not a carcass"),
    ("Glass Bottle", "mechanism", "containers", "an instance of the same"),
    # `Container/Vessel` is two names for one thing, not a vessel-kind-of-container;
    # right-headedness across the slash took `vessel.n.02`, a ship
    ("Container/Vessel", "mechanism", "containers", "alternation is not a compound"),
    ("Kitchenware", "mechanism", "household", "household left FURNITURE_LIKE too"),
    ("Mug", "mechanism", "household", "a mug lid is not a cupboard door"),
    # WordNet routes wheeled vehicles under `container.n.01`: bicycle sits 2 hops
    # from both container and vehicle, and the tie broke alphabetically into
    # containers. `wheeled_vehicle.n.01` as a vehicles anchor settles it at 1 hop.
    ("Bicycle", "mechanism", "vehicles", "the alphabetical tie"),
    ("Armored Vehicle (Tank)", "mechanism", "vehicles", "the same, parenthesised"),
    ("Car", "mechanism", "vehicles", "the plain case"),
    ("Assault Rifle", "mechanism", "firearm", "a prop with a mechanism"),
    # rank 0 of `stool` is a seat (1 hop); rank 3 is `toilet.n.02` (0 hops).
    # Ordering by hops first filed every stool under sanitary ware.
    ("Stool", "furniture-like", "furniture", "hops must not outrank sense rank"),
]


@needs_wn
def test_the_anchor_table_is_well_formed_and_decides_these_categories():
    # a typo'd anchor would silently empty a whole stratum
    idx = T._anchor_index()
    assert len(idx) == sum(len(v) for v in T.ANCHORS.values())

    seen: dict[str, str] = {}
    for dom, names in T.ANCHORS.items():
        for n in names:
            assert n not in seen, f"{n} claimed by {seen.get(n)} and {dom}"
            seen[n] = dom

    bad = []
    for cat, stratum, domain, why in STRATA:
        v = T.stratum_for(cat, True)
        if (v.stratum, v.domain) != (stratum, domain):
            bad.append(f"{cat!r} -> {v.stratum}/{v.domain} not {stratum}/{domain} ({why})")
    assert not bad, "; ".join(bad)

    # `Sanitary Ware` alone reaches no anchor and lands via the keyword list — and
    # says so, so a stratum built by two mechanisms is never averaged away
    sw = T.stratum_for("Sanitary Ware", True)
    assert sw.stratum == "furniture-like" and sw.source == "keyword"


# --- provenance, fallback, and the fields all coming off ONE set ---------------

def test_every_field_is_derived_from_one_set_whichever_mechanism_answered():
    """The wiring contract, which holds with or without WordNet."""
    cats = [c for c, _, _, _ in STRATA] + [
        "Furniture", "Wardrobe", "Drinkware", "Beverage Bottle", "Sanitary Ware",
        "Lighting Device", "Portable Audio Device", "Storage Bin", "Aircraft",
        "Mechanical Component", "Zorblax Quuxifier", "", "   ", "3d", "!!!"]

    for cat in cats:
        for art in (True, False):
            v = T.stratum_for(cat, art, None)
            assert v.source in {"wordnet", "keyword", "none"}, cat
            if v.stratum == "rigid":                 # the non-furniture prop branch
                assert not art and v.mechanism == "" and v.furniture_kind == ""
                continue
            assert v.stratum == (
                "furniture-like" if v.domain in T.FURNITURE_LIKE else "mechanism"), cat
            assert v.openable_furniture == (v.domain in T.OPENABLE_FURNITURE), cat
            assert v.mechanism == ("" if v.stratum == "furniture-like"
                                   else T.MECHANISM_OF.get(v.domain, "")), cat

    assert T.OPENABLE_FURNITURE <= T.FURNITURE_LIKE

    # the keyword path's domains
    kv = T._keyword_verdict("Drinkware", T.Verdict(status="no_anchor"))
    assert kv.source == "keyword" and kv.domain == "household"
    assert T._keyword_verdict("Beverage Bottle", T.Verdict(status="no_anchor")).domain \
        == "containers"

    # word boundaries: 'Ligh(tin)g Device' is not a container
    assert not T.CONTAINER_RE.search("Lighting Device")
    assert not T.CONTAINER_RE.search("Portable Audio Device")
    assert T.CONTAINER_RE.search("Storage Bin")

    # an unresolvable category falls back rather than crashing
    z = T.classify("Zorblax Quuxifier")
    assert z.source == "keyword" and z.stratum == "mechanism"

    # a category alone is byte-for-byte the pre-name answer: 8 call sites pass one
    for cat in ["Cabinet", "Furniture", "Beverage Container", "Sanitary Ware", "",
                "Zorblax Quuxifier", "Container/Vessel"]:
        assert T.classify(cat) == T.classify(cat, None)
        assert T.classify(cat, "") == T.classify(cat)
        v = T.classify(cat)
        assert v.name_effect == "none" and v.disagrees is False
        assert (v.name_domain, v.name_source, v.cat_domain) == ("", "", "")

    # `classify` is lru_cached and hands out shared Verdicts; `_combine` copies
    before = T.classify("Furniture")
    T.classify("Furniture", "Wardrobe")
    assert T.classify("Furniture").domain == before.domain
    assert before.name_effect == "none"

    # every record is JSON-safe, with and without a name
    rec = T.classify("Cabinet").as_record()
    assert set(rec) >= {"domain", "stratum", "tax_source", "tax_confident"}
    assert isinstance(rec["tax_confident"], int)
    nrec = T.classify("Beverage Container", "Iced Tea").as_record()
    assert set(nrec) >= {"tax_name_domain", "tax_name_effect", "tax_disagrees",
                         "tax_cat_domain"}
    assert isinstance(nrec["tax_disagrees"], int)


# --- the rigid / furniture split ----------------------------------------------

def test_a_rigid_prop_is_rigid_but_rigid_furniture_is_still_furniture():
    """`furniture_kind` is the sub-axis that split them."""
    prop = T.stratum_for("Assault Rifle", articulated=False)
    assert prop.stratum == "rigid"
    assert prop.mechanism == "" and prop.furniture_kind == ""

    cab = T.stratum_for("Cabinet", articulated=False)
    assert cab.stratum == "furniture-like"
    assert cab.furniture_kind == "missing-articulation"

    art = T.stratum_for("Cabinet", articulated=True)
    assert art.stratum == "furniture-like"
    assert art.openable_furniture is True
    assert art.furniture_kind == "articulated"

    chair = T.stratum_for("Furniture", articulated=False, name="Wooden Simple Chair")
    assert chair.stratum == "furniture-like"
    assert chair.furniture_kind == "non-articulated"

    # the kind is a sub-axis of ONE stratum, not a fourth column on every record
    for cat, a in (("Assault Rifle", True), ("Vehicle", False), ("Car", True)):
        assert T.stratum_for(cat, articulated=a).furniture_kind == ""

    # articulation is measured, not guessed: `Wardrobe` still resolves to storage
    # and the object is still furniture, but the name may never claim a joint the
    # release did not declare
    nm = T.stratum_for("Furniture", False, "Wardrobe")
    assert nm.stratum == "furniture-like"
    assert nm.furniture_kind == "missing-articulation" != "articulated"
    assert nm.domain == "storage" or not T.wordnet_available()


def test_missing_wordnet_warns_once(monkeypatch):
    """The keyword fallback changes the records' labels, so a run without WordNet says so."""
    import sys
    import warnings
    monkeypatch.setitem(sys.modules, "nltk.corpus", None)      # the import raises
    T._wn.cache_clear()
    try:
        with pytest.warns(RuntimeWarning, match="WordNet unavailable"):
            assert not T.wordnet_available()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert not T.wordnet_available()                     # cached: no second warning
    finally:
        T._wn.cache_clear()


def test_opens_in_the_world_needs_domain_or_word_and_a_veto_over_both():
    # domain says so (`Storage Container` -> storage), the word list does not
    assert T.opens_in_the_world("storage", "Storage Container", "Cerca 40 WN")
    # the word list says so, the domain is the mixed `furniture`
    v = T.classify("Furniture", "Wooden Nightstand")
    assert v.domain == "furniture"
    assert T.opens_in_the_world(v.domain, "Furniture", "Wooden Nightstand")
    # neither
    assert not T.opens_in_the_world("furniture", "Furniture", "Red Chair")

    # the veto
    assert not T.opens_in_the_world("sanitary", "Bathroom Fixture", "Classic Bathtub")
    assert not T.opens_in_the_world("sanitary", "Kitchen Sink", "Neo N4017-63R")
    assert not T.opens_in_the_world("storage", "Furniture", "Old Bookcase")
    assert T.opens_in_the_world("storage", "Furniture/Plumbing Fixture",
                                "Bathroom Sink Cabinet")
    # a toilet has a lid, and stays
    assert T.opens_in_the_world("sanitary", "Sanitary Ware", "Dirty Toilet")


# --- the object NAME as a second signal ----------------------------------------
# PhysXVerse ships `object_name` beside `category`, and on the 60 staged objects
# the two strings disagree on stratum+domain 56.7 % of the time. The rule is NOT
# "use the name": refine, fill a blank, or flag -- never override.

@needs_wn
def test_the_name_refines_fills_or_flags_but_never_overrides():
    """Every clause of `taxonomy._combine`, one case each."""
    # refine: Furniture + a cabinet word -> storage, and openable stays on
    for nm in ["Wardrobe", "Closet", "Dresser", "Chest of Drawers", "Cabinet"]:
        v = T.stratum_for("Furniture", True, nm)
        assert (v.domain, v.name_effect) == ("storage", "refine"), nm
        assert v.stratum == "furniture-like" and v.openable_furniture is True
        assert v.disagrees is False
        assert v.cat_domain == "furniture"      # what the category said is kept

    # refine that flips openable_furniture ON ...
    chest = T.stratum_for("Storage Container", True, "Treasure Chest")
    assert (chest.domain, chest.name_effect) == ("storage", "refine")
    assert chest.openable_furniture is True
    assert T.classify("Storage Container").openable_furniture is False
    # ... and its honest counterpart, a refine that moves the stratum the other way
    lamp = T.stratum_for("Lighting Furniture", True, "Floor Lamp")
    assert (lamp.domain, lamp.name_effect) == ("lighting", "refine")
    assert lamp.openable_furniture is False

    # unresolved: a SKU and a non-English name both leave the category untouched
    for cat, nm in [("Washing Machine", "SUPER WASH 69"),
                    ("Furniture - Chest of Drawers", "Sala 80 Drawer OAK"),
                    ("Furniture - Wooden Cabinet", "Aparador chico de madera"),
                    ("Furniture - Nightstand", "Table de Chevet")]:
        base, v = T.classify(cat), T.classify(cat, nm)
        assert (v.domain, v.stratum, v.openable_furniture) == (
            base.domain, base.stratum, base.openable_furniture), (cat, nm)
        assert v.name_effect == "unresolved" and v.disagrees is False

    # upgrade: `Mechanical Component` reaches no anchor and no keyword
    assert T.classify("Mechanical Component").domain == ""
    up = T.stratum_for("Mechanical Component", True, "Wheel")
    assert up.domain == "industrial" and up.name_effect == "upgrade"
    # and the fill does NOT reach a category that did answer, however weakly
    weak = T.classify("Furniture - Nightstand")
    assert weak.source == "keyword" and weak.domain == "furniture"
    kept = T.classify("Furniture - Nightstand", "Iced Tea")
    assert kept.domain == "furniture" and kept.name_effect == "disagree"

    # disagree: the category stands, the name is recorded, the object is flagged
    for cat, nm in [("Beverage Container", "Iced Tea"),
                    ("Server Cabinet", "Spytech Server"),
                    ("Furniture", "Nightstand with Drawers")]:
        v = T.classify(cat, nm)
        assert v.disagrees is True
        assert v.domain == T.classify(cat).domain
        assert v.name_domain and v.name_domain != v.domain
    tea = T.stratum_for("Beverage Container", True, "Iced Tea")
    assert tea.domain == "containers" and tea.stratum == "mechanism"
    assert tea.name_domain == "food"                 # recorded, not silently resolved
    assert tea.as_record()["tax_disagrees"] == 1

    # same: two strings agreeing is not a disagreement
    fr = T.classify("Home Appliance", "Refrigerator")
    assert fr.name_effect == "same" and fr.disagrees is False
    assert fr.domain == "appliance"


@needs_wn
def test_only_a_wordnet_confident_hyponym_counts_as_a_refinement():
    """The mechanism behind "never override": what makes a name eligible at all."""
    assert T.FURNITURE_RE.search("Sala 80 Drawer OAK")
    assert T._classify_string("Sala 80 Drawer OAK").source == "keyword"
    assert T._resolved(T._classify_string("Sala 80 Drawer OAK")) is False
    assert T._resolved(T._classify_string("Wardrobe")) is True

    assert T._is_refinement(T.classify("Furniture"), T.classify("Wardrobe"))
    assert not T._is_refinement(T.classify("Furniture"),
                                T.classify("Nightstand with Drawers"))
    assert not T._is_refinement(T.classify("Beverage Container"),
                                T.classify("Iced Tea"))

    # a modifier may label an asset but must not do so confidently, and margin 0
    # means two domains tied and the answer is a coin flip
    v = T.classify("Cabinet")
    assert v.confident and v.head
    for cat in ["Cabinet", "Bicycle", "Kitchenware"]:
        c = T.classify(cat)
        if c.source == "wordnet":
            assert c.margin > 0
