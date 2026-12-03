"""PhysXVerse category string -> content stratum, on a WordNet is-a backbone.

The strata decide which objects are sampled and how every dynamic table is broken
down. A hand-written word list cannot cover the long tail of category strings (a
source can ship thousands of distinct ones) and cannot say why "microwave" belongs
with "refrigerator".

The method follows a WordNet domain classifier: resolve the head noun, filter senses
to those that reach an object root, then take the domain whose anchor sits fewest
hops above. The anchors below are tuned for this content (plumbing, drinkware,
safety equipment, ...).

Both WordNet and a keyword list are kept, because each is wrong in a way the other
is not:

* the keyword list over-admits -- ``Office Furniture`` is furniture by word and a
  desk organiser in practice;
* WordNet under-admits where an anchor is missing -- ``Sanitary Ware``,
  ``Drinkware`` and ``Safety Equipment`` need the extra anchors below;
* WordNet can tie across domains -- ``bicycle`` sits 2 hops from both
  ``container`` and ``vehicle``. ``wheeled_vehicle.n.01`` as a vehicle anchor
  settles it at 1 hop, and the confidence gate catches whatever still ties.

So WordNet leads, the keyword list is the fallback when WordNet is not confident,
and ``Verdict.source`` records which one answered.

A second string, ``object_name``, is used beside ``category``. Name and category
often disagree, in four ways:

* the name refines the category -- ``Furniture`` + ``Wardrobe`` -> ``storage``,
  which flips ``openable_furniture`` on;
* the name is a product SKU -- ``SUPER WASH 69``;
* the name is not English -- ``Aparador chico de madera``, ``Szafka``;
* the name is worse -- ``Beverage Container`` -> ``containers`` beats
  ``Iced Tea`` -> ``food``, and ``Nightstand with Drawers`` resolves on
  ``drawers.n.01``, which is underpants.

:func:`_combine` states the rule. Nothing here language-detects or strips model
numbers: a SKU and a foreign noun phrase both fail to resolve, and the "never
override a resolved category" rule catches both.
"""
from __future__ import annotations

import functools
import re
import warnings
from dataclasses import dataclass, fields as _dc_fields

#: domain -> WordNet anchor synsets. A synset's domain is the anchor it reaches in
#: the fewest hops, so a specific anchor beats a general one.
ANCHORS: dict[str, tuple[str, ...]] = {
    # --- the manipulation-relevant content ---
    "furniture": ("furniture.n.01", "seat.n.03", "table.n.02", "bed.n.01"),
    #: `drawer.n.01` is filed under `container.n.01` in WordNet, not furniture;
    #: anchoring it here at 0 hops is what keeps a chest of drawers in storage.
    "storage": ("cabinet.n.01", "chest_of_drawers.n.01", "wardrobe.n.01",
                "locker.n.01", "safe.n.01", "file_cabinet.n.01", "shelf.n.01",
                "drawer.n.01", "bookcase.n.01", "chest.n.02"),
    "appliance": ("home_appliance.n.01", "appliance.n.02", "white_goods.n.01",
                  "kitchen_appliance.n.01"),
    #: sanitary/plumbing objects (toilets, cisterns, basins). `toilet.n.01` is a
    #: room; `toilet.n.02` is the fixture.
    "sanitary": ("plumbing_fixture.n.01", "toilet.n.02", "sink.n.01",
                 "bathtub.n.01"),
    "containers": ("container.n.01", "box.n.01", "bag.n.01", "vessel.n.03"),
    "household": ("kitchen_utensil.n.01", "tableware.n.01", "crockery.n.01",
                  "cutlery.n.02", "cooking_utensil.n.01", "utensil.n.01",
                  "drinking_vessel.n.01"),
    # --- mechanism classes, each stressing a different part of the battery ---
    #: `wheeled_vehicle.n.01` is load-bearing: without it bicycles, carts,
    #: skateboards and tanks tie with `container` and land in the wrong stratum.
    "vehicles": ("vehicle.n.01", "motor_vehicle.n.01", "craft.n.02",
                 "wheeled_vehicle.n.01"),
    "firearm": ("firearm.n.01", "gun.n.01", "weapon.n.01"),
    "figure_robot": ("automaton.n.02", "figure.n.04", "doll.n.01",
                     "plaything.n.01", "statue.n.01"),
    # --- everything else, kept so a nearest-anchor contest has real competition ---
    "tools": ("tool.n.01", "hand_tool.n.01", "power_tool.n.01"),
    "lighting": ("source_of_illumination.n.01", "lamp.n.02",
                 "lighting_fixture.n.01"),
    "electronics": ("electronic_equipment.n.01", "computer.n.01",
                    "telephone.n.01", "camera.n.01"),
    "personal": ("clothing.n.01", "footwear.n.02", "accessory.n.01",
                 "jewelry.n.01", "bag.n.04", "timepiece.n.01"),
    "architectural": ("door.n.01", "window.n.01", "stairway.n.01",
                      "building_material.n.01", "movable_barrier.n.01"),
    "industrial": ("machine.n.01", "engine.n.01", "motor.n.01",
                   "mechanical_device.n.01"),
    "instruments": ("scientific_instrument.n.01", "measuring_instrument.n.01",
                    "musical_instrument.n.01"),
    "sports": ("sports_equipment.n.01", "game_equipment.n.01"),
    "food": ("food.n.01", "food.n.02", "beverage.n.01"),
    "decor": ("decoration.n.01", "ornament.n.01", "vase.n.01", "sculpture.n.01"),
    "safety": ("protective_covering.n.01", "safety_belt.n.01",
               "breathing_device.n.01"),
}

#: a synset only counts if its closure reaches one of these -- the filter that kills
#: most-frequent-sense noise (`microwave.n.01` is radiation, `screw.n.01` a guard).
OBJECT_ROOTS = frozenset({"artifact.n.01", "food.n.01", "food.n.02"})
#: senses past this are the damaging tail. On curated category strings, 2 loses a
#: little WordNet coverage to the keyword fallback and avoids rare-sense errors such
#: as `Toy Figurine (Pony)`, whose only anchored sense is `shot_glass.n.01` at rank 3.
MAX_SENSE_RANK = 2
MAX_NGRAM = 4          # longest compound tried ("chest_of_drawers")
MAX_HOPS = 6           # an anchor further than this is not really an is-a claim
#: Sense selection orders candidates by (frequency rank, hops, -margin): frequency
#: first. Hops-first misfires on category strings when a rare sense happens to sit
#: closer to an anchor than the common sense does:
#:
#:   `stool`  rank 0 = a seat (1 hop from `seat.n.03`), rank 3 = `toilet.n.02`
#:            (0 hops). Hops-first files every stool under sanitary ware.
#:   `tank`   rank 0 = the armored vehicle (2 hops), rank 1 = a storage vessel
#:            (1 hop). Hops-first files a Light Tank as a container.
SENSE_ORDER_BY_RANK = True

#: domains that count as furniture-like: things with a carcass and a door.
#:
#: `containers` and `household` are not in it: a bare `Container` resolves to
#: `container.n.01` at full confidence and would put a gin bottle in the same bucket
#: as a wardrobe, and a mug lid turning under gravity is not a cupboard door failing
#: to stay shut.
#:
#: It is identical to OPENABLE_FURNITURE below. They stay two names because they
#: answer two questions (which stratum to report in, may this joint drift open).
#:
#: Not the VLM's per-object `class` answer: it calls many non-furniture objects
#: `furniture` (toys, animals, tools), so the word list is the better signal here.
FURNITURE_LIKE = frozenset({"furniture", "storage", "appliance", "sanitary"})
#: the strict reading: a thing with a carcass and a door, not a drinks bottle.
OPENABLE_FURNITURE = frozenset({"furniture", "storage", "appliance", "sanitary"})

#: --- the furniture articulation axis -------------------------------------------
#: A chair is furniture. So is a wardrobe that a source released with no door joint.
#: "This is not furniture" and "this is furniture the source forgot to joint" are
#: opposite findings, and the second is a defect in the dataset. `furniture_kind`
#: keeps them apart:
#:
#:   articulated          -- furniture with >= 1 declared movable group
#:   missing-articulation -- furniture that opens in the world and declares no joint.
#:                           A source annotation failure, counted as a defect.
#:   non-articulated      -- furniture with no moving part at all: a chair, a table,
#:                           an altar, a shelf. Correct as shipped, and still furniture.
FURNITURE_KINDS = ("articulated", "missing-articulation", "non-articulated")

#: domains whose members open by definition. `furniture` is not here: it is the mixed
#: domain (chairs and tables live in it, and so does any wardrobe whose `object_name`
#: failed to refine it into `storage`).
OPENS_BY_DOMAIN = frozenset({"storage", "appliance", "sanitary"})

#: ...so the domain alone is not enough, and neither is the word list: each misses
#: openable objects the other finds (nightstands, cupboards, lockers that stayed in
#: `furniture`). The rule is the union, the same shape as the WordNet-leads,
#: keyword-fallback rule elsewhere in this module.
#:
#: Not the VLM: its `class` block calls many non-furniture objects `furniture`. The
#: prior's `handle.kind` orders openable vs seating correctly but does not separate
#: them cleanly enough to classify on.
#:
#: The domain half over-admits fixtures and open shelving with no door, drawer or lid
#: (bathtubs and sinks in `sanitary`, open bookcases in `storage`); this veto drops
#: them. It loses to an explicit opening word, which is why it applies to the domain
#: half only: `Bathroom Sink Cabinet` is a sink and a cabinet, and the cabinet has a
#: door.
NEVER_OPENS_WORDS = re.compile(
    r"bathtub|bath\b|sink\b|basin|washbasin|shower|bidet|urinal|tub\b|"
    r"bookcase|book.?shelf|shelving|open.?shelf|rack\b", re.I)

OPENABLE_WORDS = re.compile(
    r"wardrobe|cabinet|cupboard|closet|dresser|drawer|chest\b|nightstand|bedside|"
    r"fridge|refrigerat|freezer|oven|microwave|dishwasher|washer|washing.?machine|"
    r"locker|sideboard|buffet|armoire|vanity|credenza|safe\b|toilet|hutch|commode|"
    r"filing", re.I)
#: domain -> mechanism stratum. Domains absent here fall to `mechanism_other`.
#: `containers` maps to `small_scale` rather than the residual bucket: containers are
#: mostly small portable goods (bottles, bins, bags), the same content `personal` and
#: `household` route there. Storage tanks are the minority this is wrong for.
MECHANISM_OF = {"vehicles": "vehicle", "figure_robot": "figure_robot",
                "firearm": "firearm", "household": "small_scale",
                "personal": "small_scale", "containers": "small_scale"}

_SPLIT = re.compile(r"[^a-z]+")
#: Category strings are not single compounds. They pack alternatives and
#: parenthetical specialisations into one string: `Container/Vessel`,
#: `Sanitary Ware (Toilet)`, `Kitchenware / Tableware`, `Armored Vehicle (Tank)`.
#: Right-headedness ("table lamp" is a lamp) is false across a slash: taking the last
#: token of `Container/Vessel` would file it under vehicles via `vessel.n.02`, a ship.
#: So the string is split into alternatives first and each is resolved on its own.
_ALTERNATIVES = re.compile(r"[/(),;]|\band\b|\bor\b|\bwith\b|\+")
_STOPWORDS = frozenset({"model", "models", "3d", "assembly", "object", "objects",
                        "generic", "misc", "other", "type", "style", "set", "unit",
                        "item", "piece", "part", "component", "device", "equipment",
                        "ware", "fixture", "product", "goods", "system"})


# --- the keyword fallback -------------------------------------------------------
# Used only for categories WordNet cannot resolve confidently. Word boundaries are
# required: a plain substring test scores "Ligh(tin)g Device" as a tin and
# "Por(table) Audio Device" as a table.
#
# Each list names a domain, and `_keyword_verdict` derives the stratum from
# FURNITURE_LIKE exactly as the WordNet path does, so one set is the source of truth.
#
# Which words sit in which list follows ANCHORS: `sink`, `safe`, `locker` and `chest`
# are furniture words here because `sink.n.01`, `safe.n.01`, `locker.n.01` and
# `chest.n.02` are furniture-like anchors.
_FURNITURE_KW = (
    "furniture", "cabinet", "drawer", "wardrobe", "dresser", "shelf", "shelving",
    "appliance", "refrigerator", "fridge", "freezer", "oven", "microwave", "dishwasher",
    "washing machine", "washer", "dryer", "sanitary", "toilet", "plumbing", "cupboard",
    "nightstand", "closet", "vanity", "storage", "desk", "stove",
    "sink", "safe", "locker", "chest",
)
_HOUSEHOLD_KW = (
    "drinkware", "kitchenware", "cookware", "tableware", "crockery", "cutlery",
    "utensil", "pot", "jug", "mug", "cup", "kettle", "teapot",
)
_CONTAINER_KW = (
    "container", "trash", "waste", "bin", "dustbin", "bottle", "flask", "jar",
    "canister", "cooler", "luggage", "suitcase", "backpack", "briefcase", "bag", "box",
    "lunchbox", "toolbox", "case", "crate", "barrel", "bucket", "basket",
    "first aid", "safety equipment", "mailbox", "urn", "tin", "vessel", "dispenser",
)
_MECHANISM_KW = {
    "vehicle": (r"\b(vehicle|car|automobile|truck|van|bus|motorcycle|aircraft|"
                r"airplane|boat|ship|tank|bicycle|cart|scooter)\b"),
    "figure_robot": (r"\b(humanoid|figure|figurine|robot|human model|mannequin|"
                     r"action figure|doll)\b"),
    "firearm": (r"\b(rifle|firearm|gun|pistol|handgun|revolver|weapon|"
                r"submachine|shotgun|carbine)\b"),
    "small_scale": (r"\b(kitchenware|cookware|eyewear|glasses|sunglasses|cutlery|"
                    r"utensil|tableware|jewelry|watch|timekeeping)\b"),
}


def _kw_re(words) -> re.Pattern:
    return re.compile(r"\b(" + "|".join(re.escape(w) for w in words) + r")\b", re.I)


CONTAINER_RE = _kw_re(_CONTAINER_KW)
HOUSEHOLD_RE = _kw_re(_HOUSEHOLD_KW)
FURNITURE_RE = _kw_re(_FURNITURE_KW)
MECHANISM_RE = {k: re.compile(v, re.I) for k, v in _MECHANISM_KW.items()}

#: (domain, pattern), most specific first -- "Storage Cabinet" is furniture, not a
#: container, and "Kitchenware Container" is household rather than either.
_KW_DOMAINS = (("furniture", FURNITURE_RE), ("household", HOUSEHOLD_RE),
               ("containers", CONTAINER_RE))


@functools.lru_cache(maxsize=1)
def _wn():
    """The WordNet corpus, or None (with one warning per process) if it is not installed.

    Returning None rather than raising is deliberate: the keyword fallback below is a
    real answer, just a weaker one, and `Verdict.source` records which ran. The warning
    says so up front, because the fallback changes the records' stratum/domain labels
    (never a verdict).
    """
    try:
        from nltk.corpus import wordnet as wn
        wn.synsets("chair", pos="n")     # forces the corpus load, not just the import
        return wn
    except Exception as e:                                          # noqa: BLE001
        warnings.warn(f"WordNet unavailable ({type(e).__name__}): the taxonomy falls back "
                      "to keywords, so records' stratum/domain labels may differ (verdicts do "
                      "not); run `simsure doctor --fetch-wordnet`",
                      RuntimeWarning, stacklevel=2)
        return None


def wordnet_available() -> bool:
    return _wn() is not None


@functools.lru_cache(maxsize=1)
def _anchor_index() -> dict[str, str]:
    """anchor synset name -> domain. An unknown anchor name fails LOUDLY.

    A typo'd anchor that silently vanished would look exactly like a domain that
    never matches, and a whole stratum would quietly empty out.
    """
    wn = _wn()
    if wn is None:
        return {}
    out: dict[str, str] = {}
    for domain, names in ANCHORS.items():
        for n in names:
            try:
                wn.synset(n)
            except Exception as exc:                                # noqa: BLE001
                raise RuntimeError(f"ANCHORS[{domain!r}]: unknown synset {n!r}") from exc
            out[n] = domain
    return out


@functools.lru_cache(maxsize=100_000)
def _hops_to_ancestors(name: str) -> dict[str, int]:
    """{ancestor: fewest hops up}, itself at 0.

    BFS, not `hypernym_paths()`: WordNet is a DAG, a synset can reach one ancestor
    by paths of different length, and only the shortest is the right specificity.
    """
    wn = _wn()
    syn = wn.synset(name)
    seen = {syn.name(): 0}
    frontier, depth = [syn], 0
    while frontier:
        depth += 1
        nxt = []
        for s in frontier:
            for h in s.hypernyms() + s.instance_hypernyms():
                if h.name() not in seen:
                    seen[h.name()] = depth
                    nxt.append(h)
        frontier = nxt
    return seen


@dataclass
class Verdict:
    """One decision, carrying the evidence that produced it.

    The leading fields always describe the **accepted** answer, so a caller that
    reads ``.domain`` / ``.stratum`` needs no change when a name is passed. The
    ``name_*`` / ``cat_*`` fields below record what each string said on its own,
    which is what makes a disagreement recomputable instead of averaged away.
    """
    domain: str = ""
    stratum: str = "mechanism"       # rigid | furniture-like | mechanism
    source: str = "none"             # wordnet | keyword | none -- the MECHANISM that
                                     # answered, never which string: `name_effect`
                                     # owns that axis (two meanings in one field is
                                     # the bug the `grounding` collision warns about)
    status: str = "no_match"         # ok | no_token | no_anchor | no_wordnet
    lemma: str = ""
    synset: str = ""
    anchor: str = ""
    hops: int = -1
    margin: int = 0                  # runner-up domain's hops - winner's; 0 = a tie
    head: bool = False               # did the resolved lemma cover the head noun?
    openable_furniture: bool = False
    #: only set on the furniture-like stratum, and only by `stratum_for` -- it needs
    #: the articulation fact, which `_classify_string` deliberately never sees.
    #: One of FURNITURE_KINDS, or "" for everything that is not furniture.
    furniture_kind: str = ""
    mechanism: str = ""
    # --- the second signal (object_name). All empty when no name was passed. ---
    #: what the CATEGORY alone said, kept even when the name's answer was accepted
    cat_domain: str = ""
    cat_stratum: str = ""
    #: what the NAME alone said, kept even when it was rejected
    name_domain: str = ""
    name_stratum: str = ""
    name_source: str = ""
    name_status: str = ""
    name_synset: str = ""
    #: none (no name) | same | refine | upgrade | unresolved | disagree
    name_effect: str = "none"
    #: both strings resolved, and they are not the same answer and not a refinement.
    #: THIS is the population a VLM call is worth spending on.
    disagrees: bool = False

    @property
    def confident(self) -> bool:
        """A unique domain, reached tightly, via the head noun."""
        return (self.status == "ok" and self.head and 0 <= self.hops <= MAX_HOPS
                and self.margin > 0)

    def as_record(self) -> dict:
        return {"domain": self.domain, "stratum": self.stratum,
                "furniture_kind": self.furniture_kind,
                "tax_source": self.source, "tax_status": self.status,
                "tax_synset": self.synset, "tax_anchor": self.anchor,
                "tax_hops": self.hops, "tax_margin": self.margin,
                "tax_confident": int(self.confident),
                "tax_cat_domain": self.cat_domain,
                "tax_name_domain": self.name_domain,
                "tax_name_stratum": self.name_stratum,
                "tax_name_source": self.name_source,
                "tax_name_effect": self.name_effect,
                "tax_disagrees": int(self.disagrees)}


def tokenize(name: str) -> list[str]:
    """Category string -> alphabetic tokens, lowercased. Trailing digits fall away."""
    return [t for t in _SPLIT.split((name or "").lower()) if t]


def _head_tokens(toks: list[str]) -> list[str]:
    """Tokens allowed to stand alone as the head noun.

    Under 3 chars goes (WordNet has "ax" and "pi", which only ever fire on noise),
    and so do the filler nouns PhysXVerse pads its categories with -- "Sanitary
    Ware" must resolve on `sanitary`, not on `ware`, whose first object sense is
    merchandise.
    """
    return [t for t in toks if len(t) >= 3 and t not in _STOPWORDS]


def _candidates(toks: list[str]) -> list[str]:
    """Lemmas to try, best-first: longest compound, then head noun.

    Right-to-left within each width because English noun compounds are right-headed
    -- "table lamp" is a lamp, "lamp table" is a table.
    """
    out = []
    for n in range(min(MAX_NGRAM, len(toks)), 1, -1):
        for i in range(len(toks) - n, -1, -1):
            out.append("_".join(toks[i:i + n]))
    out.extend(reversed(_head_tokens(toks)))
    return out


@functools.lru_cache(maxsize=100_000)
def _resolve_lemma(lemma: str) -> tuple:
    """(domain, synset, anchor, hops, margin) or () if nothing fits."""
    wn = _wn()
    if wn is None:
        return ()
    base = wn.morphy(lemma, wn.NOUN) or lemma
    try:
        senses = wn.synsets(base, pos="n")
    except Exception:                                               # noqa: BLE001
        return ()
    anchors = _anchor_index()
    best = None
    for rank, syn in enumerate(senses[:MAX_SENSE_RANK + 1]):
        ups = _hops_to_ancestors(syn.name())
        if not (OBJECT_ROOTS & ups.keys()):
            continue                        # the microwave / screw / mug repair
        hits = sorted((h, a) for a, h in ups.items() if a in anchors)
        if not hits:
            continue
        hops, anchor = hits[0]
        dom = anchors[anchor]
        # the runner-up must be a DIFFERENT domain; two anchors of one domain
        # agreeing is agreement, not ambiguity
        other = next((h for h, a in hits if anchors[a] != dom), None)
        margin = 99 if other is None else other - hops
        key = (rank, hops, -margin) if SENSE_ORDER_BY_RANK else (hops, rank, -margin)
        cand = (key, dom, syn.name(), anchor)
        if best is None or cand < best:
            best = cand
    if best is None:
        return ()
    key, dom, sname, anchor = best
    hops = key[1] if SENSE_ORDER_BY_RANK else key[0]
    return (dom, sname, anchor, hops, -key[2])


def _keyword_verdict(category: str, v: Verdict) -> Verdict:
    """Fill the domain from the word list, then derive the stratum the same way the
    WordNet path does. The fallback, never the first answer.

    The domain is recorded even though no synset backed it, because `Verdict.source`
    already says the word list answered and a bare `domain=""` made 2,964 objects
    (34 % of the corpus) unreadable in exactly the reports that break the strata down.
    """
    v.source = "keyword"
    cat = category or ""
    for dom, rx in _KW_DOMAINS:
        if rx.search(cat):
            v.domain = dom
            v.stratum = "furniture-like" if dom in FURNITURE_LIKE else "mechanism"
            v.openable_furniture = dom in OPENABLE_FURNITURE
            v.mechanism = "" if v.stratum == "furniture-like" else MECHANISM_OF.get(dom, "")
            return v
    for name, rx in MECHANISM_RE.items():
        if rx.search(cat):
            v.mechanism = name
            break
    v.stratum = "mechanism"
    return v


@functools.lru_cache(maxsize=20_000)
def _classify_string(category: str) -> Verdict:
    """One string -> a verdict, WordNet first and the word list as fallback.

    `articulated` is NOT an input: this answers *what the thing is*, and whether it
    moves is a separate fact read off `group_info`. `stratum_for` combines them.

    The cached Verdict is SHARED between callers, so nothing downstream may mutate
    it -- `_combine` and `stratum_for` both copy.
    """
    cat = category or ""
    if not _head_tokens(tokenize(cat)):
        return _keyword_verdict(cat, Verdict(status="no_token"))
    if _wn() is None:
        return _keyword_verdict(cat, Verdict(status="no_wordnet"))

    # each alternative is resolved as its own right-headed compound; the first
    # CONFIDENT one wins, so the primary label leads and a parenthetical
    # specialisation only answers when the primary reached no anchor
    v = Verdict(status="no_anchor")
    for phrase in _ALTERNATIVES.split(cat):
        toks = tokenize(phrase)
        heads = _head_tokens(toks)
        if not heads:
            continue
        head = heads[-1]
        for lemma in _candidates(toks):
            got = _resolve_lemma(lemma)
            if not got:
                continue
            dom, syn, anchor, hops, margin = got
            cand = Verdict(domain=dom, status="ok", lemma=lemma, synset=syn,
                           anchor=anchor, hops=hops, margin=margin,
                           head=head in lemma.split("_"))
            if cand.confident:
                v = cand
                break
            if v.status != "ok":
                v = cand          # keep the first resolution as evidence
        if v.confident:
            break

    if not v.confident:
        # keep the WordNet evidence on the record, but let the word list decide
        kw = _keyword_verdict(cat, v)
        return kw

    v.source = "wordnet"
    v.stratum = "furniture-like" if v.domain in FURNITURE_LIKE else "mechanism"
    v.openable_furniture = v.domain in OPENABLE_FURNITURE
    v.mechanism = "" if v.stratum == "furniture-like" else MECHANISM_OF.get(v.domain, "")
    return v


#: fields `_combine` copies wholesale when the name's answer is accepted -- i.e. the
#: answer itself plus the evidence that produced it. Listed rather than "everything"
#: so that a new `name_*` field cannot silently be overwritten by the name verdict's
#: own (empty) copy of it.
_ANSWER_FIELDS = ("domain", "stratum", "source", "status", "lemma", "synset",
                  "anchor", "hops", "margin", "head", "openable_furniture",
                  "mechanism")


def _resolved(v: Verdict) -> bool:
    """Did this string actually resolve? WordNet, confidently, or it did not.

    A keyword hit is deliberately NOT a resolution here. On a *category* the word
    list is a reasonable weak answer -- the string is curated and short. On an
    *object name* it is where the noise lives: `44 Burner Drawer - HBP14 Brazilian
    Rotizio` hits `drawer`, `Sala 80 Drawer OAK` hits `drawer`, `Single Oven Bosch
    - HBLP451RUC` hits `oven`, and `Table de Chevet` keeps a non-confident
    `table.n.02` on the record. Requiring `wordnet` + `confident` is what lets
    `_combine`'s rule 1 cover SKUs and non-English names without a single regex.
    """
    return v.source == "wordnet" and v.confident and bool(v.synset)


def _is_refinement(cat: Verdict, name: Verdict) -> bool:
    """Is the name's synset a hyponym of the category's, within MAX_HOPS?

    Hyponymy *is* the "same domain lineage" test: `wardrobe.n.01` sits 1 hop under
    `furniture.n.01`, so `Furniture` + `Wardrobe` is one claim made twice, the
    second time more precisely. `ice_tea.n.01` is nowhere under `container.n.01`,
    so `Beverage Container` + `Iced Tea` is not.

    Bounded by MAX_HOPS for the same reason the anchor search is: eight hops down
    from `container.n.01` is not "the same thing, said better", and unbounded
    descent from a general category would let almost any name through.
    """
    if not (_resolved(cat) and _resolved(name)) or _wn() is None:
        return False
    hops = _hops_to_ancestors(name.synset).get(cat.synset)
    return hops is not None and 0 < hops <= MAX_HOPS


def _combine(cat: Verdict, name: Verdict) -> Verdict:
    """Category verdict + name verdict -> one verdict, with both on the record.

    Four rules, in order, and the shape of the input is why:

    1. **A name that did not resolve never overrides a category that did.** SKUs and
       non-English names both land here, which is why no heuristic strips either.
    2. **A refinement is accepted** -- the name's synset is a hyponym of the
       category's (`Furniture` -> `Wardrobe` = `storage`, which flips
       `openable_furniture` on). This is the majority of the real gain.
    3. **A name may fill a category that answered nothing**, and only that: `domain
       == ""` means the category reached no anchor and no keyword, so there is
       nothing to demote. `Mechanical Component` + `Wheel` is the case.
    4. **Otherwise both are recorded and the disagreement is flagged.** The category
       stays the answer -- `Beverage Container` -> `containers` survives `Iced Tea`
       -> `food` -- and `disagrees` marks the object as worth a VLM call.

    A non-refinement never changes the answer: the category is the dataset's curated
    label, the name is whatever the author typed.

    A refinement can still move the stratum, in both directions, because it is the
    same claim made more precisely: `Storage Container` + `Treasure Chest` ->
    `storage` gains `openable_furniture`; `Lighting Furniture` + `Floor Lamp` ->
    `lighting` loses it, since `floor_lamp.n.01` sits 2 hops under `furniture.n.01`.
    """
    out = Verdict(**{f.name: getattr(cat, f.name) for f in _dc_fields(cat)})
    out.cat_domain, out.cat_stratum = cat.domain, cat.stratum
    out.name_domain, out.name_stratum = name.domain, name.stratum
    out.name_source, out.name_status = name.source, name.status
    out.name_synset = name.synset

    if not _resolved(name):
        out.name_effect = "unresolved"                                   # rule 1
        return out
    if (name.domain, name.stratum) == (cat.domain, cat.stratum):
        out.name_effect = "same"
        return out
    if _is_refinement(cat, name):                                        # rule 2
        out.name_effect = "refine"
    elif not cat.domain:                                                 # rule 3
        out.name_effect = "upgrade"
    else:                                                                # rule 4
        out.name_effect, out.disagrees = "disagree", True
        return out
    for f in _ANSWER_FIELDS:
        setattr(out, f, getattr(name, f))
    return out


@functools.lru_cache(maxsize=20_000)
def classify(category: str, name: str | None = None) -> Verdict:
    """Category (and optionally the object's name) -> stratum.

    `name` is optional: with no name the
    returned Verdict is the category-only one, `name_effect == "none"`, and every
    `name_*` field empty. See `_combine` for what the second string is allowed to do
    -- refine, fill a blank, or get flagged, never demote.
    """
    v = _classify_string(category or "")
    if not (name or "").strip():
        return v
    return _combine(v, _classify_string(name))


def opens_in_the_world(domain: str, category: str, name: str | None = None) -> bool:
    """Does this thing have a door, a drawer or a lid, whatever it declares?

    Domain or word list, because neither alone is enough -- see
    :data:`NEVER_OPENS_WORDS`. An explicit
    opening word always wins; the domain's coarser admission is vetoed for the
    fixtures and open shelving of :data:`NEVER_OPENS_WORDS`.
    """
    s = f"{category or ''} {name or ''}"
    if OPENABLE_WORDS.search(s):
        return True
    return domain in OPENS_BY_DOMAIN and not NEVER_OPENS_WORDS.search(s)


def stratum_for(category: str, articulated: bool, name: str | None = None) -> Verdict:
    """The stratum reports are broken down by, plus the furniture articulation axis.

    A rigid prop is `rigid`. Rigid furniture is still furniture: it keeps its stratum
    whatever it declares, and `furniture_kind` says which of the three it is. A
    `missing-articulation` verdict is a defect against the dataset
    (`audit.audit_one` counts it as `furniture_without_joint`); a `non-articulated`
    one is a chair, and correct as shipped.
    """
    v = classify(category, name)
    if v.stratum == "furniture-like":
        if articulated:
            kind = "articulated"
        elif opens_in_the_world(v.domain, category, name):
            kind = "missing-articulation"
        else:
            kind = "non-articulated"
        return Verdict(**{**v.__dict__, "furniture_kind": kind})
    if not articulated:
        return Verdict(**{**v.__dict__, "stratum": "rigid",
                          "openable_furniture": False, "mechanism": ""})
    return v
