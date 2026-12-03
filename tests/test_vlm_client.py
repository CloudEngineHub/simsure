"""The VLM client contract: swappable backends, validation-as-abstention, the cache that
refuses to re-query, and the provenance record."""
import json

import pytest

from simsure.priors.author import backends as vc


SCHEMA = vc.make_schema(
    "toy", 1,
    {"a": {"fields": {"value": {"enum": ("x", "y"), "required": True},
                      "why": {"text": 20}}},
     "b": {"fields": {"n": {"number": (0.0, 10.0), "required": True}}}},
    prompt_file="TOY_PROMPT.md", answer_file="toy_answer.json", record_file="toy.json")


class FakeBackend(vc.Backend):
    """A third vendor: a new class, no schema/validator/cache change anywhere."""

    name = "fake"

    def __init__(self, reply, model="fake-1"):
        self.reply, self._model, self.calls = reply, model, 0

    def model_version(self):
        return self._model

    def answer(self, views, prompt, schema):
        self.calls += 1
        return self.reply


@pytest.fixture
def views(tmp_path):
    p = tmp_path / "views.png"
    p.write_bytes(b"\x89PNG not-really-a-png")
    return p


# --- validation ------------------------------------------------------------- #
#: unusable answers, trimmed from a 7-case sweep to the boundary and the extremes
BAD_REPLIES = [
    {"a": {"value": "nope"}},                  # outside the closed set
    {},                                        # empty
    "a string, not a dict",                    # not even a dict
    {"_malformed": "json decode error"},       # AgentBackend's sentinel
]


def test_validation_is_an_abstention_never_an_exception(tmp_path, views):
    """Every unusable answer becomes an empty record, and a usable one round-trips."""
    # the unusable answers: a record exists, with no blocks in it
    for i, reply in enumerate(BAD_REPLIES):
        rec = vc.ask(views, "p", SCHEMA, backend=FakeBackend(reply),
                     record_dir=tmp_path / f"bad{i}", oid="o1")
        assert rec is not None                  # an answer WAS given; it was unusable
        assert "a" not in rec and "b" not in rec, reply
        assert rec["_meta"]["blocks"] == [], reply

    # a valid answer round-trips, coerced to the declared types
    good = vc.ask(views, "p", SCHEMA,
                  backend=FakeBackend({"a": {"value": "x", "why": "because"},
                                       "b": {"n": 3}}),
                  record_dir=tmp_path / "good", oid="o1")
    assert good["a"] == {"value": "x", "why": "because"}
    assert good["b"] == {"n": 3.0}
    assert good["_meta"]["problems"] == []

    # one bad block does not take the good one
    mixed = vc.ask(views, "p", SCHEMA,
                   backend=FakeBackend({"a": {"value": "y"}, "b": {"n": 99}}),
                   record_dir=tmp_path / "mixed", oid="o1")
    assert mixed["a"]["value"] == "y" and "b" not in mixed
    assert any("b.n" in p for p in mixed["_meta"]["problems"])

    # the closed set is spelling-insensitive but still CLOSED
    blocks, _ = vc.validate({"a": {"value": " X "}}, SCHEMA)
    assert blocks["a"]["value"] == "x"
    blocks, problems = vc.validate({"a": {"value": "z"}}, SCHEMA)
    assert blocks == {} and problems

    # a required field missing, a wrong shape and unhashable junk all abstain too
    for bad in ({"a": {"why": "no value at all"}}, {"a": "not an object"},
                {"a": {"value": ["x"]}}):
        assert vc.validate(bad, SCHEMA)[0] == {}

    # and a custom validator that RAISES is an abstention, not a traceback
    def boom(_a, _s):
        raise ValueError("bad")

    sch = vc.make_schema("v", 1, {}, prompt_file="P", answer_file="A", record_file="R",
                         validator=boom)
    blocks, problems = vc.validate({"anything": 1}, sch)
    assert blocks == {} and "ValueError" in problems[0]


# --- cache ------------------------------------------------------------------ #
def test_the_cache_never_re_queries_but_every_input_change_invalidates_it(tmp_path,
                                                                         views):
    be = FakeBackend({"a": {"value": "x"}})
    first = vc.ask(views, "p", SCHEMA, backend=be, record_dir=tmp_path, oid="o1")
    again = vc.ask(views, "p", SCHEMA, backend=be, record_dir=tmp_path, oid="o1")
    assert be.calls == 1                        # build-time input, never a runtime call
    assert again == first

    # a schema version bump re-asks, and the record says which version answered
    v2 = dict(SCHEMA, version=2)
    vc.ask(views, "p", v2, backend=be, record_dir=tmp_path, oid="o1")
    assert be.calls == 2
    assert json.loads((tmp_path / "toy.json").read_text())["_meta"]["schema_version"] == 2

    # new pixels re-ask
    views.write_bytes(b"different pixels")
    vc.ask(views, "p", SCHEMA, backend=be, record_dir=tmp_path, oid="o1")
    assert be.calls == 3

    # and `force` is the only other override
    vc.ask(views, "p", SCHEMA, backend=be, record_dir=tmp_path, oid="o1", force=True)
    assert be.calls == 4

    # a SILENCE is not cached: `None` means nobody answered, and recording it as an
    # abstention would freeze the pending state forever
    quiet = FakeBackend(None)
    q = tmp_path / "quiet"
    assert vc.ask(views, "p", SCHEMA, backend=quiet, record_dir=q, oid="o1") is None
    assert not (q / "toy.json").exists()
    assert vc.ask(views, "p", SCHEMA, backend=quiet, record_dir=q, oid="o1") is None
    assert quiet.calls == 2

    # a corrupt record is re-asked, not raised
    c = tmp_path / "corrupt"
    c.mkdir()
    (c / "toy.json").write_text("{not json")
    assert vc.ask(views, "p", SCHEMA, backend=FakeBackend({"a": {"value": "x"}}),
                  record_dir=c, oid="o1")["a"]["value"] == "x"

    # the key carries WHO answered: both the version and the backend name
    a = vc.AgentBackend(model_version="agent:one")
    b = vc.AgentBackend(model_version="agent:two")
    assert vc.cache_key("o1", views, SCHEMA, a) != vc.cache_key("o1", views, SCHEMA, b)

    class _Other(vc.AgentBackend):
        name = "other"

    assert vc.cache_key("o1", views, SCHEMA, a) != vc.cache_key(
        "o1", views, SCHEMA, _Other(model_version="agent:one"))
    # a keyless lookup still resolves, so a reader that does not know who is asking
    # can still find a record
    assert vc.cache_key("o1", views, SCHEMA) != vc.cache_key("o1", views, SCHEMA, a)

    # staleness, as the readers see it
    fresh = {"_meta": {"schema": SCHEMA["name"], "schema_version": SCHEMA["version"]}}
    old = {"_meta": {"schema": SCHEMA["name"], "schema_version": SCHEMA["version"] - 1}}
    assert vc.record_is_stale(fresh, SCHEMA) == ""
    assert "schema" in vc.record_is_stale(old, SCHEMA)
    assert vc.record_is_stale(None, SCHEMA) == "absent"
    keyed = {"_meta": {"schema": SCHEMA["name"], "schema_version": SCHEMA["version"],
                       "key": vc.cache_key("o1", views, SCHEMA)}}
    assert vc.record_is_stale(keyed, SCHEMA, views) == ""
    views.write_bytes(views.read_bytes() + b"\x00")      # re-rendered
    assert "re-rendered" in vc.record_is_stale(keyed, SCHEMA, views)


# --- provenance, and the registry that keeps backends swappable -------------- #
def test_provenance_says_exactly_who_answered_and_a_vendor_is_just_a_class(tmp_path,
                                                                          views):
    """Provenance is mandatory because a corpus mixing backends must be attributable BEFORE
    the numbers disagree."""
    vc.ask(views, "p", SCHEMA, backend=FakeBackend({"a": {"value": "x"}}, "fake-7"),
           record_dir=tmp_path, oid="o1")
    on_disk = json.loads((tmp_path / "toy.json").read_text())
    m = on_disk["_meta"]
    assert (m["backend"], m["model_version"]) == ("fake", "fake-7")
    assert vc.provenance(on_disk) == "fake:fake-7"
    assert m["object_id"] == "o1" and m["views_sha256_16"] == vc.views_hash(views)
    assert m["raw"] == {"a": {"value": "x"}}     # the unvalidated answer, for audit

    # two backends are distinguishable in the record
    a, b = tmp_path / "a", tmp_path / "b"
    vc.ask(views, "p", SCHEMA, backend=FakeBackend({"a": {"value": "x"}}, "m1"),
           record_dir=a, oid="o1")
    vc.ask(views, "p", SCHEMA, backend=FakeBackend({"a": {"value": "x"}}, "m2"),
           record_dir=b, oid="o1")
    assert vc.provenance(vc.load_record(a, SCHEMA)) != \
        vc.provenance(vc.load_record(b, SCHEMA))

    # the backend name is not doubled when the version already carries it
    assert vc.provenance(
        {"_meta": {"backend": "local",
                   "model_version": "local:Qwen/Qwen3-VL-8B-Instruct"}}
    ) == "local:Qwen/Qwen3-VL-8B-Instruct"
    assert vc.provenance(
        {"_meta": {"backend": "agent", "model_version": "agent:undeclared"}}
    ) == "agent:undeclared"
    # a bare model version still gets its backend, and no record is "none"
    assert vc.provenance(
        {"_meta": {"backend": "anthropic", "model_version": "claude-haiku-4-5"}}
    ) == "anthropic:claude-haiku-4-5"
    assert vc.provenance(None) == "none"

    # the AgentBackend: it writes the prompt, returns
    # nothing, and picks up a hand-written answer on the next pass.
    # (the prompt and the answer live beside the RENDERS, so each case gets its own)
    agent = tmp_path / "agent"
    agent.mkdir()
    av = agent / "views.png"
    av.write_bytes(views.read_bytes())
    be = vc.AgentBackend(model_version="claude-code:test")
    assert vc.ask(av, "THE PROMPT", SCHEMA, backend=be, record_dir=agent,
                  oid="o1") is None
    assert (agent / "TOY_PROMPT.md").read_text() == "THE PROMPT"
    (agent / "toy_answer.json").write_text(json.dumps({"a": {"value": "y"}}))
    rec = vc.ask(av, "THE PROMPT", SCHEMA, backend=be, record_dir=agent, oid="o1")
    assert rec["a"]["value"] == "y"
    assert vc.provenance(rec) == "agent:claude-code:test"

    # a malformed hand-written answer is recorded, not raised
    bad = tmp_path / "badagent"
    bad.mkdir()
    bv = bad / "views.png"
    bv.write_bytes(views.read_bytes())
    (bad / "toy_answer.json").write_text("{oops")
    brec = vc.ask(bv, "p", SCHEMA, backend=vc.AgentBackend(), record_dir=bad,
                  oid="o1")
    assert brec["_meta"]["blocks"] == []
    assert "_malformed" in brec["_meta"]["raw"]

    # prompt / answer / record are three distinct files in every schema
    for sch in (SCHEMA, __import__(
            "simsure.priors.reader", fromlist=["x"]).schema()):
        assert len({sch["prompt_file"], sch["answer_file"], sch["record_file"]}) == 3

    # the registry: a known name resolves, an unknown one is an error
    assert isinstance(vc.get_backend(None), vc.AgentBackend)
    assert isinstance(vc.get_backend("anthropic"), vc.AnthropicBackend)
    with pytest.raises(KeyError):
        vc.get_backend("acme-vision")


# --- the API backend at corpus scale -----------------------------------------

class _FakeAPIStatusError(Exception):
    pass


class _FakeAPIConnectionError(Exception):
    pass


def _fake_anthropic(monkeypatch, errors, reply='{"class": {"value": "furniture"}}'):
    """An `anthropic` module whose create() raises `errors` in order, then answers."""
    import sys, types
    calls = {"n": 0}

    class _Msg:
        model = "test-model"
        stop_reason = "end_turn"
        content = [types.SimpleNamespace(type="text", text=reply)]

    class _Messages:
        def create(self, **kw):
            i = calls["n"]
            calls["n"] += 1
            if i < len(errors):
                raise errors[i]
            return _Msg()

    class _Client:
        def __init__(self, *a, **k):
            calls["client_kwargs"] = k
            self.messages = _Messages()

    mod = types.ModuleType("anthropic")
    mod.Anthropic = _Client
    mod.APIStatusError = _FakeAPIStatusError
    mod.APIConnectionError = _FakeAPIConnectionError
    monkeypatch.setitem(sys.modules, "anthropic", mod)
    monkeypatch.setattr(vc.AnthropicBackend, "_has_credentials",
                        staticmethod(lambda: True))
    return calls


def test_a_transport_failure_is_never_recorded_as_no_opinion(tmp_path, views,
                                                             monkeypatch):
    """A 429 must not become "the model had no opinion about this object"."""
    assert "haiku" in vc.AnthropicBackend.DEFAULT_MODEL.lower()

    # retries are delegated to the SDK (which retries 429/5xx and never a 400),
    # and bounded
    calls = _fake_anthropic(monkeypatch, [])
    assert vc.AnthropicBackend(verbose=False).answer(views, "p", SCHEMA) == {
        "class": {"value": "furniture"}}
    assert calls["client_kwargs"]["max_retries"] == vc.AnthropicBackend.MAX_ATTEMPTS - 1

    # an API error that survives the SDK's retries is "no answer", never a crash
    for err in (_FakeAPIStatusError("429"), _FakeAPIConnectionError("reset")):
        calls = _fake_anthropic(monkeypatch, [err])
        assert vc.AnthropicBackend(verbose=False).answer(views, "p", SCHEMA) is None
        assert calls["n"] == 1

    # a programming error is not swallowed as an abstention
    calls = _fake_anthropic(monkeypatch, [TypeError("bad kwarg")])
    with pytest.raises(TypeError):
        vc.AnthropicBackend(verbose=False).answer(views, "p", SCHEMA)

    # with no credentials at all it degrades quietly rather than crashing the batch
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setattr(vc.AnthropicBackend, "_has_credentials",
                        staticmethod(lambda: False))
    be = vc.AnthropicBackend(verbose=False)
    assert be.available()[0] is False
    assert be.answer(views, "p", SCHEMA) is None            # no key, no crash
    assert vc.ask(views, "p", SCHEMA, backend=be, record_dir=tmp_path, oid="o1") is None


@pytest.mark.skipif(__import__("importlib.util").util.find_spec("torch") is None,
                    reason="needs torch: the [vlm-local] extra")
def test_the_local_backend_loads_once_and_swallows_only_the_right_errors(monkeypatch,
                                                                        views):
    import threading
    import time

    import torch

    be = vc.LocalVLMBackend(model="stub", verbose=False)
    type(be)._loaded.pop("stub", None)
    loads = []

    def load_via_lock(self):
        got = self._loaded.get(self.model)
        if got is not None:
            return got
        with self._load_lock:
            got = self._loaded.get(self.model)
            if got is not None:
                return got
            loads.append(1)
            time.sleep(0.15)
            self._loaded[self.model] = ("model", "processor")
            return self._loaded[self.model]

    real = vc.LocalVLMBackend._pipe
    try:
        vc.LocalVLMBackend._pipe = load_via_lock
        ts = [threading.Thread(target=be._pipe) for _ in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    finally:
        vc.LocalVLMBackend._pipe = real
        type(be)._loaded.pop("stub", None)

    assert len(loads) == 1, f"{len(loads)} threads each loaded the checkpoint"

    # -- the error filter
    be2 = vc.LocalVLMBackend(verbose=False)
    monkeypatch.setattr(vc.LocalVLMBackend, "available",
                        classmethod(lambda cls: (True, "")))

    def raiser(exc):
        def _p(self):
            raise exc
        return _p

    # degrades to "no answer": the model had nothing to say
    monkeypatch.setattr(vc.LocalVLMBackend, "_pipe",
                        raiser(TypeError("generate() got an unexpected keyword")))
    assert be2.answer(views, "p", SCHEMA) is None

    # fatal: our bug, an unreadable checkpoint, or a full GPU
    for exc in (AttributeError("no attr"), NameError("nope"),
                ImportError("no module"), OSError("Can't load the model for 'X'"),
                torch.cuda.OutOfMemoryError("CUDA out of memory")):
        monkeypatch.setattr(vc.LocalVLMBackend, "_pipe", raiser(exc))
        with pytest.raises(type(exc)):
            be2.answer(views, "p", SCHEMA)


# --- the map_of scalar shorthand names its target --------------------------------- #
_MAP_SCHEMA = vc.make_schema(
    "toy_map", 1,
    {"m": {"fields": {"parts": {"map_of": {"mass_kg": {"number": (0.0, 10.0)}},
                                "map_scalar": "mass_kg", "required": True}}}},
    prompt_file="P.md", answer_file="a.json", record_file="r.json")

_NO_SCALAR_SCHEMA = vc.make_schema(
    "toy_nomap", 1,
    {"m": {"fields": {"parts": {"map_of": {
        "role": {"enum": ("closure", "micro")},
        "travel_m": {"number": (0.0, 10.0)}}, "required": True}}}},
    prompt_file="P.md", answer_file="a.json", record_file="r.json")


def test_a_bare_value_in_a_map_goes_to_the_field_the_schema_names():
    got, _ = vc.validate({"m": {"parts": {"Lid": 3.0}}}, _MAP_SCHEMA)
    assert got["m"]["parts"]["Lid"]["mass_kg"] == 3.0


def test_a_bare_value_is_dropped_with_a_problem_where_it_has_no_meaning():
    got, probs = vc.validate({"m": {"parts": {"Trigger": 0.005}}}, _NO_SCALAR_SCHEMA)
    assert "m" not in got
    assert any("map_scalar" in p for p in probs)


# --- the agent backend must not serve an answer under a contract it never saw ------ #
def test_a_schema_bump_does_not_launder_the_agent_s_old_answer(tmp_path, views):
    """On a key miss `ask` calls `answer`, and `AgentBackend` must not hand back the
    same file on disk to be validated and re-recorded under the new key with a fresh
    `answered_at`."""
    v1 = vc.make_schema("agenty", 1, {"b": {"fields": {"n": {"number": (0.0, 9.0),
                                                             "required": True}}}},
                        prompt_file="P.md", answer_file="a.json", record_file="r.json")
    v2 = dict(v1, version=2)
    be = vc.AgentBackend(model_version="agent:test")
    (tmp_path / "a.json").write_text(json.dumps({"b": {"n": 3.0}}))
    rec = vc.ask(views, "ask", v1, backend=be, record_dir=tmp_path, oid="o1")
    assert rec["b"]["n"] == 3.0
    # a current record is served without touching the answer file
    assert vc.ask(views, "ask", v1, backend=be, record_dir=tmp_path, oid="o1")["b"]["n"] == 3.0
    assert (tmp_path / "a.json").exists()
    # the bump must RE-ASK, i.e. wait for a new answer, not re-record the old one
    assert vc.ask(views, "ask", v2, backend=be, record_dir=tmp_path, oid="o1") is None
    assert not (tmp_path / "a.json").exists()
    assert (tmp_path / "a.json.superseded").exists()         # kept, never destroyed


def test_anthropic_backend_asks_for_structured_output(tmp_path, views, monkeypatch):
    """The API path gets a JSON Schema, not a "reply with only JSON" plea, and the
    per-part map comes back as a map even though it is asked as a list."""
    from simsure.priors import reader as op

    def objects(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                yield node
            for v in node.values():
                yield from objects(v)
    for sch in (op.schema(["door"]), op.grounding_schema(), op.travel_schema()):
        js = vc.json_schema(sch)
        assert js is not None
        assert all(o.get("additionalProperties") is False for o in objects(js))
    g = vc.json_schema(op.grounding_schema())["properties"]["grounding"]["properties"]
    assert list(g)[:2] == ["what", "support"], "describe-first ordering is the finding"
    it = g["interactions"]["items"]
    assert it["required"] == ["part", "action"] and it["additionalProperties"] is False

    reply = json.dumps({"travel": {"parts": [
        {"name": "door", "role": "closure", "travel_deg": 90}]}})
    calls = _fake_anthropic(monkeypatch, [], reply=reply)
    seen = {}
    import sys
    orig = sys.modules["anthropic"].Anthropic

    class _Spy(orig):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            inner = self.messages.create
            def create(**kw):
                seen.update(kw)
                return inner(**kw)
            self.messages.create = create
    sys.modules["anthropic"].Anthropic = _Spy

    out = vc.AnthropicBackend(verbose=False).answer(views, "p", op.travel_schema())
    assert out == {"travel": {"parts": {"door": {"role": "closure", "travel_deg": 90}}}}
    assert seen["output_config"]["format"]["type"] == "json_schema"
    assert "effort" not in seen["output_config"], "Haiku 4.5 rejects effort"
    assert "ONLY the JSON" not in seen["messages"][0]["content"][1]["text"]
    assert calls["n"] == 1



def test_model_env_vars_read_the_simsure_name_first_then_the_old_one(monkeypatch):
    """SIMSURE_* is the documented name; the older name is still read as a fallback."""
    import os
    import subprocess
    import sys
    pairs = (("SIMSURE_AGENT_MODEL", "GEOMVLM_AGENT_MODEL"),
             ("SIMSURE_VISION_MODEL", "PHYSICS_EXP_VISION_MODEL"),
             ("SIMSURE_LOCAL_VLM", "PHYSICS_EXP_LOCAL_VLM"))
    for new, old in pairs:
        monkeypatch.delenv(new, raising=False)
        monkeypatch.delenv(old, raising=False)
    assert vc.AgentBackend().model_version() == "agent:undeclared"
    monkeypatch.setenv("GEOMVLM_AGENT_MODEL", "old-agent")
    assert vc.AgentBackend().model_version() == "old-agent"
    monkeypatch.setenv("SIMSURE_AGENT_MODEL", "new-agent")
    assert vc.AgentBackend().model_version() == "new-agent"

    # the class defaults are read at import: check them in a fresh interpreter
    code = ("from simsure.priors.author import backends as b\n"
            "print(b.AnthropicBackend.DEFAULT_MODEL, b.LocalVLMBackend.DEFAULT_MODEL)")
    base = {k: v for k, v in os.environ.items() if k not in sum(pairs, ())}

    def defaults(**env):
        r = subprocess.run([sys.executable, "-c", code], env={**base, **env},
                           capture_output=True, text=True, check=True)
        return r.stdout.split()

    assert defaults(PHYSICS_EXP_VISION_MODEL="ov", PHYSICS_EXP_LOCAL_VLM="ol") == ["ov", "ol"]
    assert defaults(PHYSICS_EXP_VISION_MODEL="ov", PHYSICS_EXP_LOCAL_VLM="ol",
                    SIMSURE_VISION_MODEL="nv", SIMSURE_LOCAL_VLM="nl") == ["nv", "nl"]
