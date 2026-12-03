"""One VLM interface, swappable backends: the record half.

Schema descriptors, the validator, the cache key, record I/O and provenance. The
backends and `ask` are in :mod:`simsure.priors.author.backends` ([vlm] extra). A call
looks like::

    ans = ask(views_png, prompt, SCHEMA, backend=AgentBackend(), record_dir=d, oid=oid)

and the call sites never learn which backend answered:

    ``answer(views: Path, prompt: str, schema: dict) -> dict | None``   (None = no answer)

Backends: `AgentBackend` (the default — writes the prompt, reads back the JSON an
agent leaves) and `AnthropicBackend` (the API path). A new vendor is a new backend
class and nothing else: the schema, the validator, the cache and the record live here
and none of them mentions a vendor.

Two things live here rather than in the backends, because they make answers
comparable across models:

* The validator (:func:`validate`) — declarative, closed answer sets only, and a
  malformed answer is an abstention, not a crash. Every block is independently
  omittable; a block whose required field is missing or out of set is simply absent
  from the record, and the consumer falls through to its existing default.
* The record — every cached answer stores which backend and which model version
  produced it, so a corpus mixing backends stays attributable.

Caching: key = ``oid + views hash + schema version``. An existing record is never
re-queried: the prior is a build-time input, never a runtime call. A prompt or
schema change bumps the schema version, which changes the key, which invalidates
cleanly. ``force=True`` is the only override.

Note what is not cached: ``None``. A backend that returned nothing did not answer
(the agent has not written the file yet; there is no API key), and recording a
silence as an abstention would freeze the pending state forever.
"""
from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from simsure.priors.author.backends import Backend

#: Bumped when the *record* layout changes (not when a schema does). Part of the
#: cache key, so a layout change re-asks rather than mixing two shapes.
CLIENT_VERSION = 1

_MAX_MAP_ENTRIES = 64          # a per-part map longer than this is a runaway answer
_MAX_TEXT = 400


# --------------------------------------------------------------------------- #
# 1. schema descriptors — declarative, so the validator is backend-independent
# --------------------------------------------------------------------------- #
def make_schema(name: str, version: int, blocks: dict[str, dict], *,
                prompt_file: str, answer_file: str, record_file: str,
                validator: Callable[[dict, dict], tuple[dict, list[str]]] | None = None,
                ) -> dict:
    """Build the schema dict passed to ``answer()``.

    ``blocks`` maps block name -> ``{"fields": {field: spec}}``; a field spec is one of

        {"enum": (...), "aliases": {...}, "required": bool}
        {"number": (lo, hi), "required": bool}
        {"text": max_len}
        {"bool": True}
        {"map_of": {subfield: spec}, "map_scalar": "mass_kg"}   # per-part mass_kg
        {"list_of": {subfield: spec}}                           # [{part, action}, ...]

    Closed answer sets are the point: an ``enum`` is checkable and a free string is
    not, which is the same argument the orientation plan makes about quaternions.

    The three file names are the **agent file contract**: where the prompt is written,
    where a hand-written answer is read from, and where the validated record with its
    provenance is stored. They are deliberately three different files — a record that
    doubled as the agent's answer file would read its own output back as an answer.

    ``validator`` overrides the declarative check for schemas that are not block-shaped
    (the legacy joint prior); it gets ``(answer, schema)`` and returns ``(blocks, problems)``.
    """
    return {"name": name, "version": int(version), "blocks": blocks,
            "prompt_file": prompt_file, "answer_file": answer_file,
            "record_file": record_file, "validator": validator}


def norm_key(v: Any) -> str:
    """The normal form for matching a name or a closed-set value. Exported so every
    matcher shares it: `"Bottom  Drawer"` must match the part named `"Bottom Drawer"`."""
    return _norm(v)


def _norm(v: Any) -> str:
    """Case/space/underscore/hyphen-insensitive normal form for closed-set matching."""
    s = str(v).strip().lower()
    for ch in ("_", "-", "/"):
        s = s.replace(ch, " ")
    return " ".join(s.split())


def _check_list(val: Any, spec: dict) -> tuple[list | None, list[str]]:
    """A `list_of` field: (surviving items, problems of the dropped ones).

    A list of small records, e.g. `interactions: [{"part", "action"}]`. An item with a
    required sub-field missing or out of set is DROPPED with a problem; the rest
    survive. An empty list is a real answer ("nothing"), not an abstention. Exact
    duplicates collapse.
    """
    if not isinstance(val, list):
        return None, [f"expected a list, got {type(val).__name__}"]
    out, probs = [], []
    for i, it in enumerate(val[:_MAX_MAP_ENTRIES]):
        if not isinstance(it, dict):
            probs.append(f"[{i}]: not an object")
            continue
        entry, bad = {}, False
        for sub, sub_spec in spec["list_of"].items():
            if it.get(sub) is None:
                if sub_spec.get("required"):
                    probs.append(f"[{i}].{sub}: missing")
                    bad = True
                continue
            cv, prob = _check_field(it[sub], sub_spec)
            if prob:
                probs.append(f"[{i}].{sub}: {prob}")
                bad = bad or bool(sub_spec.get("required"))
            else:
                entry[sub] = cv
        if not bad and entry and entry not in out:
            out.append(entry)
    return out, probs


def _check_field(val: Any, spec: dict) -> tuple[Any, str | None]:
    """(clean value, problem). ``problem`` non-None means the field is unusable."""
    if "enum" in spec:
        table = {_norm(c): c for c in spec["enum"]}
        table.update({_norm(k): v for k, v in (spec.get("aliases") or {}).items()})
        hit = table.get(_norm(val))
        if hit is None:
            return None, f"{val!r} not in {tuple(spec['enum'])}"
        return hit, None
    if "number" in spec:
        lo, hi = spec["number"]
        try:
            f = float(val)
        except (TypeError, ValueError):
            return None, f"{val!r} is not a number"
        if not (f == f) or f in (float("inf"), float("-inf")):
            return None, "not finite"
        if not (lo <= f <= hi):
            return None, f"{f:g} outside [{lo:g}, {hi:g}]"
        return f, None
    if "bool" in spec:
        if not isinstance(val, bool):
            return None, f"{val!r} is not a bool"
        return val, None
    if "list_of" in spec:
        out, probs = _check_list(val, spec)
        if out is None or (val and not out):
            return None, "; ".join(probs) or "no usable items"
        return out, None
    if "map_of" in spec:
        if not isinstance(val, dict):
            return None, f"expected an object, got {type(val).__name__}"
        out, probs = {}, []
        for k, v in list(val.items())[:_MAX_MAP_ENTRIES]:
            if not isinstance(v, dict):
                # `{"part": 3.0}` shorthand; the target field is named by the
                # schema (`map_scalar`), not taken by position. A map with no
                # `map_scalar` has no unambiguous scalar meaning (0.005 could be
                # metres or degrees), so the entry is dropped with a problem recorded.
                target = spec.get("map_scalar")
                if not target:
                    probs.append(f"{k}: expected an object, got "
                                 f"{type(v).__name__} and this map declares no "
                                 f"`map_scalar`")
                    continue
                v = {target: v}
            entry = {}
            for sub, sub_spec in spec["map_of"].items():
                if v.get(sub) is None:
                    continue
                cv, prob = _check_field(v[sub], sub_spec)
                if prob:
                    probs.append(f"{k}.{sub}: {prob}")
                else:
                    entry[sub] = cv
            if entry:
                out[str(k)] = entry
        if not out:
            return None, "; ".join(probs) or "no usable entries"
        return out, None
    # free text — length-capped, never load-bearing
    s = str(val).strip()
    if not s:
        return None, "empty"
    return s[: int(spec.get("text") or _MAX_TEXT)], None


def validate(answer: dict, schema: dict) -> tuple[dict, list[str]]:
    """(usable blocks, problems). **Never raises.**

    A block survives only if every ``required`` field of it is present and in set;
    otherwise the block is dropped and the consumer falls through to its default —
    the ``materials`` precedent ("omit a part when you cannot tell"), applied to a
    whole answer. A fully malformed answer yields ``({}, [...])``, which is an
    abstention, not an exception.
    """
    if schema.get("validator") is not None:
        try:
            return schema["validator"](answer, schema)
        except Exception as e:                       # a validator bug is still an abstention
            return {}, [f"validator raised {type(e).__name__}: {e}"]
    problems: list[str] = []
    if not isinstance(answer, dict):
        return {}, [f"answer is not an object, got {type(answer).__name__}"]
    out: dict[str, dict] = {}
    for bname, bspec in schema["blocks"].items():
        raw = answer.get(bname)
        if raw is None:
            continue                                  # omitted block: no problem at all
        if not isinstance(raw, dict):
            problems.append(f"{bname}: not an object, block dropped")
            continue
        block, dropped = {}, False
        for fname, fspec in bspec["fields"].items():
            if raw.get(fname) is None:
                if fspec.get("required"):
                    problems.append(f"{bname}.{fname}: missing — block dropped")
                    dropped = True
                continue
            val, prob = _check_field(raw[fname], fspec)
            if "list_of" in fspec and not prob:
                # the field survived; say which items did not
                problems += [f"{bname}.{fname}{p} — item dropped"
                             for p in _check_list(raw[fname], fspec)[1]]
            if prob:
                problems.append(f"{bname}.{fname}: {prob}"
                                + (" — block dropped" if fspec.get("required") else " — ignored"))
                dropped = dropped or bool(fspec.get("required"))
                continue
            block[fname] = val
        if dropped or not block:
            continue
        out[bname] = block
    if not out and isinstance(answer, dict) and answer:
        problems.append("no usable block in the answer")
    return out, problems


def _field_json_schema(spec: dict) -> dict:
    """One field spec as JSON Schema. Ranges and length caps are left to `validate`
    (structured outputs does not enforce numeric or length constraints)."""
    if "enum" in spec:
        return {"type": "string", "enum": [str(c) for c in spec["enum"]]}
    if "number" in spec:
        return {"type": "number"}
    if "bool" in spec:
        return {"type": "boolean"}
    if "list_of" in spec:
        sub = spec["list_of"]
        return {"type": "array", "items": {
            "type": "object",
            "properties": {k: _field_json_schema(v) for k, v in sub.items()},
            "required": [k for k, v in sub.items() if v.get("required")],
            "additionalProperties": False}}
    if "map_of" in spec:
        # A per-part map has open keys, which structured outputs cannot express
        # (`additionalProperties` must be false). It is asked as a list of
        # {"name", ...} items and folded back into a map by `_fold_maps`.
        props = {"name": {"type": "string"}}
        props.update({k: _field_json_schema(v) for k, v in spec["map_of"].items()})
        return {"type": "array", "items": {
            "type": "object", "properties": props, "required": ["name"],
            "additionalProperties": False}}
    return {"type": "string"}


def json_schema(schema: dict) -> dict | None:
    """The block schema as JSON Schema for structured outputs, or None for a schema
    with a custom validator (no block descriptors to translate).

    Every block stays optional, because omitting a block is how the model abstains.
    Property order follows the descriptor, which matters: the grounding block asks
    `what` before `value` on purpose.
    """
    if schema.get("validator") is not None or not schema.get("blocks"):
        return None
    props = {}
    for bname, bspec in schema["blocks"].items():
        fields = bspec["fields"]
        props[bname] = {
            "type": "object",
            "properties": {f: _field_json_schema(fs) for f, fs in fields.items()},
            "required": [f for f, fs in fields.items() if fs.get("required")],
            "additionalProperties": False}
    return {"type": "object", "properties": props, "additionalProperties": False}


def _fold_maps(answer: dict, schema: dict) -> dict:
    """Turn the list form of every `map_of` field back into the `{name: {...}}` map
    that `validate` and every consumer read."""
    for bname, bspec in (schema.get("blocks") or {}).items():
        block = answer.get(bname)
        if not isinstance(block, dict):
            continue
        for fname, fspec in bspec["fields"].items():
            items = block.get(fname)
            if "map_of" in fspec and isinstance(items, list):
                block[fname] = {str(it["name"]): {k: v for k, v in it.items() if k != "name"}
                                for it in items if isinstance(it, dict) and it.get("name")}
    return answer


# --------------------------------------------------------------------------- #
# 3. cache + provenance — the part that makes two backends' answers comparable
# --------------------------------------------------------------------------- #
def views_hash(views: str | Path) -> str:
    """Content hash of the rendered views. Re-rendering the object re-asks."""
    return hashlib.sha256(Path(views).read_bytes()).hexdigest()[:16]


def cache_key(oid: str, views: str | Path, schema: dict,
              backend: "Backend | None" = None) -> str:
    """``oid + views hash + schema version + who answered`` (+ record layout version).

    The backend and model belong in the key because they change the answer: without
    them, re-running an answered corpus with another backend would return the cached
    answers of the first.

    A backend of `None` leaves the backend out, so a lookup that does not know who is
    asking (`load`) can still find a record.
    """
    who = ""
    if backend is not None:
        who = f":{backend.name}/{backend.model_version()}"
        # `AnthropicBackend.model_version()` returns the alias before a call and the
        # served model after one. The alias is what a key must use: it is what the
        # caller asked for, and it is stable across the run.
    return (f"{oid or 'noid'}:{views_hash(views)}:"
            f"{schema['name']}/{schema['version']}{who}:c{CLIENT_VERSION}")


def load_record(record_dir: str | Path, schema: dict) -> dict | None:
    """The stored answer, or ``None``. Never raises on a corrupt file."""
    p = Path(record_dir) / schema["record_file"]
    if not p.exists():
        return None
    try:
        rec = json.loads(p.read_text())
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    return rec if isinstance(rec, dict) else None


def is_current(record: dict | None, oid: str, views: str | Path, schema: dict,
               backend: "Backend | None" = None) -> bool:
    return bool(record) and record.get("_meta", {}).get("key") == cache_key(
        oid, views, schema, backend)


def record_is_stale(record: dict | None, schema: dict,
                    views: "Path | None" = None) -> str:
    """Why a stored record must not be read as current, or `""` if it may be.

    Cheaper than `is_current` and usable by a reader that has only the directory:
    the schema version is in the record, and the views hash is checkable whenever
    the render sits beside it.
    """
    if not record:
        return "absent"
    m = record.get("_meta") or {}
    if m.get("schema_version") not in (None, schema["version"]):
        return (f"schema {m.get('schema')}/{m.get('schema_version')} "
                f"!= {schema['name']}/{schema['version']}")
    key = str(m.get("key") or "")
    if views is not None and Path(views).exists() and key:
        try:
            if f":{views_hash(views)}:" not in key:
                return "views were re-rendered since this answer"
        except OSError:
            pass
    return ""


def provenance(record: dict | None) -> str:
    """``"<backend>:<model version>"`` — the one string a report must carry.

    The backend is not prefixed blindly: `model_version()` may already return
    `local:Qwen/Qwen3-VL-8B-Instruct` or `agent:undeclared`.
    """
    if not record:
        return "none"
    m = record.get("_meta", {})
    backend = str(m.get("backend", "?"))
    model = str(m.get("model_version", "?"))
    return model if model.startswith(f"{backend}:") else f"{backend}:{model}"
