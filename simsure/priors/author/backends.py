"""VLM backends and `ask` ([vlm] extra): the author half of the VLM interface.
Schemas, the validator, the cache and the record are in :mod:`simsure.priors.records`
(re-exported here, so ``vc.<name>`` call sites work).
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

from simsure.core.fileio import atomic_write
from simsure.priors.records import (  # noqa: F401  (re-exported for `vc.*` callers)
    CLIENT_VERSION,
    _fold_maps,
    cache_key,
    is_current,
    json_schema,
    load_record,
    make_schema,
    norm_key,
    provenance,
    record_is_stale,
    validate,
    views_hash,
)


def _env(name: str, old: str, default: str) -> str:
    """``$name``, else the older variable ``$old`` (still read), else ``default``."""
    return os.environ.get(name, os.environ.get(old, default))


# --------------------------------------------------------------------------- #
# 2. backends: the only vendor-specific code in the VLM path
# --------------------------------------------------------------------------- #
class Backend:
    """``answer(views, prompt, schema) -> dict | None``. ``None`` = no answer.

    A backend does exactly one thing: turn images + a prompt into a raw dict. It does
    not validate, cache, or record. Those are the interface's job, so that two
    backends' answers stay comparable.
    """

    name = "backend"

    def model_version(self) -> str:
        """What actually answered, as precisely as the backend can say. Recorded."""
        return "unknown"

    def answer(self, views: Path, prompt: str, schema: dict) -> dict | None:
        raise NotImplementedError

    def invalidate(self, views: Path, schema: dict) -> None:
        """Drop anything this backend would serve for a key that is no longer current.

        A no-op for every backend that computes its answer on the spot. It exists for
        `AgentBackend`, which answers out of a file that outlives the record.
        """


class AgentBackend(Backend):
    """The default, and not a placeholder: an agent looks at ``views.png`` and writes
    the JSON. It needs no API key, and the file contract is explicit:

    * writes ``schema["prompt_file"]`` beside the renders (refreshed every call, so a
      schema bump reaches the agent);
    * reads ``schema["answer_file"]`` from the same directory.

    Absent answer file -> ``None`` (pending; nothing is recorded, so the agent's answer
    is picked up on the next run). Present-but-unparseable -> a sentinel dict, which
    validates to a full abstention and is recorded, so a broken hand-written file is
    counted rather than silently retried forever (re-ask with ``force=True`` after
    fixing it).
    """

    name = "agent"

    def __init__(self, model_version: str | None = None, answer_dir: str | Path | None = None):
        self._mv = model_version
        self.answer_dir = Path(answer_dir) if answer_dir else None

    def model_version(self) -> str:
        # Which agent/model sat in the loop is not knowable from inside the process;
        # it is declarable, and an undeclared one is recorded as undeclared rather
        # than guessed. SIMSURE_AGENT_MODEL is how a batch states it.
        return self._mv or _env("SIMSURE_AGENT_MODEL", "GEOMVLM_AGENT_MODEL",
                                "agent:undeclared")

    def _dir(self, views: Path) -> Path:
        return self.answer_dir or Path(views).parent

    def answer(self, views: Path, prompt: str, schema: dict) -> dict | None:
        d = self._dir(Path(views))
        d.mkdir(parents=True, exist_ok=True)
        atomic_write(d / schema["prompt_file"], prompt)
        f = d / schema["answer_file"]
        if not f.exists():
            return None
        try:
            return json.loads(f.read_text())
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            return {"_malformed": f"{f.name}: {e}"}

    def invalidate(self, views: Path, schema: dict) -> None:
        """Retire the answer file whose record is no longer current.

        Without this, after a key miss `answer` would hand back the same file the stale
        record was made from, and it would be re-recorded under the new key: a schema
        bump would change only the version stamp. `--force` takes the same path.

        Renamed rather than deleted, so a hand-written answer is never destroyed by a
        re-ask. It is just no longer served under a contract it was not written for.
        One `.superseded` copy is kept per answer file; its validated content is in the
        record the file already produced.
        """
        f = self._dir(Path(views)) / schema["answer_file"]
        if not f.exists():
            return
        keep = f.with_name(f"{f.name}.superseded")
        try:
            os.replace(f, keep)
        except OSError:                                              # noqa: BLE001
            pass


class AnthropicBackend(Backend):
    """The Anthropic API path.

    Degrades gracefully in every direction: no credentials, no ``anthropic`` package,
    an API error, or a reply that is not JSON all return ``None``, which leaves the
    asset with no prior and every consumer on its existing default. It never raises
    into a batch.
    """

    name = "anthropic"
    #: The questions are easy ("is this furniture", "does it stand up", "roughly how
    #: tall") and the corpus is large, so the default is a cheap vision model;
    #: SIMSURE_VISION_MODEL overrides it.
    DEFAULT_MODEL = _env("SIMSURE_VISION_MODEL", "PHYSICS_EXP_VISION_MODEL",
                         "claude-haiku-4-5-20251001")

    #: Total attempts per object. A large batch will meet a 429 or a 529, and this
    #: class turns any failure into `None` = "no prior". So without a
    #: retry a rate limit silently becomes missing coverage. The SDK retries exactly
    #: the retryable set (408/409/429/5xx, connection errors) with backoff and jitter,
    #: and never retries a 400.
    MAX_ATTEMPTS = 5

    def __init__(self, model: str | None = None, max_tokens: int = 4096,
                 effort: str | None = None, verbose: bool = True):
        # `effort` is sent only when set. Claude Haiku 4.5 (the default model) rejects
        # it with a 400, which `answer()` turns into None: every object would silently
        # get no prior. Set it only with a model that supports it (Opus/Sonnet 4.6+).
        self.model = model or self.DEFAULT_MODEL
        self.max_tokens = int(max_tokens)
        self.effort = effort
        self.verbose = verbose
        self._served: str | None = None
        self._client = None                 # one SDK client (and connection pool) per backend
        self._client_lock = threading.Lock()

    # -- availability ------------------------------------------------------- #
    @staticmethod
    def _has_credentials() -> bool:
        if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
            return True
        # an `ant auth login` profile is credentials too: an unset env var is not
        # proof that there is no key
        return (Path.home() / ".config" / "anthropic").exists()

    @classmethod
    def available(cls) -> tuple[bool, str]:
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return False, "`anthropic` not installed (pip install anthropic)"
        if not cls._has_credentials():
            return False, "no Anthropic credentials (ANTHROPIC_API_KEY / ant auth login)"
        return True, ""

    def model_version(self) -> str:
        # the model the API says served the request, which can differ from the alias
        return self._served or self.model

    # -- the call ----------------------------------------------------------- #
    def answer(self, views: Path, prompt: str, schema: dict) -> dict | None:
        ok, why = self.available()
        if not ok:
            if self.verbose:
                print(f"[vlm_client] anthropic backend unavailable: {why}")
            return None
        fmt = json_schema(schema)
        if fmt is None:
            if self.verbose:
                print(f"[vlm_client] anthropic backend needs a block schema; "
                      f"{schema.get('name')!r} has a custom validator")
            return None
        import anthropic

        views = Path(views)
        kw = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image", "source": {
                        "type": "base64", "media_type": _media_type(views),
                        "data": base64.standard_b64encode(views.read_bytes()).decode("ascii")}},
                    {"type": "text", "text": prompt},
                ],
            }],
            "output_config": {"format": {"type": "json_schema", "schema": fmt}},
        }
        if self.effort:
            kw["output_config"]["effort"] = self.effort
        with self._client_lock:             # `--workers` shares one backend across threads
            if self._client is None:
                self._client = anthropic.Anthropic(max_retries=self.MAX_ATTEMPTS - 1)
        try:
            msg = self._client.messages.create(**kw)
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as e:
            if self.verbose:
                print(f"[vlm_client] anthropic call failed ({type(e).__name__}: {e})")
            return None
        self._served = getattr(msg, "model", None) or self.model
        if getattr(msg, "stop_reason", None) in ("refusal", "max_tokens"):
            # the output is not guaranteed to match the schema in either case
            if self.verbose:
                print(f"[vlm_client] anthropic stopped on {msg.stop_reason}")
            return None
        text = next((b.text for b in msg.content if b.type == "text"), "")
        try:
            out = json.loads(text)
        except json.JSONDecodeError as e:
            if self.verbose:
                print(f"[vlm_client] anthropic reply was not JSON ({e})")
            return None
        return _fold_maps(out, schema) if isinstance(out, dict) else None


class LocalVLMBackend(Backend):
    """A vision model running on our own GPU: no key, no rate limit, no per-run bill.

    Why this exists alongside the API backend: an API model alias is not a fixed
    function. The prior feeds the metric scale and selects which gates an object is
    scored against, so a re-pointed alias silently changes an experiment input between
    runs. A pinned local checkpoint does not.

    Defaults to `DEFAULT_MODEL` in bf16 (~16 GB). `SIMSURE_LOCAL_VLM` overrides the
    checkpoint (a smaller or 4-bit model fits a smaller card).

    Weights are bulk (~16 GB) and go to the HuggingFace cache (`HF_HOME`). Point it at
    a disk with room before the first run.

    The model loads once per process and is reused, so a batch pays the load once.
    """

    name = "local"
    #: Qwen3-VL-8B: on hand-labelled objects it answers every block, where
    #: Qwen2.5-VL-7B dropped blocks and answered grounding `unknown`. ~16 GB in bf16,
    #: ~2.4 s/object.
    DEFAULT_MODEL = _env("SIMSURE_LOCAL_VLM", "PHYSICS_EXP_LOCAL_VLM",
                         "Qwen/Qwen3-VL-8B-Instruct")
    MAX_NEW_TOKENS = 512

    #: Appended for this backend only; the shared prompt is unchanged.
    #:
    #: The prompt tells the model to omit any block it cannot answer, which is right
    #: for a model that can judge its own uncertainty. A small model tends to take the
    #: easy branch and return one block. With this appended it answers every block,
    #: using the explicit abstention values where unsure, without starting to guess.
    #: That is more information without pressure to invent, which is why it lives here
    #: rather than in the prompt every backend shares.
    SMALL_MODEL_NUDGE = (
        "\n\n## Answer every key\n\n"
        "Emit ALL top-level keys: `class`, `size`, `handle`. Do not "
        "leave one out because you are unsure \u2014 each has an explicit way to say "
        "so:\n"
        '  * `handle.kind: "unknown"` when you cannot see a handle;\n'
        '  * `size.confidence: "low"` when the dimensions are a rough guess.\n'
        "A low-confidence answer is useful. A missing key is not."
    )

    #: process-wide, keyed by checkpoint: reloading 16 GB per object is not a batch.
    _loaded: dict = {}
    #: ...and check-then-set is not thread-safe. `--workers 8 --backend local` shares
    #: one instance across threads; without the lock each thread can load its own
    #: 16 GB copy of the checkpoint.
    _load_lock = threading.Lock()

    def __init__(self, model: str | None = None, max_new_tokens: int | None = None,
                 verbose: bool = True):
        self.model = model or self.DEFAULT_MODEL
        self.max_new_tokens = int(max_new_tokens or self.MAX_NEW_TOKENS)
        self.verbose = verbose

    def model_version(self) -> str:
        # A local checkpoint is its version: the point of this backend.
        return f"local:{self.model}"

    @classmethod
    def available(cls) -> tuple[bool, str]:
        try:
            import torch                                          # noqa: F401
            import transformers                                   # noqa: F401
        except ImportError as e:
            return False, f"{e.name} not installed (pip install transformers accelerate)"
        import torch
        if not torch.cuda.is_available():
            return False, "no CUDA device"
        return True, ""

    def _pipe(self):
        got = self._loaded.get(self.model)
        if got is not None:
            return got
        with self._load_lock:
            # re-check inside the lock: the thread that waited must not load again
            got = self._loaded.get(self.model)
            if got is not None:
                return got
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor
            if self.verbose:
                print(f"[vlm_client] loading {self.model} (once per process)...",
                      flush=True)
            proc = AutoProcessor.from_pretrained(self.model)
            mdl = AutoModelForImageTextToText.from_pretrained(
                self.model, dtype=torch.bfloat16, device_map="cuda")
            mdl.eval()
            self._loaded[self.model] = (mdl, proc)
            return mdl, proc

    def answer(self, views: Path, prompt: str, schema: dict) -> dict | None:
        ok, why = self.available()
        if not ok:
            if self.verbose:
                print(f"[vlm_client] local backend unavailable: {why}")
            return None
        import torch
        from PIL import Image
        try:
            mdl, proc = self._pipe()
            msgs = [{"role": "user", "content": [
                {"type": "image"},
                {"type": "text",
                 # Only for a multi-block schema. The nudge asks for every block of
                 # the main prior; on a one-block schema (focused grounding) it only
                 # buys discarded answers at about twice the wall clock, with the
                 # same accuracy.
                 #
                 # Note for an A/B: this gate makes "with nudge" unreachable for a
                 # one-block schema, so clearing SMALL_MODEL_NUDGE there measures the
                 # same arm twice.
                 "text": prompt + (self.SMALL_MODEL_NUDGE
                                   if len(schema.get("blocks") or {}) > 1 else "") +
                 "\n\nRespond with ONLY the JSON object, no prose."},
            ]}]
            # Thinking off. The Qwen3 chat template thinks by default
            # (1-3k tokens per call), which blows the 512-token cap and returns no JSON.
            # Templates without the switch ignore the kwarg.
            text = proc.apply_chat_template(msgs, tokenize=False,
                                            add_generation_prompt=True,
                                            enable_thinking=False)
            img = Image.open(views).convert("RGB")
            inputs = proc(text=[text], images=[img], return_tensors="pt").to(mdl.device)
            with torch.inference_mode():
                out = mdl.generate(**inputs, max_new_tokens=self.max_new_tokens,
                                   do_sample=False)
            reply = proc.batch_decode(
                out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        except (AttributeError, NameError, ImportError):
            # A programming error is not an abstention: swallowing it would turn a
            # missing attribute into "no answer" for every object in a batch.
            #
            # TypeError is not in the list: a transformers/processor version mismatch
            # surfaces as a TypeError out of `generate()`, and that should degrade to
            # "no answer", not kill the batch. The failures that should stop a batch
            # (CUDA out of memory, an unloadable checkpoint) arrive as RuntimeError and
            # OSError and are re-raised below.
            raise
        except RuntimeError:
            # Every RuntimeError, not just torch.cuda.OutOfMemoryError. A device-side
            # assert or a corrupted CUDA context arrives as a plain RuntimeError and
            # would poison every remaining object in the batch; reporting those as
            # abstentions is indistinguishable from a model that declined.
            raise
        except OSError:
            # `from_pretrained` raises this for a checkpoint that cannot be fetched or
            # read. Every object in the batch would hit it; failing loudly once beats
            # a batch of abstentions.
            raise
        except Exception as e:                                    # noqa: BLE001
            if self.verbose:
                print(f"[vlm_client] local call failed ({type(e).__name__}: {e})")
            return None

        reply = reply.strip()
        if "{" in reply:                        # tolerate code fences / stray prose
            reply = reply[reply.find("{"): reply.rfind("}") + 1]
        try:
            got = json.loads(reply)
        except json.JSONDecodeError as e:
            if self.verbose:
                print(f"[vlm_client] local reply was not JSON ({e})")
            return None
        return got if isinstance(got, dict) else None


def _media_type(p: Path) -> str:
    return {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".webp": "image/webp", ".gif": "image/gif"}.get(p.suffix.lower(), "image/png")


BACKENDS: dict[str, Callable[[], Backend]] = {
    "agent": AgentBackend,
    "anthropic": AnthropicBackend,
    "local": LocalVLMBackend,
}


def get_backend(name: str | None) -> Backend:
    """``None``/"" -> the default agent backend. Adding a vendor = one entry here."""
    key = (name or "agent").strip().lower()
    if key not in BACKENDS:
        raise KeyError(f"unknown VLM backend {name!r}; known: {sorted(BACKENDS)}")
    return BACKENDS[key]()


def ask(views: str | Path, prompt: str, schema: dict, *,
        backend: Backend | None = None, record_dir: str | Path | None = None,
        oid: str = "", force: bool = False) -> dict | None:
    """One cached, validated, attributed VLM answer.

    Returns the record: the surviving blocks at top level plus ``_meta`` (backend,
    model version, cache key, timestamp, problems, the raw answer). ``None`` means
    no answer was obtained, and every consumer then uses its existing default.

    An existing record for this key is returned without querying anything. The
    prior is a build-time input; a run must never turn into a fan-out of API calls.
    """
    views = Path(views)
    rec_dir = Path(record_dir) if record_dir else views.parent
    # Resolved before the key, because who is answering is part of the key: a
    # cached `local` answer must not be served to a caller that asked for
    # `anthropic`.
    backend = backend or AgentBackend()
    key = cache_key(oid, views, schema, backend)
    existing = load_record(rec_dir, schema)
    # stale: the views changed, the schema was bumped, or a different backend answered
    # it -> re-ask
    stale = existing is not None and existing.get("_meta", {}).get("key") != key
    if existing is not None and not force and not stale:
        return existing
    if stale or force:
        # What the backend would serve for the old key has to go first. The agent
        # backend answers out of a file that outlives the record, so without this the
        # re-ask reads the same answer back and records it under the new key: a
        # schema bump that changes only the version stamp. Every other backend is a
        # no-op here. `getattr`: a caller may pass any object with `answer`.
        inv = getattr(backend, "invalidate", None)
        if inv is not None:
            inv(views, schema)
    raw = backend.answer(views, prompt, schema)
    if raw is None:
        return None                       # a silence is not an answer; record nothing
    return record_answer(raw, views, schema, record_dir=rec_dir, oid=oid,
                         backend=backend.name, model_version=backend.model_version(),
                         key=key)


def record_answer(raw: dict, views: str | Path, schema: dict, *, record_dir: str | Path,
                  oid: str, backend: str, model_version: str,
                  key: str | None = None, extra_meta: dict | None = None) -> dict:
    """Validate one raw answer and write its record. The one record writer.

    `ask` calls it after a backend answered; a batch stage (many objects through one
    resident model) calls it directly with the parsed reply, so both
    routes produce the same record with the same provenance. ``extra_meta`` is merged
    into ``_meta`` (a record assembled from two calls names the earlier one there).
    """
    views = Path(views)
    if key is None:
        key = (f"{oid or 'noid'}:{views_hash(views)}:"
               f"{schema['name']}/{schema['version']}:{backend}/{model_version}"
               f":c{CLIENT_VERSION}")
    blocks, problems = validate(raw, schema)
    rec: dict[str, Any] = dict(blocks)
    rec["_meta"] = {
        "schema": schema["name"],
        "schema_version": schema["version"],
        "client_version": CLIENT_VERSION,
        "key": key,
        "object_id": oid,
        "views": views.name,
        "views_sha256_16": views_hash(views),
        # provenance: which backend and which model version answered. Without this a
        # corpus mixing two backends is unattributable.
        "backend": backend,
        "model_version": model_version,
        "answered_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "problems": problems,
        "blocks": sorted(blocks),
        "raw": raw,
        **(extra_meta or {}),
    }
    rec_dir = Path(record_dir)
    rec_dir.mkdir(parents=True, exist_ok=True)
    atomic_write(rec_dir / schema["record_file"], json.dumps(rec, indent=2))
    return rec

