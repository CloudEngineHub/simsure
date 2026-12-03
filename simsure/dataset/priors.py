"""Write an asset's `priors/` dir: the VLM prior files its converter read + the VLM joint flags.

The dataset includes each asset's prior inputs so `simsure refine <source> <id>
--prior-dir <asset>/priors --joint-flags <asset>/priors/joint_flags.json` rebuilds it.
`simsure export` writes them from the refine run's prior dir and a joint-flags file: the
prior files are copied verbatim, `joint_flags.json` is the flags file verbatim (one asset)
or `json.dumps(flags, indent=1)` of the asset's row in a JSONL index.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

#: the prior files a converter reads (`Converter.prior_dir`)
FILES = ("object_prior.json", "object_grounding.json", "object_travel.json", "views.png")
JOINT_FLAGS = "joint_flags.json"


def _put(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    t = dst.with_name("." + dst.name + ".tmp")
    t.write_bytes(data)
    os.replace(t, dst)


def load_flags_index(path: Path) -> dict[str, object]:
    """`{asset id: joint flags}` from a JSONL file whose rows carry `id` (`<source>/<oid>`
    or `<oid>`) and `joint_flags` (e.g. a priors manifest). Rows with
    `joint_flags: null` are left out: that asset gets no `joint_flags.json`."""
    out = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("joint_flags") is not None and r.get("id"):
            out[str(r["id"])] = r["joint_flags"]
    return out


class Priors:
    """Where one export run finds each asset's prior files and joint flags.

    ``prior_dir``: the prior files of the one asset exported (`simsure refine --prior-dir`).
    ``prior_root``: `<prior_root>/<oid>/` per asset, with its `joint_flags.json` when
    ``joint_flags`` names none for the asset. ``joint_flags``: a JSON file (one asset,
    copied verbatim) or a `.jsonl` index (`load_flags_index`)."""

    def __init__(self, prior_dir: Path | None = None, prior_root: Path | None = None,
                 joint_flags: Path | None = None):
        if prior_dir is not None and prior_root is not None:
            raise ValueError("give --prior-dir (one asset) or --prior-root, not both")
        self.prior_dir = Path(prior_dir) if prior_dir is not None else None
        self.prior_root = Path(prior_root) if prior_root is not None else None
        self.flags_file, self.flags_index = None, None
        if joint_flags is not None:
            if Path(joint_flags).suffix == ".jsonl":
                self.flags_index = load_flags_index(Path(joint_flags))
            else:
                self.flags_file = Path(joint_flags)

    @property
    def one_asset(self) -> bool:
        """True when the inputs name the files of one asset (no per-id lookup)."""
        return self.prior_dir is not None or self.flags_file is not None

    @property
    def any(self) -> bool:
        return any(x is not None for x in (self.prior_dir, self.prior_root, self.flags_file,
                                           self.flags_index))

    def dir_for(self, oid: str) -> Path | None:
        if self.prior_dir is not None:
            return self.prior_dir
        if self.prior_root is not None:
            return self.prior_root / oid
        return None

    def flags_for(self, source: str, oid: str) -> bytes | None:
        if self.flags_file is not None:
            return self.flags_file.read_bytes()
        if self.flags_index is not None:
            f = self.flags_index.get(f"{source}/{oid}", self.flags_index.get(oid))
            if f is not None:
                return json.dumps(f, indent=1).encode()
        if self.prior_root is not None and source != "objaverse_rigid":
            # `<root>/<id>/joint_flags.json`, as `simsure run --prior-root` reads it
            # (`runner.release_run.batch`; Objaverse rigid takes no joint flags)
            p = self.prior_root / oid / JOINT_FLAGS
            if p.is_file():
                return p.read_bytes()
        return None

    def write(self, obj_dir: Path, source: str, oid: str) -> dict:
        """Write `<obj_dir>/priors/`; returns `{files: [...], joint_flags: bool}`."""
        out, d = [], self.dir_for(oid)
        for name in FILES:
            p = d / name if d is not None else None
            if p is not None and p.is_file():
                _put(Path(obj_dir) / "priors" / name, p.read_bytes())
                out.append(name)
        flags = self.flags_for(source, oid)
        if flags is not None:
            _put(Path(obj_dir) / "priors" / JOINT_FLAGS, flags)
        return {"files": out, "joint_flags": flags is not None}
