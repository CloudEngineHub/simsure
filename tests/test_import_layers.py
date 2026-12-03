"""The import-layer contract of `.importlinter`."""
from __future__ import annotations

import ast
import configparser
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PKG = "simsure"
#: modules that must not import mujoco at load (prefix match)
NO_MUJOCO_AT_LOAD = ("simsure.core", "simsure.config", "simsure.priors.reader",
                     "simsure.priors.records", "simsure.sim", "simsure.verify.newton",
                     "simsure.cli")
#: modules that must not import mujoco at all, lazily included (as .importlinter)
NO_MUJOCO_EVER = ("simsure.core", "simsure.config")
#: (importer prefix, forbidden prefix) pairs beyond the layer order
FORBIDDEN = (("simsure.verify", "simsure.refine"),
             ("simsure.verify.mujoco", "simsure.verify.newton"),
             ("simsure.verify.newton", "simsure.verify.mujoco"))


def read_layers(config: Path = ROOT / ".importlinter") -> list[tuple[set[str], bool]]:
    """The layers contract, top first: [(modules, independent)]."""
    cp = configparser.ConfigParser()
    cp.read(config)
    sec = cp["importlinter:contract:layers"]
    container = sec["containers"].strip()
    out = []
    for line in sec["layers"].strip().splitlines():
        line = line.strip()
        if not line:
            continue
        sep = "|" if "|" in line else ":"
        mods = {f"{container}.{x.strip()}" for x in line.split(sep)}
        out.append((mods, sep == "|"))
    return out


def read_ignores(config: Path = ROOT / ".importlinter") -> set[tuple[str, str]]:
    """`ignore_imports` of every contract: {(importer, imported)} edges allowed despite a rule."""
    cp = configparser.ConfigParser()
    cp.read(config)
    out = set()
    for sec in cp.sections():
        for line in cp[sec].get("ignore_imports", "").strip().splitlines():
            if "->" in line:
                a, b = (x.strip() for x in line.split("->"))
                out.add((a, b))
    return out


def _module_name(path: Path, root: Path) -> str:
    rel = path.relative_to(root).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _resolve(node: ast.ImportFrom, module: str, is_pkg: bool) -> str:
    if not node.level:
        return node.module or ""
    base = module.split(".") if is_pkg else module.split(".")[:-1]
    base = base[: len(base) - (node.level - 1)]
    return ".".join(base + ([node.module] if node.module else []))


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING")


def imports_of(path: Path, module: str) -> list[tuple[str, bool]]:
    """[(imported module, at_load)] of one file. at_load = not inside a function body or an
    `if TYPE_CHECKING:` block."""
    tree = ast.parse(path.read_text(), str(path))
    is_pkg = path.name == "__init__.py"
    out: list[tuple[str, bool]] = []

    def visit(node: ast.AST, at_load: bool) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            at_load = False
        if isinstance(node, ast.If) and _is_type_checking(node.test):
            for child in node.body:
                visit(child, False)
            for child in node.orelse:
                visit(child, at_load)
            return
        if isinstance(node, ast.Import):
            out.extend((a.name, at_load) for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = _resolve(node, module, is_pkg)
            out.append((base, at_load))
            # `from simsure import refine` imports the subpackage simsure.refine
            out.extend((f"{base}.{a.name}", at_load) for a in node.names if a.name != "*")
        for child in ast.iter_child_nodes(node):
            visit(child, at_load)

    visit(tree, True)
    return out


def _starts(mod: str, prefix: str) -> bool:
    return mod == prefix or mod.startswith(prefix + ".")


def check_tree(root: Path, pkg: str = PKG, layers=None, ignores=None) -> list[str]:
    """All contract violations under ``root/pkg``, minus the `ignore_imports` edges."""
    layers = read_layers() if layers is None else layers
    ignores = read_ignores() if ignores is None else ignores
    rank = {}
    for i, (mods, independent) in enumerate(layers):
        for m in mods:
            rank[m] = (len(layers) - i, independent)

    def layer_of(mod: str) -> str | None:
        hits = [m for m in rank if _starts(mod, m)]
        return max(hits, key=len) if hits else None

    bad = []
    for path in sorted((root / pkg).rglob("*.py")):
        me = _module_name(path, root)
        my_layer = layer_of(me)
        for imp, at_load in imports_of(path, me):
            top = imp.split(".")[0]
            if top == "mujoco":
                if any(_starts(me, p) for p in NO_MUJOCO_EVER):
                    bad.append(f"{me} imports mujoco (never allowed)")
                elif at_load and any(_starts(me, p) for p in NO_MUJOCO_AT_LOAD):
                    bad.append(f"{me} imports mujoco at module load")
                continue
            if top != pkg:
                continue
            if any(me == a and (_starts(imp, b) or _starts(b, imp)) for a, b in ignores):
                continue
            for src, dst in FORBIDDEN:
                if _starts(me, src) and _starts(imp, dst):
                    bad.append(f"{me} imports {imp} (forbidden: {src} -> {dst})")
            their_layer = layer_of(imp)
            if my_layer is None or their_layer is None or their_layer == my_layer:
                continue
            (r_me, indep), (r_them, _) = rank[my_layer], rank[their_layer]
            if r_them > r_me:
                bad.append(f"{me} ({my_layer}) imports higher layer {imp} ({their_layer})")
            elif r_them == r_me and indep:
                bad.append(f"{me} imports independent sibling {imp}")
    return bad


def test_ast_layers_clean():
    assert check_tree(ROOT) == []


def test_ast_check_catches_violations(tmp_path):
    """The checker itself flags each kind of violation."""
    pkg = tmp_path / PKG
    for d in ("core", "sim", "refine", "verify/newton", "verify/mujoco"):
        (pkg / d).mkdir(parents=True)
        (pkg / d / "__init__.py").write_text("")
    (pkg / "__init__.py").write_text("")
    (pkg / "verify" / "__init__.py").write_text("")
    (pkg / "core" / "up.py").write_text("from simsure.refine import x\n")
    (pkg / "core" / "mj.py").write_text("def f():\n    import mujoco\n")
    (pkg / "sim" / "load.py").write_text("import mujoco\n")
    (pkg / "sim" / "lazy.py").write_text("def f():\n    import mujoco\n")
    (pkg / "verify" / "newton" / "x.py").write_text("from ..mujoco import y\n")
    (pkg / "verify" / "mujoco" / "r.py").write_text("from simsure import refine\n")
    bad = check_tree(tmp_path, ignores=set())
    joined = "\n".join(bad)
    assert "simsure.core.up (simsure.core) imports higher layer simsure.refine" in joined
    assert "simsure.core.mj imports mujoco (never allowed)" in joined
    assert "simsure.sim.load imports mujoco at module load" in joined
    assert "simsure.sim.lazy" not in joined
    assert "simsure.verify.newton.x imports simsure.verify.mujoco" in joined
    assert "simsure.verify.mujoco.r imports simsure.refine" in joined


def _lint_imports() -> str | None:
    exe = Path(sys.executable).parent / "lint-imports"
    if exe.exists():
        return str(exe)
    return shutil.which("lint-imports")


@pytest.mark.skipif(importlib.util.find_spec("importlinter") is None or _lint_imports() is None,
                    reason="import-linter not installed (the [dev] extra); AST check above covers it")
def test_lint_imports():
    r = subprocess.run([_lint_imports(), "--config", str(ROOT / ".importlinter")],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
