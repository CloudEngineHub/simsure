"""Geometric near-duplicate check between export objects (test candidates vs a training list).

    simsure neardup describe --dirs <list.txt> --out <desc.npz> [--shard i --of n]
    simsure neardup compare --test <desc.npz> --train <desc.npz>[,...] --out <pairs.jsonl>
    simsure neardup refine --pairs <pairs.jsonl> --out <refined.jsonl>
    # all-vs-all dedup of a whole corpus (distinct-geometry count):
    simsure neardup cloud --dirs <dirs.txt> --out <dir>/cloud_000 --shard 0 --of 32
    simsure neardup corpus-pairs --clouds <dir> --out <dir>/pairs_000.npz --shard 0 --of 16 [--new-from N]
    simsure neardup corpus-refine --clouds <dir> --out <dir>/chamfer_000.npz --shard 0 --of 16
    simsure neardup corpus-count --clouds <dir> --objects <objects.tsv> --out <dir>/count

Descriptor: 16,384 area-weighted surface points from every visual part mesh (`asset.json` parts,
object frame: Z up, depth X), centred on the AABB, scaled by the largest extent, voxelised to a
24^3 occupancy grid. Similarity = voxel IoU, maximised over the 8 yaw turns / mirrors of the
footprint (the export fixes Z up; depth->X fixes yaw only up to these). No renders needed, so it
runs on every split, GRUtopia included (it reuses assets turned 90 degrees).
`compare` writes each test object's top-5 train neighbours. On a sample, the same object
re-sampled scores 0.93-0.98 and distinct objects <= 0.38; IoU >= --flag (0.6) goes to the hand
check: a coarse flag only (box and cylinder furniture passes it easily). `refine` scores each
test object's top-5 with the symmetric Chamfer distance of 8,192 normalised surface samples, best
over the same 8 symmetries. On a same-category sample, re-sampled self <= 0.013, distinct mostly
>= 0.025. <= DUP_CHAMFER = copy (drop); <= HAND_CHAMFER = hand check.

Corpus dedup (`cloud` -> `corpus-pairs` -> `corpus-refine` -> `corpus-count`): every pair at voxel
IoU >= PAIR_IOU (top PAIR_TOPK per object) is a candidate; every Chamfer copy in a 508-pair
sample had IoU >= 0.50. Copies are connected components, two rules:
- "exact" (the distinct-geometry count): the same mesh, re-posed: equal face count and surface area within
  EXACT_AREA_TOL. Pose-invariant; a rescaled or merely similar shape is distinct.
- "similar" (test-set leakage, conservative): Chamfer <= DUP_CHAMFER after scale
  normalisation, except thin sticks (sorted bbox longest / second > STICK_RATIO, either object),
  where different pens match: there IoU >= STRICT_IOU.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

G = 24
N_PTS = 16384
DUP_CHAMFER = 0.015
HAND_CHAMFER = 0.025
STRICT_IOU = 0.9
STICK_RATIO = 6.0
PAIR_IOU = 0.5
PAIR_TOPK = 20
EXACT_AREA_TOL = 1e-3
N_CLOUD = 8192


def _mesh(obj: Path):
    """All visual part meshes of an export object, concatenated (None if it has none)."""
    import trimesh
    a = json.loads((obj / "asset.json").read_text())
    meshes = []
    for p in a.get("parts") or []:
        f = obj / p["mesh"]
        if f.is_file():
            m = trimesh.load(f, force="mesh", process=False, skip_materials=True)   # geometry only; textures can be GBs
            if len(m.faces):
                meshes.append(m)
    return trimesh.util.concatenate(meshes) if meshes else None


def _normalised(m, n: int, seed: int) -> np.ndarray:
    """n surface samples, AABB-centred, largest extent 1 (in [-0.5, 0.5])."""
    import trimesh
    pts, _ = trimesh.sample.sample_surface(m, n, seed=seed)
    lo, hi = pts.min(0), pts.max(0)
    return (pts - (lo + hi) / 2) / max(float((hi - lo).max()), 1e-9)


def descriptor(obj: Path, seed: int = 0) -> np.ndarray | None:
    m = _mesh(obj)
    return None if m is None else _voxels(_normalised(m, N_PTS, seed))


def _voxels(pts: np.ndarray) -> np.ndarray:
    idx = np.clip(((pts + 0.5) * G).astype(int), 0, G - 1)
    vox = np.zeros((G, G, G), bool)
    vox[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    return np.packbits(vox.ravel())


def _flips(bits: np.ndarray) -> np.ndarray:
    """(n, 8, G^3/8): each packed grid under the 8 symmetries of the square footprint (X/Y sign
    flips, with and without an X<->Y swap = every 90-degree yaw and mirror). The depth->X rule
    usually fixes yaw, but not for a near-square footprint, and GRScenes reuses assets turned 90."""
    v = np.unpackbits(bits, axis=1)[:, :G ** 3].reshape(-1, G, G, G)
    out = []
    for w in (v, v.transpose(0, 2, 1, 3)):
        out += [w, w[:, ::-1], w[:, :, ::-1], w[:, ::-1, ::-1]]
    return np.stack([np.packbits(x.reshape(len(v), -1), axis=1) for x in out], 1)


def _popcount(x: np.ndarray) -> np.ndarray:
    return np.unpackbits(x, axis=-1).sum(-1)


def describe(a) -> int:
    dirs = [l.strip() for l in Path(a.dirs).read_text().splitlines() if l.strip()]
    dirs = dirs[a.shard::a.of]
    keys, descs, bad = [], [], []
    for d in dirs:
        try:
            x = descriptor(Path(d))
        except Exception as e:                                          # noqa: BLE001
            bad.append(f"{d}\t{type(e).__name__}: {e}")
            continue
        if x is None:
            bad.append(f"{d}\tno part mesh")
            continue
        keys.append(d)
        descs.append(x)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name("." + out.name + ".tmp.npz")
    np.savez_compressed(tmp, keys=np.array(keys), desc=np.array(descs, np.uint8))
    os.replace(tmp, out)
    if bad:
        Path(str(out) + ".bad.txt").write_text("\n".join(bad) + "\n")
    print(f"{len(keys)} described, {len(bad)} skipped -> {out}")
    return 0


def compare(a) -> int:
    t = np.load(a.test)
    tr = [np.load(p) for p in a.train.split(",")]
    tk = np.concatenate([x["keys"] for x in tr])
    td = np.concatenate([x["desc"] for x in tr])
    # float32 matmuls over unpacked bits in blocks, as `corpus_pairs` (a per-object popcount
    # loop is far slower at corpus scale); counts are exact integers in float32
    tcount = _popcount(td).astype(np.float32)
    n, B, C, K = len(t["keys"]), 256, 8192, min(5, len(td))
    top_v = np.full((n, K), -1.0, np.float32)
    top_j = np.zeros((n, K), np.int64)
    for r0 in range(0, n, B):
        r1 = min(r0 + B, n)
        F = np.unpackbits(_flips(t["desc"][r0:r1]), axis=-1)[..., :G ** 3].astype(np.float32)
        fcnt = F.sum(-1)                                                  # (b, 8)
        F = F.reshape(-1, G ** 3)
        for c0 in range(0, len(td), C):
            c1 = min(c0 + C, len(td))
            M = np.unpackbits(td[c0:c1], axis=1)[:, :G ** 3].astype(np.float32)
            inter = (F @ M.T).reshape(r1 - r0, 8, c1 - c0)
            iou = (inter / np.maximum(fcnt[:, :, None] + tcount[None, None, c0:c1] - inter, 1)).max(1)
            v = np.concatenate([top_v[r0:r1], iou], 1)
            j = np.concatenate([top_j[r0:r1], np.broadcast_to(np.arange(c0, c1), iou.shape)], 1)
            o = np.argsort(-v, axis=1, kind="stable")[:, :K]
            top_v[r0:r1] = np.take_along_axis(v, o, 1)
            top_j[r0:r1] = np.take_along_axis(j, o, 1)
    rows = [{"test": str(k), "max_iou": round(float(top_v[i, 0]), 4),
             "flag": bool(top_v[i, 0] >= a.flag),
             "neighbours": [[str(tk[j]), round(float(v), 4)] for j, v in zip(top_j[i], top_v[i])]}
            for i, k in enumerate(t["keys"])]
    out = Path(a.out)
    tmp = out.with_name("." + out.name + ".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    os.replace(tmp, out)
    print(f"{len(rows)} test objects, {sum(r['flag'] for r in rows)} flagged (IoU >= {a.flag}) -> {out}")
    return 0


def points(obj: Path, seed: int = 0, n: int = N_CLOUD) -> np.ndarray:
    """n normalised surface samples (AABB-centred, unit largest extent) of the visual parts."""
    return _normalised(_mesh(obj), n, seed)


_SWAP = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1.0]])
SYMMETRIES = [np.diag([sx, sy, 1.0]) @ (_SWAP if sw else np.eye(3))
              for sw in (0, 1) for sx in (1, -1) for sy in (1, -1)]


def chamfer(a: np.ndarray, b: np.ndarray, ta=None, tb=None) -> float:
    """Symmetric mean nearest-point distance, best over `SYMMETRIES` applied to a. S is
    orthogonal, so |a_k S^T - b| = |a_k - b S|: two trees (ta, tb; reusable) serve all 8."""
    from scipy.spatial import cKDTree
    ta = cKDTree(a) if ta is None else ta
    tb, best = cKDTree(b) if tb is None else tb, np.inf
    for S in SYMMETRIES:
        best = min(best, (tb.query(a @ S.T)[0].mean() + ta.query(b @ S)[0].mean()) / 2)
    return float(best)


def refine(a) -> int:
    rows = [json.loads(l) for l in Path(a.pairs).read_text().splitlines() if l.strip()]
    out = []
    for r in rows:
        x = points(Path(r["test"]))
        sc = [[n, iou, round(chamfer(x, points(Path(n))), 4)] for n, iou in r["neighbours"]]
        m = min(s[2] for s in sc)
        out.append({"test": r["test"], "max_iou": r["max_iou"], "min_chamfer": m,
                    "verdict": "copy" if m <= DUP_CHAMFER else "hand_check" if m <= HAND_CHAMFER
                    else "clean", "neighbours": sc})
    p = Path(a.out)
    tmp = p.with_name("." + p.name + ".tmp")
    tmp.write_text("".join(json.dumps(o) + "\n" for o in out))
    os.replace(tmp, p)
    import collections
    print(dict(collections.Counter(o["verdict"] for o in out)), "->", p)
    return 0


def cloud(a) -> int:
    """Per shard: <out>.npz (keys, desc, stick, faces, area_m2) + <out>.pts.npy ((n, N_CLOUD, 3)
    float16, mmap)."""
    dirs = [l.strip() for l in Path(a.dirs).read_text().splitlines() if l.strip()][a.shard::a.of]
    keys, descs, pts, stick, faces, area, bad = [], [], [], [], [], [], []
    for d in dirs:
        try:
            m = _mesh(Path(d))
            if m is None:
                bad.append(f"{d}\tno part mesh")
                continue
            v = _voxels(_normalised(m, N_PTS, 0))
            p = _normalised(m, N_CLOUD, 0)
        except Exception as e:                                          # noqa: BLE001
            bad.append(f"{d}\t{type(e).__name__}: {e}")
            continue
        ext = np.sort(p.max(0) - p.min(0))[::-1]
        keys.append(d)
        descs.append(v)
        faces.append(len(m.faces))
        area.append(float(m.area))
        pts.append(p.astype(np.float16))
        stick.append(bool(ext[0] > STICK_RATIO * max(ext[1], 1e-9)))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name("." + out.name + ".tmp.npy")
    np.save(tmp, np.array(pts, np.float16).reshape(-1, N_CLOUD, 3))
    os.replace(tmp, Path(f"{out}.pts.npy"))
    _save(f"{out}.npz", keys=np.array(keys), desc=np.array(descs, np.uint8).reshape(len(keys), -1),
          stick=np.array(stick, bool), faces=np.array(faces, np.int64), area_m2=np.array(area, float))
    if bad:
        Path(f"{out}.bad.txt").write_text("\n".join(bad) + "\n")
    print(f"{len(keys)} clouds ({sum(stick)} thin sticks), {len(bad)} skipped -> {out}")
    return 0


def _save(out, **arrays) -> None:
    out = Path(out)
    tmp = out.with_name("." + out.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, out)


def _clouds(root: str, *extra: str) -> tuple:
    """All `cloud` shards under root in name order: keys, packed voxels, stick flags, the
    per-shard mmapped points (global index = concatenation order), then any `extra` arrays."""
    fs = sorted(Path(root).glob("cloud_*.npz"))
    zs = [np.load(f) for f in fs]
    return (np.concatenate([z["keys"] for z in zs]), np.concatenate([z["desc"] for z in zs]),
            np.concatenate([z["stick"] for z in zs]),
            [np.load(str(f)[:-4] + ".pts.npy", mmap_mode="r") for f in fs],
            *(np.concatenate([z[e] for z in zs]) for e in extra))


def corpus_pairs(a) -> int:
    """Voxel IoU (best of the 8 symmetries) of every pair i < j as float32 matmuls; row blocks go
    round-robin to shards. Keeps IoU >= PAIR_IOU, top PAIR_TOPK per row. `--new-from N`: only
    pairs with j >= N (objects added after a finished pass; write them as pairs_new*.npz)."""
    _, bits, _, _ = _clouds(a.clouds)
    n, B, C = len(bits), 512, 8192
    M = np.unpackbits(bits, axis=1)[:, :G ** 3].astype(np.float32)
    cnt = M.sum(1)
    out_i, out_j, out_v = [], [], []
    for r0 in range(a.shard * B, n, a.of * B):
        r1 = min(r0 + B, n)
        F = np.unpackbits(_flips(bits[r0:r1]), axis=-1)[..., :G ** 3].astype(np.float32).reshape(-1, G ** 3)
        bi, bj, bv = [], [], []
        for c0 in range(max(r0, a.new_from), n, C):
            c1 = min(c0 + C, n)
            inter = (F @ M[c0:c1].T).reshape(r1 - r0, 8, c1 - c0)
            iou = (inter / np.maximum(cnt[r0:r1, None, None] + cnt[None, None, c0:c1] - inter, 1)).max(1)
            iou[np.arange(r0, r1)[:, None] >= np.arange(c0, c1)[None, :]] = 0     # i < j only
            ii, jj = np.nonzero(iou >= PAIR_IOU)
            bi.append(ii + r0)
            bj.append(jj + c0)
            bv.append(iou[ii, jj])
        ii, jj, vv = np.concatenate(bi), np.concatenate(bj), np.concatenate(bv)
        o = np.lexsort((-vv, ii))                                           # by row, IoU desc
        ii, jj, vv = ii[o], jj[o], vv[o]
        keep = np.arange(len(ii)) - np.searchsorted(ii, ii) < PAIR_TOPK
        out_i.append(ii[keep])
        out_j.append(jj[keep])
        out_v.append(vv[keep])
        print(f"rows {r0}-{r1}: {int(keep.sum())} pairs", flush=True)
    cat = lambda x, t: np.concatenate(x).astype(t) if x else np.zeros(0, t)    # noqa: E731
    _save(a.out, i=cat(out_i, np.int32), j=cat(out_j, np.int32), iou=cat(out_v, np.float32))
    print(f"{sum(map(len, out_i))} pairs (IoU >= {PAIR_IOU}) -> {a.out}")
    return 0


def _pairs(root: str, name: str = "pairs", cols=("i", "j", "iou")) -> tuple:
    zs = [np.load(f) for f in sorted(Path(root).glob(f"{name}_*.npz"))]
    return tuple(np.concatenate([z[k] for z in zs]) for k in cols)


def corpus_refine(a) -> int:
    """Chamfer of every candidate pair the copy rule needs it for (neither object a thin stick).
    Pairs go to shards by first object, sorted, so its KD tree is built once."""
    from scipy.spatial import cKDTree
    _, _, stick, P = _clouds(a.clouds)
    off = np.cumsum([0] + [len(p) for p in P])
    I, J, _ = _pairs(a.clouds)
    need = ~(stick[I] | stick[J]) & (I % a.of == a.shard)
    o = np.argsort(I[need], kind="stable")
    I, J = I[need][o], J[need][o]

    def pts(k):
        s = np.searchsorted(off, k, "right") - 1
        return np.asarray(P[s][k - off[s]], np.float32)

    D = np.zeros(len(I), np.float32)
    cur, x, ta = -1, None, None
    for n, (i, j) in enumerate(zip(I, J)):
        if i != cur:
            cur, x = i, pts(i)
            ta = cKDTree(x)
        y = pts(j)
        D[n] = chamfer(x, y, ta, cKDTree(y))
        if n % 20000 == 0:
            print(f"{n}/{len(I)}", flush=True)
    _save(a.out, i=I.astype(np.int32), j=J.astype(np.int32), chamfer=D)
    print(f"{len(I)} pairs refined -> {a.out}")
    return 0


def _components(n: int, I: np.ndarray, J: np.ndarray) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    return connected_components(coo_matrix((np.ones(len(I)), (I, J)), shape=(n, n)), directed=False)[1]


def corpus_count(a) -> int:
    """Distinct geometry per source: each copy component counts once, for its first member in
    `--objects` order (sources listed first own shared geometry). Writes <out>.json (table) and
    <out>_components.tsv (dir, source, exact component, similar component)."""
    keys, _, stick, _, faces, area = _clouds(a.clouds, "faces", "area_m2")
    src, order = {}, {}
    for n, l in enumerate(Path(a.objects).read_text().splitlines()):
        k, s = l.split("\t")[:2]
        src[k], order[k] = s, n
    I, J, V = _pairs(a.clouds)
    # "similar" needs `corpus-refine`; without its files only "exact" is counted
    refined = any(Path(a.clouds).glob("chamfer_*.npz"))
    CI, CJ, CD = (_pairs(a.clouds, "chamfer", ("i", "j", "chamfer")) if refined
                  else (np.zeros(0, int), np.zeros(0, int), np.zeros(0)))
    sticks = (V >= STRICT_IOU) & (stick[I] | stick[J])
    copy = CD <= DUP_CHAMFER
    exact = (faces[I] == faces[J]) & (np.abs(area[I] - area[J]) <= EXACT_AREA_TOL * np.maximum(area[I], area[J]))
    n = len(keys)
    comp = {"exact": _components(n, I[exact], J[exact])}
    if refined:
        comp["similar"] = _components(n, np.concatenate([I[sticks], CI[copy]]),
                                      np.concatenate([J[sticks], CJ[copy]]))
    ks = [str(k) for k in keys]
    rank = np.array([order[k] for k in ks])
    table = {"objects": n, "thin_sticks": int(stick.sum()), "candidate_pairs": int(len(I)),
             "chamfer_pairs": int(len(CI)),
             "rule": {"EXACT_AREA_TOL": EXACT_AREA_TOL, "DUP_CHAMFER": DUP_CHAMFER, "STRICT_IOU": STRICT_IOU,
                      "STICK_RATIO": STICK_RATIO, "PAIR_IOU": PAIR_IOU, "PAIR_TOPK": PAIR_TOPK}}
    for name, c in comp.items():
        first = {}
        for k in np.argsort(rank, kind="stable"):
            first.setdefault(c[k], k)
        per = {}
        for k in ks:
            per.setdefault(src[k], {"objects": 0, "distinct": 0})["objects"] += 1
        for k in first.values():
            per[src[ks[k]]]["distinct"] += 1
        table[name] = {"distinct_total": len(first), "per_source": per}
    out = Path(a.out)
    tmp = out.with_name("." + out.name + ".tmp")
    tmp.write_text(json.dumps(table, indent=1))
    os.replace(tmp, Path(f"{out}.json"))
    tmp.write_text("".join(f"{k}\t{src[k]}\t{comp['exact'][n]}\t{comp['similar'][n] if refined else ''}\n" for n, k in enumerate(ks)))
    os.replace(tmp, Path(f"{out}_components.tsv"))
    print(f"distinct: exact {table['exact']['distinct_total']}, similar "
          f"{table['similar']['distinct_total'] if refined else 'not refined'}"
          f" of {n} -> {out}.json")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("describe")
    d.add_argument("--dirs", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--shard", type=int, default=0)
    d.add_argument("--of", type=int, default=1)
    c = sub.add_parser("compare")
    c.add_argument("--test", required=True)
    c.add_argument("--train", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--flag", type=float, default=0.6)
    r = sub.add_parser("refine")
    r.add_argument("--pairs", required=True)
    r.add_argument("--out", required=True)
    x = sub.add_parser("cloud")
    x.add_argument("--dirs", required=True)
    x.add_argument("--out", required=True, help="path prefix: <out>.npz + <out>.pts.npy")
    shardable = [x]
    for name in ("corpus-pairs", "corpus-refine"):
        y = sub.add_parser(name)
        y.add_argument("--clouds", required=True, help="dir of cloud_*.npz (+ pairs_*.npz)")
        y.add_argument("--out", required=True)
        shardable.append(y)
    sub.choices["corpus-pairs"].add_argument("--new-from", type=int, default=0,
                                             help="global index of the first new object")
    for y in shardable:
        y.add_argument("--shard", type=int, default=0)
        y.add_argument("--of", type=int, default=1)
    y = sub.add_parser("corpus-count")
    y.add_argument("--clouds", required=True)
    y.add_argument("--objects", required=True, help="tsv: dir, source (first listed owns shared geometry)")
    y.add_argument("--out", required=True, help="path prefix")
    a = ap.parse_args(argv)
    return {"describe": describe, "compare": compare, "refine": refine, "cloud": cloud,
            "corpus-pairs": corpus_pairs, "corpus-refine": corpus_refine,
            "corpus-count": corpus_count}[a.cmd](a)
