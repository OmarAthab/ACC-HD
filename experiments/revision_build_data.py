"""
revision_build_data.py - build the per-seed datasets of the revision protocol.

For every seed s the full scenario set (source train/val/calib/test + shifted tests) is
generated with data seed s (an independent UE population per seed: data seed = model
seed), with level-preserving features (UA_FEATURES=rawdb), raw RSRP signals and per-UE
trajectories, and then standardised with statistics fitted on that seed's training split.

    python experiments/revision_build_data.py OUT_ROOT [seeds...]      (default seeds 0-4)

Writes OUT_ROOT/seed<s>/ (model inputs) and OUT_ROOT/seed<s>_rawdb/ (unstandardised),
and OUT_ROOT/data_manifest.json with the SHA-256 of every file. With REV_ZSCORE=1 it
also writes OUT_ROOT/seed<s>_zscore/ (features of the submitted version, same UEs),
used only to diagnose the previous 3GPP baseline.
"""
import hashlib, json, os, sys
from pathlib import Path

os.environ.setdefault("UA_FEATURES", "rawdb")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.config import CFG                                   # noqa: E402
from simulator import dataset                                  # noqa: E402
from experiments.standardize_features import standardize       # noqa: E402


def sha256(p):
    """SHA-256 of the CONTENT: for .npz files the arrays (name, dtype, shape, bytes) in
    key order, so the hash does not depend on the zip container or the numpy version;
    for other files the raw bytes."""
    import numpy as np
    h = hashlib.sha256()
    if str(p).endswith(".npz"):
        z = np.load(p)
        for k in sorted(z.files):
            a = np.ascontiguousarray(z[k])
            h.update(k.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode())
            h.update(a.tobytes())
        return h.hexdigest()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def hash_tree(out_root, sub, manifest_name):
    """Content hashes of every file under OUT_ROOT/sub (e.g. a load-study folder)."""
    out_root = Path(out_root)
    man = {str(p.relative_to(out_root)): sha256(p) for p in sorted((out_root / sub).rglob("*"))
           if p.is_file() and "_rawdb" not in str(p.relative_to(out_root))}
    json.dump(man, open(out_root / manifest_name, "w"), indent=1)
    return man


FLOAT_TOL = 1e-4      # standardised features (O(1), clipped at +-6): float32 rounding differs across numpy builds


def fingerprint(p):
    """Per-array fingerprint of an .npz file: exact SHA-256 for every non-float array and
    for the raw signals; for the standardised features X only shape, dtype and summary
    values, compared with a tolerance (see verify)."""
    import numpy as np
    z = np.load(p); out = {}
    for k in sorted(z.files):
        a = np.ascontiguousarray(z[k])
        rec = {"dtype": str(a.dtype), "shape": list(a.shape)}
        if k == "X":
            v = a.astype(np.float64).ravel()
            rec.update(head=[float(x) for x in v[:5000]], absmax=float(np.abs(v).max()),
                       mean=float(v.mean()), std=float(v.std()))
        else:
            rec["sha256"] = hashlib.sha256(a.tobytes()).hexdigest()
        out[k] = rec
    return out


def write_fingerprints(out_root, sub, name):
    out_root = Path(out_root)
    fp = {str(p.relative_to(out_root)): fingerprint(p) for p in sorted((out_root / sub).rglob("*.npz"))
          if "_rawdb" not in str(p.relative_to(out_root))}
    json.dump(fp, open(out_root / name, "w"))
    return fp


def verify_tolerant(out_root, name, seeds=None, tol=FLOAT_TOL):
    """Labels, classes, UE ids, serving cells, decision steps, raw RSRP/SINR and trajectories
    must match bit for bit; the standardised features X must match within `tol` (first
    5000 values) and in mean/std/absmax. Returns a list of problems (empty = verified)."""
    import numpy as np
    out_root = Path(out_root)
    ref = json.load(open(out_root / name)); bad = []; worst = 0.0
    for f, keys in ref.items():
        seed_part = [c for c in f.split("/") if c.startswith("seed")][0]
        if seeds is not None and int(seed_part.replace("seed", "")) not in seeds:
            continue
        p = out_root / f
        if not p.exists():
            bad.append(f"{f}: missing"); continue
        got = fingerprint(p)
        for k, r in keys.items():
            g = got.get(k)
            if g is None or g["shape"] != r["shape"] or g["dtype"] != r["dtype"]:
                bad.append(f"{f}:{k} shape/dtype"); continue
            if "sha256" in r:
                if g["sha256"] != r["sha256"]:
                    bad.append(f"{f}:{k} differs")
            else:
                d = float(np.max(np.abs(np.array(g["head"]) - np.array(r["head"]))))
                d = max(d, abs(g["absmax"] - r["absmax"]), abs(g["mean"] - r["mean"]), abs(g["std"] - r["std"]))
                worst = max(worst, d)
                if d > tol:
                    bad.append(f"{f}:{k} max diff {d:.3g} > {tol:g}")
    print(f"largest difference in standardised features: {worst:.3g} (tolerance {tol:g})")
    return bad


def verify(out_root, seeds=None, manifest_name="data_manifest.json"):
    """Recompute content hashes and compare with a manifest. Returns mismatches."""
    out_root = Path(out_root)
    man = json.load(open(out_root / manifest_name))
    bad = []
    for k, v in man.items():
        seed_part = [c for c in k.split("/") if c.startswith("seed")][0]
        s = int(seed_part.replace("seed", ""))
        if seeds is not None and s not in seeds:
            continue
        p = out_root / k
        if not p.exists() or sha256(p) != v:
            bad.append(k)
    return bad


def build(out_root, seeds):
    out_root = Path(out_root); out_root.mkdir(parents=True, exist_ok=True)
    assert dataset.FEATURES == "rawdb", "set UA_FEATURES=rawdb"
    mf = out_root / "data_manifest.json"
    manifest = json.load(open(mf)) if mf.exists() else {}       # merged across runs
    for s in seeds:
        raw = out_root / f"seed{s}_rawdb"; std = out_root / f"seed{s}"
        CFG.data_dir = raw
        print(f"=== data seed {s} -> {raw}", flush=True)
        dataset.build_all(seed=s)
        standardize(raw, std)
        if os.environ.get("REV_ZSCORE") == "1":
            dataset.FEATURES = "zscore"; dataset.SAVE_TRAJ = False
            CFG.data_dir = out_root / f"seed{s}_zscore"
            dataset.build_all(seed=s)
            dataset.FEATURES = "rawdb"; dataset.SAVE_TRAJ = True
        manifest = {k: v for k, v in manifest.items() if not k.startswith(f"seed{s}/")}
        for p in sorted(std.rglob("*")):
            if p.is_file():
                manifest[str(p.relative_to(out_root))] = sha256(p)
        json.dump(dict(sorted(manifest.items())), open(mf, "w"), indent=1)
    return manifest


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "--hash":     # OUT_ROOT --hash SUBDIR MANIFEST
        print(len(hash_tree(sys.argv[1], sys.argv[3], sys.argv[4])), "files hashed"); sys.exit(0)
    if len(sys.argv) > 2 and sys.argv[2] == "--fingerprint":   # OUT_ROOT --fingerprint SUBDIR NAME
        print(len(write_fingerprints(sys.argv[1], sys.argv[3], sys.argv[4])), "files"); sys.exit(0)
    if len(sys.argv) > 2 and sys.argv[2] == "--check":         # OUT_ROOT --check NAME [seeds]
        bad = verify_tolerant(sys.argv[1], sys.argv[3], [int(a) for a in sys.argv[4:]] or None)
        print("data verified (exact labels and raw signals; features within tolerance)" if not bad
              else f"MISMATCH in {len(bad)} entries: {bad[:5]}")
        sys.exit(1 if bad else 0)
    if len(sys.argv) > 2 and sys.argv[2] == "--verify":   # OUT_ROOT --verify [MANIFEST] [seeds]
        rest = sys.argv[3:]
        name = rest.pop(0) if rest and rest[0].endswith(".json") else "data_manifest.json"
        seeds = [int(a) for a in rest] or None
        bad = verify(sys.argv[1], seeds, name)
        print("data verified: all hashes match" if not bad else f"MISMATCH in {len(bad)} files: {bad[:5]}")
        sys.exit(1 if bad else 0)
    seeds = [int(a) for a in sys.argv[2:]] or [0, 1, 2, 3, 4]
    build(sys.argv[1], seeds)
