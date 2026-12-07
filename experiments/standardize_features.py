"""
standardize_features.py - train-fitted global standardisation of the level-
preserving features. Input: a dataset built with UA_FEATURES=rawdb (RSRP of each
cell relative to the serving cell, and SINR, both in dB). One mean and one
standard deviation per feature TYPE (relative RSRP; SINR), pooled over all cells
and fitted on the TRAINING split only, are applied unchanged to every split and
scenario; values are clipped to +/- CLIP standard deviations. Pooling over cells
keeps the cross-cell ordering. Usage: python standardize_features.py SRC DST
"""
import sys, json, glob, os, shutil
import numpy as np
CLIP = 6.0


def standardize(src, dst):
    src, dst = str(src), str(dst)
    tr = np.load(os.path.join(src, "urban", "train.npz"))
    K = int(tr["num_cells"][0]); X = tr["X"]
    stats = {"rel_rsrp_db": [float(X[:, :, :K].mean()), float(X[:, :, :K].std())],
             "sinr_db": [float(X[:, :, K:2 * K].mean()), float(X[:, :, K:2 * K].std())], "clip_sd": CLIP}
    for f in sorted(glob.glob(os.path.join(src, "*", "*.npz"))):
        rel = os.path.relpath(f, src); out = os.path.join(dst, rel)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        if f.endswith("_raw.npz") or f.endswith("_traj.npz"):
            shutil.copy(f, out); continue           # raw signals / trajectories: unchanged
        d = dict(np.load(f)); X = d["X"].astype(np.float32).copy()
        for sl, key in ((slice(0, K), "rel_rsrp_db"), (slice(K, 2 * K), "sinr_db")):
            m, s = stats[key]; X[:, :, sl] = np.clip((X[:, :, sl] - m) / s, -CLIP, CLIP)
        d["X"] = X; np.savez_compressed(out, **d)
    json.dump(stats, open(os.path.join(dst, "feature_standardisation.json"), "w"), indent=2)
    return stats


if __name__ == "__main__":
    print(json.dumps(standardize(sys.argv[1], sys.argv[2])))
