"""
revision_report.py  -  quick check of what a stage produced (about 1 minute)
===========================================================================
Summarises every dump found under results/revision (and its backbone_* /
load_* sub-folders): temperature, training time, test top-1 accuracy, ECE,
static per-class coverage, the INT8 agreement with FP32, and B2 accuracy.
Writes stage_report.csv next to the dumps and prints it, so each stage can be
checked before the next one is started.

Reference for the reproducibility check: the seed-0 model of the revision run
had source-test top-1 accuracy 0.8944 with the level-preserving features
(0.8566 with the earlier per-cell z-scored features).

Run:  UA_PROFILE=full python experiments/revision_report.py
"""

import os, sys, csv, glob
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.config import CFG, SERVICE_CLASSES
from common.io_utils import load_arrays
from models import conformal as cf
from metrics.uq_metrics import ece
from simulator.scenarios import SOURCE_SCENARIO

REV = Path(os.environ.get("REV_OUT", str(CFG.results_dir / "revision")))
REF_SEED0_TOP1 = 0.8944   # level-preserving features (train-fitted scaling), seed 0, CPU run


def _labels(data_dir):
    out = {}
    for s in ("val", "calib", "test"):
        f = data_dir / SOURCE_SCENARIO / f"{s}.npz"
        if f.exists():
            d = load_arrays(f); out[s] = (d["y"], d["cls"])
    return out


def _row(f, L):
    z = np.load(f); r = {"file": str(f.relative_to(REV))}
    if "T" in z.files:
        r["T"] = round(float(z["T"][0]), 4)
    if "train_seconds" in z.files:
        r["train_min"] = round(float(z["train_seconds"][0]) / 60, 1)
    if "n_params" in z.files:
        r["params"] = int(z["n_params"][0])
    y, c = L["test"]
    p = z["p_test"].astype(np.float64)
    r["test_top1"] = round(float((p.argmax(1) == y).mean()), 4)
    if "p_calib" in z.files:
        r["test_ece"] = round(float(ece(p, y)), 4)
        pc = z["p_calib"].astype(np.float64); yc, cc = L["calib"]
        for k, sc in enumerate(SERVICE_CLASSES):
            q = cf.split_conformal_qhat(pc[cc == k], yc[cc == k], sc.alpha)
            m = c == k
            s = (1 - p[m]) <= q
            r[f"static_cov_{sc.name}"] = round(float(s[np.arange(m.sum()), y[m]].mean()), 4)
    return r, p


def main():
    rows = []
    base_data = CFG.data_dir
    fp32 = {}
    for f in sorted(REV.rglob("*.npz")):
        rel = f.relative_to(REV)
        sub = rel.parts[0] if len(rel.parts) > 1 else ""
        data_dir = base_data / sub if sub.startswith("load_") else base_data
        L = _labels(data_dir)
        if "test" not in L:
            print(f"  (skip {rel}: dataset for it not found in {data_dir})"); continue
        try:
            r, p = _row(f, L)
        except Exception as e:
            print(f"  (skip {rel}: {e})"); continue
        key = (sub, f.stem.replace("_int8", ""))
        if f.stem.endswith("_int8") and key in fp32:
            r["int8_vs_fp32_argmax_agree"] = round(float((p.argmax(1) == fp32[key].argmax(1)).mean()), 4)
            r["int8_vs_fp32_max_abs_prob_diff"] = round(float(np.abs(p - fp32[key]).max()), 4)
        elif f.stem.startswith("seed_"):
            fp32[key] = p
        if sub == "" and f.stem == "seed_0":
            r["repro_check_vs_paper_seed0"] = ("OK" if abs(r["test_top1"] - REF_SEED0_TOP1) <= 0.003
                                               else f"DIFFERS (paper {REF_SEED0_TOP1})")
        rows.append(r)
    for f in sorted(REV.rglob("deploy_cost.csv")):
        print(f"\n--- {f.relative_to(REV)} ---"); print(open(f).read())
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    if rows:
        with open(REV / "stage_report.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
            for r in rows:
                w.writerow(r)
    print("\n=== stage report ===")
    for r in rows:
        print("  " + "  ".join(f"{k}={v}" for k, v in r.items()))
    print(f"\nSaved -> {REV / 'stage_report.csv'}")


if __name__ == "__main__":
    main()
