"""
revision_reference_stats.py - reference statistics quoted in the revision text
==============================================================================
Writes <REV_TAB>/reference_stats.csv (one row per seed, plus a mean row) and
<REV_TAB>/b0_grid_to15db.csv. No training; reuses the saved predictions.

* persistence_top1      : accuracy of "the target is the current serving cell" (source test)
* change_point_share    : share of source-test windows whose target differs from the current serving cell
* top1_at_change_points : model top-1 accuracy on those windows
* top1_overall          : model top-1 accuracy on all source-test windows
* zscore_argmax_match   : share of source-test windows in which the arg-max of the per-cell causal
                          z-scored RSRP (submitted feature set, last step) is the strongest cell by
                          measured RSRP (REV_DATA_ROOT/seed<s>_zscore, same UEs)
* B0 grid 9..15 dB      : A3 rule on each seed's validation split, scored with the SAME min-max scale as
                          the equal-tuning grid (fair_trigger_grid_val.csv), to check that the selected
                          hysteresis is interior.
All statistics are per seed (data seed = model seed); a mean row is added.

Run: REV_OUT=<dir> REV_TAB=<dir>/tables REV_DATA_ROOT=<data> UA_PROFILE=full \
     python experiments/revision_reference_stats.py
"""
import os, sys, csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import experiments.revision_analysis as A
from experiments.revision_fairness import TTTS, J_KEYS, BAND

TAB = Path(os.environ.get("REV_TAB", str(A.REV / "tables")))
EXTRA_DB = [9, 10, 11, 12, 13, 14, 15]


def main():
    import json
    S = A.load_seeds(shifts=False)
    grid = list(csv.DictReader(open(TAB / "fair_trigger_grid_val.csv")))
    vmin = {q: min(float(r[q]) for r in grid) for q in J_KEYS}
    vmax = {q: max(float(r[q]) for r in grid) for q in J_KEYS}
    sel_all = [r for r in csv.DictReader(open(TAB / "fair_trigger_selected.csv")) if r["method"].startswith("B0")]
    ref = json.load(open(TAB / "fair_meta.json"))["reference_ho_per_ue_val"]
    lo_b, hi_b = (1 - BAND) * ref, (1 + BAND) * ref
    rows, out = [], []
    for s in sorted(S):
        dd = A.data_dir_of(s)
        D = {"val": A.load_split("urban", "val", dd), "source": A.load_split("urban", "test", dd)}
        src = D["source"]; y, srv = src["y"], src["serving_now"]; cp = y != srv
        zf = A.data_dir_of(s, "_zscore") / "urban" / "test.npz"
        if zf.exists():
            z = np.load(zf); k = int(z["num_cells"][0])
            zmatch = float(np.mean(z["X"][:, -1, :k].argmax(1) == src["rsrp_last"].argmax(1)))
        else:
            zmatch = float("nan")
        pred = S[s]["source"].argmax(1)
        rows.append({"seed": s, "n_windows": int(len(y)), "persistence_top1": float(np.mean(srv == y)),
                     "change_point_share": float(cp.mean()), "top1_at_change_points": float(np.mean(pred[cp] == y[cp])),
                     "top1_overall": float(np.mean(pred == y)), "zscore_argmax_match": zmatch})
        sel = next(r for r in sel_all if str(r["seed"]) == str(s))
        sv = A.a3_scores(D["val"]["rsrp_last"])
        for h in EXTRA_DB:
            for t in TTTS:
                agg, _, _ = A.kp(D["val"], sv, hyst=h, ttt=t)
                j = np.mean([(agg[q] - vmin[q]) / (vmax[q] - vmin[q]) if vmax[q] > vmin[q] else 0.0 for q in J_KEYS])
                out.append({"seed": s, "hyst_db": h, "ttt": t, **{q: float(agg[q]) for q in J_KEYS},
                            "ho_per_ue": float(agg["ho_per_ue"]), "J4_same_scale": float(j),
                            "admissible": bool(lo_b <= agg["ho_per_ue"] <= hi_b),
                            "selected_hyst_db": float(sel["hyst"]), "selected_ttt": int(float(sel["ttt"])),
                            "selected_J4": float(sel["val_J4"])})
        adm = [r for r in out if r["seed"] == s and r["admissible"]]
        best = min(adm, key=lambda r: r["J4_same_scale"]) if adm else None
        print(f"seed {s}: B0 9-15 dB admissible {len(adm)}, best",
              best and (best["hyst_db"], best["ttt"], round(best["J4_same_scale"], 4)),
              "selected", sel["hyst"], sel["ttt"], round(float(sel["val_J4"]), 4))
    keys = [c for c in rows[0] if c not in ("seed", "n_windows")]
    rows.append({"seed": "mean", "n_windows": int(np.mean([r["n_windows"] for r in rows])),
                 **{c: float(np.nanmean([r[c] for r in rows])) for c in keys}})
    with open(TAB / "reference_stats.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(TAB / "b0_grid_to15db.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    print("reference_stats mean:", {c: round(rows[-1][c], 4) for c in keys})


if __name__ == "__main__":
    main()
