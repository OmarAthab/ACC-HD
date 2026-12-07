"""
revision_score_dependence.py - dependence of the conformal scores (Section 5.6).

Per seed, on the source test split, with the conformity score s = 1 - p_hat(y):
* within_UE_lag1_autocorr : Pearson correlation of consecutive scores of the same UE
                            (pairs (s_t, s_t+1) pooled over UEs);
* between_cell_eta2       : share of the score variance explained by the realised target
                            cell (eta squared of a one-way decomposition by y).
Writes REV_OUT/tables/score_dependence_rows.csv.

    REV_OUT=... REV_DATA_ROOT=... python experiments/revision_score_dependence.py
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import experiments.revision_analysis as A        # noqa: E402


def main():
    S = A.load_seeds(shifts=False)
    rows = []
    for s in sorted(S):
        d = A.load_split("urban", "test", A.data_dir_of(s))
        y, ue = d["y"], d["ue"]
        sc = 1.0 - S[s]["source"][np.arange(len(y)), y]
        same = ue[1:] == ue[:-1]                       # samples are in time order within a UE
        a, b = sc[:-1][same], sc[1:][same]
        r = float(np.corrcoef(a, b)[0, 1])
        mu = sc.mean()
        ssb = sum(((y == c).sum() * (sc[y == c].mean() - mu) ** 2) for c in np.unique(y))
        eta2 = float(ssb / ((sc - mu) ** 2).sum())
        rows.append({"seed": s, "within_UE_lag1_autocorr": r, "between_cell_eta2": eta2,
                     "n_samples": int(len(y)), "n_UEs": int(len(np.unique(ue)))})
        print(rows[-1])
    out = A.TAB / "score_dependence_rows.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("->", out)


if __name__ == "__main__":
    main()
