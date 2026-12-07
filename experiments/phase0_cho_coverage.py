"""
phase0_cho_coverage.py - CHO candidate list: does the prepared list contain the
true future target? ACC-HD online conformal list vs size-matched 3GPP-style list
(m strongest cells by measured RSRP) and size-matched model top-k list, per
service class and scenario, 5 seeds. Size matching: a per-decision random mixture
of floor/ceil list lengths whose mean equals ACC-HD's mean list size for that
class and scenario (same procedure as the matched-control ablation). No training.
"""
import os, sys, csv
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import experiments.revision_analysis as A
from config.config import CFG

OUT = Path(os.environ.get("P0_OUT", str(CFG.results_dir / "phase0")))

def ranked_mix(order, mean_k, rng):
    n, K = order.shape
    kl = int(np.floor(mean_k)); fr = mean_k - kl
    k = np.where(rng.random(n) < fr, kl + 1, max(1, kl))
    ranks = np.argsort(order, axis=1)
    return ranks < k[:, None]

def main():
    S = A.load_seeds(); rows = []
    for s in sorted(S):
        P = S[s]; D = A.load_all(A.data_dir_of(s))       # data seed = model seed
        qM = A.static_q(P["calib"], D["calib"]["y"], D["calib"]["cls"])
        (mode, g, w), _ = A.select_online(P["val"], D["val"], qM)
        for scn in A.SCN:
            d = D[scn]; Ps = P[scn]; y = d["y"]
            on, _ = A.online_sets(Ps, d, qM, g, w, A.DELAY, mode)
            o_rsrp = np.argsort(-d["rsrp_last"], axis=1)
            o_mod = np.argsort(-Ps, axis=1)
            for k, cname in enumerate(A.CNAMES):
                m = d["cls"] == k
                size = on[m].sum(1).mean()
                rng = np.random.default_rng(100 * s + k)
                lists = {"ACC-HD conformal list": on[m],
                         "Strongest-m by RSRP (size-matched)": ranked_mix(o_rsrp[m], size, rng),
                         "Model top-k (size-matched)": ranked_mix(o_mod[m], size, np.random.default_rng(100 * s + k + 7))}
                for name, L in lists.items():
                    rows.append({"seed": s, "scenario": scn, "class": cname, "target": 1 - A.ALPHAS[k],
                                 "list": name, "coverage": float(L[np.arange(m.sum()), y[m]].mean()),
                                 "mean_size": float(L.sum(1).mean())})
        print("seed", s, "done")
    A.save  # noqa
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "phase0_cho_coverage_rows.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    summ = A.summarize(rows, ["scenario", "class", "list"], ["coverage", "mean_size"])
    with open(OUT / "phase0_cho_coverage_summary.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(summ[0])); wr.writeheader(); wr.writerows(summ)

if __name__ == "__main__":
    main()
