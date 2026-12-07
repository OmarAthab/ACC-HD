"""
revision_extra.py — analyses on the saved predictions (no training), run after
revision_analysis.py and revision_fairness.py:

  1. Every method at its equal-tuning trigger (tables/fair_trigger_selected.csv) on the
     source split, with the share of executed handovers that return to the previous cell
     within 5 s and 10 s (a ping-pong window wider than T_crit; reporting only).
  2. The 3GPP A3 rule with conditional-handover lists of the m strongest cells by measured
     RSRP (m = 2, 3), at its equal-tuning trigger, through the same replay, with
     (seed, UE)-cluster bootstrap differences against ACC-HD (Holm-corrected).
  3. Coverage of the online per-class sets with the temperature fixed to T = 1 (the
     temperature is fitted on the calibration split that also gives the conformal
     quantile; this shows its effect).

Writes tables/extra_kpi_rows.csv, extra_kpi_summary.csv, extra_kpi_stats.csv and
extra_T1_coverage.csv.
"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import experiments.revision_analysis as A
import experiments.revision_fairness as F
from models.policy import decide_actions, tune_thresholds, HOLD
from config.config import CFG
from simulator.scenarios import SHIFT_SCENARIOS

EXTRA = ("return5s_frac", "return10s_frac")


def topm_rsrp(rsrp, m):
    order = np.argsort(-np.asarray(rsrp, float), axis=1)
    ranks = np.argsort(order, axis=1)
    return ranks < m


def main():
    t0 = time.time()
    S = A.load_seeds(); seeds = sorted(S)
    DS = {s: A.load_all(A.data_dir_of(s)) for s in seeds}
    sel = pd.read_csv(A.TAB / "fair_trigger_selected.csv")

    def trig(name, s):
        r = sel[(sel.method == name) & (sel.seed == s)].iloc[0]
        return float(r.hyst), int(r.ttt)

    rows, per_src, cov_rows = [], {}, []
    for s in seeds:
        P = S[s]; D = DS[s]; d = D["source"]
        qM = A.static_q(P["calib"], D["calib"]["y"], D["calib"]["cls"])
        (mode, g, w), _ = A.select_online(P["val"], D["val"], qM)
        val_on, _ = A.online_sets(P["val"], D["val"], qM, g, w, A.DELAY, mode)
        thr = tune_thresholds(P["val"].max(1), val_on.sum(1), target_commit=CFG.train.target_commit)
        on, _ = A.online_sets(P["source"], d, qM, g, w, A.DELAY, mode)
        gate = decide_actions(P["source"].max(1), on.sum(1), **thr) != HOLD
        a3 = A.a3_scores(d["rsrp_last"])
        variants = [("ACC-HD (online, delayed)", P["source"], dict(confident=gate, cand_sets=on), "ACC-HD (online, delayed)"),
                    ("Softmax predictor (single target)", P["source"], {}, "Softmax predictor (single target)"),
                    ("B0: 3GPP A3/CHO (measured RSRP)", a3, {}, "B0: 3GPP A3/CHO (measured RSRP)"),
                    ("B0: A3 with CHO list of the 2 strongest cells", a3, dict(cand_sets=topm_rsrp(d["rsrp_last"], 2)), "B0: 3GPP A3/CHO (measured RSRP)"),
                    ("B0: A3 with CHO list of the 3 strongest cells", a3, dict(cand_sets=topm_rsrp(d["rsrp_last"], 3)), "B0: 3GPP A3/CHO (measured RSRP)"),
                    ("B3: Di-HO (raw RSRP)", A.diho_raw_probs(d["rsrp_last"], d["rsrp_first"], d["serving_now"]), {}, "B3: Di-HO (raw RSRP)")]
        f = A.REV / f"b2raw_seed{s}.npz"
        if f.exists():
            variants.append(("B2: DDQN (environment-trained)", np.load(f)["p_test"].astype(float), {}, "B2: DDQN (environment-trained)"))
        for name, sc, kw, tname in variants:
            h, t = trig(tname, s)
            agg, per, _ = A.kp(d, sc, hyst=h, ttt=t, **kw)
            r = A.kpi_row(agg, per, seed=s, method=name, hyst=h, ttt=t)
            r.update({k: agg[k] for k in EXTRA})
            rows.append(r); per_src.setdefault(name, []).append(per)

        # temperature fixed to 1: p(T=1) = softmax(T * log p(T))
        T = float(np.ravel(np.load(A.REV / f"seed_{s}.npz")["T"])[0])
        def untemp(p):
            z = T * np.log(np.clip(p, 1e-30, 1.0)); z -= z.max(1, keepdims=True)
            e = np.exp(z); return e / e.sum(1, keepdims=True)
        P1 = {k: untemp(v) for k, v in P.items() if isinstance(v, np.ndarray) and v.ndim == 2}
        q1 = A.static_q(P1["calib"], D["calib"]["y"], D["calib"]["cls"])
        for scn in A.SCN:
            for tag, PP, qq in (("deployed T", P, qM), ("T = 1", P1, q1)):
                sets, _ = A.online_sets(PP[scn], D[scn], qq, g, w, A.DELAY, mode)
                for rr in A.class_cov(sets, D[scn]):
                    cov_rows.append({"seed": s, "T_deployed": T, "variant": tag, "scenario": scn, **rr})
        print(f"seed {s} done ({(time.time() - t0) / 60:.1f} min)")

    df = pd.DataFrame(rows); df.to_csv(A.TAB / "extra_kpi_rows.csv", index=False)
    keys = [c for c in df.columns if c not in ("seed", "method", "hyst", "ttt")]
    summ = df.groupby("method")[keys].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.reset_index().to_csv(A.TAB / "extra_kpi_summary.csv", index=False)

    ref = "ACC-HD (online, delayed)"
    metrics = [("hof_rate", "hof", "ho"), ("rlf_per_ue", "rlf", None), ("mean_hit_ms", "hit_sum", "hit_events"),
               ("outage_time_frac", "outage_steps", "steps"), ("late_ho_frac", "late", "executed"),
               ("ho_per_ue", "ho", None), ("return5s_frac", "ret5", "executed")]
    st = []
    for name in [n for n in per_src if n.startswith("B0: A3 with CHO")]:
        for key, num, den in metrics:
            diff, lo, hi, p = F.boot_metric(per_src[ref], per_src[name], num, den)
            st.append({"comparison": f"{ref} - {name}", "metric": key, "diff_pooled": diff,
                       "boot_ci_lo": lo, "boot_ci_hi": hi, "boot_p": p})
    for key, _, _ in metrics:
        idx = [i for i, r in enumerate(st) if r["metric"] == key]
        for i, a in zip(idx, F.holm([st[i]["boot_p"] for i in idx])):
            st[i]["boot_p_holm"] = float(a)
    pd.DataFrame(st).to_csv(A.TAB / "extra_kpi_stats.csv", index=False)

    cv = pd.DataFrame(cov_rows); cv.to_csv(A.TAB / "extra_T1_coverage.csv", index=False)
    print(summ[[c for c in summ.columns if c.endswith("_mean")]].round(4).T.to_string())
    piv = cv.groupby(["variant", "scenario", "class"]).coverage.mean().unstack("variant")
    piv["diff"] = piv["T = 1"] - piv["deployed T"]
    print(piv.round(4).to_string())
    print(f"done ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
