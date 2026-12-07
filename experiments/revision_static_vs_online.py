"""Static split-conformal sets versus online sets (delayed labels), per class and scenario: coverage, set size,
and the handover KPIs of ACC-HD with each set type (default trigger). Reads only saved result tables; no training.

Inputs  (REV_OUT/tables): coverage_per_class_summary.csv, kpi_per_class_summary.csv, kpi_rows.csv
Outputs (REV_OUT/tables): static_vs_online_per_class.csv  (rows of Table 6)
                          static_vs_online_paired.csv     (online - static, all classes, per scenario: mean over
                                                            seeds, seeds with a lower value, paired t-test across
                                                            the five seeds, Holm correction over the four scenarios)
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

T = Path(os.environ.get("REV_OUT", "results/revision")) / "tables"
SCN = ["source", "vehicular_fast", "high_blockage", "non_stationary"]
CL = ["URLLC", "eMBB", "mMTC"]
ST_COV, ON_COV = "static per-class (paper)", "online, selected, delayed"
ST_KPI, ON_KPI = "ACC-HD (static sets, previous)", "ACC-HD (online, delayed)"


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i])); adj[i] = run
    return adj


cov = pd.read_csv(T / "coverage_per_class_summary.csv")
kpc = pd.read_csv(T / "kpi_per_class_summary.csv")
rows = []
for s in SCN:
    for c in CL:
        g = lambda df, meth: df[(df.scenario == s) & (df["class"] == c) & (df.method == meth)].iloc[0]
        cs, co, ks, ko = g(cov, ST_COV), g(cov, ON_COV), g(kpc, ST_KPI), g(kpc, ON_KPI)
        rows.append({"scenario": s, "class": c,
                     "static_coverage": cs.coverage_mean, "static_set_size": cs.set_size_mean,
                     "online_coverage": co.coverage_mean, "online_set_size": co.set_size_mean,
                     "static_hof_rate": ks.hof_rate_mean, "online_hof_rate": ko.hof_rate_mean,
                     "static_ping_pong_rate": ks.ping_pong_rate_mean, "online_ping_pong_rate": ko.ping_pong_rate_mean})
pd.DataFrame(rows).to_csv(T / "static_vs_online_per_class.csv", index=False)

kr = pd.read_csv(T / "kpi_rows.csv")
out = []
for k in ["rlf_per_ue", "msgs_per_ue_min", "hof_rate", "ping_pong_rate", "mean_hit_ms"]:
    res = []
    for s in SCN:
        a = kr[(kr.scenario == s) & (kr.method == ON_KPI)].set_index("seed")[k]
        b = kr[(kr.scenario == s) & (kr.method == ST_KPI)].set_index("seed")[k]
        d = (a - b.loc[a.index]).to_numpy(float)
        p = float(stats.ttest_1samp(d, 0.0).pvalue) if d.std() > 0 else 1.0
        res.append({"metric": k, "scenario": s, "n_seeds": len(d), "diff_mean": d.mean(),
                    "online_lower_seeds": int((d < 0).sum()), "online_higher_seeds": int((d > 0).sum()), "p_paired_t": p})
    adj = holm([r["p_paired_t"] for r in res])
    for r, q in zip(res, adj):
        r["p_holm_4_scenarios"] = q
    out += res
pd.DataFrame(out).to_csv(T / "static_vs_online_paired.csv", index=False)
print("wrote", T / "static_vs_online_per_class.csv", "and", T / "static_vs_online_paired.csv")
