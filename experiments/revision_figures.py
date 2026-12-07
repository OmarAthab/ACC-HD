"""
revision_figures.py  -  Figures 1-6 of the revised manuscript + per-UE coverage spread
====================================================================================
Reads the dumps of revision_dump.py (REV_OUT) and the tables written by
revision_analysis.py, revision_fairness.py and revision_table4.py. Writes 600-dpi PNGs
to REV_OUT/figures, the plotted numbers to REV_OUT/figures/*.csv, and the per-UE
coverage spread to REV_OUT/tables/per_ue_coverage.csv.
Data: per seed (REV_DATA_ROOT/seed<s>, data seed = model seed).
Run: REV_OUT=... REV_DATA_ROOT=... UA_PROFILE=full python experiments/revision_figures.py
"""
import os, sys, csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import experiments.revision_analysis as A
from models import conformal as cf
from simulator.scenarios import SHIFT_SCENARIOS

FIG = A.REV / "figures"; FIG.mkdir(parents=True, exist_ok=True)
import glob as _glob
from matplotlib import font_manager as _fm
for _f in _glob.glob("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyrepagella-*.otf") + _glob.glob(str(Path(__file__).resolve().parent.parent / "plotting" / "fonts" / "texgyrepagella-*.otf")):
    _fm.fontManager.addfont(_f)
_SERIF = ["TeX Gyre Pagella", "Palatino Linotype", "Palatino", "DejaVu Serif"]
# Figures are drawn at their printed size (at most 5.4 in wide, the text column of the MDPI template),
# so every font size below is the size on the page; no text is smaller than 8 pt.
plt.rcParams.update({"font.family": "serif", "font.serif": _SERIF, "font.size": 9, "axes.titlesize": 9,
                     "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                     "figure.dpi": 300, "savefig.dpi": 600})
C_STATIC, C_ONLINE, C_DT = "#D55E00", "#0072B2", "#009E73"


def rd(name):
    return list(csv.DictReader(open(A.TAB / f"{name}.csv")))


def wcsv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)



def _to_rgb():
    """Journal requirement: RGB at 8 bit per channel (no alpha channel)."""
    from PIL import Image
    for f in FIG.glob("*.png"):
        im = Image.open(f)
        if im.mode != "RGB":
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1] if im.mode == "RGBA" else None)
            bg.save(f, dpi=(600, 600))

def main():
    S = A.load_seeds(); seeds = sorted(S)
    DS = {s: A.load_all(A.data_dir_of(s)) for s in seeds}          # data seed = model seed
    Y = {s: DS[s]["source"]["y"] for s in seeds}

    # ---- Figure 1: ECE across methods (Table 4) ----
    t4 = rd("table4_summary")
    order = ["Softmax / ACC-HD (shared backbone)", "Temperature scaling", "MC-dropout", "Deep ensemble",
             "Focal backbone (ablation)", "B1: Deep hybrid", "Evidential head (ablation)"]
    lab = ["ACC-HD\n(guarded T)", "Temperature\nscaling", "MC-dropout", "Deep\nensemble",
           "Focal\nbackbone", "B1: deep\nhybrid", "Evidential\nhead"]
    have = {r["method"] for r in t4}
    lab = [l for o, l in zip(order, lab) if o in have]; order = [o for o in order if o in have]
    rows = [next(r for r in t4 if r["method"] == m) for m in order]
    m = [float(r["ece_mean"]) for r in rows]; sd = [float(r["ece_std"]) for r in rows]
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    ax.bar(range(len(m)), m, yerr=sd, color=[C_ONLINE] + ["#999999"] * (len(m) - 1), capsize=3)
    for i, v in enumerate(m):
        ax.text(i, v + sd[i] + 0.004, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(m))); ax.set_xticklabels([l_.replace("\n", " ") for l_ in lab], fontsize=8, rotation=30, ha="right")
    ax.set_ylabel("ECE (source test)"); ax.set_ylim(0, max(m) * 1.18)
    fig.tight_layout(); fig.savefig(FIG / "fig1_ece.png"); plt.close(fig)
    wcsv(FIG / "fig1_ece.csv", [{"method": o, "ece_mean": a, "ece_std": b} for o, a, b in zip(order, m, sd)])

    # ---- Figure 2: reliability diagram (ACC-HD, pooled over seeds) ----
    conf = np.concatenate([S[s]["source"].max(1) for s in seeds])
    corr = np.concatenate([(S[s]["source"].argmax(1) == Y[s]) for s in seeds]).astype(float)
    edges = np.linspace(0, 1, 16); idx = np.clip(np.digitize(conf, edges) - 1, 0, 14)
    rel = []
    for b in range(15):
        mk = idx == b
        if mk.sum() >= 50:
            rel.append({"bin_lo": edges[b], "bin_hi": edges[b + 1], "n": int(mk.sum()),
                        "mean_conf": float(conf[mk].mean()), "accuracy": float(corr[mk].mean())})
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1, label="perfect calibration")
    ax.plot([r["mean_conf"] for r in rel], [r["accuracy"] for r in rel], "o-", color=C_ONLINE, ms=4, label="ACC-HD")
    ax.set_xlabel("confidence"); ax.set_ylabel("empirical accuracy"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(FIG / "fig2_reliability.png"); plt.close(fig)
    wcsv(FIG / "fig2_reliability.csv", rel)

    # ---- Figure 3: coverage vs set size over the alpha sweep (static split conformal, pooled) ----
    sweep = []
    for a in (0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30):
        cv, sz = [], []
        for s in seeds:
            q = cf.split_conformal_qhat(S[s]["calib"], DS[s]["calib"]["y"], a)
            st = (1.0 - S[s]["source"]) <= q
            cv.append(st[np.arange(len(Y[s])), Y[s]].mean()); sz.append(st.sum(1).mean())
        sweep.append({"alpha": a, "nominal": 1 - a, "coverage_mean": float(np.mean(cv)),
                      "coverage_min": float(np.min(cv)), "coverage_max": float(np.max(cv)),
                      "set_size_mean": float(np.mean(sz))})
    fig, ax = plt.subplots(figsize=(4.4, 3.2))
    ax.errorbar([r["set_size_mean"] for r in sweep], [r["coverage_mean"] for r in sweep],
                yerr=[[r["coverage_mean"] - r["coverage_min"] for r in sweep], [r["coverage_max"] - r["coverage_mean"] for r in sweep]],
                fmt="o-", color=C_ONLINE, capsize=2, label="empirical (min–max over seeds)")
    ax.plot([r["set_size_mean"] for r in sweep], [r["nominal"] for r in sweep], "x--", color="grey", label="nominal 1 − α")
    for r in sweep:
        ax.annotate(f"α = {r['alpha']}", (r["set_size_mean"], r["coverage_mean"]), fontsize=8,
                    xytext=(7, -11), textcoords="offset points")
    _xs = [r["set_size_mean"] for r in sweep]
    ax.set_xlim(min(_xs) - 0.05, max(_xs) + 0.2)  # keep the last alpha label inside the frame
    ax.set_xlabel("mean set size (cells)"); ax.set_ylabel("coverage (source test)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "fig3_coverage_vs_size.png"); plt.close(fig)
    wcsv(FIG / "fig3_coverage_vs_size.csv", sweep)

    # ---- Figure 4a: per-class coverage, static vs online (delayed), by scenario ----
    cs = rd("coverage_per_class_summary")
    def get(meth, scn, cl):
        return float(next(r for r in cs if r["method"] == meth and r["scenario"] == scn and r["class"] == cl)["coverage_mean"])
    f4 = []
    fig, axs = plt.subplots(1, 3, figsize=(5.4, 3.4), sharey=False)
    for k, cl in enumerate(A.CNAMES):
        st = [get("static per-class (paper)", s, cl) for s in A.SCN]
        on = [get("online, selected, delayed", s, cl) for s in A.SCN]
        x = np.arange(len(A.SCN))
        axs[k].bar(x - 0.2, st, 0.4, color=C_STATIC, label="static split conformal")
        axs[k].bar(x + 0.2, on, 0.4, color=C_ONLINE, label="online, delayed labels (ACC-HD)")
        axs[k].axhline(1 - A.ALPHAS[k], color="k", ls="--", lw=1, label="nominal 1 − α")
        axs[k].set_ylim(min(st) - 0.03, 1.0); axs[k].set_title(f"{cl} (1 − α = {1 - A.ALPHAS[k]:.2f})", fontsize=9)
        axs[k].set_xticks(x); axs[k].set_xticklabels(["source", "vehicular_fast", "high_blockage", "non_stationary"], rotation=40, ha="right", fontsize=8)
        for s_, a_, b_ in zip(A.SCN, st, on):
            f4.append({"class": cl, "scenario": s_, "static": a_, "online_delayed": b_})
    axs[0].set_ylabel("class-conditional coverage")
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, fontsize=8, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(FIG / "fig4a_per_class_shift.png"); plt.close(fig)
    wcsv(FIG / "fig4a_per_class_shift.csv", f4)

    # ---- Figure 4b: drift stream, running coverage (seed 0, alpha = 0.10, delay H) ----
    s0 = seeds[0]; D = DS[s0]
    import json
    sel0 = json.load(open(A.TAB / "analysis_meta.json"))["selected"][str(s0)]
    g_fig = float(sel0[1]) if str(sel0[0]) == "aci" and float(sel0[1]) > 0 else 0.005
    dP = np.concatenate([S[s0][x] for x in SHIFT_SCENARIOS], 0)
    dy = np.concatenate([D[x]["y"] for x in SHIFT_SCENARIOS], 0)
    qd = cf.split_conformal_qhat(S[s0]["calib"], D["calib"]["y"], 0.10)
    tau = np.arange(len(dy))
    _, cv_aci = A.online_class(dP, dy, tau, 0.10, qd, g_fig, A.DRIFT_W, A.DELAY, "aci")
    _, cv_dt = A.online_class(dP, dy, tau, 0.10, qd, 0.0, A.DRIFT_W, A.DELAY, "dtaci")
    cv_st = ((1.0 - dP) <= qd)[np.arange(len(dy)), dy]
    n = np.arange(1, len(dy) + 1)
    run = {"static": np.cumsum(cv_st) / n, f"ACI γ = {g_fig:g}": np.cumsum(cv_aci) / n, "DtACI": np.cumsum(cv_dt) / n}
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    for (k_, v_), c_ in zip(run.items(), (C_STATIC, C_ONLINE, C_DT)):
        ax.plot(n[500:], v_[500:], color=c_, lw=1.2, label=k_)
    ax.axhline(0.90, color="grey", ls="--", lw=1, label="target 0.90")
    lo_y = min(float(v_[500:].min()) for v_ in run.values()); hi_y = max(float(v_[500:].max()) for v_ in run.values())
    b = 0
    for x in SHIFT_SCENARIOS:
        L = len(D[x]["y"]); ax.axvline(b, color="0.8", lw=0.8); ax.text(b + L / 2, min(0.825, lo_y - 0.005), x, ha="center", fontsize=8); b += L
    ax.set_ylim(min(0.82, lo_y - 0.01), max(0.92, hi_y + 0.01)); ax.set_xlabel("decision index on the drift stream (labels revealed 5 decisions late)", fontsize=8)
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{int(v):,}"))
    ax.set_ylabel("running coverage"); ax.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 0.12), ncol=2)
    fig.tight_layout(); fig.savefig(FIG / "fig4b_drift_stream.png"); plt.close(fig)
    step = max(1, len(n) // 500)
    wcsv(FIG / "fig4b_drift_stream.csv", [{"index": int(n[i]), **{k_: float(v_[i]) for k_, v_ in run.items()}}
                                          for i in range(0, len(n), step)])

    # ---- Figure 5: handover KPIs under equal trigger tuning (source) ----
    ft = [r for r in rd("fair_equal_tuning_summary") if r["scenario"] == "source" and r["setting"].startswith("equal")]
    names = ["ACC-HD (online, delayed)", "Softmax predictor (single target)", "B2: DDQN (environment-trained)",
             "B3: Di-HO (raw RSRP)", "B0: 3GPP A3/CHO (measured RSRP)"]
    short = ["ACC-HD", "Softmax", "B2 DDQN", "B3 Di-HO", "B0 A3"]
    sel = [next(r for r in ft if r["method"] == nm) for nm in names]
    mets = [("rlf_per_ue", "RLF per UE"), ("mean_hit_ms", "HIT (ms)"), ("hof_rate", "HOF (%)")]
    fig, axs = plt.subplots(1, 3, figsize=(5.4, 3.0))
    f5 = []
    for j, (key, ttl) in enumerate(mets):
        v = [float(r[f"{key}_mean"]) * (100 if key == "hof_rate" else 1) for r in sel]
        lo = [float(r[f"{key}_ci_lo"]) * (100 if key == "hof_rate" else 1) if r.get(f"{key}_ci_lo") else np.nan for r in sel]
        hi = [float(r[f"{key}_ci_hi"]) * (100 if key == "hof_rate" else 1) if r.get(f"{key}_ci_hi") else np.nan for r in sel]
        err = np.array([[max(0, a - l) if l == l else 0 for a, l in zip(v, lo)], [max(0, h - a) if h == h else 0 for a, h in zip(v, hi)]])
        axs[j].bar(range(5), v, yerr=err, capsize=2, color=[C_ONLINE, "#CC79A7", "#009E73", "#E69F00", C_STATIC])  # one colour per method (Okabe-Ito)
        axs[j].set_xticks(range(5)); axs[j].set_xticklabels(short, rotation=40, ha="right", fontsize=8); axs[j].set_title(ttl, fontsize=9)
        for nm, a in zip(short, v):
            f5.append({"method": nm, "metric": key, "value": a})
    fig.tight_layout(); fig.savefig(FIG / "fig5_ho_kpis.png"); plt.close(fig)
    wcsv(FIG / "fig5_ho_kpis.csv", f5)

    # ---- Figure 6: selective prediction (risk-coverage) ----
    grid = np.linspace(0.05, 1.0, 20); acc = []
    for s in seeds:
        c_ = S[s]["source"].max(1); ok = (S[s]["source"].argmax(1) == Y[s])
        o = np.argsort(-c_); acc.append([ok[o[:max(1, int(round(f * len(o))))]].mean() for f in grid])
    acc = np.array(acc)
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.fill_between(grid, acc.min(0), acc.max(0), color=C_ONLINE, alpha=0.25, lw=0, label="min–max over seeds")
    ax.plot(grid, acc.mean(0), "o-", color=C_ONLINE, ms=3, label="mean")
    ax.legend(fontsize=8)
    ax.set_xlabel("fraction of decisions committed"); ax.set_ylabel("accuracy of committed decisions")
    fig.tight_layout(); fig.savefig(FIG / "fig6_selective.png"); plt.close(fig)
    wcsv(FIG / "fig6_selective.csv", [{"committed_fraction": float(f), "accuracy_mean": float(a), "accuracy_min": float(lo), "accuracy_max": float(hi)} for f, a, lo, hi in zip(grid, acc.mean(0), acc.min(0), acc.max(0))])

    # ---- per-UE coverage spread of the online sets (R2-1/2c) ----
    pu = []
    for s in seeds:
        D = DS[s]
        qM = A.static_q(S[s]["calib"], D["calib"]["y"], D["calib"]["cls"])
        (mode, g, w), _ = A.select_online(S[s]["val"], D["val"], qM)
        for scn in A.SCN:
            d = D[scn]; on, cov = A.online_sets(S[s][scn], d, qM, g, w, A.DELAY, mode)
            for u in np.unique(d["ue"]):
                mk = d["ue"] == u; k = int(d["cls"][mk][0])
                pu.append({"seed": s, "scenario": scn, "ue": int(u), "class": A.CNAMES[k],
                           "target": float(1 - A.ALPHAS[k]), "coverage": float(cov[mk].mean()), "n": int(mk.sum())})
    wcsv(A.TAB / "per_ue_coverage.csv", pu)
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
    _to_rgb()
