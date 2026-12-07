"""
revision_fairness.py  -  fairness controls added after the first analysis pass
==============================================================================
Reuses the data, dumps and procedures of revision_analysis.py (no training) and
writes four extra groups of tables to <REV_OUT>/tables/fair_*.csv:

1. Equal trigger tuning (every method, ACC-HD included).
   Each method's handover trigger (hysteresis on its own score scale, TTT in
   decision steps) is selected on the VALIDATION split by ONE common rule:
     * admissible = handovers per UE within +/-15 % of the reference budget
       (ACC-HD with the paper's default trigger on validation, mean over seeds);
     * among admissible points, minimum of J4 = mean of HOF rate, ping-pong
       rate, interruption time and RLF per UE, each min-max normalised over the
       pooled validation grid of ALL methods (same scale for every method);
     * if no point is admissible, the point closest to the budget is used and
       flagged.
   ACC-HD keeps its policy thresholds (tuned on validation with the default
   trigger); only hysteresis/TTT are re-selected, as for the baselines.

2. Test-budget-matched comparators (diagnostic).  On the source test split the
   random top-k mixture and the perplexity heuristic are matched to ACC-HD's
   TEST mean number of prepared cells, per seed. This uses test information
   and is reported only as a diagnostic of the validation-matched comparison.
   Plus the HOF-versus-prepared-cells curve (fixed top-k, mixture, heuristic)
   and ACC-HD's HOF difference to the fixed top-k curve interpolated at
   ACC-HD's own prepared count.

3. Oracle predictor.  Scores = one-hot of the true future target label, with
   the same replay, to show the ceiling of label prediction in this simulator.

Run:  REV_OUT=<dir> UA_PROFILE=full python experiments/revision_fairness.py
"""

import os, sys, json, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import experiments.revision_analysis as A
from models.policy import decide_actions, tune_thresholds, HOLD
from config.config import CFG
from simulator.scenarios import SHIFT_SCENARIOS

BAND = 0.15
H_PROB = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]
H_DB = [0, 1, 2, 3, 4, 5, 6, 8]
TTTS = [1, 2, 3, 4, 6, 8, 10]
if A.QUICK:
    H_PROB, H_DB, TTTS = H_PROB[:2], H_DB[:2], TTTS[:2]
J_KEYS = ("hof_rate", "ping_pong_rate", "mean_hit_ms", "rlf_per_ue")
RNG = np.random.default_rng(777)


def boot_metric(per_a, per_b, num, den, B=4000):
    """(seed, UE)-cluster bootstrap of ratio(a) - ratio(b), stratified by seed;
    ratio = sum(num)/sum(den) over seeds and resampled UEs. den=None -> per-UE mean.
    Within a seed a and b are replayed on the same UEs (paired); UE populations
    differ between seeds (data seed = model seed)."""
    def arr(per):
        return [np.array([[c[num], (c[den] if den else 1.0)] for c in sd], float) for sd in per]
    a, b = arr(per_a), arr(per_b)
    if [len(x) for x in a] != [len(x) for x in b]:
        raise ValueError("different UE sets")
    sizes = [len(x) for x in a]
    def rate(xs, idxs):
        t = sum(x[i].sum(0) for x, i in zip(xs, idxs)); return t[0] / max(1e-12, t[1])
    full = [np.arange(n) for n in sizes]
    base = rate(a, full) - rate(b, full)
    d = np.empty(B)
    for i in range(B):
        idx = [RNG.integers(0, n, n) for n in sizes]
        d[i] = rate(a, idx) - rate(b, idx)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = min(1.0, 2 * min((d >= 0).mean(), (d <= 0).mean()))
    return float(base), float(lo), float(hi), float(p)


def holm(ps):
    ps = np.asarray(ps, float); order = np.argsort(ps); m = len(ps)
    adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i])); adj[i] = run
    return adj


def main():
    t0 = time.time()
    S = A.load_seeds(); seeds = sorted(S)
    DS = {s: A.load_all(A.data_dir_of(s)) for s in seeds}      # data seed = model seed
    print(f"seeds {seeds}")

    # ------------------------------------------------ per-seed ACC-HD state ----
    st = {}
    for s in seeds:
        P = S[s]; D = DS[s]
        qM = A.static_q(P["calib"], D["calib"]["y"], D["calib"]["cls"])
        (mode, g, w), _ = A.select_online(P["val"], D["val"], qM)
        val_on, _ = A.online_sets(P["val"], D["val"], qM, g, w, A.DELAY, mode)
        thr = tune_thresholds(P["val"].max(1), val_on.sum(1), target_commit=CFG.train.target_commit)
        sets, gates = {}, {}
        for scn in A.SCN:
            on, _ = A.online_sets(P[scn], D[scn], qM, g, w, A.DELAY, mode)
            sets[scn] = on
            gates[scn] = decide_actions(P[scn].max(1), on.sum(1), **thr) != HOLD
        gates["val"] = decide_actions(P["val"].max(1), val_on.sum(1), **thr) != HOLD
        sets["val"] = val_on
        st[s] = dict(sets=sets, gates=gates, cfg=(mode, g, w))
        print(f"seed {s}: config {mode} {g} {w} ({(time.time()-t0)/60:.1f} min)")

    # ------------------------------------------------ 1. equal trigger tuning --
    def acc_kw(s, key):
        return dict(confident=st[s]["gates"][key], cand_sets=st[s]["sets"][key])
    methods = []      # (name, seed, score_fn(key), kw_fn(key), hyst grid); data = DS[seed]
    for s in seeds:
        methods.append(("ACC-HD (online, delayed)", s, lambda k, s=s: S[s][k],
                        lambda k, s=s: acc_kw(s, k), H_PROB))
        methods.append(("Softmax predictor (single target)", s, lambda k, s=s: S[s][k],
                        lambda k: {}, H_PROB))
    for s in seeds:
        D = DS[s]
        methods.append(("B0: 3GPP A3/CHO (measured RSRP)", s, lambda k, D=D: A.a3_scores(D[k]["rsrp_last"]),
                        lambda k: {}, H_DB))
        methods.append(("B3: Di-HO (raw RSRP)", s,
                        lambda k, D=D: A.diho_raw_probs(D[k]["rsrp_last"], D[k]["rsrp_first"], D[k]["serving_now"]),
                        lambda k: {}, H_PROB))
        f = A.REV / f"b2raw_seed{s}.npz"
        if f.exists():
            z = np.load(f)
            b2 = {"val": z["p_val"].astype(float), "source": z["p_test"].astype(float),
                  **{x: z[f"p_{x}"].astype(float) for x in SHIFT_SCENARIOS}}
            methods.append(("B2: DDQN (environment-trained)", s, lambda k, b2=b2: b2[k], lambda k: {}, H_PROB))

    # reference budget: ACC-HD with the default trigger on validation
    ref = float(np.mean([A.kp(DS[s]["val"], S[s]["val"], **acc_kw(s, "val"))[0]["ho_per_ue"] for s in seeds]))
    lo_b, hi_b = (1 - BAND) * ref, (1 + BAND) * ref
    print(f"reference budget {ref:.2f} HO/UE on validation; band [{lo_b:.2f}, {hi_b:.2f}]")

    grid = []
    for mi, (name, tag, sc, kw, hs) in enumerate(methods):
        sv = sc("val"); kv = kw("val")
        for h in hs:
            for t in TTTS:
                agg, _, _ = A.kp(DS[tag]["val"], sv, hyst=h, ttt=t, **kv)
                grid.append({"mi": mi, "method": name, "seed": tag, "hyst": h, "ttt": t,
                             **{k: agg[k] for k in J_KEYS + ("ho_per_ue", "mean_prepared")}})
        print(f"  grid {name} [{tag}] ({(time.time()-t0)/60:.1f} min)")
    J = np.zeros(len(grid))
    for k in J_KEYS:
        v = np.array([r[k] for r in grid], float)
        rng = v.max() - v.min()
        J += (v - v.min()) / rng if rng > 0 else 0.0
    for r, j in zip(grid, J / len(J_KEYS)):
        r["J4"] = float(j); r["admissible"] = bool(lo_b <= r["ho_per_ue"] <= hi_b)

    chosen, tune_rows, rows, per_src = {}, [], [], {}
    for mi, (name, tag, sc, kw, hs) in enumerate(methods):
        g_ = [r for r in grid if r["mi"] == mi]
        adm = [r for r in g_ if r["admissible"]]
        r_ = min(adm, key=lambda r: r["J4"]) if adm else min(g_, key=lambda r: abs(r["ho_per_ue"] - ref))
        chosen[mi] = r_
        tune_rows.append({"method": name, "seed": tag, "hyst": r_["hyst"], "ttt": r_["ttt"],
                          "val_ho_per_ue": r_["ho_per_ue"], "val_J4": r_["J4"],
                          "admissible_found": bool(adm), "n_admissible": len(adm)})
        for scn in A.SCN:
            agg, per, _ = A.kp(DS[tag][scn], sc(scn), hyst=r_["hyst"], ttt=r_["ttt"], **kw(scn))
            rows.append(A.kpi_row(agg, per, seed=tag, scenario=scn, method=name,
                                  setting="equal tuning (band, J4)", hyst=r_["hyst"], ttt=r_["ttt"]))
            if scn == "source":
                per_src.setdefault(name, []).append(per)
    # ACC-HD with the paper's default trigger, for reference
    for s in seeds:
        for scn in A.SCN:
            agg, per, _ = A.kp(DS[s][scn], S[s][scn], **acc_kw(s, scn))
            rows.append(A.kpi_row(agg, per, seed=s, scenario=scn, method="ACC-HD (online, delayed)",
                                  setting="default trigger (paper)", hyst=CFG.hexec.a3_hysteresis,
                                  ttt=CFG.hexec.ttt_steps))

    # statistics on the source split: ACC-HD (equal tuning) vs each tuned comparator
    n_seed = len(seeds)
    ref_name = "ACC-HD (online, delayed)"
    metrics = [("hof_rate", "hof", "ho"), ("rlf_per_ue", "rlf", None), ("mean_hit_ms", "hit_sum", "hit_events"),
               ("outage_time_frac", "outage_steps", "steps"), ("late_ho_frac", "late", "executed"),
               ("ho_per_ue", "ho", None)]
    stat_rows = []
    for name, pl in per_src.items():
        if name == ref_name:
            continue
        pb = pl                                           # one entry per seed (same order)
        if len(pb) != n_seed:
            continue
        for key, num, den in metrics:
            diff, lo, hi, p = boot_metric(per_src[ref_name], pb, num, den)
            stat_rows.append({"comparison": f"{ref_name} - {name}", "metric": key,
                              "diff_pooled": diff, "boot_ci_lo": lo, "boot_ci_hi": hi, "boot_p": p})
    for key, _, _ in metrics:
        idx = [i for i, r in enumerate(stat_rows) if r["metric"] == key]
        for i, a in zip(idx, holm([stat_rows[i]["boot_p"] for i in idx])):
            stat_rows[i]["boot_p_holm"] = float(a)

    # ------------------------------------------------ 2. test-matched + curve --
    tm_rows, curve_rows, per_tm = [], [], {}
    def ppl(PP):
        H = -(PP * np.log(np.clip(PP, 1e-12, 1))).sum(1); return np.exp(H)
    for s in seeds:
        d = DS[s]["source"]; K = d["sinr_raw"].shape[1]
        Ps = S[s]["source"]; gate = st[s]["gates"]["source"]; on = st[s]["sets"]["source"]
        order_ = np.argsort(-Ps, axis=1); ranks = np.argsort(order_, axis=1); pt = ppl(Ps)
        def run(sets):
            return A.kp(d, Ps, confident=gate, cand_sets=sets)
        def mixture(mk):
            kl = int(np.floor(mk)); fr = mk - kl
            rnd = np.random.default_rng(2000 + s).random(len(Ps)) < fr
            return np.where(rnd[:, None], ranks < kl + 1, ranks < max(1, kl))
        def heur(lam):
            kk = np.clip(np.round(lam * pt), 1, K).astype(int); return ranks < kk[:, None]
        a_acc, per_acc, _ = run(on)
        target = a_acc["mean_prepared"]
        # mixture: mean k matched by bisection on the achieved prepared count
        lo_, hi_ = 1.0, float(K)
        for _ in range(16):
            mid = 0.5 * (lo_ + hi_)
            if run(mixture(mid))[0]["mean_prepared"] < target: lo_ = mid
            else: hi_ = mid
        mk = 0.5 * (lo_ + hi_)
        lo_, hi_ = 0.05, 20.0
        for _ in range(16):
            mid = 0.5 * (lo_ + hi_)
            if run(heur(mid))[0]["mean_prepared"] < target: lo_ = mid
            else: hi_ = mid
        lam = 0.5 * (lo_ + hi_)
        for vn, sets, par in [("ACC-HD (online, delayed)", on, ""),
                              ("Random top-k mixture (test-matched)", mixture(mk), f"mean k={mk:.3f}"),
                              ("Heuristic risk list (test-matched)", heur(lam), f"lambda={lam:.3f}")]:
            agg, per, _ = run(sets)
            tm_rows.append(A.kpi_row(agg, per, seed=s, variant=vn, parameter=par))
            per_tm.setdefault(vn, []).append(per)
        # curve
        curve_rows.append({"seed": s, "family": "ACC-HD", "param": "", "mean_prepared": target,
                           "hof_rate": a_acc["hof_rate"]})
        fk = []
        for kk in range(1, 13):
            a_, _, _ = run(ranks < kk)
            curve_rows.append({"seed": s, "family": "fixed top-k", "param": kk,
                               "mean_prepared": a_["mean_prepared"], "hof_rate": a_["hof_rate"]})
            fk.append((a_["mean_prepared"], a_["hof_rate"]))
        for mk_ in np.arange(1.5, 10.0, 1.0):
            a_, _, _ = run(mixture(float(mk_)))
            curve_rows.append({"seed": s, "family": "random top-k mixture", "param": float(mk_),
                               "mean_prepared": a_["mean_prepared"], "hof_rate": a_["hof_rate"]})
        for lam_ in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0):
            a_, _, _ = run(heur(lam_))
            curve_rows.append({"seed": s, "family": "heuristic (perplexity)", "param": lam_,
                               "mean_prepared": a_["mean_prepared"], "hof_rate": a_["hof_rate"]})
        fk = np.array(sorted(fk))
        interp = float(np.interp(target, fk[:, 0], fk[:, 1]))
        curve_rows.append({"seed": s, "family": "fixed top-k interpolated at ACC-HD budget",
                           "param": "", "mean_prepared": target, "hof_rate": interp,
                           "acc_minus_interp": a_acc["hof_rate"] - interp})
        print(f"seed {s}: test-matched mixture k={mk:.2f}, heuristic lambda={lam:.2f} "
              f"({(time.time()-t0)/60:.1f} min)")
    tm_stats = []
    for vn in [v for v in per_tm if v != "ACC-HD (online, delayed)"]:
        diff, lo, hi, p = boot_metric(per_tm["ACC-HD (online, delayed)"], per_tm[vn], "hof", "ho")
        a = [r["hof_rate"] for r in tm_rows if r["variant"] == "ACC-HD (online, delayed)"]
        b = [r["hof_rate"] for r in tm_rows if r["variant"] == vn]
        tm_stats.append({"comparison": f"ACC-HD - {vn}", "metric": "hof_rate", "diff_pooled": diff,
                         "boot_ci_lo": lo, "boot_ci_hi": hi, "boot_p": p, "paired_t_p": A.paired_p(a, b)})
    for key in ("boot_p", "paired_t_p"):
        for r, a in zip(tm_stats, holm([r[key] if r[key] == r[key] else 1.0 for r in tm_stats])):
            r[f"{key}_holm"] = float(a)

    # ------------------------------------------------ 3. oracle predictor ------
    or_rows = []
    for s, scn in [(s, x) for s in seeds for x in A.SCN]:
        dd = DS[s][scn]; K_ = dd["sinr_raw"].shape[1]
        oh = np.eye(K_)[dd["y"]]
        cur = np.eye(K_)[dd["sinr_raw"].argmax(1)]
        for vn, sc, h, t in [("Oracle future label (default trigger)", oh, CFG.hexec.a3_hysteresis, CFG.hexec.ttt_steps),
                             ("Oracle future label (TTT 1)", oh, 0.05, 1),
                             ("Genie current best SINR (TTT 1)", cur, 0.05, 1)]:
            agg, per, _ = A.kp(dd, sc, hyst=h, ttt=t)
            or_rows.append(A.kpi_row(agg, per, seed=s, scenario=scn, method=vn, hyst=h, ttt=t))

    # ------------------------------------------------ write --------------------
    kmet = ["hof_rate", "ping_pong_rate", "rlf_per_ue", "mean_hit_ms", "ho_per_ue", "mean_prepared",
            "late_ho_frac", "outage_time_frac", "too_late_hof_frac", "msgs_per_ue_min"]
    A.save("fair_trigger_grid_val", [{k: v for k, v in r.items() if k != "mi"} for r in grid])
    A.save("fair_trigger_selected", tune_rows)
    A.save("fair_equal_tuning_rows", rows)
    A.save("fair_equal_tuning_summary", A.summarize(rows, ["scenario", "method", "setting"], kmet))
    A.save("fair_equal_tuning_stats", stat_rows)
    A.save("fair_test_matched_rows", tm_rows)
    A.save("fair_test_matched_summary", A.summarize(tm_rows, ["variant"], kmet))
    A.save("fair_test_matched_stats", tm_stats)
    A.save("fair_hof_vs_prepared_curve", curve_rows)
    A.save("fair_oracle", or_rows)
    A.save("fair_oracle_summary", A.summarize(or_rows, ["scenario", "method"], kmet))
    from metrics import ho_replay_detail as _hr
    json.dump({"late_fail": _hr.LATE_FAIL, "exec_delay": _hr.EXEC_DELAY, "reference_ho_per_ue_val": ref, "band": BAND, "J4_keys": J_KEYS,
               "h_prob": H_PROB, "h_db": H_DB, "ttt": TTTS, "seeds": seeds,
               "minutes": (time.time() - t0) / 60},
              open(A.TAB / "fair_meta.json", "w"), indent=2)
    print(f"done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
