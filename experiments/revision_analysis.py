"""
revision_analysis.py  -  every revision table from the per-seed dumps (NumPy only)
==================================================================================
Inputs : the dataset (data/...), raw RSRP side files (revision_raw_signals.py),
         results/revision/seed_<s>.npz and b2raw_seed0.npz (revision_dump.py).
Outputs: results/revision/tables/*.csv  (per-seed rows + mean/std summaries)

Protocol
--------
* Online conformal = per-service-class adaptive conformal inference (ACI) run as
  a network-side stream per class, decisions interleaved in time across UEs.
  A decision's label is revealed only after the prediction horizon
  (H / stride = 5 decision steps); the threshold is the empirical quantile
  (conservative "higher" interpolation) of the most recent revealed scores, and
  is initialised from the class's split-conformal threshold on the CALIBRATION
  split (never from test data).
* The ACI step size and window are selected on the VALIDATION split under the
  delayed feedback (criterion: smallest worst-class shortfall below 1-alpha,
  then smallest mean set size); the selected configuration is used on every
  test scenario. Policy thresholds are tuned on validation with the same sets.
* Measurement-based baselines act on RAW RSRP (baselines/a3_measured.py).
  Their trigger (hysteresis, TTT) is tuned on validation in two ways:
  (i) budget-matched: handovers per UE closest to ACC-HD's on validation;
  (ii) objective-tuned: minimum of the paper's Eq. (2) (equal-weight sum of
  min-max-normalised HOF, ping-pong and interruption time) over the grid.
* Statistics: mean, std and 95% t-interval over seeds; paired t-test across
  seeds; UE-cluster bootstrap (resampling test UEs) pooled over seeds.

Run:  UA_PROFILE=full python experiments/revision_analysis.py
"""

import os, sys, csv, json, math, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.config import CFG, SERVICE_CLASSES
from common.io_utils import load_arrays, ensure_dir
from models import conformal as cf
from models.policy import decide_actions, tune_thresholds, HOLD
from metrics.ho_execution import compute_ho_kpis
from metrics.ho_replay_detail import replay
from baselines.a3_measured import a3_scores, topm_by_rsrp, diho_raw_probs
from baselines import b0_3gpp
from simulator.scenarios import SOURCE_SCENARIO, SHIFT_SCENARIOS

REV = Path(os.environ.get("REV_OUT", str(CFG.results_dir / "revision")))
# Per-seed datasets (data seed = model seed): REV_DATA_ROOT/seed<s>/ built by
# experiments/revision_build_data.py. An optional REV_DATA_ROOT/seed<s>_zscore/ (features
# of the submitted version) is used only for the diagnosis of the previous B0.
DATA_ROOT = Path(os.environ.get("REV_DATA_ROOT", str(CFG.data_dir.parent / "data_seeds")))


def data_dir_of(seed, sub=""):
    return DATA_ROOT / f"seed{seed}{sub}"
TAB = Path(os.environ.get("REV_TAB", str(REV / "tables")))
ALPHAS = np.array([sc.alpha for sc in SERVICE_CLASSES])
CNAMES = [sc.name for sc in SERVICE_CLASSES]
DELAY = max(1, round(CFG.task.horizon / max(1, CFG.task.window_stride)))
SCN = ["source"] + list(SHIFT_SCENARIOS)
GAMMAS = [0.005, 0.01, 0.02]
WINDOWS = [200, 500, 1000]
MIN_HIST = 50
DRIFT_W = 1000          # window of the drift-stream study (= largest window of the selection grid)
QUICK = bool(os.environ.get("REV_QUICK"))       # code check: fewer grid points
RNG = np.random.default_rng(12345)

# CHO signalling model (per committed handover preparing m cells), following the
# conditional-handover flow of 3GPP TS 38.300: m x (HANDOVER REQUEST + ACK) on Xn;
# one RRCReconfiguration carrying the m CHO configurations; on execution
# RRCReconfigurationComplete, HANDOVER SUCCESS, SN STATUS TRANSFER,
# PATH SWITCH REQUEST/ACKNOWLEDGE and UE CONTEXT RELEASE; HANDOVER CANCEL to every
# prepared candidate that is not used (m-1 after success, m after failure).
MSG_PREP_PER_CELL = 2
MSG_CONFIG = 1
MSG_EXEC = 6
MSG_CANCEL_PER_CELL = 1


# ============================================================ data ===========
def _pos_in_ue(ue):
    pos = np.zeros(len(ue), dtype=np.int64)
    start = 0
    for i in range(1, len(ue) + 1):
        if i == len(ue) or ue[i] != ue[i - 1]:
            pos[start:i] = np.arange(i - start); start = i
    return pos


def load_split(scn, split, data_dir=None):
    data_dir = data_dir or CFG.data_dir
    d = load_arrays(data_dir / scn / f"{split}.npz")
    out = {k: d[k] for k in ("y", "cls", "ue", "sinr_raw", "serving_now")}
    rf = data_dir / scn / f"{split}_raw.npz"
    if rf.exists():
        r = load_arrays(rf)
        out["rsrp_last"] = r["rsrp_last"]; out["rsrp_first"] = r["rsrp_first"]
    out["tau"] = _pos_in_ue(out["ue"])
    zf = Path(str(data_dir) + "_zscore") / scn / f"{split}.npz"
    if zf.exists():                                                 # previous (z-scored) B0
        dz = load_arrays(zf)
        out["b0z"] = b0_3gpp.predict(dz["X"], int(dz["num_cells"][0]))
    out["ue_cls"] = {int(u): int(out["cls"][out["ue"] == u][0]) for u in np.unique(out["ue"])}
    return out


def load_all(data_dir=None):
    D = {"val": load_split(SOURCE_SCENARIO, "val", data_dir),
         "calib": load_split(SOURCE_SCENARIO, "calib", data_dir),
         "source": load_split(SOURCE_SCENARIO, "test", data_dir)}
    for s in SHIFT_SCENARIOS:
        D[s] = load_split(s, "test", data_dir)
    return D


def load_seeds(folder=None, shifts=True):
    folder = folder or REV
    S = {}
    for f in sorted(folder.glob("seed_*.npz")):
        if f.stem.endswith("_int8"):
            continue
        s = int(f.stem.split("_")[1]); z = np.load(f)
        S[s] = {"val": z["p_val"].astype(np.float64), "calib": z["p_calib"].astype(np.float64),
                "source": z["p_test"].astype(np.float64), "T": float(z["T"][0])}
        if shifts:
            for scn in SHIFT_SCENARIOS:
                S[s][scn] = z[f"p_{scn}"].astype(np.float64)
    return S


# ============================================================ conformal ======
def static_q(pc, yc, cc, pooled=False):
    if pooled:
        return np.array([cf.split_conformal_qhat(pc, yc, a) for a in ALPHAS])
    return np.array([cf.split_conformal_qhat(pc[cc == k], yc[cc == k], a)
                     for k, a in enumerate(ALPHAS)])


def static_sets(P, cls, q):
    return (1.0 - P) <= q[cls][:, None]


# DtACI (Gibbs & Candes, "Conformal inference for online prediction with arbitrary
# distribution shifts", JMLR 25, 2024, Algorithm 1 and Section 4): k ACI experts with
# step sizes DTACI_GAMMAS; exponential weights on the pinball loss
# l(beta, theta) = alpha (beta - theta) - min(0, beta - theta), mixed with the uniform
# distribution (sigma); the level used at each decision is that of ONE expert sampled
# with probability proportional to its weight; sigma = 1/(2 I), eta as the paper's fixed
# heuristic, I = 500. Expert starting points (not given in the paper) = nominal alpha.
# With delayed feedback, each expert and the weights are updated when the label of a
# past decision is revealed, using that decision's beta and per-expert coverage.
DTACI_GAMMAS = np.array([0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128])
DTACI_I = 500


def _qlev(h, lev):
    if lev <= 0:
        return np.inf
    return float(np.quantile(h, min(1.0, 1.0 - lev), method="higher")) if lev < 1 else -np.inf


def online_class(P, y, tau, alpha, q0, gamma, window, delay, mode="aci", seed=0):
    """Online conformal for ONE class stream. Decisions are processed in order of
    `tau` (ties = same decision instant, share one threshold). A decision's label
    is revealed max(1, delay) instants later. mode: "aci" (Gibbs & Candes 2021) or
    "dtaci" (Gibbs & Candes 2024). Returns (sets, covered) in input order."""
    n = len(y)
    order = np.argsort(tau, kind="stable")
    Pt = P[order]; yt = y[order]; tt = tau[order]
    s_all = 1.0 - Pt
    s_true = s_all[np.arange(n), yt]
    sets = np.zeros_like(Pt, dtype=bool); cov = np.zeros(n, dtype=bool)
    lag = max(1, int(delay))
    a = float(alpha)
    k = len(DTACI_GAMMAS)
    a_k = np.full(k, float(alpha)); w = np.ones(k) / k
    sigma = 1.0 / (2 * DTACI_I)
    eta = np.sqrt(3.0 / DTACI_I) * np.sqrt((np.log(k * DTACI_I) + 2) / (((1 - alpha) * alpha) ** 2))
    rng = np.random.default_rng(seed)
    exp_cov = np.zeros((n, k), dtype=bool) if mode == "dtaci" else None
    beta = np.zeros(n) if mode == "dtaci" else None
    q = float(q0); qk = np.full(k, float(q0)); hist = []
    rev = 0
    bounds = np.flatnonzero(np.diff(tt)) + 1
    starts = np.concatenate([[0], bounds]); ends = np.concatenate([bounds, [n]])
    for st, en in zip(starts, ends):
        now = tt[st]
        changed = False
        while rev < st and tt[rev] + lag <= now:
            if mode == "aci":
                e = 0.0 if cov[rev] else 1.0
                a = min(1.0, max(0.0, a + gamma * (alpha - e)))
            else:
                b = beta[rev]
                loss = alpha * (b - a_k) - np.minimum(0.0, b - a_k)
                wb = w * np.exp(-eta * loss); Wb = wb.sum()
                w = (1 - sigma) * wb + Wb * sigma / k
                w = w / w.sum()
                e_k = (~exp_cov[rev]).astype(float)
                a_k = a_k + DTACI_GAMMAS * (alpha - e_k)
            hist.append(s_true[rev]); rev += 1; changed = True
        if changed and len(hist) >= MIN_HIST:
            h = np.asarray(hist[-window:])
            if mode == "aci":
                q = _qlev(h, a)
            else:
                lv = np.clip(1.0 - a_k, 0.0, 1.0)
                qk = np.quantile(h, lv, method="higher")
                qk = np.where(a_k <= 0, np.inf, np.where(a_k >= 1, -np.inf, qk))
            if len(hist) > 4 * window:
                hist = hist[-window:]
        if mode == "aci":
            blk = s_all[st:en] <= q
        else:
            m = en - st
            st_true = s_true[st:en]
            exp_cov[st:en] = st_true[:, None] <= qk[None, :]
            if len(hist) >= MIN_HIST:
                h = np.asarray(hist[-window:])
                beta[st:en] = (h[None, :] >= st_true[:, None]).mean(1)
            else:
                beta[st:en] = np.where(st_true <= q0, 1.0, 0.0)
            pick = rng.choice(k, size=m, p=w)
            blk = s_all[st:en] <= qk[pick][:, None]
        sets[st:en] = blk
        cov[st:en] = blk[np.arange(en - st), yt[st:en]]
    out_sets = np.zeros_like(sets); out_cov = np.zeros_like(cov)
    out_sets[order] = sets; out_cov[order] = cov
    return out_sets, out_cov


def online_sets(P, d, q0, gamma, window, delay, mode="aci", order="time"):
    sets = np.zeros_like(P, dtype=bool); cov = np.zeros(len(P), dtype=bool)
    for k, a in enumerate(ALPHAS):
        m = np.flatnonzero(d["cls"] == k)
        if len(m) == 0:
            continue
        tau = d["tau"][m] if order == "time" else np.arange(len(m))
        s, c = online_class(P[m], d["y"][m], tau, a, q0[k], gamma, window, delay, mode)
        sets[m] = s; cov[m] = c
    return sets, cov


def class_cov(sets, d):
    covered = sets[np.arange(len(d["y"])), d["y"]]
    rows = []
    for k, a in enumerate(ALPHAS):
        m = d["cls"] == k
        ues = np.unique(d["ue"][m])
        ue_cov = np.array([covered[m & (d["ue"] == u)].mean() for u in ues])
        rows.append({"class": CNAMES[k], "alpha": a, "target": 1 - a,
                     "coverage": float(covered[m].mean()), "set_size": float(sets[m].sum(1).mean()),
                     "n": int(m.sum()), "n_ue": int(len(ues)),
                     "ue_cov_min": float(ue_cov.min()) if len(ue_cov) else float("nan"),
                     "ue_frac_below_target": float((ue_cov < 1 - a).mean()) if len(ue_cov) else float("nan")})
    return rows


def select_online(Pval, dval, q0):
    """Choose (mode, gamma, window) on validation under the delayed feedback."""
    cands = [("aci", g, w) for g in GAMMAS for w in WINDOWS] + [("dtaci", None, w) for w in WINDOWS]
    if QUICK:
        cands = [("aci", 0.01, 200), ("dtaci", None, 200)]
    best = None; table = []
    for mode, g, w in cands:
        sets, _ = online_sets(Pval, dval, q0, g or 0.0, w, DELAY, mode)
        rows = class_cov(sets, dval)
        short = max(max(0.0, r["target"] - r["coverage"]) for r in rows)
        size = float(np.mean([r["set_size"] for r in rows]))
        table.append({"mode": mode, "gamma": g if g else "auto", "window": w,
                      "worst_shortfall": short, "mean_set_size": size,
                      **{f"cov_{r['class']}": r["coverage"] for r in rows}})
        key = (round(short, 3), size)
        if best is None or key < best[0]:
            best = (key, (mode, g or 0.0, w))
    return best[1], table


def acc_metrics(P, y):
    """Top-1/top-k accuracy, macro-F1, ECE/ACE and the selective-prediction curve."""
    from metrics.uq_metrics import ece, adaptive_ece, macro_f1
    order = np.argsort(-P, axis=1)
    r = {"top1": float((order[:, 0] == y).mean())}
    for k in (2, 3, 5):
        r[f"top{k}"] = float((order[:, :k] == y[:, None]).any(1).mean())
    r["macro_f1"] = float(macro_f1(P, y)); r["ece"] = float(ece(P, y)); r["ace"] = float(adaptive_ece(P, y))
    conf = P.max(1); corr = (order[:, 0] == y).astype(float)
    o = np.argsort(-conf); cum = np.cumsum(corr[o]) / np.arange(1, len(y) + 1)
    for f in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
        r[f"selective_acc_at_{int(f*100)}"] = float(cum[max(1, int(f * len(y))) - 1])
    return r


# ============================================================ replay =========
def kp(d, scores, mask=None, **kw):
    """Detailed replay on all samples (mask=None) or on a UE subset."""
    if mask is None:
        return replay(d["sinr_raw"], d["serving_now"], d["ue"], scores, **kw)
    sub = lambda a: None if a is None else a[mask]
    kw2 = {k: (sub(v) if isinstance(v, np.ndarray) else v) for k, v in kw.items()}
    return replay(d["sinr_raw"][mask], d["serving_now"][mask], d["ue"][mask], scores[mask], **kw2)


def signalling(per):
    """Messages and prepared-cell reservations per UE-minute from per-UE counts."""
    ho = sum(c["ho"] for c in per); prep = sum(c["prep"] for c in per)
    exe = sum(c["executed"] for c in per); fail = sum(c["hof"] for c in per)
    sec = sum(c["steps"] for c in per) * CFG.task.window_stride * CFG.mobility.time_step_s
    cancel = (prep - exe) * MSG_CANCEL_PER_CELL
    msgs = prep * MSG_PREP_PER_CELL + ho * MSG_CONFIG + exe * MSG_EXEC + cancel
    mins = max(1e-9, sec / 60.0)
    return {"msgs_per_ue_min": msgs / mins, "prep_msgs_per_ue_min": prep * MSG_PREP_PER_CELL / mins,
            "prepared_cells_per_ue_min": prep / mins, "cancelled_per_ue_min": (prep - exe) / mins,
            "ho_per_ue_min": ho / mins, "msgs_per_ho": msgs / max(1, ho), "_fail": fail}


def kpi_row(agg, per, **tags):
    r = dict(tags)
    r.update({k: agg[k] for k in ("hof_rate", "ping_pong_rate", "rlf_per_ue", "mean_hit_ms",
                                   "ho_per_ue", "mean_prepared", "mean_servable_prepared",
                                   "executed_per_ue", "late_ho_frac", "src_outage_at_ho_frac",
                                   "outage_time_frac", "too_late_hof_frac")})
    r.update({k: v for k, v in signalling(per).items() if not k.startswith("_")})
    return r


def objective_j(rows):
    """Eq. (2): equal-weight sum of min-max-normalised HOF, ping-pong, HIT."""
    J = np.zeros(len(rows))
    for key in ("hof_rate", "ping_pong_rate", "mean_hit_ms"):
        v = np.array([r[key] for r in rows], dtype=float)
        rng = v.max() - v.min()
        J += (v - v.min()) / rng if rng > 0 else 0.0
    return J / 3.0


# ============================================================ statistics =====
def tci(vals):
    v = np.asarray([x for x in vals if x == x], dtype=float)
    if len(v) < 2:
        return (float(v.mean()) if len(v) else float("nan"), float("nan"), float("nan"), float("nan"))
    try:
        from scipy import stats
        t = stats.t.ppf(0.975, len(v) - 1)
    except Exception:
        t = 2.776 if len(v) == 5 else 1.96
    m = v.mean(); s = v.std(ddof=1)
    return float(m), float(s), float(m - t * s / math.sqrt(len(v))), float(m + t * s / math.sqrt(len(v)))


def paired_p(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if len(a) < 2:
        return float("nan")
    try:
        from scipy import stats
        return float(stats.ttest_rel(a, b).pvalue)
    except Exception:
        return float("nan")


def strat_resample(sizes):
    """One bootstrap draw of (seed, UE) clusters: within every seed (stratum) its own
    UEs are resampled with replacement. Seeds have independent UE populations (data
    seed = model seed), so UEs are not matched across seeds."""
    return [RNG.integers(0, n, n) for n in sizes]


def cluster_boot(per_a, per_b, B=4000):
    """(seed, UE)-cluster bootstrap of HOF(a) - HOF(b), stratified by seed. per_x: list
    over seeds of per-UE dicts; within a seed a and b are replayed on the same UEs in
    the same order (paired). Returns diff, 95% CI, two-sided p."""
    ua = [np.array([[c["hof"], c["ho"]] for c in seed], float) for seed in per_a]
    ub = [np.array([[c["hof"], c["ho"]] for c in seed], float) for seed in per_b]
    assert [len(x) for x in ua] == [len(x) for x in ub], "paired replay expected"
    sizes = [len(x) for x in ua]
    def rate(xs, idxs):
        s = sum(x[i].sum(0) for x, i in zip(xs, idxs)); return s[0] / max(1.0, s[1])
    full = [np.arange(n) for n in sizes]
    base = rate(ua, full) - rate(ub, full)
    diffs = np.empty(B)
    for b in range(B):
        idx = strat_resample(sizes)
        diffs[b] = rate(ua, idx) - rate(ub, idx)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = 2 * min((diffs >= 0).mean(), (diffs <= 0).mean())
    return float(base), float(lo), float(hi), float(min(1.0, p))


def quant_check(P, D, cfg, tag):
    """Communication KPIs of one model (FP32 or INT8) with the SAME procedure:
    calibration thresholds, the given online configuration, thresholds tuned on
    validation. Used to accept/reject INT8 quantisation (deployment criterion)."""
    mode, g, w = cfg
    qM = static_q(P["calib"], D["calib"]["y"], D["calib"]["cls"])
    val_on, _ = online_sets(P["val"], D["val"], qM, g, w, DELAY, mode)
    thr = tune_thresholds(P["val"].max(1), val_on.sum(1), target_commit=CFG.train.target_commit)
    rows = []
    for scn in SCN:
        d = D[scn]; Ps = P[scn]
        on, _ = online_sets(Ps, d, qM, g, w, DELAY, mode)
        act = decide_actions(Ps.max(1), on.sum(1), **thr)
        agg, per, _ = kp(d, Ps, confident=act != HOLD, cand_sets=on, y_true=d["y"])
        r = kpi_row(agg, per, model=tag, scenario=scn)
        r["top1"] = float((Ps.argmax(1) == d["y"]).mean())
        for c in class_cov(on, d):
            r[f"cov_{c['class']}"] = c["coverage"]; r[f"size_{c['class']}"] = c["set_size"]
        rows.append(r)
    return rows


# ============================================================ io =============
def save(name, rows):
    ensure_dir(TAB)
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(TAB / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"  -> {TAB / (name + '.csv')}  ({len(rows)} rows)")


def summarize(rows, keys, metrics):
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = []
    for g, rs in groups.items():
        o = dict(zip(keys, g)); o["n_seeds"] = len(rs)
        for m in metrics:
            mean, sd, lo, hi = tci([r[m] for r in rs if m in r])
            o[f"{m}_mean"] = mean; o[f"{m}_std"] = sd; o[f"{m}_ci_lo"] = lo; o[f"{m}_ci_hi"] = hi
        out.append(o)
    return out


# ============================================================ main ===========
def main_study():
    t0 = time.time()
    S = load_seeds(); seeds = sorted(S)
    if not S:
        print(f"no seed_*.npz in {REV}: main study skipped"); return
    DS = {s: load_all(data_dir_of(s)) for s in seeds}          # data seed = model seed
    D = DS[seeds[0]]
    print(f"seeds {seeds}; delay = {DELAY} decision steps; data {DATA_ROOT}; output {TAB}")

    # sanity: instrumented replay == compute_ho_kpis
    P0 = S[seeds[0]]["source"]
    ref = compute_ho_kpis(D["source"]["sinr_raw"], D["source"]["serving_now"], D["source"]["ue"], P0)
    mine, _, _ = replay(D["source"]["sinr_raw"], D["source"]["serving_now"], D["source"]["ue"], P0,
                        late_fail=False)
    for k in ref:
        a, b = ref[k], mine[k]
        if not (a == b or (a != a and b != b) or abs(a - b) < 1e-9):
            raise SystemExit(f"replay mismatch on {k}: {a} vs {b}")
    print("instrumented replay verified identical to compute_ho_kpis")

    cov_rows, sel_rows, kpi_rows, cls_kpi_rows, match_rows, cap_rows = [], [], [], [], [], []
    acc_rows = []
    cov_ue_store = {}
    drift_rows, thr_rows, ps_rows = [], [], []
    per_store = {}                       # (variant) -> list over seeds of per-UE dicts (source)
    accval = {}

    for s in seeds:
        P = S[s]; D = DS[s]
        qM = static_q(P["calib"], D["calib"]["y"], D["calib"]["cls"])            # per-class (paper)
        qP = static_q(P["calib"], D["calib"]["y"], D["calib"]["cls"], pooled=True)
        (mode, g, w), tab = select_online(P["val"], D["val"], qM)
        for r in tab:
            sel_rows.append({"seed": s, **r, "selected": (r["mode"], r["gamma"] if r["gamma"] != "auto" else 0.0,
                                                          r["window"]) == (mode, g, w)})
        print(f"seed {s}: selected online config mode={mode} gamma={g} window={w}")

        # thresholds on validation for the online sets and for the static sets
        val_on, _ = online_sets(P["val"], D["val"], qM, g, w, DELAY, mode)
        thr_on = tune_thresholds(P["val"].max(1), val_on.sum(1), target_commit=CFG.train.target_commit)
        val_st = static_sets(P["val"], D["val"]["cls"], qM)
        thr_st = tune_thresholds(P["val"].max(1), val_st.sum(1), target_commit=CFG.train.target_commit)
        act_v = decide_actions(P["val"].max(1), val_on.sum(1), **thr_on)
        a_v, _, _ = kp(D["val"], P["val"], confident=act_v != HOLD, cand_sets=val_on, y_true=D["val"]["y"])
        accval[s] = {"ho_per_ue": a_v["ho_per_ue"], "mean_prepared": a_v["mean_prepared"],
                     "thr_on": thr_on, "cfg": (mode, g, w), "val_on": val_on}

        for scn in SCN:
            d = D[scn]; Ps = P[scn]
            acc_rows.append({"seed": s, "scenario": scn, **acc_metrics(Ps, d["y"])})
            variants = {
                "static per-class (paper)": static_sets(Ps, d["cls"], qM),
                "static pooled calibration": static_sets(Ps, d["cls"], qP),
                "ACI previous config (gamma 0.02, w 200, no delay, calibration-initialised)":
                    online_sets(Ps, d, qM, 0.02, 200, 0, "aci", order="ue")[0],
                "online, selected, delayed": online_sets(Ps, d, qM, g, w, DELAY, mode)[0],
                "ACI gamma 0.01, w 200, delayed": online_sets(Ps, d, qM, 0.01, 200, DELAY, "aci")[0],
                # control: no level adaptation, only the sliding-window recalibration
                "ACI gamma 0 (window recalibration only), selected window, delayed":
                    online_sets(Ps, d, qM, 0.0, w, DELAY, "aci")[0],
                "DtACI, w 200, delayed": online_sets(Ps, d, qM, 0.0, 200, DELAY, "dtaci")[0],
            }
            for vn, st in variants.items():
                covered = st[np.arange(len(d["y"])), d["y"]]
                for k in range(len(ALPHAS)):
                    m = d["cls"] == k
                    ue_c = [(int(covered[m & (d["ue"] == u)].sum()), int((m & (d["ue"] == u)).sum()))
                            for u in np.unique(d["ue"][m])]
                    cov_ue_store.setdefault((scn, vn, CNAMES[k]), []).append(ue_c)
                for r in class_cov(st, d):
                    cov_rows.append({"seed": s, "scenario": scn, "method": vn, **r})
                allc = st[np.arange(len(d["y"])), d["y"]].mean()
                cov_rows.append({"seed": s, "scenario": scn, "method": vn, "class": "ALL (pooled)",
                                 "coverage": float(allc), "set_size": float(st.sum(1).mean()),
                                 "n": len(d["y"])})
            on = variants["online, selected, delayed"]; stc = variants["static per-class (paper)"]
            act_on = decide_actions(Ps.max(1), on.sum(1), **thr_on)
            act_st = decide_actions(Ps.max(1), stc.sum(1), **thr_st)
            methods = {
                "ACC-HD (online, delayed)": dict(scores=Ps, confident=act_on != HOLD, cand_sets=on, y_true=d["y"]),
                "ACC-HD (static sets, previous)": dict(scores=Ps, confident=act_st != HOLD, cand_sets=stc, y_true=d["y"]),
                "Softmax predictor (single target)": dict(scores=Ps),
            }
            for mn, kw in methods.items():
                sc = kw.pop("scores")
                agg, per, _ = kp(d, sc, **kw)
                kpi_rows.append(kpi_row(agg, per, seed=s, scenario=scn, method=mn))
                if scn == "source":
                    per_store.setdefault(mn, []).append(per)
                for k in range(len(ALPHAS)):
                    mask = d["cls"] == k
                    agg_c, per_c, _ = kp(d, sc, mask=mask, **kw)
                    cls_kpi_rows.append(kpi_row(agg_c, per_c, seed=s, scenario=scn, method=mn,
                                                **{"class": CNAMES[k]}))
                kw["scores"] = sc
            if scn == "source":
                _, _, prs = kp(d, Ps, confident=act_on != HOLD, cand_sets=on, y_true=d["y"])
                prs = np.array(prs).reshape(-1, 2)
                for m_ in sorted(set(prs[:, 0])):
                    sel = prs[:, 0] == m_
                    ps_rows.append({"seed": s, "prepared": int(m_), "n_handovers": int(sel.sum()),
                                    "mean_servable": float(prs[sel, 1].mean()),
                                    "frac_none_servable": float((prs[sel, 1] == 0).mean())})

                # ---------- matched-control ablation (R1-7) on source test ----------
                gate = act_on != HOLD
                K = Ps.shape[1]
                order_ = np.argsort(-Ps, axis=1)
                def topk(kk):
                    st_ = np.zeros_like(Ps, dtype=bool)
                    np.put_along_axis(st_, order_[:, :kk], True, axis=1); return st_
                # budget for matching: ACC-HD mean prepared on VALIDATION
                target_prep = accval[s]["mean_prepared"]
                Pv = P["val"]; ov = np.argsort(-Pv, axis=1)
                def topk_v(kk):
                    st_ = np.zeros_like(Pv, dtype=bool)
                    np.put_along_axis(st_, ov[:, :kk], True, axis=1); return st_
                gate_v = act_v != HOLD
                # randomised top-k mixture with mean k = target (fixed per decision via RNG)
                kl = int(np.floor(target_prep)); frac = target_prep - kl
                rnd = np.random.default_rng(1000 + s).random(len(Ps)) < frac
                mix = np.where(rnd[:, None], topk(kl + 1), topk(max(1, kl)))
                # perplexity-scaled heuristic list, lambda matched on validation
                def ppl(PP):
                    H = -(PP * np.log(np.clip(PP, 1e-12, 1))).sum(1); return np.exp(H)
                pv, pt = ppl(Pv), ppl(Ps)
                def heur(PP, oo, pp, lam):
                    kk = np.clip(np.round(lam * pp), 1, K).astype(int)
                    st_ = np.zeros_like(PP, dtype=bool)
                    ranks = np.argsort(oo, axis=1)       # rank of each cell
                    return ranks < kk[:, None]
                lo_, hi_ = 0.1, 20.0
                for _ in range(14 if not QUICK else 4):
                    mid = 0.5 * (lo_ + hi_)
                    a_h, _, _ = kp(D["val"], Pv, confident=gate_v, cand_sets=heur(Pv, ov, pv, mid),
                                   y_true=D["val"]["y"])
                    if a_h["mean_prepared"] < target_prep:
                        lo_ = mid
                    else:
                        hi_ = mid
                lam = 0.5 * (lo_ + hi_)
                variants_m = {"ACC-HD (online, delayed)": on,
                              "Confidence-only (1 target)": None,
                              f"Random top-k mixture (mean k={target_prep:.2f}, matched)": mix,
                              f"Heuristic risk list (perplexity, lambda={lam:.2f}, matched)": heur(Ps, order_, pt, lam)}
                for kk in (2, 3, 4, 5, 6, 8):
                    variants_m[f"Fixed top-{kk}"] = topk(kk)
                for vn, st_ in variants_m.items():
                    agg, per, _ = kp(d, Ps, confident=gate, cand_sets=st_, y_true=d["y"])
                    match_rows.append(kpi_row(agg, per, seed=s, variant=vn.split(" (")[0] if vn.startswith(("Random", "Heuristic")) else vn,
                                              detail=vn))
                    per_store.setdefault("M:" + match_rows[-1]["variant"], []).append(per)
                # ---------- hard cap on the conformal candidate list (R2-5/6) ----------
                ranks = np.argsort(order_, axis=1)
                for cap in (1, 2, 3, 4, 6, 8, K):
                    capped = on & (ranks < cap)
                    agg, per, _ = kp(d, Ps, confident=gate, cand_sets=capped, y_true=d["y"])
                    cap_rows.append(kpi_row(agg, per, seed=s, cap=cap if cap < K else "none"))
                # ---------- threshold sensitivity around the tuned point ----------
                th = thr_on
                grid_h = [th["theta_high"] - 0.05, th["theta_high"], th["theta_high"] + 0.05]
                grid_l = [th["theta_low"] - 0.05, th["theta_low"], th["theta_low"] + 0.03]
                grid_k = [max(th["ho_max_set"] + 1, th["kappa"] - 2), th["kappa"], th["kappa"] + 2]
                if QUICK:
                    grid_h, grid_l, grid_k = grid_h[1:2], grid_l[1:2], grid_k[1:2]
                for a1 in grid_h:
                    for a2 in grid_l:
                        for a3 in grid_k:
                            ac = decide_actions(Ps.max(1), on.sum(1), theta_high=a1, theta_low=a2,
                                                ho_max_set=th["ho_max_set"], kappa=a3)
                            agg, per, _ = kp(d, Ps, confident=ac != HOLD, cand_sets=on, y_true=d["y"])
                            thr_rows.append({"seed": s, "theta_high": a1, "theta_low": a2, "kappa": a3,
                                             "eta": th["ho_max_set"], "hof_rate": agg["hof_rate"],
                                             "ping_pong_rate": agg["ping_pong_rate"],
                                             "ho_per_ue": agg["ho_per_ue"]})

        # ---------- drift stream (previous Table 8), deployed model ----------
        drift_P = np.concatenate([P[x] for x in SHIFT_SCENARIOS], 0)
        drift_y = np.concatenate([D[x]["y"] for x in SHIFT_SCENARIOS], 0)
        qd = cf.split_conformal_qhat(P["calib"], D["calib"]["y"], 0.10)
        tau = np.arange(len(drift_y))
        for gg in ([0.0, 0.005, 0.01, 0.02, 0.05, 0.10] if not QUICK else [0.0, 0.01]):
            for dl in (0, DELAY):
                st_, cv_ = online_class(drift_P, drift_y, tau, 0.10, qd, gg, DRIFT_W, dl, "aci")
                drift_rows.append({"seed": s, "method": "ACI", "gamma": gg, "delay": dl,
                                   "coverage": float(cv_.mean()), "set_size": float(st_.sum(1).mean())})
        for dl in (0, DELAY):
            st_, cv_ = online_class(drift_P, drift_y, tau, 0.10, qd, 0.0, DRIFT_W, dl, "dtaci")
            drift_rows.append({"seed": s, "method": "DtACI", "gamma": "auto", "delay": dl,
                               "coverage": float(cv_.mean()), "set_size": float(st_.sum(1).mean())})
        stat = static_sets(drift_P, np.zeros(len(drift_y), int), np.array([qd]))
        drift_rows.append({"seed": s, "method": "static", "gamma": "", "delay": "",
                           "coverage": float(stat[np.arange(len(drift_y)), drift_y].mean()),
                           "set_size": float(stat.sum(1).mean())})
        print(f"seed {s} done ({(time.time()-t0)/60:.1f} min)")

    # ---------- measurement-based and RL baselines, per data seed ----------
    # Every seed has its own UE population, so the rule baselines are tuned (on that
    # seed's validation split) and evaluated per seed; budget matching uses that seed's
    # ACC-HD validation operating point.
    print("baselines ...")
    acc_ho_val = float(np.mean([accval[s]["ho_per_ue"] for s in seeds]))
    acc_prep_val = float(np.mean([accval[s]["mean_prepared"] for s in seeds]))
    base_rows, grid_rows, diag_rows = [], [], []
    HS_B0, TS_ALL = [0, 1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6, 8]
    HS_P = [0.05, 0.2, 0.4, 0.6, 0.8]
    for s in seeds:
        D = DS[s]
        rules = [
            ("B0: 3GPP A3/CHO (measured RSRP)", lambda d, key: a3_scores(d["rsrp_last"]), HS_B0, TS_ALL),
            ("B3: Di-HO (raw RSRP)",
             lambda d, key: diho_raw_probs(d["rsrp_last"], d["rsrp_first"], d["serving_now"]), HS_P, TS_ALL),
        ]
        f = REV / f"b2raw_seed{s}.npz"
        if f.exists():
            z = np.load(f)
            b2 = {"val": z["p_val"].astype(float), "source": z["p_test"].astype(float),
                  **{x: z[f"p_{x}"].astype(float) for x in SHIFT_SCENARIOS}}
            rules.append(("B2: DDQN (environment-trained)", lambda d, key, b2=b2: b2[key], HS_P, TS_ALL))
        if QUICK:
            rules = [(n, f_, h[:2], t[:2]) for n, f_, h, t in rules]
        for name, sc, hs, ts in rules:
            sv = sc(D["val"], "val")
            grid = []
            for h in hs:
                for t in ts:
                    agg, per, _ = kp(D["val"], sv, hyst=h, ttt=t)
                    grid.append({"method": name, "seed": s, "hyst": h, "ttt": t, **{k: agg[k] for k in
                                 ("hof_rate", "ping_pong_rate", "rlf_per_ue", "mean_hit_ms", "ho_per_ue")}})
            J = objective_j(grid)
            for r, j in zip(grid, J):
                r["J_eq2"] = float(j)
            grid_rows += grid
            bud = min(grid, key=lambda r: abs(r["ho_per_ue"] - accval[s]["ho_per_ue"]))
            obj = grid[int(np.argmin(J))]
            settings = {"budget-matched": bud, "objective-tuned (Eq. 2)": obj}
            for scn in SCN:
                d = D[scn]; scs = sc(d, scn)
                for tag, r in settings.items():
                    agg, per, _ = kp(d, scs, hyst=r["hyst"], ttt=r["ttt"])
                    base_rows.append(kpi_row(agg, per, seed=s, scenario=scn,
                                             method=name, setting=tag, hyst=r["hyst"], ttt=r["ttt"]))
                    if scn == "source":
                        per_store.setdefault(f"B:{name} [{tag}]", []).append(per)
                    for k in range(len(ALPHAS)):
                        mask = d["cls"] == k
                        agg_c, per_c, _ = kp(d, scs, mask=mask, hyst=r["hyst"], ttt=r["ttt"])
                        cls_kpi_rows.append(kpi_row(agg_c, per_c, seed=s,
                                                    scenario=scn, method=f"{name} [{tag}]", **{"class": CNAMES[k]}))
                if name.startswith("B0"):
                    m_ = int(round(accval[s]["mean_prepared"]))
                    for m2 in sorted({2, 3, m_}):
                        agg, per, _ = kp(d, scs, hyst=bud["hyst"], ttt=bud["ttt"],
                                         cand_sets=topm_by_rsrp(d["rsrp_last"], m2))
                        base_rows.append(kpi_row(agg, per, seed=s, scenario=scn, method=name,
                                                 setting=f"budget-matched + CHO top-{m2} by RSRP",
                                                 hyst=bud["hyst"], ttt=bud["ttt"]))
        # previous (z-scored) B0 and diagnosis of why it failed (if z-score features exist)
        for scn in SCN:
            d = D[scn]
            if "b0z" not in d:
                continue
            agg, per, _ = kp(d, d["b0z"])
            base_rows.append(kpi_row(agg, per, seed=s, scenario=scn, method="B0 previous version (z-scored RSRP)",
                                     setting="original", hyst=CFG.hexec.a3_hysteresis, ttt=CFG.hexec.ttt_steps))
            zt = d["b0z"].argmax(1); strongest = d["rsrp_last"].argmax(1)
            gap = d["rsrp_last"][np.arange(len(zt)), strongest] - d["rsrp_last"][np.arange(len(zt)), zt]
            sinr_t = d["sinr_raw"][np.arange(len(zt)), zt]
            diag_rows.append({"seed": s, "scenario": scn,
                              "z_argmax_is_strongest_frac": float((zt == strongest).mean()),
                              "rsrp_gap_db_median_when_different": float(np.median(gap[zt != strongest])) if (zt != strongest).any() else 0.0,
                              "z_target_sinr_below_qout_frac": float((sinr_t < CFG.hexec.q_out_sinr_db).mean()),
                              "strongest_sinr_below_qout_frac": float((d["sinr_raw"].max(1) < CFG.hexec.q_out_sinr_db).mean())})

    # ---------- INT8 quantisation check (deployment criterion, step 3) ----------
    q_rows = []
    for sq in seeds:
        fq = REV / f"seed_{sq}_int8.npz"
        if not fq.exists():
            continue
        z = np.load(fq)
        Pq = {"val": z["p_val"].astype(np.float64), "calib": z["p_calib"].astype(np.float64),
              "source": z["p_test"].astype(np.float64)}
        for x in SHIFT_SCENARIOS:
            Pq[x] = z[f"p_{x}"].astype(np.float64)
        for r in quant_check(S[sq], DS[sq], accval[sq]["cfg"], "FP32") + \
                quant_check(Pq, DS[sq], accval[sq]["cfg"], "INT8 (dynamic PTQ)"):
            q_rows.append({"seed": sq, **r})

    # ---------- statistics for the matched-control ablation ----------
    stat_rows = []
    ref_name = "ACC-HD (online, delayed)"
    names = sorted({r["variant"] for r in match_rows})
    for vn in names:
        if vn == ref_name:
            continue
        a = [r["hof_rate"] for r in match_rows if r["variant"] == ref_name]
        b = [r["hof_rate"] for r in match_rows if r["variant"] == vn]
        ba = [r["mean_prepared"] for r in match_rows if r["variant"] == vn]
        diff, lo, hi, p = cluster_boot(per_store["M:" + ref_name], per_store["M:" + vn])
        dm, dsd, dlo, dhi = tci(np.array(a) - np.array(b))
        stat_rows.append({"comparison": f"{ref_name} - {vn}", "comparator_mean_prepared": float(np.mean(ba)),
                          "hof_diff_seed_mean": dm, "hof_diff_seed_ci_lo": dlo, "hof_diff_seed_ci_hi": dhi,
                          "paired_t_p": paired_p(a, b),
                          "hof_diff_pooled": diff, "boot_ci_lo": lo, "boot_ci_hi": hi, "boot_p": p})

    # ---------- UE-cluster bootstrap CIs for coverage (M-3) + UE counts ----------
    cov_boot_rows = []
    for (scn, vn, cname), per_seed in cov_ue_store.items():
        arrs = [np.array(x, dtype=float).reshape(-1, 2) for x in per_seed]   # per seed: (ues, 2)
        sizes = [len(x) for x in arrs]
        point = sum(x[:, 0].sum() for x in arrs) / max(1.0, sum(x[:, 1].sum() for x in arrs))
        bs = np.empty(2000)
        for b in range(2000):
            idx = strat_resample(sizes)
            num = sum(x[i, 0].sum() for x, i in zip(arrs, idx))
            den = sum(x[i, 1].sum() for x, i in zip(arrs, idx))
            bs[b] = num / max(1.0, den)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        tgt = 1 - ALPHAS[CNAMES.index(cname)]
        cov_boot_rows.append({"scenario": scn, "method": vn, "class": cname, "target": tgt,
                              "coverage_pooled": float(point), "boot_ci_lo": float(lo),
                              "boot_ci_hi": float(hi), "n_test_ue_total": int(sum(sizes)),
                              "n_test_ue_per_seed_min": int(min(sizes)), "n_seeds": len(sizes),
                              "target_inside_ci": bool(lo <= tgt <= hi)})
    ue_rows = []
    for s in seeds:
        D = DS[s]
        for name, d in [("calibration", D["calib"]), ("validation", D["val"])] + [(f"test: {x}", D[x]) for x in SCN]:
            for k, cname in enumerate(CNAMES):
                m = d["cls"] == k
                ue_rows.append({"seed": s, "split": name, "class": cname, "n_ue": int(len(np.unique(d["ue"][m]))),
                                "n_windows": int(m.sum())})

    if stat_rows:
        def holm(ps):
            ps = np.asarray(ps, float); order = np.argsort(ps); m = len(ps)
            adj = np.empty(m); run = 0.0
            for rank, i in enumerate(order):
                run = max(run, min(1.0, (m - rank) * ps[i])); adj[i] = run
            return adj
        for key in ("boot_p", "paired_t_p"):
            vals = [r[key] if r[key] == r[key] else 1.0 for r in stat_rows]
            for r, a in zip(stat_rows, holm(vals)):
                r[f"{key}_holm"] = float(a)

    # ---------- write ----------
    print("writing tables ...")
    save("coverage_per_class_rows", cov_rows)
    save("coverage_per_class_ue_bootstrap", cov_boot_rows)
    save("ue_counts_per_class", ue_rows)
    save("ue_counts_per_class_summary", summarize(ue_rows, ["split", "class"], ["n_ue", "n_windows"]))
    save("coverage_per_class_summary", summarize(cov_rows, ["scenario", "method", "class"],
                                                 ["coverage", "set_size", "ue_cov_min", "ue_frac_below_target"]))
    save("online_config_selection_val", sel_rows)
    save("kpi_rows", kpi_rows)
    kmet = ["hof_rate", "ping_pong_rate", "rlf_per_ue", "mean_hit_ms", "ho_per_ue", "mean_prepared",
            "mean_servable_prepared", "late_ho_frac", "src_outage_at_ho_frac", "outage_time_frac", "too_late_hof_frac",
            "msgs_per_ue_min", "prepared_cells_per_ue_min", "msgs_per_ho"]
    save("kpi_summary", summarize(kpi_rows, ["scenario", "method"], kmet))
    save("kpi_per_class_rows", cls_kpi_rows)
    save("kpi_per_class_summary", summarize(cls_kpi_rows, ["scenario", "method", "class"], kmet))
    save("baselines_rows", base_rows)
    save("baseline_tuning_grid_val", grid_rows)
    save("baseline_diagnosis_zscore", diag_rows)
    save("quantization_check", q_rows)
    qm = ["hof_rate", "rlf_per_ue", "mean_hit_ms", "ho_per_ue", "top1"] + \
         [f"cov_{c}" for c in CNAMES] + [f"size_{c}" for c in CNAMES]
    save("quantization_summary", summarize(q_rows, ["model", "scenario"], qm))
    save("accuracy_topk_risk_rows", acc_rows)
    save("accuracy_topk_risk_summary", summarize(acc_rows, ["scenario"],
         [k for k in acc_rows[0] if k not in ("seed", "scenario")] if acc_rows else []))
    save("matched_rows", match_rows)
    save("matched_summary", summarize(match_rows, ["variant"], kmet))
    save("matched_stats", stat_rows)
    save("cap_rows", cap_rows)
    save("cap_summary", summarize(cap_rows, ["cap"], kmet))
    save("prepared_servable_rows", ps_rows)
    save("threshold_sensitivity_rows", thr_rows)
    save("drift_stream_rows", drift_rows)
    save("drift_stream_summary", summarize(drift_rows, ["method", "gamma", "delay"], ["coverage", "set_size"]))
    from metrics import ho_replay_detail as _hr
    meta = {"seeds": seeds, "delay": DELAY, "late_fail": _hr.LATE_FAIL, "exec_delay": _hr.EXEC_DELAY, "acc_ho_per_ue_val": acc_ho_val,
            "acc_mean_prepared_val": acc_prep_val,
            "selected": {str(s): accval[s]["cfg"] for s in seeds},
            "thresholds": {str(s): accval[s]["thr_on"] for s in seeds},
            "signalling_model": {"prep_per_cell": MSG_PREP_PER_CELL, "config": MSG_CONFIG,
                                 "exec": MSG_EXEC, "cancel_per_cell": MSG_CANCEL_PER_CELL},
            "quick": QUICK, "minutes": (time.time() - t0) / 60}
    json.dump(meta, open(TAB / "analysis_meta.json", "w"), indent=2, default=str)
    print(f"done in {(time.time()-t0)/60:.1f} min")


def sub_study(folder, data_dir_fn, tag):
    """Backbone-generality and load-sensitivity studies on the source test split, with
    the same online conformal + policy procedure. data_dir_fn(seed) -> data folder."""
    S = load_seeds(folder, shifts=False)
    if not S:
        return []
    rows = []
    for s, P in sorted(S.items()):
        dd = data_dir_fn(s)
        D = {"val": load_split(SOURCE_SCENARIO, "val", dd),
             "calib": load_split(SOURCE_SCENARIO, "calib", dd),
             "source": load_split(SOURCE_SCENARIO, "test", dd)}
        qM = static_q(P["calib"], D["calib"]["y"], D["calib"]["cls"])
        (mode, g, w), _ = select_online(P["val"], D["val"], qM)
        val_on, _ = online_sets(P["val"], D["val"], qM, g, w, DELAY, mode)
        thr = tune_thresholds(P["val"].max(1), val_on.sum(1), target_commit=CFG.train.target_commit)
        d = D["source"]; Ps = P["source"]
        on, _ = online_sets(Ps, d, qM, g, w, DELAY, mode)
        act = decide_actions(Ps.max(1), on.sum(1), **thr)
        agg, per, _ = kp(d, Ps, confident=act != HOLD, cand_sets=on, y_true=d["y"])
        r = kpi_row(agg, per, study=tag, seed=s, method="ACC-HD (online, delayed)")
        r.update(acc_metrics(Ps, d["y"])); r["T"] = P["T"]; r["guard_fired"] = int(abs(P["T"] - 1) > 1e-6)
        r["online_cfg"] = f"{mode}/{g}/{w}"
        for c in class_cov(on, d):
            r[f"cov_{c['class']}"] = c["coverage"]; r[f"size_{c['class']}"] = c["set_size"]
        serv = d["sinr_raw"][np.arange(len(d["y"])), d["serving_now"]]
        r["sinr_serv_median_db"] = float(np.median(serv))
        r["serv_outage_pct"] = float((serv < CFG.hexec.q_out_sinr_db).mean() * 100)
        rows.append(r)
        agg, per, _ = kp(d, Ps)
        r2 = kpi_row(agg, per, study=tag, seed=s, method="Softmax predictor (single target)")
        rows.append(r2)
    return rows


def main():
    if os.environ.get("REV_SUB_ONLY") != "1":      # REV_SUB_ONLY=1: Table 5/11 sub-studies only
        main_study()
    sub = []
    for folder in sorted(REV.glob("backbone_*")) + sorted(REV.glob("load_*")):
        tag = folder.name
        # backbones: the per-seed source data; load study: DATA_ROOT/<load_tag>/seed<s>/
        fn = (lambda s, t=tag: DATA_ROOT / t / f"seed{s}") if tag.startswith("load_") else data_dir_of
        print(f"sub-study {tag} ...")
        sub += sub_study(folder, fn, tag)
    if sub:
        save("substudies_rows", sub)
        mets = [k for k in sub[0] if k not in ("study", "seed", "method", "online_cfg")]
        save("substudies_summary", summarize(sub, ["study", "method"], mets))


if __name__ == "__main__":
    main()
