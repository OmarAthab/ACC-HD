"""
phase0_pilot.py  -  go/no-go pilot (NO training): is there room for prediction?
==============================================================================
Compares the tuned 3GPP A3 rule with ORACLE predictors (that know the true future
label) under two simulator variants and two label definitions:

  simulator  current   : the paper's channel (i.i.d. per-step blockage), A3 sees
                         the true RSRP instantly.
             realistic : blockage as a two-state Markov process per link with the
                         SAME marginal blocked probability but mean duration
                         BLK_DUR steps; measured RSRP = true + N(0, MEAS_STD) dB,
                         L3-filtered F_n = (1-a) F_{n-1} + a M_n with a = 1/2^(k/4),
                         reported REPORT_DELAY steps late. A3 and the legacy serving
                         cell use the reported values; KPIs use the TRUE SINR.
  label      A3        : serving cell H steps ahead under the legacy A3-like rule
                         (the paper's label).
             sustain   : cell with the highest MINIMUM true SINR over the next H
                         steps (the cell that keeps the link alive).

Every trigger (A3 hysteresis/TTT, oracle TTT) is selected on validation UEs of the
source scenario by the same rule: minimum RLF per UE subject to handovers per UE
<= CAP (the budget band upper edge used in the fairness study). Test KPIs are
reported on held-out source UEs and on the three shifted scenarios.
Pilot assumptions (BLK_DUR, MEAS_STD, L3 k, REPORT_DELAY) are NOT taken from a
verified source yet; they are a sensitivity probe, not a final model.

Run: UA_PROFILE=full python experiments/phase0_pilot.py  -> $P0_OUT/*.csv
"""

import os, sys, csv, json, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.config import CFG
from simulator.network import build_cell_positions
from simulator.mobility import generate_ue_trajectory
from simulator.channel import compute_rsrp_sinr
from simulator.events import compute_serving_cells
from simulator.scenarios import SCENARIOS, SOURCE_SCENARIO, SHIFT_SCENARIOS
from metrics.ho_replay_detail import replay

OUT = Path(os.environ.get("P0_OUT", str(CFG.results_dir / "phase0")))
OUT.mkdir(parents=True, exist_ok=True)
BLK_DUR = float(os.environ.get("P0_BLK_DUR", "5"))      # steps (x 0.1 s)
MEAS_STD = float(os.environ.get("P0_MEAS_STD", "2.0"))   # dB
L3_K = int(os.environ.get("P0_L3_K", "4"))
REPORT_DELAY = int(os.environ.get("P0_REPORT_DELAY", "1"))
CAP = 62.65
H = CFG.task.horizon; W = CFG.task.window_len; S = CFG.task.window_stride
N_VAL, N_TEST = 18, 14


def sinr_from_rsrp(rsrp_dbm):
    ch = CFG.channel
    lin = 10.0 ** (rsrp_dbm / 10.0)
    noise = 10.0 ** (ch.noise_floor_dbm / 10.0)
    interf = ch.load_factor * (lin.sum(1, keepdims=True) - lin)
    return 10.0 * np.log10(np.maximum(lin / (interf + noise), 1e-12))


def markov_blockage(rng, T, K, p_marg):
    p_exit = 1.0 / BLK_DUR
    p_enter = p_marg * p_exit / max(1e-9, 1.0 - p_marg)
    b = np.zeros((T, K), bool)
    b[0] = rng.random(K) < p_marg
    u = rng.random((T, K))
    for t in range(1, T):
        b[t] = np.where(b[t - 1], u[t] >= p_exit, u[t] < p_enter)
    return b


def one_ue(rng, scen, cells, variant):
    pos, _, blk = generate_ue_trajectory(rng, scen)
    if variant == "current":
        rsrp, sinr = compute_rsrp_sinr(pos, cells, rng, blockage_mult=blk)
        obs = rsrp
    else:
        rsrp0, _ = compute_rsrp_sinr(pos, cells, rng, blockage_mult=0.0)
        T, K = rsrp0.shape
        b = markov_blockage(rng, T, K, CFG.channel.blockage_prob * blk)
        rsrp = rsrp0 - b * CFG.channel.blockage_extra_loss_db
        sinr = sinr_from_rsrp(rsrp)
        meas = rsrp + rng.normal(0.0, MEAS_STD, rsrp.shape)
        a = 1.0 / 2 ** (L3_K / 4.0)
        F = np.empty_like(meas); F[0] = meas[0]
        for t in range(1, T):
            F[t] = (1 - a) * F[t - 1] + a * meas[t]
        obs = np.vstack([np.repeat(F[:1], REPORT_DELAY, 0), F[:T - REPORT_DELAY]]) if REPORT_DELAY else F
    serving = compute_serving_cells(obs)
    T, K = sinr.shape
    ts = np.arange(W - 1, T - H, S)
    # future windows t+1..t+H (true SINR)
    fut = np.stack([sinr[ts + j] for j in range(1, H + 1)], 1)      # (n,H,K)
    return {"sinr_raw": sinr[ts], "serving_now": serving[ts], "obs": obs[ts],
            "y_a3": serving[ts + H], "y_sustain": fut.min(1).argmax(1)}


def build(variant, seed=2026):
    rng = np.random.default_rng(seed)
    cells = build_cell_positions()
    out = {}
    def gen(scen, n):
        ues = [one_ue(rng, scen, cells, variant) for _ in range(n)]
        d = {k: np.concatenate([u[k] for u in ues]) for k in ues[0]}
        d["ue"] = np.concatenate([np.full(len(u["y_a3"]), i) for i, u in enumerate(ues)])
        return d
    src = gen(SCENARIOS[SOURCE_SCENARIO], N_VAL + N_TEST)
    m = src["ue"] < N_VAL
    out["val"] = {k: v[m] for k, v in src.items()}
    out["source"] = {k: v[~m] for k, v in src.items()}
    for s in SHIFT_SCENARIOS:
        out[s] = gen(SCENARIOS[s], CFG.mobility.num_ues_shift)
    return out


def kpis(d, scores, h, t):
    a, _, _ = replay(d["sinr_raw"], d["serving_now"], d["ue"], scores, hyst=h, ttt=t)
    a["total_interruption_ms_per_ue"] = a["ho_per_ue"] * a["mean_hit_ms"] + \
        (a["rlf_per_ue"] * CFG.hexec.rlf_recovery_ms)
    return a


def main():
    t0 = time.time()
    rows, grid_rows, meta = [], [], {}
    for variant in ("current", "realistic"):
        D = build(variant)
        K = D["val"]["sinr_raw"].shape[1]
        meta[variant] = {k: int(len(v["ue"])) for k, v in D.items()}
        meta[variant]["label_agreement_val"] = float((D["val"]["y_a3"] == D["val"]["y_sustain"]).mean())
        print(f"{variant}: built ({(time.time()-t0)/60:.1f} min); "
              f"A3-label = sustain-label in {meta[variant]['label_agreement_val']:.3f} of val samples")
        methods = {
            "A3 (reported RSRP)": (lambda d: d["obs"], [0, 1, 2, 3, 4, 5, 6, 8, 10], [1, 2, 3, 4, 5, 6, 8]),
            "Oracle, A3 label": (lambda d: np.eye(K)[d["y_a3"]], [0.05], [1, 2, 3, 4, 6]),
            "Oracle, sustain label": (lambda d: np.eye(K)[d["y_sustain"]], [0.05], [1, 2, 3, 4, 6]),
        }
        for name, (sc, hs, ts) in methods.items():
            g = []
            for h in hs:
                for t in ts:
                    a = kpis(D["val"], sc(D["val"]), h, t)
                    g.append((h, t, a))
                    grid_rows.append({"variant": variant, "method": name, "hyst": h, "ttt": t,
                                      **{k: a[k] for k in ("rlf_per_ue", "ho_per_ue", "hof_rate", "mean_hit_ms",
                                                           "outage_time_frac", "total_interruption_ms_per_ue")}})
            ok = [x for x in g if x[2]["ho_per_ue"] <= CAP] or g
            h, t, _ = min(ok, key=lambda x: x[2]["rlf_per_ue"])
            for scn in ["source"] + SHIFT_SCENARIOS:
                a = kpis(D[scn], sc(D[scn]), h, t)
                rows.append({"variant": variant, "method": name, "scenario": scn, "hyst": h, "ttt": t,
                             **{k: a[k] for k in ("rlf_per_ue", "hof_rate", "ho_per_ue", "mean_hit_ms",
                                                  "ping_pong_rate", "outage_time_frac", "late_ho_frac",
                                                  "total_interruption_ms_per_ue")}})
            print(f"  {name}: selected h={h} ttt={t} ({(time.time()-t0)/60:.1f} min)")
    for name, rs in (("phase0_oracle_vs_a3", rows), ("phase0_grid_val", grid_rows)):
        with open(OUT / f"{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0])); w.writeheader()
            for r in rs:
                w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    meta.update({"BLK_DUR_steps": BLK_DUR, "MEAS_STD_dB": MEAS_STD, "L3_k": L3_K,
                 "REPORT_DELAY_steps": REPORT_DELAY, "CAP_ho_per_ue": CAP,
                 "minutes": (time.time() - t0) / 60})
    json.dump(meta, open(OUT / "phase0_meta.json", "w"), indent=2)
    print("done", OUT)


if __name__ == "__main__":
    main()
