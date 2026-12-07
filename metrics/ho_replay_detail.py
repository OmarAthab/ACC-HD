"""
ho_replay_detail.py  -  instrumented copy of metrics/ho_execution.compute_ho_kpis
================================================================================
Identical execution model and identical aggregate KPIs (checked by
experiments/revision_analysis.py against compute_ho_kpis), plus the counts the
revision needs:
  * per-UE counts (handovers, failures, ping-pongs, RLFs, prepared cells,
    handover interruption) for UE-cluster bootstrap confidence intervals,
  * per committed handover: number of prepared cells and how many of them
    became servable within the arrival window (CHO execution detail),
  * successful executions and cancelled preparations (signalling model),
  * two KPIs that discriminate reactive from predictive schemes, which the
    handover-failure rate cannot do (a reactive rule hands over to a cell that
    is servable now, so its HOF is ~0 by construction):
      late_ho_frac        executed handovers whose source SINR was already below
                          the proactive margin (legacy-interruption band),
      src_outage_at_ho_frac  ... whose source SINR was already below Q_out,
      outage_time_frac    share of decision steps with serving SINR below Q_out.
"""

import os
import numpy as np

from config.config import CFG
from metrics.ho_execution import causal_landing

# Too-late handover failure (revision, applied identically to every method).
# 3GPP terminology: a handover is "too late" when the link to
# the source cell breaks before the handover is completed. With LATE_FAIL on, a
# triggered handover fails if the source SINR is below Q_out at the trigger step
# or at any of the next EXEC_DELAY decision steps (command delivery / execution
# time). EXEC_DELAY = 0 is the parameter-free rule; 1 and 2 are a sensitivity
# analysis. Off by default (= the paper's original execution model).
LATE_FAIL = os.environ.get("REV_LATE_FAIL", "0") == "1"
EXEC_DELAY = int(os.environ.get("REV_EXEC_DELAY", "0"))


def replay(sinr_raw, serving_now, ue, scores, confident=None, cand_sets=None,
           y_true=None, step_seconds=None, hyst=None, ttt=None, late_fail=None, exec_delay=None):
    hx = CFG.hexec
    late_fail = LATE_FAIL if late_fail is None else bool(late_fail)
    exec_delay = EXEC_DELAY if exec_delay is None else int(exec_delay)
    ttt = int(hx.ttt_steps if ttt is None else ttt)
    hyst = float(hx.a3_hysteresis if hyst is None else hyst)
    w_arr = int(getattr(hx, "arrival_window_steps", 5))
    if step_seconds is None:
        step_seconds = CFG.task.window_stride * CFG.mobility.time_step_s

    sinr_raw = np.asarray(sinr_raw, dtype=float)
    serving_now = np.asarray(serving_now).astype(int)
    ue = np.asarray(ue).astype(int)
    scores = np.asarray(scores, dtype=float)
    K = scores.shape[1]
    confident = np.ones(len(ue), bool) if confident is None else np.asarray(confident).astype(bool)
    if cand_sets is not None:
        cand_sets = np.asarray(cand_sets).astype(bool)
    if y_true is not None:
        y_true = np.asarray(y_true).astype(int)
    cand_all = scores.argmax(axis=1)

    per = []
    tos_all = []
    prep_servable = []          # (prepared, servable) per committed handover
    for u in np.unique(ue):
        idx = np.where(ue == u)[0]
        if len(idx) == 0:
            continue
        c = dict(ue=int(u), steps=len(idx), ho=0, hof=0, pp=0, rlf=0, reest=0, prep=0, ret5=0, ret10=0,
                 hit_sum=0.0, hit_events=0, rec_sum=0.0, executed=0, servable_prep=0,
                 late=0, src_outage_at_ho=0, outage_steps=0, too_late=0)
        cur = int(serving_now[idx[0]]); prev = cur
        pending_tgt = -1; pending_cnt = 0; steps_since_ho = 0; below = 0
        for p, i in enumerate(idx):
            s_src = float(sinr_raw[i, cur]) if cur < K else -100.0
            if s_src < hx.q_out_sinr_db:
                c["outage_steps"] += 1
                below += 1
                if below >= hx.t310_steps:
                    c["rlf"] += 1
                    best = int(np.argmax(sinr_raw[i]))
                    if best != cur:
                        prev, cur = cur, best
                        c["reest"] += 1
                    c["rec_sum"] += hx.rlf_recovery_ms
                    below = 0; steps_since_ho = 0; pending_tgt = -1; pending_cnt = 0
                    continue
            else:
                below = 0
            cand = int(cand_all[i])
            margin = float(scores[i, cand] - (scores[i, cur] if cur < K else -1e9))
            want = (cand != cur) and (margin >= hyst)
            if want and cand == pending_tgt:
                pending_cnt += 1
            elif want:
                pending_tgt = cand; pending_cnt = 1
            else:
                pending_tgt = -1; pending_cnt = 0
            trigger = (want and (pending_cnt >= ttt) and bool(confident[i])
                       and not (cand == prev and steps_since_ho <= hx.tcrit_steps))
            if trigger:
                tgt = cand
                c["ho"] += 1
                fut = idx[p:min(len(idx), p + 1 + w_arr)]
                if cand_sets is not None and cand_sets[i].any():
                    prepared = list(np.where(cand_sets[i])[0])
                    if tgt not in prepared:
                        prepared.append(tgt)
                else:
                    prepared = [tgt]
                c["prep"] += len(prepared)
                servable = [cc for cc in prepared
                            if cc < K and bool(np.any(sinr_raw[fut, cc] >= hx.q_out_sinr_db))]
                c["servable_prep"] += len(servable)
                prep_servable.append((len(prepared), len(servable)))
                too_late = False
                if late_fail and cur < K:
                    win = idx[p:min(len(idx), p + 1 + exec_delay)]
                    too_late = bool(np.any(sinr_raw[win, cur] < hx.q_out_sinr_db))
                if too_late:
                    c["too_late"] += 1
                if servable and not too_late:
                    elig = [cc for cc in servable
                            if not (cc == prev and steps_since_ho <= hx.tcrit_steps)] or servable
                    # causal execution (y_true is not used): see ho_execution.causal_landing
                    land = causal_landing(sinr_raw, fut, elig, hx.q_out_sinr_db)
                    c["hit_sum"] += (hx.hit_ltm_ms if s_src >= hx.proactive_margin_db
                                     else hx.hit_legacy_ms)
                    c["hit_events"] += 1
                    c["executed"] += 1
                    if s_src < hx.proactive_margin_db:      # executed after the source degraded
                        c["late"] += 1
                    if s_src < hx.q_out_sinr_db:            # source already out of sync
                        c["src_outage_at_ho"] += 1
                    if land == prev and steps_since_ho <= hx.tcrit_steps:
                        c["pp"] += 1
                    if land == prev and steps_since_ho * step_seconds <= 5.0:    # return within 5 s
                        c["ret5"] += 1
                    if land == prev and steps_since_ho * step_seconds <= 10.0:   # return within 10 s
                        c["ret10"] += 1
                    tos_all.append(steps_since_ho)
                    prev, cur = cur, land
                    steps_since_ho = 0; below = 0
                else:
                    c["hof"] += 1
                    c["hit_sum"] += hx.hit_failed_ms
                    c["hit_events"] += 1
                    steps_since_ho += 1
                pending_tgt = -1; pending_cnt = 0
            else:
                steps_since_ho += 1
        per.append(c)

    n_ue = max(1, len(per))
    tot = {k: sum(c[k] for c in per) for k in
           ("ho", "hof", "pp", "rlf", "reest", "prep", "hit_sum", "hit_events", "rec_sum",
            "executed", "servable_prep", "steps", "late", "src_outage_at_ho", "outage_steps",
            "too_late", "ret5", "ret10")}
    tho = max(1, tot["ho"])
    agg = {
        "hof_rate": tot["hof"] / tho,
        "ping_pong_rate": tot["pp"] / tho,
        "rlf_per_ue": tot["rlf"] / n_ue,
        "reestab_per_ue": tot["reest"] / n_ue,
        "mean_hit_ms": tot["hit_sum"] / max(1, tot["hit_events"]),
        "mean_recovery_ms": (tot["rec_sum"] / tot["rlf"]) if tot["rlf"] else 0.0,
        "mean_tos_s": (float(np.mean(tos_all)) * step_seconds) if tos_all else float("nan"),
        "ho_per_ue": tot["ho"] / n_ue,
        "mean_prepared": tot["prep"] / tho,
        # extra (revision)
        "mean_servable_prepared": tot["servable_prep"] / tho,
        "executed_per_ue": tot["executed"] / n_ue,
        "ue_seconds": tot["steps"] * step_seconds,
        # discriminating KPIs (HOF alone is ~0 by construction for reactive rules)
        "late_ho_frac": tot["late"] / max(1, tot["executed"]),
        "src_outage_at_ho_frac": tot["src_outage_at_ho"] / max(1, tot["executed"]),
        "outage_time_frac": tot["outage_steps"] / max(1, tot["steps"]),
        "too_late_hof_frac": tot["too_late"] / tho,
        # returns to the previous cell (a ping-pong window wider than T_crit; reporting only)
        "return5s_frac": tot["ret5"] / max(1, tot["executed"]),
        "return10s_frac": tot["ret10"] / max(1, tot["executed"]),
    }
    return agg, per, prep_servable
