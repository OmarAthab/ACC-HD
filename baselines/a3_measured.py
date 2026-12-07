"""
a3_measured.py  -  measurement-based baselines on RAW RSRP (dBm)
================================================================
B0 (3GPP A3/CHO).  The A3 event: a neighbour's RSRP exceeds the serving cell's
RSRP by a hysteresis offset (dB) for a time-to-trigger. Here the per-cell score
is the measured RSRP in dBm, so the replay's uniform trigger
(metrics/ho_execution.py: candidate = argmax score, margin over the serving
cell >= hysteresis, held for TTT decision steps) IS the A3 event with the
hysteresis expressed in dB. With CHO, the m strongest cells are prepared.

B3 (direction-aware mobility prediction, Di-HO).  Same rule as
baselines/b3_diho.py (score = last RSRP + beta * mean RSRP trend over the
window; declining "black" cells penalised; serving cell kept when it is not
declining), computed on raw RSRP in dB instead of per-UE z-scored RSRP.
The mean of successive differences over the window equals
(last - first) / (W - 1), so only the first and last raw samples are needed.

Earlier versions applied both rules to per-UE, per-cell z-scored RSRP, whose
argmax is the cell that is highest relative to its own history rather than
the physically strongest cell.
"""

import numpy as np

from config.config import CFG


def a3_scores(rsrp_last_dbm):
    """Per-cell score for the A3 rule: measured RSRP (dBm)."""
    return np.asarray(rsrp_last_dbm, dtype=np.float64)


def topm_by_rsrp(rsrp_last_dbm, m):
    """CHO candidate list: the m strongest cells by measured RSRP."""
    r = np.asarray(rsrp_last_dbm)
    m = max(1, int(m))
    idx = np.argsort(-r, axis=1)[:, :m]
    sets = np.zeros(r.shape, dtype=bool)
    np.put_along_axis(sets, idx, True, axis=1)
    return sets


def diho_raw_probs(rsrp_last_dbm, rsrp_first_dbm, serving_now, window_len=None,
                   beta=2.0, big=1e3):
    """Di-HO rule on raw RSRP; returns probability rows (softmax over scores)."""
    W = int(window_len or CFG.task.window_len)
    last = np.asarray(rsrp_last_dbm, dtype=np.float64)
    trend = (last - np.asarray(rsrp_first_dbm, dtype=np.float64)) / max(1, W - 1)
    serving = np.asarray(serving_now).astype(int)
    black = trend < 0.0
    score = last + beta * trend - big * black
    rows = np.arange(len(last))
    ok = trend[rows, serving] >= 0.0
    score[rows, serving] = np.where(ok, last[rows, serving] + beta * np.abs(trend[rows, serving]),
                                    score[rows, serving])
    score = score - score.max(axis=1, keepdims=True)
    ex = np.exp(score)
    return (ex / ex.sum(axis=1, keepdims=True)).astype(np.float32)
