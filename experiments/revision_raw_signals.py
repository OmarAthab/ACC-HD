"""
revision_raw_signals.py  -  raw (un-normalised) per-cell RSRP for the baselines
===============================================================================
The learned models consume causally z-scored features (per UE, per cell). A
measurement-based handover rule must instead compare ABSOLUTE signal levels:
the 3GPP A3 event fires when a neighbour's RSRP exceeds the serving cell's RSRP
by a hysteresis offset (in dB) for a time-to-trigger. This script re-runs the
dataset generation with the identical random stream (same seed, same calls,
same order) and stores, for every window, the RAW RSRP (dBm) of every cell at
the decision step and at the first step of the window. These are used by
  * the A3/CHO rule on measured RSRP (baselines/a3_measured.py),
  * the direction-aware rule on raw RSRP trends (baselines/a3_measured.py),
  * the DDQN reward on raw RSRP differences (experiments/revision_dump.py).

The existing dataset files are not modified; the script verifies that the
regenerated labels and SINR are bit-identical to them before writing.

Run (after run_simulator.py, same profile):
    UA_PROFILE=full python experiments/revision_raw_signals.py
Output: data/<scenario>/<split>_raw.npz  with rsrp_last, rsrp_first (float32, dBm)
"""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.config import CFG
from common.seeding import set_all_seeds
from common.io_utils import load_arrays, save_arrays
from simulator import dataset as ds
from simulator.scenarios import SCENARIOS, SOURCE_SCENARIO, SHIFT_SCENARIOS
from simulator.network import build_cell_positions

_orig_windows = ds._windows_from_ue


def _windows_with_raw(rsrp, sinr, serving, targets, window_len, stride):
    """Same windows as dataset._windows_from_ue, plus raw RSRP at the window's
    last and first step (same start indices, same label filter)."""
    out = _orig_windows(rsrp, sinr, serving, targets, window_len, stride)
    if out is None:
        return None
    last, first = [], []
    num_steps = rsrp.shape[0]
    for start in range(0, num_steps - window_len, max(1, stride)):
        now = start + window_len - 1
        if targets[now] < 0:
            continue
        last.append(rsrp[now]); first.append(rsrp[start])
    out["rsrp_last"] = np.asarray(last, np.float32)
    out["rsrp_first"] = np.asarray(first, np.float32)
    assert len(out["rsrp_last"]) == len(out["y"])
    return out


def _concat_raw(ues, idxs):
    y = np.concatenate([ues[i]["y"] for i in idxs], 0)
    sinr = np.concatenate([ues[i]["sinr_raw"] for i in idxs], 0)
    last = np.concatenate([ues[i]["rsrp_last"] for i in idxs], 0)
    first = np.concatenate([ues[i]["rsrp_first"] for i in idxs], 0)
    return y, sinr, last, first


def _check_and_save(scn, split, y, sinr, last, first):
    ref = load_arrays(CFG.data_dir / scn / f"{split}.npz")
    if len(ref["y"]) != len(y) or not np.array_equal(ref["y"], y) \
            or not np.array_equal(ref["sinr_raw"], sinr):
        raise SystemExit(f"{scn}/{split}: regenerated data differ from the saved dataset "
                         f"(different profile/seed?). Run run_simulator.py with the same profile first.")
    save_arrays(CFG.data_dir / scn / f"{split}_raw.npz", rsrp_last=last, rsrp_first=first)
    print(f"  {scn}/{split}: {len(y)} windows verified identical; raw RSRP saved")


def main():
    ds._windows_from_ue = _windows_with_raw          # same RNG use, extra outputs only
    set_all_seeds(CFG.seed)
    # --- identical sequence of RNG calls to simulator.dataset.build_all() ---
    rng = np.random.default_rng(CFG.seed)
    cell_positions = build_cell_positions()
    task = CFG.task
    src = ds._gen_scenario_ues(SCENARIOS[SOURCE_SCENARIO], CFG.mobility.num_ues,
                               cell_positions, rng, SOURCE_SCENARIO)
    n = len(src)
    order = rng.permutation(n)
    n_tr = int(task.train_ue_frac * n); n_va = int(task.val_ue_frac * n)
    n_ca = int(task.calib_ue_frac * n)
    splits = {"train": order[:n_tr], "val": order[n_tr:n_tr + n_va],
              "calib": order[n_tr + n_va:n_tr + n_va + n_ca],
              "test": order[n_tr + n_va + n_ca:]}
    for split, idxs in splits.items():
        _check_and_save(SOURCE_SCENARIO, split, *_concat_raw(src, idxs))
    for name in SHIFT_SCENARIOS:
        ues = ds._gen_scenario_ues(SCENARIOS[name], CFG.mobility.num_ues_shift,
                                   cell_positions, rng, name)
        _check_and_save(name, "test", *_concat_raw(ues, list(range(len(ues)))))
    print("Raw RSRP files written next to the dataset splits.")


if __name__ == "__main__":
    main()
