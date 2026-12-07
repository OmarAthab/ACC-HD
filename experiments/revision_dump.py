"""
revision_dump.py  -  per-seed probability dump + deployment-cost measurement
============================================================================
For each seed, trains the HPO-selected cross-entropy GRU backbone with exactly
the run_all.py pipeline (same seeding, early stopping, LR schedule, gradient
clipping, best-validation checkpoint, ECE-guarded temperature) and stores the
calibrated probabilities on every split and scenario:
    results/revision/seed_<s>.npz   p_val, p_calib, p_test, p_<shift>, T
All revision analyses (experiments/revision_analysis.py) are pure NumPy on these
files plus the dataset, so any table can be recomputed without retraining.

Options (environment variables), so the work can be split into short,
independent stages that may run on different machines:
  UA_SEEDS="0,1"        seeds of the backbone to train in this stage
  REV_INT8=1            post-training INT8 quantisation of each trained seed and
                        its probabilities (communication-KPI check)
                        ->  seed_<s>_int8.npz                      (default on)
  REV_B2_SEEDS="0,1"    B2 (Double DQN) trained in the trajectory environment of
                        baselines/b2_dqn_env.py on that seed's data
                        ->  b2raw_seed<s>.npz, b2_train_log_seed<s>.json  (default none)
  REV_COST=1            deployment cost (below)                     (default off)
  REV_BACKBONE=gru|transformer|mlp   backbone-generality study (Table 5): the
                        common untuned configuration (hidden 128) of
                        run_backbones.py, source splits only  ->  backbone_<b>/
  REV_LOAD=0.2          network-load sensitivity (Table 11): source dataset
                        regenerated at this load, tuned GRU, source splits only
                        ->  load_<x>/
Deployment cost (REV_COST=1): batch-1 latency of
    the full decision step (forward + calibration + conformal set + policy +
    ACI update with the delayed-label queue), memory footprint, operation
    count, and energy where the runtime exposes a power counter
    ->  results/revision/deploy_cost.csv

Data: data seed = model seed. Seed s uses REV_DATA_ROOT/seed<s>/ (built by
experiments/revision_build_data.py); the load study uses REV_DATA_ROOT/load_<x>/seed<s>/
(generated here on first use).

Run (FULL profile):
    UA_PROFILE=full REV_DATA_ROOT=data_seeds UA_SEEDS="0,1,2,3,4" \
    UA_HP_JSON=results/metrics/hpo_best.json python experiments/revision_dump.py
Resumable: seeds whose file exists are skipped (REV_FORCE=1 recomputes).
"""

import os, sys, io, json, time, platform
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.config import CFG, SERVICE_CLASSES
from common.seeding import set_all_seeds
from common.io_utils import load_arrays, ensure_dir
from models.train import train_model, predict_probs, get_device
from models.calibration import fit_temperature_ece, apply_temperature
from models import conformal as cf
from baselines.uq_baselines import build_softmax
from baselines import b2_dqn
from simulator.scenarios import SOURCE_SCENARIO, SHIFT_SCENARIOS

OUT = Path(os.environ.get("REV_OUT", str(CFG.results_dir / "revision")))
SEEDS = [int(s) for s in os.environ.get("UA_SEEDS", "0,1,2,3,4").split(",") if s.strip()]
HP_JSON = os.environ.get("UA_HP_JSON", str(CFG.results_dir / "metrics" / "hpo_best.json"))
SMOKE = bool(os.environ.get("REV_SMOKE"))          # code check only: no training
FORCE = bool(os.environ.get("REV_FORCE"))
COST_ONLY = os.environ.get("REV_COST_ONLY", "0") == "1"   # re-time the deployed configuration only
DO_INT8 = os.environ.get("REV_INT8", "1") != "0"
DO_COST = os.environ.get("REV_COST", "0") == "1"
B2_SEEDS = [int(x) for x in os.environ.get("REV_B2_SEEDS", "").split(",") if x.strip()]
BACKBONE = os.environ.get("REV_BACKBONE", "").strip().lower()
LOAD = os.environ.get("REV_LOAD", "").strip()
MAIN = not BACKBONE and not LOAD                     # the paper's main configuration
if BACKBONE:
    OUT = OUT / f"backbone_{BACKBONE}"
if LOAD:
    OUT = OUT / f"load_{float(LOAD):.2f}"


DATA_ROOT = Path(os.environ.get("REV_DATA_ROOT", str(CFG.data_dir.parent / "data_seeds")))


def _data_dir(seed):
    if LOAD:
        return DATA_ROOT / f"load_{float(LOAD):.2f}" / f"seed{seed}"
    return DATA_ROOT / f"seed{seed}"


def _load(scn, split, data_dir):
    return load_arrays(data_dir / scn / f"{split}.npz")


def _load_seed_data(seed):
    dd = _data_dir(seed)
    if LOAD and not (dd / SOURCE_SCENARIO / "test.npz").exists():
        _build_load_data(seed, dd)
    D = {s: _load(SOURCE_SCENARIO, s, dd) for s in ("train", "val", "calib", "test")}
    if MAIN:
        for scn in SHIFT_SCENARIOS:
            D[scn] = _load(scn, "test", dd)
    return D, dd


def _build_load_data(seed, target):
    """Source scenario at network load LOAD with data seed `seed`, level-preserving
    features standardised with that dataset's own training statistics."""
    from simulator import dataset as ds
    from experiments.standardize_features import standardize
    if ds.FEATURES != "rawdb":
        raise SystemExit("load study requires UA_FEATURES=rawdb (default)")
    CFG.channel.load_factor = float(LOAD)
    keep = CFG.data_dir
    CFG.data_dir = target.parent / (target.name + "_rawdb")
    ds.build_source_only(seed=seed)
    print("feature standardisation:", standardize(CFG.data_dir, target))
    CFG.data_dir = keep


def _logit(p):
    return np.log(np.clip(p, 1e-12, 1.0))


def _hp():
    if not os.path.exists(HP_JSON):
        raise SystemExit(f"missing {HP_JSON}: point UA_HP_JSON at the HPO result of the paper run.")
    return json.load(open(HP_JSON))["best_params"]


def _fit(model, loss_fn, Xtr, ytr, Xva, yva, hp, name):
    if SMOKE:
        return model
    model, _ = train_model(
        model, loss_fn, Xtr, ytr,
        max_epochs=CFG.train.max_epochs, batch_size=hp["batch"],
        lr=hp["lr"], weight_decay=hp["weight_decay"],
        grad_clip=CFG.train.grad_clip, patience=CFG.train.patience,
        min_delta=CFG.train.min_delta,
        sched_patience=CFG.train.lr_schedule_patience,
        sched_factor=CFG.train.lr_schedule_factor,
        name=name, edl=False, X_val=Xva, y_val=yva)
    return model


def _probs(model, T, X):
    return apply_temperature(_logit(predict_probs(model, X)), T).astype(np.float32)


# --------------------------------------------------------------------------
def dump_seed(seed, hp, D):
    path = OUT / f"seed_{seed}.npz"
    if path.exists() and not FORCE:
        print(f"seed {seed}: {path} exists -> skipped")
        return None
    CFG.seed = seed
    set_all_seeds(seed)
    F = D["train"]["X"].shape[-1]; K = int(D["train"]["num_cells"][0])
    t0 = time.time()
    if BACKBONE:
        from experiments.run_backbones import _build
        model, loss_fn, _ = _build(BACKBONE, D["train"]["X"].shape[1], F, K, hp["hidden"], hp["dropout"])
    else:
        model, loss_fn, _ = build_softmax(F, K, hp["hidden"], hp["dropout"])
    model = _fit(model, loss_fn, D["train"]["X"], D["train"]["y"],
                 D["val"]["X"], D["val"]["y"], hp, f"backbone-seed{seed}")
    t_train = time.time() - t0
    T = fit_temperature_ece(_logit(predict_probs(model, D["calib"]["X"])), D["calib"]["y"],
                            logits_val=_logit(predict_probs(model, D["val"]["X"])),
                            labels_val=D["val"]["y"])
    out = {"T": np.array([T]), "train_seconds": np.array([t_train])}
    out["p_val"] = _probs(model, T, D["val"]["X"])
    out["p_calib"] = _probs(model, T, D["calib"]["X"])
    out["p_test"] = _probs(model, T, D["test"]["X"])
    if MAIN:
        for scn in SHIFT_SCENARIOS:
            out[f"p_{scn}"] = _probs(model, T, D[scn]["X"])
    out["n_params"] = np.array([sum(p.numel() for p in model.parameters())])
    np.savez_compressed(path, **out)
    if MAIN:
        torch.save({"state_dict": model.state_dict(), "T": T, "hp": hp, "F": F, "K": K},
                   OUT / f"model_seed{seed}.pt")
    acc = float((out["p_test"].argmax(1) == D["test"]["y"]).mean())
    print(f"seed {seed}: T={T:.3f} test top-1={acc:.4f} train {t_train/60:.1f} min -> {path}")
    return model, T


# --------------------------------------------------------------------------
def dump_b2_raw(D, seed, data_dir):
    """B2: Double DQN trained in the trajectory environment (baselines/b2_dqn_env.py)
    of this seed's training UEs, model selection on the validation UEs. The file name
    b2raw_seed<s>.npz is kept for the analysis scripts."""
    from baselines import b2_dqn_env as envm
    path = OUT / f"b2raw_seed{seed}.npz"
    if path.exists() and not FORCE:
        print(f"B2: {path} exists -> skipped"); return
    K = int(D["train"]["num_cells"][0])
    set_all_seeds(seed)
    t0 = time.time()
    if SMOKE:
        q = b2_dqn.QNet(D["train"]["X"][0].size, K); log = []
    else:
        q, log = envm.train_dqn_env(
            envm.load_traj(data_dir / SOURCE_SCENARIO / "train_traj.npz"),
            envm.load_traj(data_dir / SOURCE_SCENARIO / "val_traj.npz"),
            envm.load_stats(data_dir), CFG.task.window_len, CFG.task.window_stride,
            CFG.task.horizon, seed=seed, max_epochs=int(os.environ.get("REV_B2_EPOCHS", "60")))
    json.dump({"seed": seed, "minutes": (time.time() - t0) / 60, "log": log},
              open(OUT / f"b2_train_log_seed{seed}.json", "w"), indent=1)
    out = {"p_val": b2_dqn.predict(q, D["val"]["X"], K).astype(np.float32),
           "p_test": b2_dqn.predict(q, D["test"]["X"], K).astype(np.float32)}
    for scn in SHIFT_SCENARIOS:
        out[f"p_{scn}"] = b2_dqn.predict(q, D[scn]["X"], K).astype(np.float32)
    np.savez_compressed(path, **out)
    acc = float((out["p_test"].argmax(1) == D["test"]["y"]).mean())
    print(f"B2-raw seed {seed}: greedy test top-1={acc:.4f} -> {path}")


# --------------------------------------------------------------------------
# Deployment-feasibility evaluation following the sequential criterion of
# Miuccio et al. (ACM Trans. Internet Things, 2026, doi:10.1145/3859282):
# (1) memory footprint, (2) baseline CPU latency/energy, (3) post-training INT8
# quantisation, accepted only if the COMMUNICATION KPIs are preserved
# (checked in revision_analysis.py on the probabilities saved here).
def quantize_int8(model):
    """Post-training dynamic INT8 quantisation of the GRU and linear layers (CPU)."""
    import torch.nn as nn
    m = model.to("cpu").eval()
    return torch.ao.quantization.quantize_dynamic(m, {nn.GRU, nn.Linear}, dtype=torch.qint8)


@torch.no_grad()
def _probs_cpu(model, T, X, bs=1024):
    out = []
    for i in range(0, len(X), bs):
        z = model(torch.as_tensor(X[i:i + bs], dtype=torch.float32))
        out.append(torch.softmax(z / T, dim=1).numpy())
    return np.concatenate(out, 0).astype(np.float32)


def dump_int8(model, T, D, seed):
    path = OUT / f"seed_{seed}_int8.npz"
    if path.exists() and not FORCE:
        print(f"INT8: {path} exists -> skipped"); return
    q = quantize_int8(model)
    t0 = time.time()
    out = {"T": np.array([T]), "p_val": _probs_cpu(q, T, D["val"]["X"]),
           "p_calib": _probs_cpu(q, T, D["calib"]["X"]), "p_test": _probs_cpu(q, T, D["test"]["X"])}
    for scn in SHIFT_SCENARIOS:
        out[f"p_{scn}"] = _probs_cpu(q, T, D[scn]["X"])
    np.savez_compressed(path, **out)
    acc = float((out["p_test"].argmax(1) == D["test"]["y"]).mean())
    print(f"INT8 seed {seed}: test top-1={acc:.4f} ({time.time()-t0:.0f} s) -> {path}")


# Analytical energy ESTIMATES (reported separately from measurements):
#  * arithmetic-only lower bound, 45 nm per-operation energies of Horowitz,
#    "Computing's energy problem", ISSCC 2014: FP32 mult 3.7 pJ + add 0.9 pJ;
#    INT8 mult 0.2 pJ + add 0.03 pJ (memory access excluded, so a lower bound).
#  * microcontroller-class estimate scaled by MAC count from the measurements
#    of Miuccio et al. (2026) on an STM32F401RE (Cortex-M4, 84 MHz, FP32, plain C):
#    about 40 uJ and about 700 us per inference for an MLP with 4M+1 inputs,
#    two 64-unit hidden layers and 6 outputs (M = 1..4 -> mean 5,184 MACs).
#    The 700 us value is inferred from their statement that the optimised
#    library saves about 105 us, about 15 % of the plain-C latency.
E_FP32_MAC_PJ = 3.7 + 0.9
E_INT8_MAC_PJ = 0.2 + 0.03
REF_MCU_MACS = np.mean([(4 * M + 1) * 64 + 64 * 64 + 64 * 6 for M in (1, 2, 3, 4)])
REF_MCU_UJ = 40.0
REF_MCU_US = 105.0 / 0.15


def _rapl_read():
    for p in ("/sys/class/powercap/intel-rapl:0/energy_uj",
              "/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj"):
        try:
            return int(open(p).read().strip())
        except Exception:
            continue
    return None


def _cpu_name():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "CPU"


def _decision_loop(model, T, X, y, cls, q0, thr, device, n_dec=2000, warm=200,
                   gamma=0.01, window=200, delay=5):
    """Batch-1 timing of one complete ACC-HD decision step.
    Returns per-decision latencies (ms) for: forward only, full step."""
    model.eval().to(device)
    alphas = np.array([sc.alpha for sc in SERVICE_CLASSES])
    a_t = alphas.copy(); q = np.array(q0, dtype=float)
    hist = [[] for _ in alphas]; queue = []
    t_fwd, t_all = [], []
    with torch.no_grad():
        for i in range(warm + n_dec):
            c = int(cls[i])
            x = torch.as_tensor(X[i:i + 1], dtype=torch.float32)
            ts = time.perf_counter()
            xd = x.to(device)
            z = model(xd)
            p = torch.softmax(z / T, dim=1).cpu().numpy()[0]
            tf = time.perf_counter()
            s = 1.0 - p
            inset = s <= q[c]; size = int(inset.sum()); conf = float(p.max())
            if conf >= thr["theta_high"] and size <= thr["ho_max_set"]:
                act = 0
            elif conf <= thr["theta_low"] or size >= thr["kappa"]:
                act = 2
            else:
                act = 1
            queue.append((c, bool(inset[y[i]]), float(s[y[i]])))   # label arrives later
            if len(queue) > delay:                                  # delayed feedback
                cc, covered, strue = queue.pop(0)
                err = 0.0 if covered else 1.0
                a_t[cc] = min(1.0, max(0.0, a_t[cc] + gamma * (alphas[cc] - err)))
                hist[cc].append(strue); hist[cc] = hist[cc][-window:]
                if len(hist[cc]) >= 20:
                    q[cc] = float(np.quantile(hist[cc], 1.0 - a_t[cc], method="higher")) if a_t[cc] > 0 else np.inf
            te = time.perf_counter()
            if i >= warm:
                t_fwd.append((tf - ts) * 1e3); t_all.append((te - ts) * 1e3)
            _ = act
    return np.array(t_fwd), np.array(t_all)


def deploy_cost(model, T, D, seed=0):
    """CPU (1 thread and all threads) and GPU batch-1 cost of the full step."""
    X = D["test"]["X"]; y = D["test"]["y"]; cls = D["test"]["cls"]
    pc = predict_probs(model, D["calib"]["X"])
    pc = apply_temperature(_logit(pc), T)
    q0 = [cf.split_conformal_qhat(pc[D["calib"]["cls"] == k], D["calib"]["y"][D["calib"]["cls"] == k],
                                  sc.alpha) for k, sc in enumerate(SERVICE_CLASSES)]
    # Deployed configuration: thresholds and online-conformal setting selected on validation
    # by experiments/revision_analysis.py (tables/analysis_meta.json) when available.
    thr = {"theta_high": 0.83, "theta_low": 0.76, "ho_max_set": 2, "kappa": 7}
    gamma, window, cfg_note = 0.01, 200, "previous thresholds (0.83/0.76/2/7), gamma 0.01, window 200"
    # NOTE: the deployed configuration exists only after revision_analysis.py; run REV_COST=1 again
    # after the analysis (as the pipeline in README does) so that the timing uses it.
    meta_p = OUT / "tables" / "analysis_meta.json"
    if meta_p.exists():
        import json as _json
        meta = _json.load(open(meta_p))
        if isinstance(meta.get("thresholds"), str):          # stored as a repr by older runs
            import ast as _ast
            meta["thresholds"] = _ast.literal_eval(meta["thresholds"])
        if str(seed) in meta.get("thresholds", {}):
            thr = meta["thresholds"][str(seed)]
            _, g_sel, w_sel = meta["selected"][str(seed)]
            gamma, window = float(g_sel), int(w_sel)
            cfg_note = (f"deployed seed-{seed} configuration: thresholds {thr['theta_high']:.3f}/"
                        f"{thr['theta_low']:.3f}/{thr['ho_max_set']}/{thr['kappa']}, gamma {gamma}, window {window}")
    n_params = int(sum(p.numel() for p in model.parameters()))
    buf = io.BytesIO(); torch.save(model.state_dict(), buf)
    H = int(model.backbone.gru.hidden_size) if hasattr(model.backbone, "gru") else None
    Fd = X.shape[-1]; W = X.shape[1]; K = int(D["test"]["num_cells"][0])
    macs = (W * 3 * (Fd * H + H * H) + H * K) if H else None
    rows = []
    settings = [("cpu", 1), ("cpu", torch.get_num_threads())]
    if torch.cuda.is_available():
        settings.append(("cuda", None))
    nthreads0 = torch.get_num_threads()
    for dev, nth in settings:
        if nth:
            torch.set_num_threads(nth)
        device = torch.device(dev)
        e0 = _rapl_read() if dev == "cpu" else None
        nv = None
        if dev == "cuda":
            try:
                import pynvml
                pynvml.nvmlInit(); nv = (pynvml, pynvml.nvmlDeviceGetHandleByIndex(0))
            except Exception:
                nv = None
        w0 = time.perf_counter()
        t_fwd, t_all = _decision_loop(model, T, X, y, cls, q0, thr, device, n_dec=5000, warm=3000,
                                      gamma=gamma, window=window)
        wall = time.perf_counter() - w0
        e1 = _rapl_read() if dev == "cpu" else None
        row = {"device": dev if dev == "cuda" else f"cpu x{nth} thread(s)",
               "hardware": (torch.cuda.get_device_name(0) if dev == "cuda" else _cpu_name()),
               "forward_p50_ms": round(float(np.median(t_fwd)), 4),
               "step_p50_ms": round(float(np.median(t_all)), 4),
               "step_p95_ms": round(float(np.percentile(t_all, 95)), 4),
               "step_p99_ms": round(float(np.percentile(t_all, 99)), 4),
               "postproc_p50_ms": round(float(np.median(t_all - t_fwd)), 4)}
        if e0 is not None and e1 is not None and e1 >= e0:
            row["energy_mJ_per_decision_pkg"] = round((e1 - e0) / 1e3 / (len(t_all) + 200), 4)
            row["energy_source"] = "Intel RAPL package counter (whole CPU package, incl. idle)"
        elif nv is not None:
            pw = []
            t1 = time.perf_counter()
            while time.perf_counter() - t1 < 2.0:
                _decision_loop(model, T, X, y, cls, q0, thr, device, n_dec=200, warm=0)
                pw.append(nv[0].nvmlDeviceGetPowerUsage(nv[1]) / 1000.0)
            row["avg_power_W"] = round(float(np.mean(pw)), 2)
            row["energy_mJ_per_decision_pkg"] = round(float(np.mean(pw)) * float(np.median(t_all)), 4)
            row["energy_source"] = "NVML board power x step latency (whole GPU board, incl. idle)"
        else:
            row["energy_mJ_per_decision_pkg"] = ""
            row["energy_source"] = "no power counter exposed by this runtime"
        row.update({"params": n_params, "param_bytes_fp32": n_params * 4,
                    "state_dict_bytes": buf.getbuffer().nbytes,
                    "macs_per_decision": macs,
                    "input_bytes_fp32": int(W * Fd * 4),
                    "aci_state_floats_per_class": f"window {window} + queue 5 + level 1",
                    "note": "timing with the " + cfg_note,
                    "wall_s": round(wall, 2)})
        rows.append(row)
        print("  ", row)
    torch.set_num_threads(nthreads0)
    # ---- INT8 (post-training dynamic quantisation), CPU single thread ----
    try:
        q = quantize_int8(model)
        bq = io.BytesIO(); torch.save(q.state_dict(), bq)
        torch.set_num_threads(1)
        t_fwd, t_all = _decision_loop(q, T, X, y, cls, q0, thr, torch.device("cpu"))
        torch.set_num_threads(nthreads0)
        rows.append({"device": "cpu x1 thread(s), INT8 dynamic PTQ", "hardware": _cpu_name(),
                     "forward_p50_ms": round(float(np.median(t_fwd)), 4),
                     "step_p50_ms": round(float(np.median(t_all)), 4),
                     "step_p95_ms": round(float(np.percentile(t_all, 95)), 4),
                     "step_p99_ms": round(float(np.percentile(t_all, 99)), 4),
                     "postproc_p50_ms": round(float(np.median(t_all - t_fwd)), 4),
                     "energy_mJ_per_decision_pkg": "", "energy_source": "not measured",
                     "params": n_params, "param_bytes_fp32": n_params * 4,
                     "state_dict_bytes": bq.getbuffer().nbytes, "macs_per_decision": macs})
    except Exception as e:
        print("  (INT8 timing skipped:", e, ")")
    if macs:
        rows.append({"device": "ESTIMATE: arithmetic only, 45 nm (Horowitz 2014)",
                     "energy_uJ_fp32": round(macs * E_FP32_MAC_PJ * 1e-6, 3),
                     "energy_uJ_int8": round(macs * E_INT8_MAC_PJ * 1e-6, 3),
                     "energy_source": "MACs x per-operation energy; excludes memory access (lower bound)",
                     "macs_per_decision": macs})
        scale = macs / REF_MCU_MACS
        rows.append({"device": "ESTIMATE: Cortex-M4 MCU, FP32 (scaled from Miuccio et al. 2026)",
                     "energy_uJ_fp32": round(REF_MCU_UJ * scale, 1),
                     "step_p50_ms": round(REF_MCU_US * scale / 1000.0, 1),
                     "energy_source": f"measured 40 uJ / ~700 us for {REF_MCU_MACS:.0f} MACs, scaled x{scale:.0f} by MACs; "
                                      "GRU gate nonlinearities not included",
                     "macs_per_decision": macs})
    import csv
    with open(OUT / "deploy_cost.csv", "w", newline="") as f:
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"deployment cost -> {OUT/'deploy_cost.csv'}")


# --------------------------------------------------------------------------
def _hp_untuned():
    """Common untuned configuration of the backbone-generality study (run_backbones.py)."""
    t = CFG.train
    return {"hidden": t.hidden_size, "dropout": t.dropout, "lr": t.lr,
            "weight_decay": t.weight_decay, "batch": t.batch_size}


def main():
    ensure_dir(OUT)
    hp = _hp_untuned() if BACKBONE else _hp()
    if LOAD:
        CFG.channel.load_factor = float(LOAD)
    print(f"hyper-parameters: {hp}\nseeds: {SEEDS}  output: {OUT}  device: {get_device()}"
          f"  backbone: {BACKBONE or 'gru (tuned)'}  load: {LOAD or CFG.channel.load_factor}"
          f"  data: {DATA_ROOT}")
    if COST_ONLY:                        # after revision_analysis.py: time the selected configuration
        s = SEEDS[0]; D, dd = _load_seed_data(s)
        ck = torch.load(OUT / f"model_seed{s}.pt", map_location="cpu")
        model, _, _ = build_softmax(ck["F"], ck["K"], hp["hidden"], hp["dropout"])
        model.load_state_dict(ck["state_dict"])
        deploy_cost(model, float(ck["T"]), D, seed=s)
        return
    for s in SEEDS:
        D, dd = _load_seed_data(s)
        dump_seed(s, hp, D)
    if MAIN and B2_SEEDS:
        for s in B2_SEEDS:
            D, dd = _load_seed_data(s)
            dump_b2_raw(D, s, dd)
    if MAIN and (DO_INT8 or DO_COST):
        for s in SEEDS:
            D, dd = _load_seed_data(s)
            mp = OUT / f"model_seed{s}.pt"
            if not mp.exists():
                continue
            ck = torch.load(mp, map_location="cpu")
            model, _, _ = build_softmax(ck["F"], ck["K"], hp["hidden"], hp["dropout"])
            model.load_state_dict(ck["state_dict"])
            if DO_COST and s == SEEDS[0] and (FORCE or not (OUT / "deploy_cost.csv").exists()):
                deploy_cost(model, float(ck["T"]), D, seed=s)
            if DO_INT8:
                try:
                    dump_int8(model, float(ck["T"]), D, s)
                except Exception as e:
                    print("  (INT8 quantisation unavailable in this PyTorch build:", e, ")")
    with open(OUT / f"dump_meta_{'_'.join(map(str, SEEDS)) or 'none'}.json", "w") as f:
        json.dump({"seeds": SEEDS, "b2_seeds": B2_SEEDS, "hp": hp, "backbone": BACKBONE,
                   "load": LOAD, "profile": os.environ.get("UA_PROFILE", ""),
                   "torch": torch.__version__, "device": str(get_device()),
                   "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""),
                   "smoke": SMOKE}, f, indent=2)
    print("done.")


if __name__ == "__main__":
    main()
