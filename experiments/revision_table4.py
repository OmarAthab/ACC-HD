"""
revision_table4.py  -  Table 4 comparators with the level-preserving features
===========================================================================
Same protocol as experiments/run_all.py, per seed, on that seed's dataset
(REV_DATA_ROOT/seed<s>, data seed = model seed) and with the shared backbone already trained by revision_dump.py
(REV_OUT/model_seed<s>.pt):
  * softmax (shared backbone, T from the ECE guard = the ACC-HD row),
  * temperature scaling (NLL-fitted on calibration, no guard),
  * MC-dropout (CFG.train.mc_dropout_passes passes),
  * deep ensemble (shared backbone + members seeded seed+101, seed+102, ...),
  * evidential head (ablation), focal-loss backbone (ablation, ECE-guarded T),
  * B1 deep hybrid.
Per seed and method the source-test probabilities are saved (resumable) to
REV_OUT/table4/seed_<s>_<method>.npz; rows -> REV_OUT/tables/table4_rows.csv and
table4_summary.csv.
The focal-loss ablation uses the focal parameter gamma = 2 (Lin et al., 2017) unless the
hyper-parameter record contains "focal_gamma" (the revision search tunes the deployed
cross-entropy model, which has no focal parameter).
Run: UA_SEEDS=0,1 REV_OUT=... REV_DATA_ROOT=... python experiments/revision_table4.py
"""
import os, sys, csv
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.config import CFG
from common.seeding import set_all_seeds
import experiments.run_all as R
from experiments.revision_analysis import summarize, tci, data_dir_of   # noqa: F401

OUT = Path(os.environ.get("REV_OUT", str(CFG.results_dir / "revision")))
T4 = OUT / "table4"; T4.mkdir(parents=True, exist_ok=True)
SEEDS = [int(s) for s in os.environ.get("UA_SEEDS", "0,1,2,3,4").split(",") if s.strip()]
SUMMARY_ONLY = os.environ.get("REV_T4_SUMMARY") == "1"
METHODS = ["Softmax / ACC-HD (shared backbone)", "Temperature scaling", "MC-dropout", "Deep ensemble",
           "Evidential head (ablation)", "Focal backbone (ablation)", "B1: Deep hybrid"]


def _hp():
    import json
    return json.load(open(os.environ.get("UA_HP_JSON", str(CFG.results_dir / "metrics" / "hpo_best.json"))))["best_params"]


def lg(p):
    return np.log(np.clip(p, 1e-12, 1))


def run_seed(s, hp, D):
    (Xtr, ytr), (Xva, yva), (Xca, yca), (Xte, yte) = D
    F, K = Xtr.shape[-1], CFG.network.num_cells
    HID, DROP, GAMMA = hp["hidden"], hp["dropout"], hp.get("focal_gamma", 2.0)
    def path(m):
        return T4 / f"seed_{s}_{m.split(' ')[0].split(':')[0].replace('/', '')}.npz"
    skip = [x.strip() for x in os.environ.get("REV_T4_SKIP", "").split(",") if x.strip()]
    def done(m):
        return path(m).exists() or any(m.startswith(k) for k in skip)
    def save(m, p):
        np.savez_compressed(path(m), p_test=p.astype(np.float32))
    ck = torch.load(OUT / f"model_seed{s}.pt", map_location="cpu")
    sm, _, _ = R.build_softmax(ck["F"], ck["K"], HID, DROP)
    sm.load_state_dict(ck["state_dict"]); sm.eval()
    smca, smva, smte = R.predict_probs(sm, Xca), R.predict_probs(sm, Xva), R.predict_probs(sm, Xte)
    T = R.fit_temperature_ece(lg(smca), yca, logits_val=lg(smva), labels_val=yva)
    save(METHODS[0], R.apply_temperature(lg(smte), T))
    save(METHODS[1], R.apply_temperature(lg(smte), R.fit_temperature(lg(smca), yca)))
    if not done(METHODS[2]):
        set_all_seeds(s)
        save(METHODS[2], R.predict_probs(sm, Xte, mc_dropout_passes=CFG.train.mc_dropout_passes))
    if not done(METHODS[3]):
        members = [smte]
        for mi in range(1, CFG.train.ensemble_members):
            set_all_seeds(s + 100 + mi)
            em, el, _ = R.build_softmax(F, K, HID, DROP)
            em, _ = R._fit(em, el, Xtr, ytr, Xva, yva, f"ens-seed{s}-{mi}", False, hp)
            members.append(R.predict_probs(em, Xte))
        save(METHODS[3], R.ensemble_average(members))
    if not done(METHODS[4]):
        try:
            set_all_seeds(s)
            ev, evl, edl = R.build_evidential(F, K, HID, DROP)
            ev, _ = R._fit(ev, evl, Xtr, ytr, Xva, yva, f"evidential-seed{s}", edl, hp)
            save(METHODS[4], R.predict_probs(ev, Xte, edl=True))
        except Exception as e:
            print("evidential skipped:", e)
    if not done(METHODS[5]):
        set_all_seeds(s)
        pf = R.SoftmaxGRU(F, K, HID, DROP)
        pf, _ = R._fit(pf, lambda o, t: R.focal_loss(o, t, GAMMA), Xtr, ytr, Xva, yva, f"focal-seed{s}", False, hp)
        Tf = R.fit_temperature_ece(lg(R.predict_probs(pf, Xca)), yca,
                                   logits_val=lg(R.predict_probs(pf, Xva)), labels_val=yva)
        save(METHODS[5], R.apply_temperature(lg(R.predict_probs(pf, Xte)), Tf))
    if not done(METHODS[6]):
        set_all_seeds(s)
        b1, b1l, _ = R.b1_deep_hybrid.build(F, K, HID)
        b1, _ = R._fit(b1, b1l, Xtr, ytr, Xva, yva, f"B1-seed{s}", False, hp)
        save(METHODS[6], R.predict_probs(b1, Xte))
    print(f"seed {s} done", flush=True)


def main():
    from simulator.scenarios import SOURCE_SCENARIO as SRC
    def ld(split):
        X, y, _, _ = R._load(SRC, split); return X, y
    def data(s):                                   # data seed = model seed
        CFG.data_dir = data_dir_of(s)
        return (ld("train"), ld("val"), ld("calib"), ld("test"))
    if not SUMMARY_ONLY:
        hp = _hp()
        for s in SEEDS:
            run_seed(s, hp, data(s))
    rows = []; ytest = {}
    for f in sorted(T4.glob("seed_*.npz")):
        s = int(f.stem.split("_")[1]); key = f.stem.split("_", 2)[2]
        if s not in ytest:
            CFG.data_dir = data_dir_of(s); ytest[s] = ld("test")[1]
        yte = ytest[s]
        name = next(m for m in METHODS if m.split(' ')[0].split(':')[0].replace('/', '') == key)
        p = np.load(f)["p_test"].astype(np.float64)
        r = R.um.summarize(p, yte, None)
        for k in (2, 3):
            r[f"top{k}"] = R._topk_acc(p, yte, k)
        rows.append({"seed": s, "method": name, **{k: v for k, v in r.items() if isinstance(v, (int, float))}})
    if rows:
        (OUT / "tables").mkdir(exist_ok=True)
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(OUT / "tables" / "table4_rows.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
        mets = [k for k in keys if k not in ("seed", "method")]
        summ = summarize(rows, ["method"], mets)
        keys2 = list(summ[0])
        with open(OUT / "tables" / "table4_summary.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys2); w.writeheader(); w.writerows(summ)
        print("table4 written:", len(rows), "rows")


if __name__ == "__main__":
    main()
