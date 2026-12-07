"""
revision_hpo.py - hyper-parameter search of the GRU backbone for the revision protocol.

Bayesian search (Optuna TPE, median pruning), 30 trials, on the training/validation
splits of data seed 0, with the model and loss that are deployed (SoftmaxGRU trained
with cross-entropy; the search of the submitted version optimised a focal-loss variant
that was not the deployed model). Objective: best validation macro-F1, as before.
The selected configuration is used unchanged for all seeds (0-4); seeds 1-4 never
enter the search. The record (search space, trials, best value) is written to
results/metrics/hpo_best.json (or the path in argv[2]).

    python experiments/revision_hpo.py DATA_DIR_OF_SEED0 [OUT_JSON]
"""
import json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import optuna                                                     # noqa: E402
from config.config import CFG                                     # noqa: E402
from common.io_utils import load_arrays                           # noqa: E402
from common.seeding import set_all_seeds                          # noqa: E402
from baselines.uq_baselines import build_softmax                  # noqa: E402
from models.train import train_model                              # noqa: E402
from simulator.scenarios import SOURCE_SCENARIO                   # noqa: E402

SEARCH_SEED = 0


def main(data_dir, out_json):
    h = CFG.hpo
    tr = load_arrays(Path(data_dir) / SOURCE_SCENARIO / "train.npz")
    va = load_arrays(Path(data_dir) / SOURCE_SCENARIO / "val.npz")
    F = tr["X"].shape[-1]; K = int(tr["num_cells"][0])
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.time(); log = []

    def objective(trial):
        hidden = trial.suggest_categorical("hidden", list(h.hidden_choices))
        dropout = trial.suggest_float("dropout", *h.dropout_range)
        lr = trial.suggest_float("lr", *h.lr_range, log=True)
        wd = trial.suggest_float("weight_decay", *h.weight_decay_range, log=True)
        batch = trial.suggest_categorical("batch", list(h.batch_choices))
        set_all_seeds(SEARCH_SEED)
        model, loss_fn, _ = build_softmax(F, K, hidden, dropout)

        def cb(epoch, val_f1):
            trial.report(val_f1, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
        _, hist = train_model(model, loss_fn, tr["X"], tr["y"], max_epochs=h.max_epochs_per_trial,
                              batch_size=batch, lr=lr, weight_decay=wd, patience=h.patience_per_trial,
                              name=f"hpo-t{trial.number}", edl=False, X_val=va["X"], y_val=va["y"],
                              verbose=False, report_cb=cb)
        v = max(hist["val_f1"])
        log.append({"trial": trial.number, "val_macro_f1": v, "minutes": (time.time() - t0) / 60,
                    **trial.params})
        print(f"  trial {trial.number}: val macro-F1 {v:.4f} {trial.params} "
              f"({(time.time()-t0)/60:.1f} min)", flush=True)
        return v

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEARCH_SEED),
                                pruner=optuna.pruners.MedianPruner(n_warmup_steps=5))
    study.optimize(objective, n_trials=h.n_trials)
    rec = {"best_val_macro_f1": float(study.best_value), "best_params": dict(study.best_params),
           "n_trials_run": len(study.trials),
           "n_pruned": sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials),
           "search_space": {"hidden_choices": list(h.hidden_choices), "dropout_range": list(h.dropout_range),
                            "lr_range": list(h.lr_range), "weight_decay_range": list(h.weight_decay_range),
                            "batch_choices": list(h.batch_choices)},
           "objective": "best validation macro-F1", "loss": "cross-entropy (deployed model)",
           "max_epochs_per_trial": h.max_epochs_per_trial, "patience_per_trial": h.patience_per_trial,
           "sampler": f"TPE (seed {SEARCH_SEED})", "pruner": "MedianPruner(n_warmup_steps=5)",
           "data": f"{data_dir} (data seed {SEARCH_SEED}: train/val only)",
           "optuna": optuna.__version__, "minutes": (time.time() - t0) / 60, "trials": log}
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rec, open(out_json, "w"), indent=2)
    print("best:", rec["best_params"], rec["best_val_macro_f1"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else str(CFG.results_dir / "metrics" / "hpo_best.json"))
