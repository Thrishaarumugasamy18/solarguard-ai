"""Run one named experiment (one or more seeds) and evaluate it on the held-out test split."""
from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import labels as L
from . import report as R
from .evaluation import evaluate
from .train import TrainConfig, predict, train_model

_MOD = {"EL": L.MODALITY_EL, "IR": L.MODALITY_IR}


def run_experiment(name: str, cfg: TrainConfig, splits: dict, device, seeds=(42,), out_dir: str | Path | None = None,
                   keep_model_for_first_seed: bool = True, log=print) -> dict:
    """Train with every seed, evaluate on the test split of the modalities the experiment uses.
    Returns {"name", "runs": [ {seed, history, best_epoch, result, row, train_seconds, [model, pred, test_index]} ]}."""
    mods = [_MOD[m] for m in cfg.modalities]
    test = splits["test"].subset(np.isin(splits["test"].modality, mods))
    runs = []
    for k, seed in enumerate(seeds):
        c = replace(cfg, name=f"{name} [seed {seed}]", seed=seed)
        t0 = time.time()
        model, history, best_epoch = train_model(c, splits["train"], splits["val"], device, log)
        seconds = time.time() - t0
        pred = predict(model, test, device, c.image_size)
        result = evaluate(pred["cls_logits"] if "cls" in c.tasks else None,
                          pred["sev_logits"] if "sev" in c.tasks else None, test)
        run = {"seed": seed, "history": history, "best_epoch": best_epoch, "result": result,
               "row": R.experiment_row(name, result), "train_seconds": seconds, "config": c.to_dict()}
        if keep_model_for_first_seed and k == 0:
            run.update(model=model, pred=pred, test_index=test)
        runs.append(run)
        if out_dir:
            slim = {k_: v for k_, v in run.items() if k_ not in ("model", "pred", "test_index")}
            R.dump_json(Path(out_dir) / "runs" / f"{name.replace(' ', '_').replace('/', '-')}_seed{seed}.json", slim)
        log(f"[{name}] seed {seed}: best epoch {best_epoch}, {seconds / 60:.1f} min")
    return {"name": name, "runs": runs}
