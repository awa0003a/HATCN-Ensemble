#!/usr/bin/env python3
"""
reference_models.py -- PatchTST, Informer and TimesNet from the NeuralForecast library (Nixtla), tuned on validation
data only, evaluated on the SAME rolling-origin folds as hatcn_ensemble.py.

Why this file exists: the earlier comparison used compact re-implementations written for the study. This file uses the
published library implementations (neuralforecast.models.PatchTST / Informer / TimesNet; PyTorch) and selects the
input length and learning rate on the VALIDATION period of every fold (test forecasts of non-selected configurations are
never looked at).

It needs only torch + neuralforecast + pandas (NOT TensorFlow), so the launcher runs it in a separate virtual
environment. Input is written by reference_export.py (fold dates + the series); output is read by reference_report.py.

Protocol (identical to the main pipeline)
  * information at forecast origin o:  series observed up to o - delay (delay = reporting delay, 1 week);
  * targets o+1 ... o+4  =>  with the library's horizon h = delay + 4 the last four steps are scored;
  * training uses only windows whose targets end at or before the training cut, early stopping uses the validation
    period (val_size), and the forecasts for test origins are produced WITHOUT refitting (cross_validation, refit=False);
  * univariate ILI channel per region (global model over regions), window-wise standardisation (scaler_type="standard").

  python reference_models.py --export-dir ref_export --output-dir ref_out --seeds 42,43,44
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
os.environ.setdefault("TORCH_WARN_ONCE", "1")
import logging  # noqa: E402

for _n in ("pytorch_lightning", "lightning", "lightning.pytorch", "lightning_fabric", "neuralforecast"):
    logging.getLogger(_n).setLevel(logging.ERROR)

MODELS = ("PatchTST", "Informer", "TimesNet")
GRID_INPUT = (16, 52)
GRID_LR = (1e-3, 3e-4)


def make_model(name, h, input_size, lr, steps, seed, patience, check_every, batch, accelerator):
    from neuralforecast.losses.pytorch import MSE
    from neuralforecast.models import Informer, PatchTST, TimesNet
    common = dict(h=h, input_size=input_size, learning_rate=lr, max_steps=steps, val_check_steps=check_every,
                  early_stop_patience_steps=patience, batch_size=batch, windows_batch_size=256,
                  scaler_type="standard", random_seed=seed, loss=MSE(), valid_loss=MSE(),
                  accelerator=accelerator, devices=1, enable_progress_bar=False, enable_model_summary=False,
                  logger=False, enable_checkpointing=False)
    if name == "PatchTST":
        patch = 4 if input_size <= 24 else 8
        return PatchTST(patch_len=patch, stride=patch // 2, hidden_size=32, n_heads=4, encoder_layers=2,
                        linear_hidden_size=64, dropout=0.2, **common)
    if name == "Informer":
        return Informer(hidden_size=32, n_head=4, encoder_layers=2, decoder_layers=1, conv_hidden_size=32,
                        dropout=0.1, **common)
    if name == "TimesNet":
        return TimesNet(hidden_size=32, conv_hidden_size=32, top_k=3, num_kernels=3, encoder_layers=2, dropout=0.1,
                        **common)
    raise ValueError(name)


def weekly_panel(series: pd.DataFrame, end) -> pd.DataFrame:
    """Complete weekly grid per region; gaps are filled with the last PAST value (never a future one)."""
    s = series[pd.to_datetime(series.date) <= pd.Timestamp(end)].copy()
    s["date"] = pd.to_datetime(s.date)
    grid = pd.date_range(s.date.min(), s.date.max(), freq="7D")
    frames = []
    for region, g in s.groupby("region"):
        g = g.drop_duplicates("date").set_index("date").reindex(grid)
        g["y"] = pd.to_numeric(g["ili_percent"], errors="coerce").ffill()
        g = g.dropna(subset=["y"])
        frames.append(pd.DataFrame({"unique_id": str(region), "ds": g.index, "y": g.y.to_numpy(float)}))
    return pd.concat(frames, ignore_index=True)


def fold_geometry(panel: pd.DataFrame, meta: dict):
    """Positions on the common weekly grid -> val_size and test_size for NeuralForecast."""
    grid = pd.DatetimeIndex(sorted(panel.ds.unique()))
    pos = {d: i for i, d in enumerate(grid)}
    n = len(grid)
    train_cut = pd.Timestamp(meta["train_cut"])
    val_cut = pd.Timestamp(meta["val_cut"])
    delay, horizon = int(meta["delay"]), int(meta["horizon"])
    i_train = int(grid.searchsorted(train_cut, side="right")) - 1     # last grid point <= train_cut
    i_val = int(grid.searchsorted(val_cut, side="right")) - 1
    first_cutoff = i_val - delay                                      # origin = i_val -> cutoff = origin - delay
    val_size = first_cutoff - i_train
    test_size = n - first_cutoff - 1
    h = delay + horizon
    if val_size < h + 4 or test_size < h:
        raise ValueError(f"fold too short: val_size={val_size}, test_size={test_size}, h={h}")
    return grid, n, val_size, test_size, h


def run_fold(name, panel, meta, cfgs, seeds, steps, patience, check_every, batch, accelerator, log):
    from neuralforecast import NeuralForecast
    grid, n, val_size, test_size, h = fold_geometry(panel, meta)
    rows, cfg_rows = [], []
    best = None
    for k, (isz, lr) in enumerate(cfgs):
        if isz + h > n - test_size - val_size + val_size:      # not enough history for even one window
            continue
        t0 = time.time()
        m = make_model(name, h, isz, lr, steps, seeds[0], patience, check_every, batch, accelerator)
        nf = NeuralForecast(models=[m], freq="7D")
        cv = nf.cross_validation(df=panel, val_size=val_size, test_size=test_size, n_windows=None, step_size=1,
                                 refit=False, verbose=False)
        traj = [v for _, v in getattr(nf.models[0], "valid_trajectories", [])]
        val_loss = float(np.min(traj)) if traj else float("nan")
        cfg_rows.append({"model": name, "fold": meta["label"], "seed": seeds[0], "input_size": isz, "lr": lr,
                         "val_mse": val_loss, "fit_seconds": time.time() - t0})
        log(f"  {name} fold {meta['label']} input={isz} lr={lr:g}: val MSE {val_loss:.4f} "
            f"({time.time() - t0:.0f}s)")
        if best is None or (np.isfinite(val_loss) and val_loss < best[0]):
            best = (val_loss, isz, lr, cv)
    if best is None:
        raise RuntimeError(f"{name}: no usable configuration for fold {meta['label']}")
    _, isz, lr, cv = best
    rows.append(_tidy(cv, name, meta["label"], seeds[0], isz, lr, name))
    for seed in seeds[1:]:
        t0 = time.time()
        m = make_model(name, h, isz, lr, steps, seed, patience, check_every, batch, accelerator)
        nf = NeuralForecast(models=[m], freq="7D")
        cv = nf.cross_validation(df=panel, val_size=val_size, test_size=test_size, n_windows=None, step_size=1,
                                 refit=False, verbose=False)
        rows.append(_tidy(cv, name, meta["label"], seed, isz, lr, name))
        log(f"  {name} fold {meta['label']} seed {seed} (selected input={isz}, lr={lr:g}) "
            f"({time.time() - t0:.0f}s)")
    return pd.concat(rows, ignore_index=True), pd.DataFrame(cfg_rows).assign(
        selected=lambda d: (d.input_size == isz) & (d.lr == lr))


def _tidy(cv, name, fold, seed, isz, lr, col):
    out = cv.rename(columns={"unique_id": "region", "ds": "target_date", name: "yhat", "y": "y_true"})
    out["model"], out["fold"], out["seed"], out["input_size"], out["lr"] = name, fold, seed, isz, lr
    return out[["model", "fold", "seed", "region", "cutoff", "target_date", "yhat", "y_true", "input_size", "lr"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--patience", type=int, default=6, help="validation checks without improvement before stopping")
    ap.add_argument("--check-every", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grid-input", default=",".join(map(str, GRID_INPUT)))
    ap.add_argument("--grid-lr", default=",".join(map(str, GRID_LR)))
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    import torch
    accelerator = "cpu" if a.cpu or not torch.cuda.is_available() else "gpu"
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    store = out / "parts"
    store.mkdir(exist_ok=True)
    export = Path(a.export_dir)
    series = pd.read_csv(export / "series.csv")
    folds = json.loads((export / "folds.json").read_text())
    seeds = [int(s) for s in a.seeds.split(",")]
    cfgs = list(itertools.product([int(x) for x in a.grid_input.split(",")], [float(x) for x in a.grid_lr.split(",")]))

    def log(msg):
        print(msg, flush=True)

    log(f"reference_models: accelerator={accelerator}, torch {torch.__version__}, "
        f"folds={[f['label'] for f in folds]}, seeds={seeds}, grid={cfgs}")
    for meta in folds:
        end = meta.get("test_end") or series.date.max()
        panel = weekly_panel(series, end)
        for name in a.models.split(","):
            f_fc, f_cfg = store / f"{name}__{meta['label']}__forecasts.csv", store / f"{name}__{meta['label']}__config.csv"
            if f_fc.exists() and f_cfg.exists():
                continue
            fc, cfg = run_fold(name, panel, meta, cfgs, seeds, a.max_steps, a.patience, a.check_every, a.batch_size,
                               accelerator, log)
            cfg.to_csv(f_cfg, index=False)
            fc.to_csv(f_fc, index=False)
    parts = sorted(store.glob("*__forecasts.csv"))
    if not parts:
        sys.exit("no forecasts produced")
    pd.concat([pd.read_csv(p) for p in parts]).to_csv(out / "reference_forecasts.csv", index=False)
    pd.concat([pd.read_csv(p) for p in sorted(store.glob("*__config.csv"))]).to_csv(
        out / "reference_tuning.csv", index=False)
    log("done")


if __name__ == "__main__":
    main()
