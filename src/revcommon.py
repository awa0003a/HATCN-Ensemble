"""Shared helpers for the revision analyses: load saved predictions and run paired block tests on them."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

import hatcn_ensemble as H


def load_runs(root: Path) -> List[Dict]:
    """One dict per (fold, seed) from <root>/**/tables/predictions.npz written by hatcn_ensemble.py."""
    root = Path(root)
    runs = []
    for f in sorted(root.glob("**/seed_*/tables/predictions.npz")):
        z = np.load(f, allow_pickle=False)
        names = [str(n) for n in z["model_names"]]
        fold = next((p[5:] for p in f.parts if p.startswith("fold_")), "single")
        seed = int(re.search(r"seed_(\d+)", str(f)).group(1))
        r = {"fold": fold, "seed": seed, "dir": f.parent,
             "val": {n: z[f"val_{i}"] for i, n in enumerate(names)},
             "test": {n: z[f"test_{i}"] for i, n in enumerate(names)}}
        for tag in ("val", "test"):
            for k in ("y", "origin", "target", "region", "week"):
                r[f"{tag}_{k}"] = z[f"{tag}_{k}"]
        runs.append(r)
    if not runs:
        raise SystemExit(f"No predictions.npz below {root}. Run hatcn_ensemble.py (v14) first.")
    return runs


def sq_loss(y, p) -> np.ndarray:
    """Per-window mean squared error over horizons."""
    return np.mean((y - np.clip(p, 0, None)) ** 2, axis=1)


def paired_from_losses(loss_a, loss_b, origin, horizon=4, n_boot=1000, block=8, seed=73) -> Dict[str, float]:
    """RMSE(a) - RMSE(b) with a moving-block bootstrap CI and a Diebold-Mariano p-value. Negative = a is better.
    loss_* are per-window squared errors (already averaged over seeds when several seeds are used)."""
    idx = H.moving_block_indices(origin, n_boot, block, seed)
    diff = np.array([np.sqrt(loss_a[i].mean()) - np.sqrt(loss_b[i].mean()) for i in idx])
    obs = float(np.sqrt(loss_a.mean()) - np.sqrt(loss_b.mean()))
    p_boot = (1 + np.sum(np.abs(diff - diff.mean()) >= abs(obs))) / (len(diff) + 1)
    z = pd.DataFrame({"d": loss_a - loss_b, "t": pd.to_datetime(origin)}).groupby("t").d.mean().sort_index().to_numpy()
    n = len(z)
    dc = z - z.mean()
    lag = min(n - 1, max(horizon - 1, int(4 * (n / 100) ** (2 / 9))))
    lrv = dc @ dc / n + 2 * sum((1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / n for k in range(1, lag + 1))
    if lrv > 0:
        stat = z.mean() / np.sqrt(lrv / n) * np.sqrt(max((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n, 0))
        p_dm = float(2 * H.stats.t.sf(abs(stat), df=n - 1))
    else:
        p_dm = np.nan
    return {"rmse_difference": obs, "ci_lower": float(np.quantile(diff, .025)),
            "ci_upper": float(np.quantile(diff, .975)), "p_boot": float(min(1, p_boot)), "p_dm": p_dm}


def pooled_by_seed(runs, getter) -> Dict[int, tuple]:
    """seed -> (y, prediction, origin) concatenated over folds; getter(run) returns the test prediction."""
    out = {}
    for s in sorted({r["seed"] for r in runs}):
        rs = sorted([r for r in runs if r["seed"] == s], key=lambda r: str(r["test_origin"][0]))
        out[s] = (np.concatenate([r["test_y"] for r in rs]), np.concatenate([getter(r) for r in rs]),
                  np.concatenate([r["test_origin"] for r in rs]))
    return out


def seed_mean_loss(by_seed: Dict[int, tuple]):
    keys = sorted(by_seed)
    loss = np.mean([sq_loss(by_seed[s][0], by_seed[s][1]) for s in keys], axis=0)
    # nanmean: graph models have no forecast for dates on which a region is missing
    rmse = [float(np.sqrt(np.nanmean(sq_loss(by_seed[s][0], by_seed[s][1])))) for s in keys]
    return loss, by_seed[keys[0]][2], float(np.mean(rmse)), float(np.std(rmse, ddof=1)) if len(rmse) > 1 else 0.0
