# HATCN-Ensemble

Code, data snapshots and result tables for

> Ehsan, H., Awan, M. Z., Jhangeer, A., Riha, L., Kubicek, J. **HATCN-Ensemble: A Hybrid Attention-Based Temporal
> Convolutional Network with Adaptive Ensemble Fusion for Multi-Regional Influenza-Like Illness Forecasting.**

Release **v2.0.0** (Zenodo DOI: [10.5281/zenodo.25187574](https://doi.org/10.5281/zenodo.25187574)). The earlier release v1.0.0 stays available under *Releases*.

## What is here

| Path | Content |
|---|---|
| `hatcn_fix_v15.py` | single, resumable script that runs every experiment of the paper (52 stages) |
| `src/` | the same modules in readable form (model, rolling-origin protocol, fusion, conformal methods, nowcast, audit, ablation, tables) |
| `data/` | weekly ILI snapshots of the four real benchmarks, see `DATA_SOURCES.md` |
| `results/` | all result tables of the reported run (`us/`, `ecdc/`, `tw/`, `ko/`, `supplement/`), plus `settings.json`, `environment.txt`, `run_summary.txt` |
| `docs/HOW_TO_RUN.md` | commands, run time, environments |
| `requirements.txt`, `requirements_nf.txt` | main environment; separate environment for the library reference models |

## Method in one paragraph

HATCN-Ensemble combines a hybrid attention-based temporal convolutional network with tree ensembles and a recurrent
expert. The experts are fused per forecast horizon with simplex-constrained stacking weights and a shrinkage factor
lambda toward the best validated expert, chosen on the validation block only. Forecasts are evaluated with a rolling
origin (input window 16 weeks, horizons 1 to 4, one week reporting delay, delta targets), paired moving-block bootstrap,
Diebold-Mariano tests with the Harvey correction and Holm adjustment, and three seeds.

## Benchmarks

CDC ILINet (10 HHS regions, 5 test seasons), ECDC ERVISS (10 countries, 2 seasons), Taiwan NIDSS (6 regions, 5 seasons)
and Korea KCDC (one national series, 12 seasons): 24 test seasons in total. Sources and citations: `DATA_SOURCES.md`.

## Quick start

    pip install -r requirements.txt
    python hatcn_fix_v15.py --check
    python hatcn_fix_v15.py --quick        # about 1 h, numbers are not meaningful
    python hatcn_fix_v15.py                # full run, 17.6 h on a laptop; resumable

Details: `docs/HOW_TO_RUN.md`. Python 3.12 was used (TensorFlow 2.19, pandas 2.2.3, numpy 2.1.3; full list in
`results/environment.txt`).

## Reproducing the tables

The result tables in `results/` come from one run with code version 14.0, seeds 42, 43, 44, 60 epochs, 100 trees and
1,000 bootstrap draws (`results/settings.json`). Re-running with the same settings regenerates them up to the
non-determinism of the deep-learning libraries across hardware.

## Notes

* The graph model is an adaptation of GATE-GNN to regression (the original solves node classification).
* PatchTST, Informer and TimesNet are the NeuralForecast library implementations, tuned per fold on the validation period.
* The Delphi API can change; Taiwan and Korea are paused sources, so their historical weeks are stable.

## Citation

See `CITATION.cff` (GitHub shows a "Cite this repository" button). Each release is archived at Zenodo; the DOI of all versions is [10.5281/zenodo.24664431](https://doi.org/10.5281/zenodo.24664431).

## License

MIT, see `LICENSE`.
