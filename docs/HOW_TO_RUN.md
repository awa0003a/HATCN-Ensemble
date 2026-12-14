# How to run

`hatcn_fix_v15.py` is one self-contained, resumable script. It carries the modules of `src/` inside itself (so it also
works when copied alone), unpacks them into `_hatcn_fix_code/` and runs the stages in order. `src/` in this repository is
the same code in readable form (`python hatcn_fix_v15.py --extract` regenerates it).

## Setup

    python -m venv .venv
    .venv\Scripts\activate            (Windows)   or   source .venv/bin/activate
    pip install -r requirements.txt

The CDC snapshot is found automatically in `data/cdc_ilinet_snapshot.csv`. Use `--cache-csv FILE` for another file.
Taiwan and Korea (and the CDC vintages for the backfill study) are downloaded from the Delphi Epidata API. A free API key
in the environment variable `DELPHI_EPIDATA_KEY` raises the rate limit. The ready-made Taiwan and Korea panels are in `data/`.

## Commands

    python hatcn_fix_v15.py --check          installation, GPU, Delphi reachability, snapshot found?
    python hatcn_fix_v15.py --quick          tiny end-to-end test of every stage (about 1 h, numbers meaningless)
    python hatcn_fix_v15.py                  the full run; run the same command again to resume after any stop
    python hatcn_fix_v15.py --list           all stages
    python hatcn_fix_v15.py --only us        only the stages of one benchmark (us, ecdc, tw, ko) or one group
    python hatcn_fix_v15.py --out DIR        results folder (default: ./hatcn_rev_v15)
    python hatcn_fix_v15.py --nf-cuda cu126  install the CUDA build of PyTorch for the reference models

Default profile: seeds 42, 43, 44; up to 60 epochs; 100 trees; 1,000 bootstrap draws; five US test seasons (2019-20,
2022-23, 2023-24, 2024-25, 2025-26).

## Reference models

The first run creates `_nf_env/` next to the script and installs PyTorch and NeuralForecast there (several GB, a separate
environment because NeuralForecast needs a newer pandas than the TensorFlow environment). PatchTST, Informer and TimesNet
are tuned on each fold's validation period (input length {16, 52} x learning rate {1e-3, 3e-4}); their forecasts are
checked against the main run's targets (maximum mismatch must stay below 0.001, otherwise the stage stops).
`--nf-python PATH` uses an existing environment instead.

The graph model is an adaptation of GATE-GNN to regression: the original code solves node classification.

## Time

The reported run (Acer Aspire 17, Core i5, 16 GB, CPU for TensorFlow, NVIDIA GPU for the PyTorch models) took 17.6 h
for all 52 stages. `us_main` 3.4 h, `us_ablation` 3.7 h, `us_ref_models` 1.9 h, Korea 3.3 h in total, Taiwan 2.9 h,
ECDC 1.1 h. `run_summary.txt` in the results folder lists every stage.

## Output

Each benchmark writes to `<out>/{us,ecdc,tw,ko}/`: `main/` (aggregate and rolling tables), `reference/`, `recent/`,
`ablation/`, `fusion/`, `conformal/`, `nowcast/`, `audit/`, `selection/`, `extras/` and for the US `backfill/`.
`<out>/supplement/` has 66 supplementary tables (CSV, LaTeX and, with openpyxl, an Excel workbook).
`send_results.zip` bundles the tables and logs.
