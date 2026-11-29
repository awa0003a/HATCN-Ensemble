#!/usr/bin/env bash
# Reproduces the analyses of the manuscript. Run from the repository root:
#   bash scripts/run_all.sh real        # CDC ILINet: rolling-origin evaluation, stress tests, graph baseline,
#                                       #   clustering sweep, ARIMA/GRU baselines, conformal recalibration
#   bash scripts/run_all.sh synthetic   # synthetic panel: leakage audit, leak-free pipeline, same extra analyses
#   bash scripts/run_all.sh all
# Defaults (3 seeds, 60 epochs, 100 trees, 500 bootstrap draws) give a fast run. For the settings of the final
# tables use e.g.:  SEEDS=42,43,44 EPOCHS=120 TREES=200 BOOT=1000 bash scripts/run_all.sh all
set -euo pipefail
STEP="${1:-all}"
SEEDS="${SEEDS:-42,43,44}"; EPOCHS="${EPOCHS:-60}"; TREES="${TREES:-100}"; BOOT="${BOOT:-500}"
export TF_CPP_MIN_LOG_LEVEL=3
COMMON="--seeds ${SEEDS} --epochs ${EPOCHS} --rf-trees ${TREES} --bootstrap ${BOOT}"
SRC="$(dirname "$0")/../src"

if [[ "$STEP" == "real" || "$STEP" == "all" ]]; then
  echo "=== [real] main pipeline on CDC ILINet (downloads from Delphi Epidata, cached in cdc_snapshot.csv) ==="
  python "$SRC/hatcn_ensemble.py" --data-mode real_cdc --cache-csv cdc_snapshot.csv --drop-last-weeks 2 ${COMMON} \
      --output-dir flu_output_full 2>&1 | tee log_real_full.txt
  echo "=== [real] clustering sweep, ARIMA/GRU baselines, conformal recalibration ==="
  python "$SRC/extra_analyses.py" --tasks cluster,baselines,conformal --skip-prophet --data-mode real_cdc \
      --cache-csv cdc_snapshot.csv --drop-last-weeks 2 ${COMMON} \
      --existing-dir flu_output_full --output-dir flu_output_pending 2>&1 | tee log_real_pending.txt
fi

if [[ "$STEP" == "synthetic" || "$STEP" == "all" ]]; then
  echo "=== [synthetic] generate panel + leakage audit ==="
  python "$SRC/synthetic_audit.py" --out-dir syn_audit 2>&1 | tee log_syn_audit.txt
  echo "=== [synthetic] leak-free pipeline ==="
  python "$SRC/hatcn_ensemble.py" --data-mode csv --csv-path syn_audit/synthetic_paper_hhs.csv --eval-mode single ${COMMON} \
      --output-dir syn_output_full 2>&1 | tee log_syn_full.txt
  echo "=== [synthetic] clustering sweep, ARIMA/GRU baselines, conformal recalibration ==="
  python "$SRC/extra_analyses.py" --tasks cluster,baselines,conformal --skip-prophet --data-mode csv \
      --csv-path syn_audit/synthetic_paper_hhs.csv --eval-mode single ${COMMON} \
      --existing-dir syn_output_full --output-dir syn_pending 2>&1 | tee log_syn_pending.txt
fi
echo "Done."
