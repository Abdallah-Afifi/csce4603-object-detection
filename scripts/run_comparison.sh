#!/bin/sh
# The four comparison runs, one after another, all with the same epoch budget (fair comparison).
#   sh scripts/run_comparison.sh            # 60 epochs each (default)
#   EPOCHS=120 sh scripts/run_comparison.sh
# Re-running resumes each unfinished run from runs/<name>/last.pt; finished runs are skipped quickly.
set -e
cd "$(dirname "$0")/.."
EPOCHS=${EPOCHS:-60}
PY=${PY:-.venv/bin/python}
run() {  # run <config> <name>
  mkdir -p "runs/$2"
  echo "=== $2 ($1, $EPOCHS epochs) started $(date)"
  caffeinate -i "$PY" -u scripts/train.py --config "configs/$1" --out "runs/$2" --set train.epochs="$EPOCHS" \
    >> "runs/$2/train.log" 2>&1
  echo "=== $2 finished $(date)"
}
run centernet_voc5.yaml       A_centernet
run grid_voc5.yaml            C_grid
run centernet_voc5_noaug.yaml B_noaug
run grid_voc5_noaug.yaml      D_grid_noaug
