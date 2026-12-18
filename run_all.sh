#!/usr/bin/env bash
# Full CPU pipeline. Each step is resumable; re-run this script after an interruption.
set -eo pipefail
cd "$(dirname "$0")"
PY=.venv/Scripts/python
mkdir -p logs

[ -f cache/index.csv ] || $PY src/preprocess.py 2>&1 | tee logs/preprocess.log

for m in mobilenetv2 vit densenet121; do
  [ -f cache/feat_$m.dim ] || $PY src/extract_features.py $m 2>&1 | tee -a logs/extract_$m.log
  [ -f "cache/head_$m.done" ] || $PY src/train_heads.py $m 2>&1 | tee logs/head_$m.log && touch "cache/head_$m.done"
done

$PY src/train_end2end.py --model custom_cnn --size 128 --epochs 10 --bs 64 --workers 3 2>&1 | tee -a logs/custom_cnn.log
$PY src/explain.py 2>&1 | tee logs/explain.log
$PY src/report.py 2>&1 | tee logs/report.log
