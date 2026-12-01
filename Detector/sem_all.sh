#!/usr/bin/env bash
# Sem dense head (133 panoptic classes) on the frozen E of each size's seg head: smoke test, 1 epoch, 500-image score.
# Run from Detector/: ./sem_all.sh [sizes...] > log/sem_all.log
set -u
PY=../.venv/bin/python
$PY dense.py train sem n --split val --images 160 --eval-every 10 --val 20 --tag=-smoke > log/sem-smoke.log 2>&1 || { echo "SMOKE FAILED"; tail -5 log/sem-smoke.log; exit 1; }
grep "val(" log/sem-smoke.log | tail -1; rm -r weight/sem-n-smoke
for s in ${@:-n s m l x}; do
  echo "===== $s $(date +%H:%M)"
  $PY dense.py train sem $s --epochs 1 > log/train-sem-$s.log 2>&1; grep -E "val\(|Error|Killed" log/train-sem-$s.log | tail -2
  echo "final500 sem $($PY dense.py eval sem $s --limit 500 --show 6 2>&1 | tail -1)"
done
echo "===== done $(date +%H:%M)"
