#!/usr/bin/env bash
# One pass over every D-FINE size: feature engine, D-FINE-seg head, ceiling, 1 epoch of head training on the frozen detector, final scores.
# Run from Detector/: ./seg_all.sh [sizes...] > log/seg_all.log
set -u
PY=../.venv/bin/python
mkdir -p log
for s in ${@:-n s m l x}; do
  echo "===== $s $(date +%H:%M)"
  [ -s weight/dfine-$s/feat.engine ] || $PY -c "from model import export_features; from pathlib import Path; export_features('$s', Path('weight/dfine-$s/feat.onnx'))" 2>&1 | grep -E "Error|error"
  f=cache/dfine-seg/dfine_seg_${s}_coco.pt; [ -s $f ] || curl -sSfL -o $f https://huggingface.co/ArgoSA/D-FINE-seg/resolve/main/dfine_seg_${s}_coco.pt
  f=cache/dfine-seg/dfine_${s}_coco.pt; [ -s $f ] || curl -sSfL -o $f https://huggingface.co/ArgoSA/D-FINE-seg/resolve/main/dfine_${s}_coco.pt
  echo "ceiling200 $($PY seg.py eval $s --mode theirs --limit 200 2>&1 | tail -1)"
  $PY seg.py train $s --epochs 1 --batch 8 --lr 1e-3 --warmup 1000 --init > log/train-$s.log 2>&1; grep -E "val\(|Error|Killed|stop" log/train-$s.log
  for m in head init box; do echo "final500 $m $($PY seg.py eval $s --mode $m --limit 500 2>&1 | tail -1)"; done
done
echo "===== done $(date +%H:%M)"
