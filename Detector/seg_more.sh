#!/usr/bin/env bash
# Ceiling of D-FINE-seg on the same 500 val images as our heads (the more-epochs step was dropped by the user, 2026-12-01).
# Run from Detector/: ./seg_more.sh [sizes...] > log/seg_more.log
set -u
PY=../.venv/bin/python
for s in ${@:-n s m l x}; do echo "ceiling500 $($PY seg.py eval $s --mode theirs --limit 500 2>&1 | tail -1)"; done
echo "===== done $(date +%H:%M)"
