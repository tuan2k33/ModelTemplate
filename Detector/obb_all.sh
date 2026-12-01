#!/usr/bin/env bash
# OBB from the final mask heads (no stride-4 branch): 3 ways on m, the default (search) on every other size, 500 val images.
# Run from Detector/: ./obb_all.sh > log/obb_all.log 2>&1
set -u
PY=../.venv/bin/python
for o in search extent moment; do echo "m obb-$o $($PY seg.py eval m --mode head --limit 500 --obb $o 2>&1 | tail -1)"; done
for s in n s l x; do echo "$s obb-search $($PY seg.py eval $s --mode head --limit 500 --obb search 2>&1 | tail -1)"; done
echo "== obb done $(date +%H:%M)"
