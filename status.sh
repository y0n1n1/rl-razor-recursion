#!/usr/bin/env bash
# Last progress line of every arm, plus GPU usage.
cd "$(dirname "$0")"
for f in ${RRR_RUNS:-runs}/*.log; do echo "== $f: $(grep -v -i warn "$f" | tail -1 | cut -c1-200)"; done
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
