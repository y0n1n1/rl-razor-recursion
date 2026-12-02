#!/usr/bin/env bash
# Phase 4 on a fresh node: train the phase-4 arms (one per GPU) while, on the same GPUs, the existing final
# checkpoints are re-diagnosed; then diagnose the new arms and pack everything.
#   bash phase4.sh <dirs with finished runs...>     (resumable)
set -u
cd "$(dirname "$0")"
OLD=${*:-runs}
NGPU=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 8)
RRR_PHASE=4 RRR_RUNS=runs_p4 bash launch.sh > phase4.log 2>&1 &
sleep 120   # let launch.sh finish installing packages and caching data
mkdir -p runs_p4
for i in $(seq 0 $((NGPU - 1))); do
  CUDA_VISIBLE_DEVICES=$i nohup python diag.py run --shard "$i/$NGPU" $OLD > "runs_p4/diag_old_$i.log" 2>&1 &
done
wait
for i in $(seq 0 $((NGPU - 1))); do
  CUDA_VISIBLE_DEVICES=$i nohup python diag.py run --shard "$i/$NGPU" runs_p4 > "runs_p4/diag_new_$i.log" 2>&1 &
done
wait
python diag.py summary runs_p4 $OLD > runs_p4/diag_summary.log 2>&1
python analyze.py runs_p4 $OLD > runs_p4/analyze_all.log 2>&1
mkdir -p diag_all && for d in runs_p4 $OLD; do mkdir -p "diag_all/$(basename "$d")" && cp -r "$d/analysis/diag" "diag_all/$(basename "$d")/" 2>/dev/null; done
tar czf results_p4.tgz runs_p4/analysis runs_p4/*/metrics.jsonl runs_p4/*.log diag_all config.json
echo "ALL DONE -> results_p4.tgz"
