#!/usr/bin/env bash
# Follow-up on the node that holds the finished runs: KL-coefficient sweep (phase 3, one arm per GPU)
# and, sharing the same GPUs, weight interpolation of every finished arm toward the original model.
#   bash followup.sh runs runs_seed20     (directories with finished arms; resumable)
set -u
cd "$(dirname "$0")"
DIRS=${*:-runs}
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
RRR_PHASE=3 bash launch.sh > phase3.log 2>&1 &
for i in $(seq 0 $((NGPU - 1))); do
  CUDA_VISIBLE_DEVICES=$i nohup python interp.py run --shard "$i/$NGPU" $DIRS > "runs/interp_$i.log" 2>&1 &
done
wait
python interp.py summary $DIRS > runs/interp_summary.log 2>&1
python analyze.py $DIRS > runs/analyze_all.log 2>&1
tar czf results_followup.tgz runs*/analysis runs*/interp runs*/*/metrics.jsonl runs*/*.log config.json
echo "ALL DONE -> results_followup.tgz"
