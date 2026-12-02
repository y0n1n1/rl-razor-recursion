#!/usr/bin/env bash
# One command does everything: install, calibrate on GPU 0, launch one arm per GPU, analyze.
# Safe to re-run after a preemption: finished rounds are skipped, unfinished arms resume.
# Optional env: RRR_PHASE=2 (second batch of arms)  RRR_ARMS=a,b,c (explicit arms)  RRR_SEED_OFFSET=10 (fresh seeds)
#               RRR_RUNS=runs_seed10 (output dir)  RRR_MINUTES=45 (shorter run)
set -u
cd "$(dirname "$0")"
RUNS=${RRR_RUNS:-runs}
pip install -q -U "transformers>=4.56" datasets accelerate matplotlib scipy pandas tabulate
python -c "import torch,transformers;print('torch',torch.__version__,'transformers',transformers.__version__,'gpus',torch.cuda.device_count(),torch.cuda.get_device_name(0))"
huggingface-cli download Qwen/Qwen3-0.6B >/dev/null 2>&1 || python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-0.6B')"
python -c "import core; core.load_mmlu(1,0); core.load_gsm8k(1,0)"   # cache eval data once

mkdir -p "$RUNS"
[ -f config.json ] || python run.py calibrate 2>&1 | tee "$RUNS/calibrate.log"

ARMS=${RRR_ARMS:-$(python -c "import run; print(','.join(run.PHASE${RRR_PHASE:-1}))")}
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
i=0
for arm in ${ARMS//,/ }; do
  CUDA_VISIBLE_DEVICES=$((i % NGPU)) nohup python run.py train --arm "$arm" > "$RUNS/$arm.log" 2>&1 &
  i=$((i + 1))
done
echo "launched $i arms on $NGPU GPUs; monitor with: RRR_RUNS=$RUNS bash status.sh"
wait
python run.py analyze 2>&1 | tee "$RUNS/analyze.log"
tar czf "results_$RUNS.tgz" "$RUNS/analysis" "$RUNS"/*/metrics.jsonl "$RUNS"/*.log config.json
echo "ALL DONE -> results_$RUNS.tgz"
