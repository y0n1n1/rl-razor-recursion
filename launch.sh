#!/usr/bin/env bash
# One command does everything: install, calibrate on GPU 0, launch one arm per GPU, analyze.
# Safe to re-run after a preemption: finished rounds are skipped, unfinished arms resume.
set -u
cd "$(dirname "$0")"
pip install -q -U "transformers>=4.56" datasets accelerate matplotlib scipy pandas tabulate
python -c "import torch,transformers;print('torch',torch.__version__,'transformers',transformers.__version__,'gpus',torch.cuda.device_count(),torch.cuda.get_device_name(0))"
huggingface-cli download Qwen/Qwen3-0.6B >/dev/null 2>&1 || python -c "from huggingface_hub import snapshot_download as s; s('Qwen/Qwen3-0.6B')"
python -c "import core; core.load_mmlu(1,0); core.load_gsm8k(1,0)"   # cache eval data once

mkdir -p runs
[ -f config.json ] || python run.py calibrate 2>&1 | tee runs/calibrate.log

ARMS=$(python -c "import run; print(' '.join(run.ARMS))")
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
i=0
for arm in $ARMS; do
  CUDA_VISIBLE_DEVICES=$((i % NGPU)) nohup python run.py train --arm "$arm" > "runs/$arm.log" 2>&1 &
  i=$((i + 1))
done
echo "launched $i arms on $NGPU GPUs; monitor with: bash status.sh"
wait
python run.py analyze 2>&1 | tee runs/analyze.log
tar czf results.tgz runs/analysis runs/*/metrics.jsonl runs/*.log config.json
echo "ALL DONE -> results.tgz"
