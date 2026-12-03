# Does RL's Razor survive recursion?

**[Write-up page](https://y0n1n1.github.io/rl-razor-recursion/)** · **[Paper (PDF)](paper/main.pdf)** · **[3-minute video](https://y0n1n1.github.io/rl-razor-recursion/#video)**

[![Watch the 3-minute explainer video](docs/img/video_poster.jpg)](https://y0n1n1.github.io/rl-razor-recursion/#video)

*Click the image to watch the explainer video (3 minutes, with sound). The file is [`docs/video.mp4`](docs/video.mp4); `video/` holds the source that renders it.*

**Result in one paragraph.** A 0.6B model taught six skills in a row forgets far more GSM8K with SFT on
short answers (61% to 5%) than with RL (44%), and that gap does not close over six rounds. But most of it is
answer format: a seven-token "Let's solve this step by step." prefix restores the SFT model to 50%, and SFT on
worked solutions forgets about as little as RL (0.12 vs 0.17) while drifting further in KL from the original
model. Forgetting of earlier skills is real, and a KL penalty to the previous round's model nearly removes
it (0.03 vs 0.14). One small model, six rounds.

## The experiment

RL's Razor (arXiv 2509.04259): in a single fine-tuning round, on-policy RL forgets less than SFT,
and forgetting is predicted by KL(new || base) measured on the new task. This repo tests whether that
holds when training is recursive: 6 rounds, each learning a new task starting from the previous round's model.

**Measured after every round:** accuracy on every task learned so far; GSM8K and MMLU retention;
KL to the *original* model; KL to the *previous* round's model.

**Arms** (full fine-tuning of Qwen3-0.6B, one per GPU): GRPO (2 learning rates + 1 extra seed), GRPO with
KL to the original model, rejection-sampling SFT on the model's own correct answers (2 learning rates),
and gold-answer SFT (2 learning rates). The learning-rate sweep lets you compare forgetting at matched
new-task gain.

**Questions answered by `runs/analysis/summary.md`:**
1. Does the SFT-minus-RL retention gap shrink over rounds (slope < 0)?
2. Which predicts forgetting better: KL to the original model, KL to the previous round, or cumulative KL?

## Run (8 GPUs)
```
bash launch.sh          # installs, calibrates (~5 min), runs all arms (~65 min), analyzes
bash status.sh          # progress, from another shell
```
Re-run `launch.sh` after a preemption to resume. `RRR_MINUTES=40 bash launch.sh` shortens the run.
The output is `results.tgz`.

## Follow-up (after phases 1-2): causal interpolation + KL-coefficient sweep

On the node that still holds the finished runs (final checkpoints are needed):

```
git pull && bash followup.sh runs runs_seed20
```

- `interp.py`: moves each finished arm's final model back toward the original (alpha = 0.25/0.5/0.75) and
  re-evaluates. Tests whether forgetting is a method-independent function of KL to the original.
- Phase 3 arms (`RRR_PHASE=3`): GRPO with KL coefficient 0.01 and 1.0, anchored to the original or the
  previous round, two seeds each.
- Output: `results_followup.tgz` (`runs/analysis/interp.md`, `fig4_interp.png`, combined `summary.md`).

## Phase 4: is RL's Razor here mostly about answer format?

Phases 1-2 showed that SFT on bare gold answers makes the model answer in ~12 tokens and drop GSM8K
from 0.63 to 0.03, while a 7-token step-by-step prefill restores 0.50 (`diag.py`). Phase 4 trains SFT on
gold answers *with* templated worked solutions (`tasks.worked_solution`), 3 seeds x 2 learning rates,
plus the previous-round KL anchor at coefficients 0.01 and 1.0:

```
cp config_phase1.json config.json && bash phase4.sh runs ../seed10-replicate/rl-razor-recursion/runs_seed20
```
While the arms train, `diag.py` re-tests every existing final checkpoint (GSM8K and each schedule task,
default vs prefilled); the new arms are diagnosed afterwards. Output: `results_p4.tgz`.
