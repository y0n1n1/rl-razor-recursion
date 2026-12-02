"""Causal test of the drift law: is forgetting a function of distance from the original model, whatever the method?

Each finished arm's final model is moved back toward the original in weight space,
theta(a) = theta_0 + a * (theta_final - theta_0), and re-evaluated with the training evaluator.
If SFT and GRPO models at equal KL-to-original forget equally, drift explains forgetting, not the method.
  python interp.py run --shard 3/8 runs [runs_seed20 ...]   -> <dir>/interp/<arm>.jsonl (resumable)
  python interp.py summary runs [runs_seed20 ...]           -> runs/analysis/interp.{md,png}
"""
import argparse
import glob
import json
import os

import torch

import core
import run
from diag import final_checkpoint

ALPHAS = (0.25, 0.5, 0.75)


def finished_arms(dirs, n_rounds):
    """(runs_dir, arm_dir, final checkpoint) for every arm that completed all rounds."""
    out = []
    for d in dirs:
        for arm_dir in sorted(p for p in glob.glob(os.path.join(d, "*")) if os.path.isdir(p)):
            ckpt = final_checkpoint(arm_dir, n_rounds)
            if ckpt:
                out.append((d, arm_dir, ckpt))
    return out


@torch.no_grad()
def interpolate(model, theta0, theta1, alpha):
    for name, p in model.named_parameters():
        p.copy_((theta0[name].float() + alpha * (theta1[name].float() - theta0[name].float())).to(p.dtype))


def run_shard(dirs, shard):
    k, n = map(int, shard.split("/"))
    specs = json.load(open(run.CONFIG_PATH))["tasks"]
    run.H["gen_batch"] = 64  # shares GPUs with training arms
    tok = core.load_tokenizer(run.MODEL)
    evaluator = run.Evaluator(tok, specs)
    orig = core.load_model(run.MODEL, trainable=False)
    theta0 = {name: p.detach().clone() for name, p in orig.named_parameters()}
    for d, arm_dir, ckpt in finished_arms(dirs, len(specs))[k::n]:
        out_path = os.path.join(d, "interp", os.path.basename(arm_dir) + ".jsonl")
        done = {json.loads(l)["alpha"] for l in open(out_path)} if os.path.exists(out_path) else set()
        todo = [a for a in ALPHAS if a not in done]
        if not todo:
            continue
        meta = {key: v for key, v in json.loads(open(os.path.join(arm_dir, "metrics.jsonl")).readline()).items()
                if key in ("arm", "method", "lr", "kl", "kl_ref", "seed")}
        model = core.load_model(ckpt, trainable=False)
        theta1 = {name: p.detach().clone() for name, p in model.named_parameters()}
        for a in todo:
            interpolate(model, theta0, theta1, a)
            row = dict(meta, alpha=a, eval=evaluator(model, {"orig": orig}))
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with open(out_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            run.log(meta["arm"], f"seed{meta['seed']}", f"alpha={a}", "gsm8k", row["eval"]["gsm8k"]["acc"])
        del model, theta1
        core.free()


def summary(dirs):
    """Retention drop vs KL-to-original along each arm's interpolation path (alpha 0..1)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from analyze import _family, color, r2

    rows = []
    for d in dirs:
        for path in glob.glob(os.path.join(d, "interp", "*.jsonl")):
            metrics = [json.loads(l) for l in open(os.path.join(d, os.path.basename(path)[:-6], "metrics.jsonl"))]
            base, final = metrics[0], max(metrics, key=lambda r: r["round"])
            points = [dict(final, alpha=1.0)] + [json.loads(l) for l in open(path)]
            for r in points:
                ev = r["eval"]
                rows.append(dict(arm=f'{r["arm"].removesuffix("_s1")}@seed{r["seed"]}', family=_family(r),
                                 alpha=r["alpha"], kl_orig=np.mean([v["orig"] for v in ev["kl"].values()]),
                                 gsm8k_drop=base["eval"]["gsm8k"]["acc"] - ev["gsm8k"]["acc"],
                                 mmlu_acc_drop=base["eval"]["mmlu"]["acc"] - ev["mmlu"]["acc"]))
    df = pd.DataFrame(rows).sort_values(["arm", "alpha"])
    df["retention_drop"] = (df["gsm8k_drop"] + df["mmlu_acc_drop"]) / 2
    out = os.path.join(dirs[0], "analysis")
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "interp.csv"), index=False)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for arm, g in df.groupby("arm"):
        ax.plot(g["kl_orig"], g["retention_drop"], "-o", ms=3, color=color(g["family"].iloc[0]), alpha=.7, label=arm)
    ax.set(xlabel="KL to original", ylabel="retention drop", title="weight interpolation toward the original")
    ax.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig4_interp.png"), dpi=130)

    with open(os.path.join(out, "interp.md"), "w") as f:
        f.write("# Weight interpolation toward the original\n\n")
        f.write(df.pivot_table(index="arm", columns="alpha", values="retention_drop").round(3).to_markdown() + "\n\n")
        f.write(f"Pooled R² (retention drop ~ KL to original): {r2(df['kl_orig'].values, df['retention_drop'].values):.3f}\n\n")
        for fam, g in df.groupby("family"):
            f.write(f"- {fam}: R² = {r2(g['kl_orig'].values, g['retention_drop'].values):.3f} (n={len(g)})\n")
    print(open(os.path.join(out, "interp.md")).read())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "summary"])
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--shard", default="0/1", help="k/n: this process handles every n-th arm starting at k")
    args = ap.parse_args()
    run_shard(args.dirs, args.shard) if args.cmd == "run" else summary(args.dirs)
