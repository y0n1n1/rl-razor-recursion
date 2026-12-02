"""Figures and a short summary from runs/*/metrics.jsonl (CPU only)."""
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {"grpo": "tab:blue", "grpokl": "tab:cyan", "grpoklprev": "tab:purple", "rft": "tab:green", "sft": "tab:red", "sftcot": "tab:orange"}


def _family(row):
    """Method name; KL-anchored GRPO also names its anchor and, if not the default 0.1, its coefficient."""
    if row["method"] == "grpo" and row["kl"] > 0:
        fam = "grpoklprev" if row.get("kl_ref") == "prev" else "grpokl"
        return fam if row["kl"] == 0.1 else f"{fam}{row['kl']:g}"
    return row["method"]


def arm_label(row):
    """Arm name without its seed suffix, plus the actual seed (replicates share a label stem)."""
    return f'{re.sub(r"_s[0-9]+$", "", row["arm"])}@seed{row["seed"]}'


def color(family):
    return COLORS[family.rstrip("0123456789.")]


def load(runs_dirs):
    """One row per (arm, seed, round>=1) with retention drops (positive = forgot) and KL measures."""
    rows = []
    paths = sorted(p for d in runs_dirs for p in glob.glob(os.path.join(d, "*", "metrics.jsonl")))
    for path in paths:
        recs = sorted((json.loads(l) for l in open(path) if l.strip()), key=lambda r: r["round"])
        recs = list({r["round"]: r for r in recs}.values())  # de-duplicate resumed rounds
        if not recs or recs[0]["round"] != 0:
            continue
        base, cum_prev, acc_after_learning = recs[0]["eval"], 0.0, {}
        for r in recs[1:]:
            ev = r["eval"]
            kl_orig = np.mean([v["orig"] for v in ev["kl"].values()])
            kl_prev = np.mean([v["prev"] for v in ev["kl"].values()])
            cum_prev += kl_prev
            acc_after_learning[r["trained_task"]] = ev["task"][r["trained_task"]]["acc"]
            learned = [acc_after_learning[t] - ev["task"][t]["acc"] for t in acc_after_learning if t != r["trained_task"]]
            new_gain = ev["task"][r["trained_task"]]["acc"] - base["task"][r["trained_task"]]["acc"]
            rows.append(dict(
                arm=arm_label(r), family=_family(r), lr=r["lr"], seed=r["seed"], round=r["round"], trained_task=r["trained_task"],
                gsm8k_drop=base["gsm8k"]["acc"] - ev["gsm8k"]["acc"],
                mmlu_acc_drop=base["mmlu"]["acc"] - ev["mmlu"]["acc"],
                mmlu_logp_drop=base["mmlu"]["logp_correct"] - ev["mmlu"]["logp_correct"],
                learned_task_drop=np.mean(learned) if learned else np.nan,
                new_task_gain=new_gain,
                kl_orig=kl_orig, kl_prev=kl_prev, cum_kl_prev=cum_prev,
                kl_orig_new_task=ev["kl"][r["trained_task"]]["orig"]))
    df = pd.DataFrame(rows)
    if len(df):
        df["retention_drop"] = (df["gsm8k_drop"] + df["mmlu_acc_drop"]) / 2
    return df


def r2(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3 or np.std(x[m]) == 0:
        return float("nan")
    return float(np.corrcoef(x[m], y[m])[0, 1] ** 2)


def main(runs_dir, extra_dirs=()):
    df = load([runs_dir, *extra_dirs])
    if df.empty:
        print("no completed rounds found in", runs_dir)
        return
    out = os.path.join(runs_dir, "analysis")
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "rounds.csv"), index=False)

    metrics = [("retention_drop", "GSM8K+MMLU acc drop"), ("gsm8k_drop", "GSM8K acc drop"),
               ("mmlu_logp_drop", "MMLU log p(correct) drop"), ("learned_task_drop", "earlier-task acc drop")]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
    for ax, (col, title) in zip(axes, metrics):
        for arm, g in df.groupby("arm"):
            ax.plot(g["round"], g[col], "-o", color=color(g["family"].iloc[0]), label=arm, alpha=.8)
        ax.axhline(0, color="k", lw=.5)
        ax.set(title=title, xlabel="round (one new task per round)")
    axes[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig1_forgetting_vs_round.png"), dpi=130)

    kls = [("kl_orig", "KL to ORIGINAL model"), ("kl_prev", "KL to PREVIOUS round"),
           ("cum_kl_prev", "cumulative per-round KL"), ("kl_orig_new_task", "KL to original, on new task (RL's Razor)")]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
    r2s = {}
    for ax, (col, title) in zip(axes, kls):
        for fam, g in df.groupby("family"):
            ax.scatter(g[col], g["retention_drop"], c=color(fam), label=fam, alpha=.8)
        r2s[col] = r2(df[col].values, df["retention_drop"].values)
        ax.set(title=f"{title}\nR²={r2s[col]:.2f}", xlabel=col, ylabel="retention drop")
    axes[0].legend()
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig2_forgetting_vs_kl.png"), dpi=130)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for arm, g in df.groupby("arm"):
        ax.plot(g["new_task_gain"].cumsum(), g["retention_drop"], "-o", color=color(g["family"].iloc[0]), label=arm)
    ax.set(xlabel="cumulative new-task accuracy gain", ylabel="retention drop", title="learning vs forgetting")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(out, "fig3_pareto.png"), dpi=130)

    fam_round = df.groupby(["family", "round"])[["retention_drop", "new_task_gain", "kl_orig"]].mean().unstack(0)
    gap = (fam_round["retention_drop"].get("sft") - fam_round["retention_drop"].get("grpo")) \
        if {"sft", "grpo"} <= set(df["family"]) else None
    slope = float(np.polyfit(gap.index, gap.values, 1)[0]) if gap is not None and len(gap.dropna()) >= 2 else float("nan")

    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("# Does RL's Razor survive recursion? — summary\n\n")
        f.write("## Retention drop by method family and round (positive = forgot)\n\n")
        f.write(fam_round["retention_drop"].round(3).to_markdown() + "\n\n")
        last = df[df["round"] == df["round"].max()]
        per_lr = last.groupby(["family", "lr"]).agg(
            n_seeds=("seed", "nunique"), retention_drop=("retention_drop", "mean"),
            retention_sd=("retention_drop", "std"), learned_task_drop=("learned_task_drop", "mean"),
            cum_new_gain=("new_task_gain", "mean"), kl_orig=("kl_orig", "mean"), cum_kl_prev=("cum_kl_prev", "mean"))
        f.write(f"## Final round ({int(df['round'].max())}) by family and learning rate, mean over seeds\n\n")
        f.write(per_lr.round(4).to_markdown() + "\n\n")
        f.write("## New-task accuracy gain by family and round\n\n" + fam_round["new_task_gain"].round(3).to_markdown() + "\n\n")
        f.write("## KL to original by family and round\n\n" + fam_round["kl_orig"].round(4).to_markdown() + "\n\n")
        if gap is not None:
            f.write("## SFT-minus-GRPO retention gap per round (RL's advantage)\n\n" + gap.round(3).to_markdown()
                    + f"\n\nSlope of gap over rounds: {slope:+.4f} per round "
                    "(negative = RL's advantage shrinks with recursion).\n\n")
        f.write("## Which KL predicts forgetting? (pooled over arms and rounds, linear R²)\n\n")
        for col, _ in kls:
            f.write(f"- {col}: R² = {r2s[col]:.3f}\n")
        f.write("\nFigures: fig1_forgetting_vs_round.png, fig2_forgetting_vs_kl.png, fig3_pareto.png; data: rounds.csv\n")
    print(open(os.path.join(out, "summary.md")).read())


if __name__ == "__main__":
    import sys
    dirs = sys.argv[1:] or [os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")]
    main(dirs[0], dirs[1:])  # e.g. python analyze.py runs runs_seed20
