"""Images for the X thread: one PNG per post, written to thread/img/. Every number is read from results/.

Usage: python figs.py
"""
import os
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path += [os.path.join(HERE, "..", "paper"), os.path.join(HERE, "..")]
import stats  # noqa: E402  (paper/stats.py: diagnostic loader)
import tasks  # noqa: E402

RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "img")
BG, INK, MUTED, RULE = "#F5F3EE", "#0A0A0A", "#6B6860", "#D8D4CA"
COLOR = {"base": "#8A867C", "sft": "#FF4D00", "sftcot": "#B8860B", "rft": "#7A5C99",
         "grpo": "#1F5FBF", "grpokl": "#5B8DEF", "grpoklprev": "#0E8A6D"}
NAME = {"base": "Original model", "sft": "SFT, short answers", "sftcot": "SFT, worked solutions",
        "rft": "Self-SFT", "grpo": "RL (GRPO)", "grpokl": "RL + KL to original",
        "grpoklprev": "RL + KL to previous round"}
LR = 3e-6  # the learning rate shared by every method in the headline comparison
FOOT = "Qwen3-0.6B · 6 sequential tasks · 3 seeds per method · github.com/y0n1n1/rl-razor-recursion"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK, "figure.facecolor": BG,
    "axes.facecolor": BG, "savefig.facecolor": BG, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": RULE, "grid.linewidth": .8, "axes.axisbelow": True,
    "legend.frameon": False,
})


def canvas(title, subtitle, ncols=1, **grid):
    """A 1600x900 figure with a headline, a one-line takeaway and `ncols` axes below them."""
    fig, axes = plt.subplots(1, ncols, figsize=(16, 9), dpi=100, squeeze=False, gridspec_kw=grid)
    fig.subplots_adjust(left=.07, right=.96, top=.76, bottom=.14, wspace=.28)
    fig.text(.07, .93, title, fontsize=30, fontweight="bold", va="top")
    fig.text(.07, .845, subtitle, fontsize=16, color=MUTED, va="top")
    fig.text(.07, .035, FOOT, fontsize=11, color=MUTED)
    return fig, list(axes[0])


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".png"))
    plt.close(fig)


def plain(text, width):
    """Model text for display: wrapped, with `$` escaped so matplotlib does not read it as maths."""
    lines = [textwrap.fill(l, width) for l in text.strip().splitlines() if l.strip()]
    return "\n".join(lines).replace("$", r"\$")


def panel(ax, heading, body, color, size=13):
    """Turn an axes into a text card with a coloured heading."""
    ax.set_axis_off()
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fc="white", ec=RULE, lw=1.5))
    ax.add_patch(plt.Rectangle((0, .0), .012, 1, transform=ax.transAxes, fc=color, ec="none"))
    ax.text(.045, .93, heading, transform=ax.transAxes, fontsize=15, fontweight="bold", color=color, va="top",
            linespacing=1.35)
    ax.text(.045, .87 - .075 * heading.count("\n") - .08, body, transform=ax.transAxes, fontsize=size, family="DejaVu Sans Mono", va="top",
            linespacing=1.45)


def paired_bars(ax, groups, left, right, colors, labels):
    """Two bars per group (hatched = second condition), each labelled with its value."""
    x = np.arange(len(groups))
    for vals, off, hatch in ((left, -.2, None), (right, .2, "///")):
        bars = ax.bar(x + off, vals, .38, color=colors, hatch=hatch, edgecolor=BG, linewidth=1.5)
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=14, fontweight="bold")
    ax.set_xticks(x, groups, fontsize=14)
    ax.bar([0], [0], color=MUTED, label=labels[0])
    ax.bar([0], [0], color=MUTED, hatch="///", edgecolor=BG, label=labels[1])
    ax.legend(loc="upper right", fontsize=13)
    ax.grid(axis="x", visible=False)


def seed_bars(ax, final, families, column, ylabel):
    """Mean bar per method with one dot per seed."""
    for i, fam in enumerate(families):
        v = final[final.family == fam][column]
        ax.bar(i, v.mean(), .6, color=COLOR[fam])
        ax.scatter([i] * len(v), v, color=INK, s=36, zorder=3)
        ax.text(i, max(v.max(), 0) + .02, f"{v.mean():.2f}", ha="center", fontsize=15, fontweight="bold")
    ax.set_xticks(range(len(families)), [NAME[f].replace(", ", ",\n").replace(" + ", "\n+ ") for f in families])
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)


def load():
    rounds = pd.read_csv(os.path.join(RES, "rounds.csv"))
    task_acc = pd.read_csv(os.path.join(RES, "task_acc.csv"))
    diag = stats.load_diag()
    return rounds, task_acc, diag


def diag_mean(diag, fam, lr=LR):
    return diag[(diag.family == fam) & np.isclose(diag.lr, lr)].mean(numeric_only=True)


def fig_hook(diag):
    base = diag[diag.model == "base"].iloc[0]
    rows = [base, diag_mean(diag, "grpo"), diag_mean(diag, "sft")]
    fig, (ax,) = canvas("It didn't forget maths. It stopped showing its work.",
                        "GSM8K accuracy after six rounds of training on short-answer tasks, with and without "
                        "a 7-token reply prefix")
    paired_bars(ax, ["Original model", "After RL (GRPO)", "After SFT on short answers"],
                [r.gsm_default for r in rows], [r.gsm_prefilled for r in rows],
                [COLOR["base"], COLOR["grpo"], COLOR["sft"]],
                ["Default reply", "Reply prefilled with \"Let's solve this step by step.\""])
    ax.set_ylabel("GSM8K accuracy")
    ax.set_ylim(0, .85)
    save(fig, "01_hook")


def fig_compare():
    rows = [("", "RL's Razor (Shenfeld et al., ICLR 2026)", "This study"),
            ("Training rounds", "1 (each model fine-tuned once from the base)", "6, each starting from the last checkpoint"),
            ("Model", "Qwen2.5-3B-Instruct, OpenVLA-7B", "Qwen3-0.6B, full fine-tuning"),
            ("New tasks", "Maths, science Q&A, tool use, robot pick-and-place",
             "Multiply, sort, binary, digit sum,\ncount letters, second largest"),
            ("SFT targets", "Reasoning chains from a stronger model", "Short answers; worked solutions as a control"),
            ("Forgetting tests", "HellaSwag, TruthfulQA, MMLU, Winogrande,\nIFEval, HumanEval",
             "GSM8K (generated answers), MMLU,\nand every earlier task"),
            ("Claim tested", "KL to the base model on the new task\npredicts forgetting",
             "Does that still hold when the starting\nmodel changes every round?")]
    fig, (ax,) = canvas("One round of training vs. six in a row",
                        "What the original result tested, and what changes in a recursive loop")
    ax.set_axis_off()
    xs, top, step = (0, .2, .62), .97, .15
    for i, row in enumerate(rows):
        y = top - i * step
        for x, cell, col in zip(xs, row, (MUTED, INK, COLOR["sft"] if i == 0 else INK)):
            ax.text(x, y, cell, transform=ax.transAxes, va="top", color=col,
                    fontsize=16 if i else 17, fontweight="bold" if i == 0 or x == 0 else "normal")
        ax.plot([0, 1], [y + .03, y + .03], transform=ax.transAxes, color=RULE, lw=1, clip_on=False)
    save(fig, "02_one_round_vs_six")


def fig_setup(task_acc):
    cfg = stats.json.load(open(os.path.join(HERE, "..", "config_phase1.json")))["tasks"]
    title = {"mul": "Multiply", "sort": "Sort", "binary": "To binary", "digit_sum": "Digit sum",
             "count_char": "Count letters", "second_largest": "Second largest"}
    fig, axes = canvas("Six skills, taught one after another",
                       "Each round trains one new task, starting from the previous round's model. "
                       "Real questions from the training data.", ncols=6)
    fig.subplots_adjust(wspace=.08, bottom=.2)
    after = task_acc[task_acc.trained_task == task_acc.task].groupby("task").acc.mean()
    for r, (ax, t) in enumerate(zip(axes, cfg), start=1):
        q, a = tasks.make_split(t["task"], t["level"], 1, 123)[0]
        body = (plain(q.split("\n")[0], 19) + f"\n\n→ {plain(a, 19)}\n\n"
                f"correct before:\n  {t['base_acc']:.0%}\nright after\ntraining (mean):\n  {after[t['task']]:.0%}")
        panel(ax, f"Round {r}\n{title[t['task']]}", body, COLOR["grpo"], size=11.5)
    fig.text(.07, .12, "After every round: GSM8K word problems (never trained), MMLU, and all six tasks are re-tested.",
             fontsize=15)
    save(fig, "03_setup")


def fig_methods():
    q, a = tasks.make_split("mul", 0, 1, 123)[0]
    rows = [("Method", "What the model is trained on", "Reference model for the KL penalty"),
            (NAME["sft"], f"The gold answer:  <answer>{a}</answer>", "none"),
            (NAME["rft"] + " (RFT)", "Its own sampled replies, correct ones only", "none"),
            (NAME["grpo"], "8 own replies per question, weighted by\nreward (1 if correct) minus the group mean", "none"),
            (NAME["grpokl"], "Same as RL", "the original model, every round"),
            (NAME["grpoklprev"], "Same as RL", "the model from the previous round")]
    fig, (ax,) = canvas("Five ways to teach the same task",
                        f"Example question: \"{q.splitlines()[0]}\"   ·   learning rates 1e-6, 3e-6, 1e-5   ·   "
                        "24 runs here, 32 with the later control arms")
    ax.set_axis_off()
    fams = [None, "sft", "rft", "grpo", "grpokl", "grpoklprev"]
    for i, (row, fam) in enumerate(zip(rows, fams)):
        y = .97 - i * .165
        for x, cell in zip((0, .3, .72), row):
            ax.text(x, y, cell, transform=ax.transAxes, va="top", fontsize=16,
                    color=MUTED if i == 0 else (COLOR[fam] if x == 0 else INK),
                    fontweight="bold" if i == 0 or x == 0 else "normal",
                    family="DejaVu Sans Mono" if (i, x) == (1, .3) else "DejaVu Sans")
        ax.plot([0, 1], [y + .035, y + .035], transform=ax.transAxes, color=RULE, lw=1, clip_on=False)
    save(fig, "04_methods")


def fig_gap(rounds):
    fig, (ax,) = canvas("The gap doesn't close in six rounds",
                        "Change in GSM8K accuracy after each round, same learning rate (3e-6). "
                        "Thin lines are seeds, thick lines the mean.")
    means = {}
    for fam in ("grpo", "sft"):
        d = rounds[(rounds.family == fam) & np.isclose(rounds.lr, LR)]
        for _, s in d.groupby("seed"):
            ax.plot(s["round"], -s.gsm8k_drop, color=COLOR[fam], lw=1.2, alpha=.45)
        means[fam] = -d.groupby("round").gsm8k_drop.mean()
        ax.plot(means[fam].index, means[fam], color=COLOR[fam], lw=4, marker="o", ms=9, label=NAME[fam])
    for r in means["sft"].index:
        gap = means["grpo"][r] - means["sft"][r]
        ax.annotate("", (r + .06, means["sft"][r]), (r + .06, means["grpo"][r]),
                    arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1.2))
        ax.text(r + .1, (means["sft"][r] + means["grpo"][r]) / 2, f"gap {gap:.2f}", color=MUTED, fontsize=13, va="center")
    ax.axhline(0, color=INK, lw=1)
    ax.text(1, .012, "original model", fontsize=12, color=MUTED)
    ax.set_xlabel("Round (one new task each)")
    ax.set_ylabel("GSM8K accuracy change vs. original")
    ax.set_xlim(.8, 6.75)
    ax.set_ylim(-.62, .16)
    ax.legend(loc="upper right", ncols=2, fontsize=14)
    save(fig, "05_gap_over_rounds")


def fig_outputs(diag):
    i = 2  # the third logged GSM8K sample: the original and the prefilled SFT model both solve it
    d = {m: stats.json.load(open(os.path.join(RES, "diag", "main", m + ".json"))) for m in ("base", "sft_lr3e-6")}
    base, sft = d["base"]["gsm8k/default"], d["sft_lr3e-6"]["gsm8k/default"]
    pre = d["sft_lr3e-6"]["gsm8k/prefilled"]
    fig, axes = canvas("Same question, same model family, three replies",
                       "GSM8K: \"Grace weighs 125 pounds. Alex weighs 2 pounds less than 4 times what Grace weighs.\n"
                       "What are their combined weights?\"  Correct answer: 623.", ncols=3)
    fig.subplots_adjust(wspace=.06, bottom=.1, top=.74)
    cards = [(f"Original model\nmean reply {base['mean_tokens']:.0f} tokens\naccuracy {base['acc']:.0%}",
              "[...]\n" + base["samples"][i][-230:], COLOR["base"]),
             (f"After SFT on short answers\nmean reply {sft['mean_tokens']:.0f} tokens\naccuracy {sft['acc']:.0%}\n"
              f"{sft['frac_short_lt30']:.0%} of replies under 30 tokens",
              "\n" + sft["samples"][i], COLOR["sft"]),
             (f"Same SFT model, reply prefilled\naccuracy {pre['acc']:.0%}",
              "Let's solve this step by step.\n" + pre["samples"][i], COLOR["grpo"])]
    for ax, (head, body, col) in zip(axes, cards):
        panel(ax, head, plain(body.replace("\\text", "").replace("\\boxed", "boxed"), 40), col, size=11.5)
    save(fig, "06_real_outputs")


def fig_worked(rounds, diag):
    q, a = tasks.make_split("mul", 0, 1, 123)[0]
    fig, axes = canvas("Teach the working, and SFT forgets about as little as RL",
                       "Left: the two SFT targets for one real question. Right: GSM8K accuracy lost after six rounds.",
                       ncols=2, width_ratios=[1, 1.15])
    axes[0].set_axis_off()
    for y, fam, target in ((.52, "sft", f"<answer>{a}</answer>"),
                           (0, "sftcot", plain(tasks.worked_solution(q, a), 38))):
        sub = axes[0].inset_axes([0, y, 1, .46])
        panel(sub, f"{NAME[fam]}\n" + q.splitlines()[0], "\n" + target, COLOR[fam], size=12.5)
    final = rounds[(rounds["round"] == 6) & np.isclose(rounds.lr, LR)]
    seed_bars(axes[1], final, ["sft", "sftcot", "grpo"], "gsm8k_drop", "GSM8K accuracy lost (lower is better)")
    w = diag_mean(diag, "sftcot")
    axes[1].text(.98, .95, f"Worked-solution SFT scores {w.gsm_default:.2f} by default and "
                 f"{w.gsm_prefilled:.2f} with the prefix:\nit never stopped reasoning.",
                 transform=axes[1].transAxes, ha="right", va="top", fontsize=13, color=MUTED)
    axes[1].set_ylim(-.05, .75)
    save(fig, "07_worked_solutions")


def fig_kl(rounds):
    final = rounds[(rounds["round"] == 6) & np.isclose(rounds.lr, LR)]
    fig, (ax,) = canvas("More drift from the original, less forgetting",
                        "Each dot is one run after six rounds (lr 3e-6). If KL on the new task set forgetting, "
                        "dots further right would sit higher.")
    for fam in ("sft", "sftcot", "rft", "grpo", "grpokl", "grpoklprev"):
        d = final[final.family == fam]
        ax.scatter(d.kl_orig_new_task, d.gsm8k_drop, s=190, color=COLOR[fam], edgecolor=BG, lw=1.5,
                   label=f"{NAME[fam]}  (mean KL {d.kl_orig_new_task.mean():.2f}, drop {d.gsm8k_drop.mean():.2f})")
    ax.axhline(0, color=INK, lw=1)
    ax.set_xlabel("KL to the original model on new-task prompts (RL's Razor's predictor)")
    ax.set_ylabel("GSM8K accuracy lost")
    ax.legend(loc="center left", bbox_to_anchor=(.0, .62), fontsize=13)
    r2, lo, hi = stats.json.load(open(os.path.join(HERE, "..", "paper", "stats.json")))["r2"]["retention_drop~kl_orig_new_task"]
    ax.text(.01, .97, f"Across all 32 runs and all rounds: R² = {r2:.2f} (95% CI {lo:.2f}–{hi:.2f})",
            transform=ax.transAxes, va="top", fontsize=13, color=MUTED)
    save(fig, "08_kl_vs_forgetting")


def fig_tasks(task_acc):
    d = task_acc[task_acc.run.str.contains("sftcot_lr3e-6")]
    order = list(d[d["round"] > 0].sort_values("round").trained_task.unique())
    fig, (ax,) = canvas("Multiplication collapsed, then came back on its own",
                        "Worked-solution SFT (lr 3e-6): accuracy on the first two tasks as later tasks are trained. "
                        "Thin lines are seeds.")
    for task, col in (("mul", COLOR["sft"]), ("sort", COLOR["grpo"])):
        t = d[d.task == task]
        for _, s in t.groupby("run"):
            ax.plot(s["round"], s.acc, color=col, lw=1.2, alpha=.45)
        m = t.groupby("round").acc.mean()
        ax.plot(m.index, m, color=col, lw=4, marker="o", ms=9,
                label={"mul": "Multiplication (trained in round 1)", "sort": "Sorting (trained in round 2)"}[task])
        if task == "mul":
            for r in (3, 4, 5, 6):
                ax.text(r, m[r] + (.05 if m[r] > .5 else -.1), f"{m[r]:.0%}", ha="center", fontsize=14, fontweight="bold", color=col)
    names = {"mul": "multiply", "sort": "sort", "binary": "binary", "digit_sum": "digit sum",
             "count_char": "count letters", "second_largest": "second largest"}
    ax.set_xticks(range(7), ["original"] + [f"round {i + 1}\ntrains {names[t]}" for i, t in enumerate(order)])
    ax.axvspan(3.5, 4.5, color=RULE, alpha=.6, zorder=0)
    ax.set_ylabel("Accuracy")
    ax.set_ylim(-.03, 1.15)
    ax.legend(loc="upper left", ncols=2, fontsize=14)
    save(fig, "09_reversible_forgetting")


def fig_anchor(rounds):
    lr3 = rounds[np.isclose(rounds.lr, LR)]
    final = lr3[lr3["round"] == 6]
    gain = lr3.groupby(["family", "seed"], as_index=False).new_task_gain.mean()
    fams = ["grpo", "grpokl", "grpoklprev"]
    fig, axes = canvas("Anchor each round to the previous model, not the original",
                       "Same RL method, different reference for the KL penalty. Dots are seeds.", ncols=2)
    seed_bars(axes[0], final, fams, "learned_task_drop", "Accuracy lost on earlier tasks (lower is better)")
    seed_bars(axes[1], gain, fams, "new_task_gain", "Accuracy gained on each new task (higher is better)")
    axes[0].set_ylim(0, .3)
    axes[1].set_ylim(0, 1)
    save(fig, "10_previous_round_anchor")


def fig_failed(diag):
    fig, axes = canvas("What didn't work",
                       "Left: at learning rate 1e-5 the damage is real and the prefix recovers nothing. "
                       "Right: anchoring to the original model, seed by seed.", ncols=2)
    fams = ["sft", "sftcot", "rft"]
    hi = [diag_mean(diag, f, 1e-5) for f in fams]
    paired_bars(axes[0], [NAME[f].replace(", ", ",\n") for f in fams], [r.gsm_default for r in hi],
                [r.gsm_prefilled for r in hi], [COLOR[f] for f in fams], ["Default reply", "With prefix"])
    base = diag[diag.model == "base"].iloc[0].gsm_default
    axes[0].axhline(base, color=MUTED, ls="--", lw=1.5)
    axes[0].text(-.45, base + .012, f"original model {base:.2f}", color=MUTED, fontsize=12)
    axes[0].set_ylabel("GSM8K accuracy, lr 1e-5")
    axes[0].set_ylim(0, .85)
    kl = diag[(diag.family == "grpokl")].sort_values("model")
    seeds = [m.split("_s")[-1] if "_s" in m else "0" for m in kl.model]
    paired_bars(axes[1], [f"seed {s}" for s in seeds], list(kl.gsm_default), list(kl.gsm_prefilled),
                [COLOR["grpokl"]] * len(kl), ["Default reply", "With prefix"])
    axes[1].axhline(base, color=MUTED, ls="--", lw=1.5)
    axes[1].set_ylabel("GSM8K accuracy, RL + KL to original")
    axes[1].set_ylim(0, .85)
    save(fig, "11_what_didnt_work")


def main():
    rounds, task_acc, diag = load()
    fig_hook(diag)
    fig_compare()
    fig_setup(task_acc)
    fig_methods()
    fig_gap(rounds)
    fig_outputs(diag)
    fig_worked(rounds, diag)
    fig_kl(rounds)
    fig_tasks(task_acc)
    fig_anchor(rounds)
    fig_failed(diag)


if __name__ == "__main__":
    main()
