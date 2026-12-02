"""Every number and figure in the paper, from ../results (rounds.csv, task_acc.csv, diagnostic JSONs).
  python stats.py                    -> figs/*.pdf and stats.json, plus a printed report
  python stats.py export RUNDIR...   -> ../results/task_acc.csv (per-task accuracy after every round)
"""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FIGS = os.path.join(HERE, "figs")
RNG = np.random.default_rng(0)
LABEL = {"sft": "SFT (bare answers)", "sftcot": "SFT (worked solutions)", "rft": "Self-SFT (RFT)",
         "grpo": "GRPO", "grpokl": "GRPO + KL(orig)", "grpoklprev": "GRPO + KL(prev)",
         "grpoklprev0.01": "GRPO + KL(prev), $\\beta$=0.01", "grpoklprev1": "GRPO + KL(prev), $\\beta$=1"}
COLOR = {"sft": "tab:red", "sftcot": "tab:orange", "rft": "tab:green", "grpo": "tab:blue",
         "grpokl": "tab:purple", "grpoklprev": "tab:cyan", "grpoklprev0.01": "tab:cyan", "grpoklprev1": "tab:cyan"}
SHORT = {"sft": "SFT", "sftcot": "SFT\nworked", "rft": "Self-SFT", "grpo": "GRPO", "grpokl": "+KL\norig",
         "grpoklprev": "+KL\nprev"}
MAIN = ["sft", "sftcot", "rft", "grpo", "grpokl", "grpoklprev"]
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": .3, "figure.dpi": 150})


def r2(x, y):
    return float(np.corrcoef(x, y)[0, 1] ** 2)


def cluster_boot_r2(df, x, y, n=2000):
    """95% interval for pooled R^2, resampling whole runs (arm x seed) to respect within-run correlation."""
    runs = df["arm"].unique()
    groups = {a: g for a, g in df.groupby("arm")}
    vals = []
    for _ in range(n):
        s = pd.concat([groups[a] for a in RNG.choice(runs, len(runs))])
        vals.append(r2(s[x], s[y]))
    return np.percentile(vals, [2.5, 97.5]).tolist()


def load_diag():
    rows = []
    for sub in ("main", "p4"):
        for p in glob.glob(os.path.join(RES, "diag", sub, "*.json")):
            name = os.path.basename(p)[:-5]
            if name == "base" and sub == "p4":
                continue
            d = json.load(open(p))
            tasks = sorted({k.split("/")[0] for k in d if "/" in k} - {"gsm8k"})
            row = dict(model=name)
            for m in ("default", "prefilled"):
                row[f"gsm_{m}"] = d[f"gsm8k/{m}"]["acc"]
                row[f"tok_{m}"] = d[f"gsm8k/{m}"]["mean_tokens"]
                row[f"short_{m}"] = d[f"gsm8k/{m}"]["frac_short_lt30"]
                row[f"task_{m}"] = np.mean([d[f"{t}/{m}"]["acc"] for t in tasks])
            row["sample_default"] = d["gsm8k/default"]["samples"][0]
            row["sample_prefilled"] = d["gsm8k/prefilled"]["samples"][0]
            rows.append(row)
    # the expanded (v2) diagnostic OOMed on the seed-20 checkpoints; their GSM8K-only v1 diagnostic stands in
    d = json.load(open(os.path.join(RES, "diag_v1", "seed20.json")))
    for k, v in d.items():
        if k == "base":
            continue
        rows.append(dict(model=k.split("/")[1] + "_s20",
                         **{f"gsm_{m}": v[m]["acc"] for m in v}, **{f"tok_{m}": v[m]["mean_tokens"] for m in v},
                         **{f"short_{m}": v[m]["frac_short_lt30"] for m in v}))
    df = pd.DataFrame(rows)
    stem = df["model"].str.replace(r"_s\d+$", "", regex=True)
    df["family"] = stem.str.replace(r"_lr.*$", "", regex=True)
    df["lr"] = stem.str.extract(r"_lr(.*)$")[0].astype(float)
    return df


def export_task_acc(run_dirs):
    rows = []
    for rd in run_dirs:
        for p in sorted(glob.glob(os.path.join(rd, "*", "metrics.jsonl"))):
            run = f"{os.path.basename(os.path.normpath(rd))}/{os.path.basename(os.path.dirname(p))}"
            for line in open(p):
                r = json.loads(line)
                ev = r.get("eval", r)
                if "task" in ev:
                    rows += [dict(run=run, round=r["round"], trained_task=r.get("trained_task"), task=t, acc=v["acc"])
                             for t, v in ev["task"].items()]
    pd.DataFrame(rows).to_csv(os.path.join(RES, "task_acc.csv"), index=False)
    print(f"{len(rows)} rows from {len({r['run'] for r in rows})} runs")


def main():
    S = {}
    df = pd.read_csv(os.path.join(RES, "rounds.csv"))
    fin = df[df["round"] == df["round"].max()]

    # ---- final-round table: mean, min, max over seeds
    cols = ["gsm8k_drop", "mmlu_acc_drop", "mmlu_logp_drop", "learned_task_drop", "new_task_gain",
            "kl_orig", "kl_orig_new_task", "kl_prev", "cum_kl_prev"]
    g = fin.groupby(["family", "lr"])
    tab = g[cols].mean().join(g["seed"].nunique().rename("n"))
    for c in ["gsm8k_drop", "learned_task_drop", "kl_orig_new_task"]:
        tab[c + "_min"], tab[c + "_max"] = g[c].min(), g[c].max()
    # mean new-task gain over all 6 rounds (plasticity), not only the last task
    tab["mean_new_gain"] = df.groupby(["family", "lr"])["new_task_gain"].mean()
    S["final"] = {f"{f}|{lr:g}": {k: (round(v, 4) if isinstance(v, float) else int(v)) for k, v in r.items()}
                  for (f, lr), r in tab.iterrows()}
    S["seeds"] = {f"{f}|{lr:g}": sorted(gg["seed"].unique().tolist()) for (f, lr), gg in g}
    print(tab[["n", "gsm8k_drop", "gsm8k_drop_min", "gsm8k_drop_max", "mmlu_acc_drop", "mmlu_logp_drop",
               "learned_task_drop", "mean_new_gain", "kl_orig", "kl_orig_new_task"]].round(3).to_string())

    # ---- predictors of forgetting (pooled over all runs and rounds), cluster-bootstrap CIs
    S["r2"] = {}
    for y in ["retention_drop", "gsm8k_drop", "learned_task_drop"]:
        d = df.dropna(subset=[y])
        for x in ["kl_orig", "kl_orig_new_task", "kl_prev", "cum_kl_prev"]:
            S["r2"][f"{y}~{x}"] = [round(r2(d[x], d[y]), 3)] + [round(v, 3) for v in cluster_boot_r2(d, x, y)]
            no = d[d.family != "sftcot"]
            S["r2"][f"{y}~{x}|no_sftcot"] = round(r2(no[x], no[y]), 3)
    print(json.dumps(S["r2"], indent=0))
    S["n_rows"], S["n_runs"] = len(df), df["arm"].nunique()

    # ---- matched-KL contrast at lr 3e-6
    a = fin[(fin.lr == 3e-6) & fin.family.isin(["sft", "sftcot"])]
    S["matched"] = a.groupby("family")[["kl_orig_new_task", "kl_orig", "gsm8k_drop"]].mean().round(3).to_dict()

    # ---- gap slope (SFT minus GRPO, lr 3e-6 only, retention_drop)
    gp = df[df.lr == 3e-6].groupby(["round", "family"])["gsm8k_drop"].mean().unstack()
    gap = gp["sft"] - gp["grpo"]
    S["gap_gsm"] = gap.round(3).tolist()
    S["gap_slope"] = round(float(np.polyfit(gap.index, gap.values, 1)[0]), 4)
    rp = df[df.lr == 3e-6].groupby(["round", "family"])["retention_drop"].mean().unstack()
    rgap = rp["sft"] - rp["grpo"]
    S["gap_ret"], S["gap_ret_slope"] = rgap.round(3).tolist(), round(float(np.polyfit(rgap.index, rgap.values, 1)[0]), 4)
    S["kl_orig_by_round"] = df[df.lr == 3e-6].groupby(["family", "round"])["kl_orig"].mean().unstack().round(3).T.to_dict()

    # ---- within-run: does KL to original track forgetting across rounds of the same run?
    sp = [gg[["kl_orig", "gsm8k_drop"]].corr("spearman").iloc[0, 1] for _, gg in df.groupby("arm")]
    sp = [v for v in sp if np.isfinite(v)]
    S["within_spearman_median"], S["within_spearman_frac_pos"] = round(float(np.median(sp)), 3), round(float(np.mean(np.array(sp) > 0)), 3)

    # ---- diagnostics
    dg = load_diag()
    base = dg[dg.model == "base"].iloc[0]
    S["base"] = {k: round(float(base[k]), 3) for k in ["gsm_default", "gsm_prefilled", "tok_default", "task_default", "task_prefilled"]}
    dd = dg[dg.model != "base"]
    agg = dd.groupby(["family", "lr"]).agg(n=("model", "size"), gsm_default=("gsm_default", "mean"),
                                           gsm_prefilled=("gsm_prefilled", "mean"), tok_default=("tok_default", "mean"),
                                           short_default=("short_default", "mean"),
                                           task_default=("task_default", "mean"), task_prefilled=("task_prefilled", "mean"))
    # share of the lost GSM8K accuracy that the prefix restores; undefined when little was lost
    lost = S["base"]["gsm_default"] - agg.gsm_default
    agg["recovered_frac"] = ((agg.gsm_prefilled - agg.gsm_default) / lost).where(lost > 0.1)
    print(agg.round(3).to_string())
    S["diag"] = {f"{f}|{lr:g}": {k: round(float(v), 3) for k, v in r.items()} for (f, lr), r in agg.iterrows()}
    ok = dd[dd.tok_default < 300]  # exclude runs that degenerate to max-length gibberish
    S["len_acc_r2"] = round(r2(np.log(ok.tok_default), ok.gsm_default), 3)
    S["len_acc_n"] = int(len(ok))
    S["n_diag_models"] = int(len(dd))
    S["examples"] = {m: {k: dd[dd.model == m].iloc[0][k] for k in ["sample_default", "sample_prefilled"]}
                     for m in ["sft_lr3e-6", "sftcot_lr3e-6", "grpokl_lr3e-6"]}

    # ---- Figure 1: GSM8K drop over rounds (lr 3e-6)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for ax, col, title in [(axes[0], "gsm8k_drop", "GSM8K accuracy drop"), (axes[1], "learned_task_drop", "Earlier-task accuracy drop")]:
        for fam in MAIN:
            sub = df[(df.lr == 3e-6) & (df.family == fam)].groupby("round")[col]
            m, lo, hi = sub.mean(), sub.min(), sub.max()
            ax.plot(m.index, m, "-o", ms=3, color=COLOR[fam], label=LABEL[fam])
            ax.fill_between(m.index, lo, hi, color=COLOR[fam], alpha=.12)
        ax.axhline(0, color="k", lw=.5)
        ax.set(xlabel="round (one new task per round)", title=title)
    axes[0].legend(fontsize=6.5, loc="upper left", ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "rounds.pdf"))

    # ---- Figure 2: KL on new task vs GSM8K drop (final round, lr 3e-6)
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    f3 = fin[fin.lr == 3e-6]
    for fam in MAIN:
        s = f3[f3.family == fam]
        ax.scatter(s.kl_orig_new_task, s.gsm8k_drop, c=COLOR[fam], label=LABEL[fam], s=28, edgecolor="k", lw=.5)
    ax.set(xlabel="KL(fine-tuned $\\|$ base) on new-task prompts", ylabel="GSM8K accuracy drop")
    ax.legend(fontsize=6, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "kl_vs_gsm.pdf"))

    # ---- Figure 3: default vs prefilled GSM8K, and accuracy vs length
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax = axes[0]
    order = [("sft", 3e-6), ("sftcot", 3e-6), ("rft", 3e-6), ("grpo", 3e-6), ("grpokl", 3e-6), ("grpoklprev", 3e-6),
             ("sft", 1e-5), ("sftcot", 1e-5), ("rft", 1e-5)]
    order = [o for o in order if o in agg.index]
    x = np.arange(len(order))
    ax.bar(x - .2, [agg.loc[o, "gsm_default"] for o in order], .4, color=[COLOR[o[0]] for o in order], label="default")
    ax.bar(x + .2, [agg.loc[o, "gsm_prefilled"] for o in order], .4, color=[COLOR[o[0]] for o in order], alpha=.4,
           hatch="//", label="+ step-by-step prefix")
    for o, xi in zip(order, x):
        pts = dd[(dd.family == o[0]) & (dd.lr == o[1])]
        ax.scatter([xi - .2] * len(pts), pts.gsm_default, s=6, c="k", zorder=3)
        ax.scatter([xi + .2] * len(pts), pts.gsm_prefilled, s=6, c="k", zorder=3)
    ax.axhline(S["base"]["gsm_default"], color="k", ls="--", lw=.7)
    ax.set_xticks(x, [f"{SHORT[f]}\n{lr:g}" for f, lr in order], fontsize=5.5)
    ax.set(ylabel="GSM8K accuracy (greedy)"); ax.legend(fontsize=6)
    ax = axes[1]
    for fam in MAIN:
        s = dd[dd.family == fam]
        ax.scatter(s.tok_default, s.gsm_default, c=COLOR[fam], s=22, edgecolor="k", lw=.5, label=LABEL[fam])
    ax.scatter([base.tok_default], [base.gsm_default], marker="*", s=90, c="k", label="base")
    ax.set_xscale("log"); ax.set(xlabel="mean response length on GSM8K (tokens)", ylabel="GSM8K accuracy (default)")
    ax.legend(fontsize=5.5, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "diag.pdf"))

    # ---- Figure 4: retention vs plasticity (final round)
    fig, ax = plt.subplots(figsize=(3.6, 2.9))
    marker = {"grpoklprev0.01": "v", "grpoklprev1": "^"}
    for (fam, lr), r in tab.iterrows():
        lab = LABEL[fam] + ("" if lr == 3e-6 else f", lr {lr:g}") + ("" if r.n == 3 else " (1 seed)")
        ax.scatter(r.mean_new_gain, r.learned_task_drop, c=COLOR[fam], s=40, label=lab,
                   marker=marker.get(fam, "o" if lr == 3e-6 else "s"), edgecolor="k", lw=.5)
    ax.legend(fontsize=5, loc="upper left")
    ax.set(xlabel="mean new-task accuracy gain per round", ylabel="earlier-task drop after round 6")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "pareto.pdf"))

    # ---- Figure 5: per-task accuracy after each round, seed 0, lr 3e-6
    ta = pd.read_csv(os.path.join(RES, "task_acc.csv"))
    runs = [("runs/sft_lr3e-6", "sft"), ("runs_p4/sftcot_lr3e-6", "sftcot"), ("runs/grpo_lr3e-6", "grpo"),
            ("runs/grpoklprev_lr3e-6", "grpoklprev")]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.2), sharey=True)
    for ax, (run, fam) in zip(axes, runs):
        piv = ta[ta.run == run].pivot(index="round", columns="task", values="acc")
        for t in ta.drop_duplicates("task").task:
            ax.plot(piv.index, piv[t], "-o", ms=2, lw=1, label=t)
        ax.set(title=LABEL[fam], xlabel="round")
        ax.title.set_fontsize(7)
    axes[0].set_ylabel("task accuracy"); axes[-1].legend(fontsize=5, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "tasks.pdf"))
    S["task_acc_sftcot"] = {run: ta[ta.run == run].pivot(index="round", columns="task", values="acc").round(2).to_dict()
                            for run in sorted(ta.run.unique()) if "sftcot_lr3e-6" in run}

    json.dump(S, open(os.path.join(HERE, "stats.json"), "w"), indent=1, default=str)
    print({k: v for k, v in S.items() if k in ("matched", "gap_gsm", "gap_slope", "gap_ret", "gap_ret_slope", "kl_orig_by_round", "within_spearman_median",
                                               "within_spearman_frac_pos", "base", "len_acc_r2", "len_acc_n", "n_rows", "n_runs", "n_diag_models")})
    print(json.dumps(S["examples"], indent=0)[:1500])


if __name__ == "__main__":
    export_task_acc(sys.argv[2:]) if sys.argv[1:2] == ["export"] else main()
