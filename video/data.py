"""Collect the real numbers and model replies the film shows into build/data.js."""
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..")
sys.path.append(REPO)
import tasks  # noqa: E402

LR = 3e-6
BASE_GSM8K = 0.61  # the original model on the per-round GSM8K evaluation set
GRACE = 2  # index of the logged GSM8K sample that the original and the prefilled SFT model both solve
GRACE_QUESTION = ("Grace weighs 125 pounds. Alex weighs 2 pounds less than 4 times what Grace weighs. "
                  "What are their combined weights?")
TITLES = {"mul": "Multiply", "sort": "Sort", "binary": "To binary", "digit_sum": "Digit sum",
          "count_char": "Count letters", "second_largest": "Second largest"}
MUL_QUESTION, MUL_ANSWER = "Compute 57 * 4.", "228"  # the first multiplication item in the diagnostic


def diag(name):
    return json.load(open(os.path.join(REPO, "results", "diag", name + ".json")))


def skills():
    config = json.load(open(os.path.join(REPO, "config_phase1.json")))["tasks"]
    acc = pd.read_csv(os.path.join(REPO, "results", "task_acc.csv"))
    before = acc[acc["round"] == 0].groupby("task").acc.mean()
    after = acc[acc.trained_task == acc.task].groupby("task").acc.mean()
    out = []
    for t in config:
        q, a = tasks.make_split(t["task"], t["level"], 1, 123)[0]
        if t["task"] == "mul":
            q, a = MUL_QUESTION, MUL_ANSWER
        out.append({"title": TITLES[t["task"]], "question": q.split("\n")[0], "answer": a,
                    "before": float(before[t["task"]]), "after": float(after[t["task"]])})
    return out


def main():
    rounds = pd.read_csv(os.path.join(REPO, "results", "rounds.csv"))
    rounds = rounds[rounds.lr == LR]
    by_round = rounds.groupby(["family", "round"]).gsm8k_drop.mean()
    final = rounds[rounds["round"] == rounds["round"].max()].groupby("family").mean(numeric_only=True)
    base, sft = diag("main/base"), diag("main/sft_lr3e-6")
    acc = pd.read_csv(os.path.join(REPO, "results", "task_acc.csv"))
    sft_mul = acc[acc.run.str.contains("/sft_lr3e-6") & (acc.task == "mul")]
    data = {
        "skills": skills(),
        "mul": {"question": MUL_QUESTION, "before": float(sft_mul[sft_mul["round"] == 0].acc.mean()),
                "afterSft": float(sft_mul[sft_mul["round"] == 1].acc.mean()), "target": f"<answer>{MUL_ANSWER}</answer>",
                "worked": tasks.worked_solution(MUL_QUESTION, MUL_ANSWER),
                "baseReply": base["mul/default"]["samples"][0], "sftReply": sft["mul/default"]["samples"][0]},
        "gsm8k": {
            "question": GRACE_QUESTION, "answer": "623", "base": BASE_GSM8K,
            "rl": [BASE_GSM8K] + [BASE_GSM8K - by_round["grpo", r] for r in range(1, 7)],
            "sft": [BASE_GSM8K] + [BASE_GSM8K - by_round["sft", r] for r in range(1, 7)],
            "baseReply": base["gsm8k/default"]["samples"][GRACE],
            "sftReply": sft["gsm8k/default"]["samples"][GRACE],
            "sftPrefilledReply": sft["gsm8k/prefilled"]["samples"][GRACE],
        },
        "final": {fam: {"gsm8kDrop": float(final.gsm8k_drop[fam]), "earlierDrop": float(final.learned_task_drop[fam]),
                        "klNewTask": float(final.kl_orig_new_task[fam])}
                  for fam in ("sft", "sftcot", "grpo", "grpoklprev")},
    }
    os.makedirs(os.path.join(HERE, "build"), exist_ok=True)
    open(os.path.join(HERE, "build", "data.js"), "w").write("window.DATA = " + json.dumps(data) + ";\n")


if __name__ == "__main__":
    main()
