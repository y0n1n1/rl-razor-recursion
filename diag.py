"""Is lost accuracy forgotten skill or a switched-off behaviour?

For the base model and the final checkpoint of every finished arm, each probe (GSM8K and every task of
the schedule) is answered greedily twice: as is, and with the reply prefilled by a step-by-step opener.
If prefilling restores accuracy, the capability is still there and only the default behaviour changed.
  python diag.py run --shard 3/8 runs [runs_seed20 ...]   -> <dir>/analysis/diag/<arm>.json (resumable)
  python diag.py summary runs [runs_seed20 ...]           -> <first dir>/analysis/diag.md
"""
import glob
import json
import os
import sys

import core
import tasks as T
from run import CONFIG_PATH, H

MODEL = os.environ.get("RRR_MODEL", "Qwen/Qwen3-0.6B")
N_GSM8K = int(os.environ.get("RRR_DIAG_ITEMS", 200))
N_TASK = 64
PREFILL = "Let's solve this step by step.\n"
VERSION = 2  # bump when probes change, so stale per-arm results are recomputed


def final_checkpoint(arm_dir, n_rounds):
    """Last round's checkpoint, only if the arm has finished every round."""
    state = os.path.join(arm_dir, "state.json")
    if not os.path.exists(state) or json.load(open(state))["done_round"] < n_rounds:
        return None
    rounds = sorted(glob.glob(os.path.join(arm_dir, "round_*")), key=lambda p: int(p.rsplit("_", 1)[1]))
    return rounds[-1] if rounds else None


def probes():
    """{name: (items, max_new_tokens, correct(text, answer))}: GSM8K plus the schedule's tasks."""
    gsm = lambda t, a: core.same_number(core.last_number(t), a)
    out = {"gsm8k": (core.load_gsm8k(N_GSM8K, seed=0), H["gsm8k_tokens"], gsm)}
    for s in json.load(open(CONFIG_PATH))["tasks"]:
        out[s["task"]] = (T.make_split(s["task"], s["level"], N_TASK, seed=12345), H["max_new_tokens"], T.score)
    return out


def diagnose(path, tok, probe_set):
    model = core.load_model(path, trainable=False)
    prefill_ids = tok(PREFILL, add_special_tokens=False).input_ids
    out = {"version": VERSION}
    for probe, (items, max_tokens, correct) in probe_set.items():
        prompts = core.encode_prompts(tok, [q for q, _ in items])
        for mode, ps in [("default", prompts), ("prefilled", [p + prefill_ids for p in prompts])]:
            comps = core.generate(model, tok, ps, 1, 0.0, max_tokens, H["gen_batch"])
            texts = tok.batch_decode(comps, skip_special_tokens=True)
            out[f"{probe}/{mode}"] = {
                "acc": sum(correct(t, a) for t, (_, a) in zip(texts, items)) / len(items),
                "mean_tokens": sum(map(len, comps)) / len(comps),
                "frac_short_lt30": sum(len(c) < 30 for c in comps) / len(comps),
                "samples": texts[:3]}
    del model
    core.free()
    return out


def jobs(dirs):
    """(output file, checkpoint) for the base model and every finished arm, in a fixed order."""
    n_rounds = len(json.load(open(CONFIG_PATH))["tasks"])
    out = [(os.path.join(dirs[0], "analysis", "diag", "base.json"), MODEL)]
    for d in dirs:
        for arm_dir in sorted(p for p in glob.glob(os.path.join(d, "*")) if os.path.isdir(p)):
            ckpt = final_checkpoint(arm_dir, n_rounds)
            if ckpt:
                out.append((os.path.join(d, "analysis", "diag", os.path.basename(arm_dir) + ".json"), ckpt))
    return out


def run_shard(dirs, shard):
    i, n = map(int, shard.split("/"))
    tok, probe_set = core.load_tokenizer(MODEL), probes()
    for path, ckpt in jobs(dirs)[i::n]:
        if os.path.exists(path) and json.load(open(path)).get("version") == VERSION:
            continue
        res = diagnose(ckpt, tok, probe_set)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        json.dump(res, open(path, "w"), indent=1)
        print(path, {k: round(v["acc"], 3) for k, v in res.items() if k.startswith("gsm8k")}, flush=True)


def summary(dirs):
    """Per model: default vs prefilled accuracy on GSM8K and on the mean of the schedule's tasks."""
    task_names = [s["task"] for s in json.load(open(CONFIG_PATH))["tasks"]]
    rows = []
    for path, _ in jobs(dirs):
        if not os.path.exists(path):
            continue
        r = json.load(open(path))
        name = "base" if path.endswith("base.json") else \
            f'{os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(path))))}/{os.path.basename(path)[:-5]}'
        task = {m: sum(r[f"{t}/{m}"]["acc"] for t in task_names) / len(task_names) for m in ("default", "prefilled")}
        rows.append(f'| {name} | {r["gsm8k/default"]["acc"]:.3f} | {r["gsm8k/prefilled"]["acc"]:.3f} | '
                    f'{r["gsm8k/default"]["mean_tokens"]:.0f} | {task["default"]:.3f} | {task["prefilled"]:.3f} |')
    md = ("| model | GSM8K default | GSM8K prefilled | GSM8K tokens | tasks default | tasks prefilled |\n"
          "|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n")
    os.makedirs(os.path.join(dirs[0], "analysis"), exist_ok=True)
    open(os.path.join(dirs[0], "analysis", "diag.md"), "w").write(md)
    print(md)


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "run":
        run_shard(args[2:] or ["runs"], args[1])
    else:
        summary(args or ["runs"])
