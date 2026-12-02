"""Is the GSM8K loss forgotten skill or a switched-off behaviour?

For the base model and the latest checkpoint of every arm: greedy GSM8K accuracy, completion length,
and accuracy when the reply is prefilled with a step-by-step opener. If prefilling restores accuracy,
the capability is still there and only the default behaviour changed.
  python diag.py runs [runs_seed20 ...]   -> <dir>/analysis/diag.json
"""
import glob
import json
import os
import re
import sys

import core

MODEL = os.environ.get("RRR_MODEL", "Qwen/Qwen3-0.6B")
N_ITEMS = int(os.environ.get("RRR_DIAG_ITEMS", 100))
PREFILL = "Let's solve this step by step.\n"


def final_checkpoint(arm_dir, n_rounds):
    """Last round's checkpoint, only if the arm has finished every round."""
    state = os.path.join(arm_dir, "state.json")
    if not os.path.exists(state) or json.load(open(state))["done_round"] < n_rounds:
        return None
    rounds = sorted(glob.glob(os.path.join(arm_dir, "round_*")), key=lambda p: int(p.rsplit("_", 1)[1]))
    return rounds[-1] if rounds else None


def diagnose(path, tok, items):
    model = core.load_model(path, trainable=False)
    prompts = core.encode_prompts(tok, [q for q, _ in items])
    prefill_ids = tok(PREFILL, add_special_tokens=False).input_ids
    out = {}
    for name, ps in [("default", prompts), ("prefilled", [p + prefill_ids for p in prompts])]:
        comps = core.generate(model, tok, ps, 1, 0.0, 320, 128)
        texts = tok.batch_decode(comps, skip_special_tokens=True)
        acc = sum(core.same_number(core.last_number(t), a) for t, (_, a) in zip(texts, items)) / len(items)
        out[name] = {"acc": acc, "mean_tokens": sum(map(len, comps)) / len(comps),
                     "frac_answer_tag": sum("<answer>" in t for t in texts) / len(texts),
                     "frac_short_lt30": sum(len(c) < 30 for c in comps) / len(comps),
                     "samples": texts[:4]}
    del model
    core.free()
    return out


def main(dirs):
    """Re-runnable: arms already in <dir>/analysis/diag.json and unfinished arms are skipped."""
    tok = core.load_tokenizer(MODEL)
    items = core.load_gsm8k(N_ITEMS, seed=0)
    n_rounds = len(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")))["tasks"])
    for d in dirs:
        path = os.path.join(d, "analysis", "diag.json")
        results = json.load(open(path)) if os.path.exists(path) else {}
        if "base" not in results:
            results["base"] = diagnose(MODEL, tok, items)
        for arm_dir in sorted(p for p in glob.glob(os.path.join(d, "*")) if os.path.isdir(p)):
            ckpt = final_checkpoint(arm_dir, n_rounds)
            key = f"{os.path.basename(d)}/{os.path.basename(arm_dir)}"
            if ckpt and key not in results:
                results[key] = diagnose(ckpt, tok, items)
                print(key, {k: (v["acc"], round(v["mean_tokens"])) for k, v in results[key].items()}, flush=True)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                json.dump(results, open(path, "w"), indent=1)
        print("base", {k: (v["acc"], round(v["mean_tokens"])) for k, v in results["base"].items()})


if __name__ == "__main__":
    main(sys.argv[1:] or ["runs"])
