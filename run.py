"""Does RL's Razor survive recursion?  Entry point.

  python run.py calibrate               # pick task difficulties + steps budget -> config.json
  python run.py train --arm grpo_lr2e-6 # one arm: rounds of (train on new task -> evaluate)
  python run.py analyze                 # figures + summary.md from runs/*/metrics.jsonl
"""
import argparse
import json
import os
import random
import shutil
import time

import torch

import core
import tasks as T

MODEL = os.environ.get("RRR_MODEL", "Qwen/Qwen3-0.6B")
HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "config.json")
RUNS_DIR = os.path.join(HERE, os.environ.get("RRR_RUNS", "runs"))
SEED_OFFSET = int(os.environ.get("RRR_SEED_OFFSET", 0))  # replicate runs: same arms, fresh seeds

# method: grpo (on-policy RL, group-normalised advantages), rft (SFT on own correct samples),
# sft (SFT on gold answers, off-policy), sftcot (SFT on gold answers with a worked solution). kl: coefficient of k3-KL to the ORIGINAL model (or kl_ref="prev").
ARMS = {
    "grpo_lr1e-6":      dict(method="grpo", lr=1e-6, kl=0.0, seed=0),
    "grpo_lr3e-6":      dict(method="grpo", lr=3e-6, kl=0.0, seed=0),
    "grpo_lr3e-6_s1":   dict(method="grpo", lr=3e-6, kl=0.0, seed=1),
    "grpokl_lr3e-6":    dict(method="grpo", lr=3e-6, kl=0.1, seed=0),
    "rft_lr3e-6":       dict(method="rft",  lr=3e-6, kl=0.0, seed=0),
    "rft_lr1e-5":       dict(method="rft",  lr=1e-5, kl=0.0, seed=0),
    "sft_lr3e-6":       dict(method="sft",  lr=3e-6, kl=0.0, seed=0),
    "sft_lr1e-5":       dict(method="sft",  lr=1e-5, kl=0.0, seed=0),
    # phase 2: KL anchored to the PREVIOUS round's model (local anchor), plus second seeds
    "grpoklprev_lr3e-6":    dict(method="grpo", lr=3e-6, kl=0.1, kl_ref="prev", seed=0),
    "grpoklprev_lr3e-6_s1": dict(method="grpo", lr=3e-6, kl=0.1, kl_ref="prev", seed=1),
    "grpokl_lr3e-6_s1":     dict(method="grpo", lr=3e-6, kl=0.1, seed=1),
    "grpo_lr1e-6_s1":       dict(method="grpo", lr=1e-6, kl=0.0, seed=1),
    "rft_lr3e-6_s1":        dict(method="rft",  lr=3e-6, kl=0.0, seed=1),
    "rft_lr1e-5_s1":        dict(method="rft",  lr=1e-5, kl=0.0, seed=1),
    "sft_lr3e-6_s1":        dict(method="sft",  lr=3e-6, kl=0.0, seed=1),
    "sft_lr1e-5_s1":        dict(method="sft",  lr=1e-5, kl=0.0, seed=1),
    # phase 3: KL-coefficient sweep for both anchors (0.1 is covered by phases 1-2)
    **{f"grpokl{ref}{c:g}_lr3e-6{sfx}": dict(method="grpo", lr=3e-6, kl=c, kl_ref=ref or "orig", seed=seed)
       for ref in ("", "prev") for c in (0.01, 1.0) for seed, sfx in ((0, ""), (1, "_s1"))},
    # phase 4: causal test of format-driven forgetting (SFT on gold answers WITH worked solutions)
    # and the dose-response of the previous-round anchor
    **{f"sftcot_lr{lr}{sfx}": dict(method="sftcot", lr=float(lr), kl=0.0, seed=seed)
       for lr in ("3e-6", "1e-5") for seed, sfx in ((0, ""), (1, "_s1"), (2, "_s2"))},
}
PHASE1, PHASE2, PHASE3 = list(ARMS)[:8], list(ARMS)[8:16], list(ARMS)[16:24]
PHASE4 = list(ARMS)[24:] + ["grpoklprev0.01_lr3e-6", "grpoklprev1_lr3e-6"]

# Fixed hyperparameters (identical for every arm).
H = dict(
    prompts_per_step=16, group_size=8, temperature=1.0, max_new_tokens=160,
    gen_batch=256, micro_batch=16,
    eval_items_per_task=64, eval_samples=8, mmlu_items=200, gsm8k_items=200, gsm8k_tokens=320,
    kl_prompts_per_source=24, train_items_per_task=4000, calib_items=32,
    warmup_steps=10, target_minutes_per_arm=int(os.environ.get("RRR_MINUTES", 65)), default_steps_per_round=40,
)
if os.environ.get("RRR_SMOKE"):  # tiny settings to check the pipeline end to end in minutes
    H.update(prompts_per_step=4, group_size=4, max_new_tokens=48, eval_items_per_task=4, eval_samples=2,
             mmlu_items=8, gsm8k_items=4, gsm8k_tokens=64, kl_prompts_per_source=2, train_items_per_task=50,
             target_minutes_per_arm=3, default_steps_per_round=2, calib_items=2)
TASK_ORDER = ["mul", "sort", "modular", "caesar", "binary", "digit_sum", "count_char",
              "second_largest", "add", "reverse", "gcd", "vowel_strip"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- calibrate
def calibrate(args):
    """Choose ~6 tasks whose base accuracy is in a learnable range, and a steps-per-round
    budget that fits target_minutes_per_arm, measured on this GPU."""
    tok = core.load_tokenizer(MODEL)
    model = core.load_model(MODEL, trainable=True)
    t0, n_gen, results = time.time(), 0, {}
    for task in TASK_ORDER:
        for level in T.LEVELS:
            split = T.make_split(task, level, H["calib_items"], seed=999)
            r = core.eval_task(model, tok, split, 4, H["max_new_tokens"], H["gen_batch"])
            n_gen += H["calib_items"] * 4
            results[f"{task}:{level}"] = r["acc"]
            log(f"calib {task} L{level} acc={r['acc']:.3f}")
    gen_per_sec = n_gen / (time.time() - t0)

    chosen = []
    for task in TASK_ORDER:
        cands = [(abs(results[f"{task}:{l}"] - 0.3), l) for l in T.LEVELS
                 if 0.05 <= results[f"{task}:{l}"] <= 0.7]
        if cands:
            chosen.append({"task": task, "level": min(cands)[1], "base_acc": results[f"{task}:{min(cands)[1]}"]})
        if len(chosen) == args.rounds:
            break
    if len(chosen) < args.rounds:  # fall back to the closest-to-range levels
        for task in TASK_ORDER:
            if len(chosen) == args.rounds:
                break
            if task not in {c["task"] for c in chosen}:
                l = min(T.LEVELS, key=lambda l: abs(results[f"{task}:{l}"] - 0.3))
                chosen.append({"task": task, "level": l, "base_acc": results[f"{task}:{l}"]})

    # time real GRPO steps (lr ~0 so the model is unchanged)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-12)
    split = T.make_split(chosen[0]["task"], chosen[0]["level"], H["prompts_per_step"], seed=5)
    t1 = time.time()
    for _ in range(2):
        items, _ = make_step_items("grpo", model, tok, split, H)
        core.weighted_logprob_step(model, opt, items, H["micro_batch"])
    step_sec = (time.time() - t1) / 2
    rounds = len(chosen)
    eval_gens = rounds * H["eval_items_per_task"] * H["eval_samples"] + H["gsm8k_items"] * 2 + \
        (rounds + 1) * H["kl_prompts_per_source"]
    eval_sec = eval_gens / gen_per_sec + 30
    budget = H["target_minutes_per_arm"] * 60 - (rounds + 1) * eval_sec
    steps = int(max(15, min(60, budget / (rounds * step_sec))))
    cfg = {"tasks": chosen, "steps_per_round": steps, "step_sec": step_sec, "eval_sec_per_round": eval_sec,
           "est_minutes_per_arm": ((rounds + 1) * eval_sec + rounds * steps * step_sec) / 60,
           "calibration": results, "gpu": torch.cuda.get_device_name(0) if core.DEVICE == "cuda" else "cpu"}
    json.dump(cfg, open(CONFIG_PATH, "w"), indent=2)
    log("wrote", CONFIG_PATH, json.dumps({k: cfg[k] for k in ["tasks", "steps_per_round", "est_minutes_per_arm"]}))


# ---------------------------------------------------------------- training
def _grpo_items(model, tok, split, h):
    """Sample a group per prompt; return (prompt, completion, reward) triples and mean reward."""
    prompts = core.encode_prompts(tok, [q for q, _ in split])
    comps = core.generate(model, tok, prompts, h["group_size"], h["temperature"], h["max_new_tokens"], h["gen_batch"])
    texts = tok.batch_decode(comps, skip_special_tokens=True)
    G = h["group_size"]
    return [(prompts[i // G], comps[i], T.score(texts[i], split[i // G][1])) for i in range(len(comps))]


def make_step_items(method, model, tok, split, h):
    """Turn a batch of (question, answer) into weighted (prompt, completion, weight) items."""
    if method in ("sft", "sftcot"):
        prompts = core.encode_prompts(tok, [q for q, _ in split])
        target = (lambda q, a: T.worked_solution(q, a)) if method == "sftcot" else (lambda q, a: f"<answer>{a}</answer>")
        return [(p, core.encode_target(tok, target(q, a)), 1.0) for p, (q, a) in zip(prompts, split)], None
    scored = _grpo_items(model, tok, split, h)
    mean_reward = sum(r for _, _, r in scored) / len(scored)
    if method == "rft":
        seen, items = set(), []
        for p, c, r in scored:
            if r > 0 and (tuple(p), tuple(c)) not in seen:
                seen.add((tuple(p), tuple(c)))
                items.append((p, c, 1.0))
        return items, mean_reward
    G, items = h["group_size"], []
    for g in range(0, len(scored), G):
        rs = torch.tensor([r for _, _, r in scored[g:g + G]])
        if rs.std() < 1e-6:
            continue
        adv = (rs - rs.mean()) / (rs.std() + 1e-4)
        items += [(p, c, a.item()) for (p, c, _), a in zip(scored[g:g + G], adv)]
    return items, mean_reward


class Evaluator:
    """Fixed evaluation sets, shared by every arm and round."""

    def __init__(self, tok, task_specs):
        self.tok, self.task_specs = tok, task_specs
        self.task_eval = {s["task"]: T.make_split(s["task"], s["level"], H["eval_items_per_task"], seed=12345)
                          for s in task_specs}
        self.mmlu = core.load_mmlu(H["mmlu_items"], seed=0)
        self.gsm8k = core.load_gsm8k(H["gsm8k_items"], seed=0)
        k = H["kl_prompts_per_source"]
        self.kl_prompts = {t: core.encode_prompts(tok, [q for q, _ in sp[:k]]) for t, sp in self.task_eval.items()}
        self.kl_prompts["gsm8k"] = core.encode_prompts(tok, [q for q, _ in self.gsm8k[:k]])

    def __call__(self, model, refs):
        tok, out = self.tok, {"task": {}}
        for t, sp in self.task_eval.items():
            out["task"][t] = core.eval_task(model, tok, sp, H["eval_samples"], H["max_new_tokens"], H["gen_batch"])
        out["mmlu"] = core.eval_mmlu(model, tok, self.mmlu, 32)
        out["gsm8k"] = core.eval_gsm8k(model, tok, self.gsm8k, H["gsm8k_tokens"], H["gen_batch"])
        out["kl"] = {src: (core.kl_to(model, refs, tok, ps, H["max_new_tokens"], H["gen_batch"], H["micro_batch"])
                           if refs else {"orig": 0.0, "prev": 0.0})
                     for src, ps in self.kl_prompts.items()}
        return out


def train(args):
    cfg = json.load(open(CONFIG_PATH))
    arm = dict(ARMS[args.arm], seed=ARMS[args.arm]["seed"] + SEED_OFFSET)
    steps = args.steps or cfg.get("steps_per_round", H["default_steps_per_round"])
    specs = cfg["tasks"][:args.rounds]
    out_dir = os.path.join(RUNS_DIR, args.arm)
    os.makedirs(out_dir, exist_ok=True)
    state_path, metrics_path = os.path.join(out_dir, "state.json"), os.path.join(out_dir, "metrics.jsonl")
    state = json.load(open(state_path)) if os.path.exists(state_path) else {"done_round": -1}
    random.seed(arm["seed"])
    torch.manual_seed(arm["seed"])

    tok = core.load_tokenizer(MODEL)
    evaluator = Evaluator(tok, specs)
    orig = core.load_model(MODEL, trainable=False)

    def ckpt(r):
        return MODEL if r == 0 else os.path.join(out_dir, f"round_{r}")

    def record(r, row):
        row.update(arm=args.arm, **dict(dict(kl_ref="orig"), **arm), round=r, steps_per_round=steps, time=time.time())
        with open(metrics_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        json.dump({"done_round": r}, open(state_path, "w"))
        log(args.arm, f"round {r}", "gsm8k", row["eval"]["gsm8k"], "mmlu", row["eval"]["mmlu"],
            "tasks", {k: round(v["acc"], 3) for k, v in row["eval"]["task"].items()})

    policy = core.load_model(ckpt(max(state["done_round"], 0)), trainable=True)
    if state["done_round"] < 0:
        record(0, {"eval": evaluator(policy, {}), "trained_task": None})

    for r in range(state["done_round"] + 1 if state["done_round"] >= 0 else 1, len(specs) + 1):
        spec = specs[r - 1]
        prev = core.load_model(ckpt(r - 1), trainable=False)
        kl_anchor = {"orig": orig, "prev": prev}[arm.get("kl_ref", "orig")] if arm["kl"] > 0 else None
        train_set = T.make_split(spec["task"], spec["level"], H["train_items_per_task"], seed=arm["seed"],
                                 exclude={q for q, _ in evaluator.task_eval[spec["task"]]})
        opt = torch.optim.AdamW(policy.parameters(), lr=arm["lr"], weight_decay=0.0)
        # Adam's first steps move every weight by ~lr; warm up to avoid a large initial jump.
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / H["warmup_steps"]))
        rng, rewards, t0 = random.Random(f"{args.arm}-{arm['seed']}-{r}"), [], time.time()
        for s in range(steps):
            batch = rng.sample(train_set, H["prompts_per_step"])
            items, mean_reward = make_step_items(arm["method"], policy, tok, batch, H)
            stats = core.weighted_logprob_step(policy, opt, items, H["micro_batch"],
                                               ref=kl_anchor, kl_coef=arm["kl"])
            sched.step()
            if mean_reward is not None:
                rewards.append(mean_reward)
            if s % 10 == 0:
                log(args.arm, f"r{r} step {s}/{steps} reward={mean_reward} {stats}")
        del opt, sched
        core.free()
        policy.save_pretrained(ckpt(r), safe_serialization=True)
        ev = evaluator(policy, {"orig": orig, "prev": prev})
        del prev, kl_anchor
        core.free()
        record(r, {"eval": ev, "trained_task": spec["task"], "train_reward_mean": sum(rewards) / max(len(rewards), 1),
                   "train_reward_last10": sum(rewards[-10:]) / max(len(rewards[-10:]), 1), "train_sec": time.time() - t0})
        if r >= 2 and not args.keep_all:
            shutil.rmtree(ckpt(r - 1), ignore_errors=True)
    log(args.arm, "DONE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate", "train", "analyze"])
    ap.add_argument("--arm", choices=list(ARMS))
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--steps", type=int, default=0, help="override steps per round (0 = from config.json)")
    ap.add_argument("--keep_all", action="store_true", help="keep every round's checkpoint")
    args = ap.parse_args()
    if args.cmd == "calibrate":
        calibrate(args)
    elif args.cmd == "train":
        train(args)
    else:
        import analyze
        analyze.main(RUNS_DIR)


if __name__ == "__main__":
    main()
