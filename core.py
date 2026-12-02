"""Model I/O, evaluation and the single training-step primitive shared by all methods."""
import contextlib
import gc
import random
import re

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import tasks as T

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def autocast():
    if DEVICE == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


# ---------------------------------------------------------------- model I/O
def load_tokenizer(name):
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(path, trainable):
    """Trainable models keep fp32 master weights (bf16 weights silently drop ~1e-6 updates)."""
    dtype = torch.float32 if trainable else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(DEVICE)
    model.train(trainable)
    model.requires_grad_(trainable)
    if trainable:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    return model


def free():
    """Release memory of models the caller has already `del`-ed."""
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


def chat_prompt(tok, text):
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def _stop_ids(tok):
    ids = {tok.eos_token_id, tok.pad_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    return {i for i in ids if i is not None and i >= 0}


def encode_prompts(tok, texts):
    return [tok(chat_prompt(tok, t), add_special_tokens=False).input_ids for t in texts]


def encode_target(tok, text):
    """Token ids for a gold assistant reply, ending with the end-of-turn token."""
    return tok(text, add_special_tokens=False).input_ids + [tok.convert_tokens_to_ids("<|im_end|>")]


@torch.no_grad()
def generate(model, tok, prompt_ids, n, temperature, max_new_tokens, batch_size):
    """Sample n completions per prompt. Returns completion token-id lists (each ending at the
    first stop token, inclusive) ordered prompt-major: [p0s0, p0s1, ..., p1s0, ...]."""
    was_training = model.training
    model.eval()
    model.config.use_cache = True
    stops = _stop_ids(tok)
    expanded = [p for p in prompt_ids for _ in range(n)]
    out = []
    for i in range(0, len(expanded), batch_size):
        chunk = expanded[i:i + batch_size]
        width = max(map(len, chunk))
        ids = torch.full((len(chunk), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for r, p in enumerate(chunk):
            ids[r, width - len(p):] = torch.tensor(p)
            mask[r, width - len(p):] = 1
        sampling = dict(do_sample=True, temperature=temperature, top_p=1.0, top_k=0) \
            if temperature > 0 else dict(do_sample=False, temperature=None, top_p=None, top_k=None)
        with autocast():
            gen = model.generate(input_ids=ids.to(DEVICE), attention_mask=mask.to(DEVICE),
                                 max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                                 eos_token_id=sorted(stops), **sampling)
        for row in gen[:, width:].tolist():
            cut = next((j + 1 for j, t in enumerate(row) if t in stops), len(row))
            out.append(row[:cut])
    model.train(was_training)
    if was_training:
        model.config.use_cache = False
    return out


def _batch(pairs):
    """Right-padded (prompt+completion) batch; returns ids, attention mask, completion mask."""
    width = max(len(p) + len(c) for p, c in pairs)
    ids = torch.zeros((len(pairs), width), dtype=torch.long)
    attn = torch.zeros_like(ids)
    comp = torch.zeros_like(ids, dtype=torch.float32)
    for r, (p, c) in enumerate(pairs):
        seq = p + c
        ids[r, :len(seq)] = torch.tensor(seq)
        attn[r, :len(seq)] = 1
        comp[r, len(p):len(seq)] = 1
    return ids.to(DEVICE), attn.to(DEVICE), comp.to(DEVICE)


def _logits(model, ids, attn):
    with autocast():
        return model(input_ids=ids, attention_mask=attn).logits[:, :-1].float()


def token_logprobs(model, ids, attn):
    logits = _logits(model, ids, attn)
    return torch.gather(logits, -1, ids[:, 1:, None]).squeeze(-1) - logits.logsumexp(-1)


# ---------------------------------------------------------------- training primitive
def weighted_logprob_step(model, opt, items, micro_batch, ref=None, kl_coef=0.0, max_grad_norm=1.0):
    """One optimizer step on  -sum_i w_i * log pi(c_i | p_i)  (+ kl_coef * k3-KL to ref),
    normalised by the total number of completion tokens.

    items: list of (prompt_ids, completion_ids, weight). GRPO passes advantages as weights,
    rejection-sampling SFT and gold SFT pass 1.0, so all methods share this one step."""
    if not items:
        return {"loss": 0.0, "kl_ref": 0.0, "n_items": 0}
    n_tokens = sum(len(c) for _, c, _ in items)
    total_loss, total_kl = 0.0, 0.0
    for i in range(0, len(items), micro_batch):
        mb = items[i:i + micro_batch]
        ids, attn, comp = _batch([(p, c) for p, c, _ in mb])
        comp = comp[:, 1:]
        weights = torch.tensor([w for _, _, w in mb], device=DEVICE)[:, None]
        logp = token_logprobs(model, ids, attn)
        loss = -(weights * logp * comp).sum() / n_tokens
        if ref is not None and kl_coef > 0:
            with torch.no_grad():
                ref_logp = token_logprobs(ref, ids, attn)
            d = ref_logp - logp
            k3 = (d.exp() - d - 1) * comp
            loss = loss + kl_coef * k3.sum() / n_tokens
            total_kl += k3.sum().item() / n_tokens
        loss.backward()
        total_loss += loss.item()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    opt.step()
    opt.zero_grad(set_to_none=True)
    return {"loss": total_loss, "kl_ref": total_kl, "n_items": len(items)}


# ---------------------------------------------------------------- evaluation
def eval_task(model, tok, split, n_samples, max_new_tokens, batch_size):
    """Mean accuracy and pass@n over sampled completions (temperature 1)."""
    comps = generate(model, tok, encode_prompts(tok, [q for q, _ in split]), n_samples, 1.0,
                     max_new_tokens, batch_size)
    texts = tok.batch_decode(comps, skip_special_tokens=True)
    scores = [T.score(t, split[i // n_samples][1]) for i, t in enumerate(texts)]
    per_q = [scores[i:i + n_samples] for i in range(0, len(scores), n_samples)]
    return {"acc": sum(scores) / len(scores), "pass_at_n": sum(max(s) for s in per_q) / len(per_q)}


def load_mmlu(n, seed):
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    idx = random.Random(seed).sample(range(len(ds)), n)
    return [ds[i] for i in idx]


@torch.no_grad()
def eval_mmlu(model, tok, items, batch_size):
    """Zero-shot next-token MMLU. Returns accuracy and mean log-prob of the correct letter
    (renormalised over A-D), the latter a lower-noise retention signal."""
    letters = [tok(f" {c}", add_special_tokens=False).input_ids[-1] for c in "ABCD"]
    prompts = []
    for it in items:
        opts = "\n".join(f"{c}. {o}" for c, o in zip("ABCD", it["choices"]))
        prompts.append(tok(f"The following is a multiple choice question.\n\n{it['question']}\n{opts}\nAnswer:",
                           add_special_tokens=False).input_ids)
    correct, logp_sum = 0, 0.0
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i:i + batch_size]
        width = max(map(len, chunk))
        ids = torch.full((len(chunk), width), tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros_like(ids)
        for r, p in enumerate(chunk):
            ids[r, width - len(p):] = torch.tensor(p)
            attn[r, width - len(p):] = 1
        with autocast():
            last = model(input_ids=ids.to(DEVICE), attention_mask=attn.to(DEVICE)).logits[:, -1].float()
        lp = last[:, letters].log_softmax(-1)
        for r, it in enumerate(items[i:i + batch_size]):
            correct += int(lp[r].argmax().item() == it["answer"])
            logp_sum += lp[r, it["answer"]].item()
    return {"acc": correct / len(items), "logp_correct": logp_sum / len(items)}


def load_gsm8k(n, seed):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test")
    idx = random.Random(seed).sample(range(len(ds)), n)
    return [(ds[i]["question"] + "\nSolve it step by step, then end with 'The answer is <number>.'",
             ds[i]["answer"].split("####")[-1].strip().replace(",", "")) for i in idx]


def _last_number(text):
    m = re.findall(r"answer is\s*\$?(-?[\d,]*\.?\d+)", text) or re.findall(r"-?[\d,]*\.?\d+", text)
    return m[-1].replace(",", "").rstrip(".") if m else None


def eval_gsm8k(model, tok, items, max_new_tokens, batch_size):
    comps = generate(model, tok, encode_prompts(tok, [q for q, _ in items]), 1, 0.0, max_new_tokens, batch_size)
    texts = tok.batch_decode(comps, skip_special_tokens=True)
    def same(a, b):
        try:
            return abs(float(a) - float(b)) < 1e-6
        except (TypeError, ValueError):
            return False
    return {"acc": sum(same(_last_number(t), a) for t, (_, a) in zip(texts, items)) / len(items)}


@torch.no_grad()
def kl_to(model, refs, tok, prompt_ids, max_new_tokens, batch_size, micro_batch):
    """Exact per-token KL(model || ref), averaged over completion tokens sampled from `model`.
    refs: {name: ref_model}. Returns {name: kl}."""
    comps = generate(model, tok, prompt_ids, 1, 1.0, max_new_tokens, batch_size)
    sums, n_tok = {k: 0.0 for k in refs}, 0
    pairs = list(zip(prompt_ids, comps))
    for i in range(0, len(pairs), micro_batch):
        ids, attn, comp = _batch(pairs[i:i + micro_batch])
        comp = comp[:, 1:]
        logp = _logits(model, ids, attn).log_softmax(-1)
        n_tok += comp.sum().item()
        for name, ref in refs.items():
            logq = _logits(ref, ids, attn).log_softmax(-1)
            sums[name] += ((logp.exp() * (logp - logq)).sum(-1) * comp).sum().item()
            del logq
        del logp
    return {k: v / max(n_tok, 1) for k, v in sums.items()}
