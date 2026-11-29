"""Greedy answers, exact-match accuracy per category, and teacher-forced answer log-probabilities.

Adapted from `eval_accuracy` in CircuitLoRA_Replication/circuitlora_replication_Gen_Ai.ipynb (cell 4),
with `newline=False` (prompt format `prompt + target`, target = " " + answer) and extended to
multi-token answers (Llama-2 splits numbers into single digits).

Target tokens are always found as `tok(prompt + target)[len(tok(prompt)):]`, so the leading space is
tokenized the way it is in context (Pythia: one token " 35"; Llama: "▁", "3", "5").
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import torch


def target_ids(tok, prompt: str, target: str) -> tuple[list[int], list[int]]:
    """(prompt token ids, target token ids), with the target tokenized in context."""
    p = tok(prompt)["input_ids"]
    full = tok(prompt + target)["input_ids"]
    assert full[:len(p)] == p, f"prompt tokens change when the target is appended: {prompt!r} + {target!r}"
    return p, full[len(p):]


def max_new_tokens_for(tok, df: pd.DataFrame) -> int:
    """1 if every target is a single token (Pythia: next-token argmax), else the longest target + 2 of slack."""
    n = max(len(target_ids(tok, p, t)[1]) for p, t in zip(df["prompt"], df["target"]))
    return 1 if n == 1 else n + 2


def parse_number(text: str) -> int | None:
    """The integer at the start of `text` (after whitespace), or None."""
    m = re.match(r"\s*(-?\d+)", text)
    return int(m.group(1)) if m else None


def _autocast(dev):
    return torch.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda"))


@torch.no_grad()
def predict(model, tok, prompts: list[str], max_new_tokens: int, batch_size: int = 64) -> list[str]:
    """Greedy continuation of each prompt. max_new_tokens == 1: next-token argmax (as the replication);
    otherwise greedy generation, stopped at EOS, and cut at the first newline."""
    model.eval()
    dev = next(model.parameters()).device
    old_side = tok.padding_side
    out = []
    try:
        for i in range(0, len(prompts), batch_size):
            batch = prompts[i:i + batch_size]
            if max_new_tokens == 1:
                tok.padding_side = "right"
                enc = tok(batch, return_tensors="pt", padding=True).to(dev)
                with _autocast(dev):
                    logits = model(**enc).logits
                last = enc["attention_mask"].sum(1) - 1
                pred = logits[torch.arange(len(batch), device=dev), last].argmax(-1)
                out += [tok.decode([p]) for p in pred.tolist()]
            else:
                tok.padding_side = "left"
                enc = tok(batch, return_tensors="pt", padding=True).to(dev)
                with _autocast(dev):
                    gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                         pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                out += [t.split("\n")[0] for t in texts]
    finally:
        tok.padding_side = old_side
    return out


def accuracy(df: pd.DataFrame, preds: list[str]) -> dict:
    """{'acc': overall %, 'acc_<category>': % per category}; exact match on the parsed number."""
    correct = pd.Series([parse_number(p) == int(a) for p, a in zip(preds, df["answer"])], index=df.index)
    res = {"acc": 100.0 * correct.mean()}
    for cat, c in correct.groupby(df["category"], sort=True):
        res[f"acc_{cat}"] = 100.0 * c.mean()
    return res


def label_success(model, tok, df: pd.DataFrame, batch_size: int = 64) -> pd.Series:
    """Base-model greedy exact match per problem (bool Series aligned with df)."""
    preds = predict(model, tok, list(df["prompt"]), max_new_tokens_for(tok, df), batch_size)
    return pd.Series([parse_number(p) == int(a) for p, a in zip(preds, df["answer"])], index=df.index, dtype=bool)


@torch.no_grad()
def answer_logprob(model, tok, prompts: list[str], targets: list[str], batch_size: int = 64) -> np.ndarray:
    """Sum over target tokens of log p(token | prompt, earlier target tokens), teacher-forced. Computed in fp32."""
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(prompts), batch_size):
        pairs = [target_ids(tok, p, t) for p, t in zip(prompts[i:i + batch_size], targets[i:i + batch_size])]
        seqs = [p + t for p, t in pairs]
        L = max(map(len, seqs))
        pad = tok.pad_token_id
        ids = torch.tensor([s + [pad] * (L - len(s)) for s in seqs], device=dev)
        mask = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device=dev)
        logp = torch.log_softmax(model(input_ids=ids, attention_mask=mask).logits.float(), -1)
        for j, (p, t) in enumerate(pairs):
            pos = torch.arange(len(p) - 1, len(p) + len(t) - 1, device=dev)   # position predicting each target token
            out.append(logp[j, pos, torch.tensor(t, device=dev)].sum().item())
    return np.array(out)
