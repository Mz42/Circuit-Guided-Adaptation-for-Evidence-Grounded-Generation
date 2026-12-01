"""Per-problem EAP-IG edge scores (ROADMAP §3 `attribution.py`, steps 2.4, 4.1, 5.4).

Built on the EAP-IG `eap` package (Hanna et al.) as shipped in the CircuitLoRA authors' repo
Xu0615/FinetuneCircuits @ fdaeeaac63d555aa4bfcae1d4d0cf25e30b8c70f, and on the replication
notebook's `load_hooked` / `find_circuit` (CircuitLoRA_Replication/circuitlora_replication_Gen_Ai.ipynb, cell 4).

Per-problem scores. `eap.attribute.get_scores_eap_ig` sums `activation_difference x gradient` over
the batch inside its einsum, so per-problem scores are lost. `_raw_scores` is the same algorithm
with the batch axis kept in that einsum and a metric that is a *sum* over the batch (so each
problem's gradient is its own). Problems in one batch have equal token length (no padding), so
nothing couples them: a batch gives exactly the scores each problem gets alone (tested).

Metric ("logprob"). log p(target tokens | prompt), teacher-forced: the model reads prompt + target,
and the log-probs of the target tokens are summed. The corrupted run reads corrupt_prompt + the same
(correct) target, so only the prompt differs. Tokenization is the HF tokenizer's default, i.e. exactly
what `evaluate.py` sees when it labels successes: no BOS for Pythia, BOS for Llama. (`eap` itself
always prepends BOS; only `circuitlora_circuit`, which reproduces the authors' recipe, keeps that.) As in the
replication's attribution call (`kl_divergence(loss=True)`), the loss form is attributed
(-log p), so a raw edge score approximates log p(clean) - log p(corrupted) carried by that edge:
**positive = the edge raises the correct answer's probability** ("misleading" relies on this sign).

Shares (contract 1.3): raw score / sum(|raw|) over all edges of that problem; signs kept.
Stored as fp16 multiplied by SHARE_SCALE (meta.json "scale"); `load_scores` divides it back out.
Unscaled, an average share (1/n_edges: 4e-6 on Pythia-1.4B, 6e-7 on Llama-2) would sit below fp16's
normal range (6.1e-5) and lose precision. The scale is 2**15 rather than n_edges: n_edges * share
overflows fp16 (max 65504) once one edge holds > 65504/n_edges of a problem's effect (4% on Llama-2),
whereas 2**15 keeps any share <= 1 finite and puts shares down to 1.9e-9 in the normal range.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
import types
from functools import lru_cache, partial

import numpy as np
import pandas as pd
import torch

EAP_REPO = "https://github.com/Xu0615/FinetuneCircuits.git"
EAP_COMMIT = "fdaeeaac63d555aa4bfcae1d4d0cf25e30b8c70f"
SOURCE = f"Xu0615/FinetuneCircuits@{EAP_COMMIT} (eap package, Hanna et al.)"

# Replication settings (notebook cell 3): paper keeps the top 5% of edges; m = 5 IG steps; batch 4.
CIRCUIT_EDGE_FRAC = 0.05
IG_STEPS = 5
EAP_BATCH_SIZE = 4
SHARE_SCALE = 2 ** 15   # stored value = share * SHARE_SCALE (power of two: scaling is exact)


def ensure_eap(path: str | None = None) -> str:
    """Clone the authors' repo at the pinned commit (if missing) and put it and `Circuit_LoRa/` on sys.path."""
    if path is None:
        path = "/content/FinetuneCircuits" if os.path.isdir("/content") else \
            os.path.expanduser("~/.cache/contrastlora/FinetuneCircuits")
    if not os.path.isdir(os.path.join(path, "eap")):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        subprocess.run(["git", "clone", "-q", EAP_REPO, path], check=True)
        subprocess.run(["git", "-C", path, "checkout", "-q", EAP_COMMIT], check=True)
    # As in the replication (cell 4): pygraphviz is only used to draw graphs, which we don't need.
    try:
        import pygraphviz  # noqa: F401
    except ImportError:
        stub = types.ModuleType("pygraphviz")
        stub.AGraph = object
        sys.modules["pygraphviz"] = stub
    for p in (os.path.join(path, "Circuit_LoRa"), path):
        if p not in sys.path:
            sys.path.insert(0, p)
    return path


@contextlib.contextmanager
def _eap_device(device):
    """`eap` allocates its matrices with device='cuda' hard-coded; redirect them to `device` (CPU tests)."""
    if torch.device(device).type == "cuda":
        yield
        return
    orig = torch.zeros

    def zeros(*args, **kwargs):
        if kwargs.get("device") == "cuda":
            kwargs["device"] = device
        return orig(*args, **kwargs)

    torch.zeros = zeros
    try:
        yield
    finally:
        torch.zeros = orig


# Adapted from the replication's `load_hooked` (cell 4): fp32 and the three hook settings EAP-IG needs.
def load_hooked(model_id: str, hf_model=None, dtype: str = "float32", device: str | None = None,
                weights_dtype: str = "float16"):
    """HookedTransformer for EAP-IG. `dtype="bfloat16"` is allowed for Llama-2 (memory).

    Llama: to avoid several fp32 7B copies in CPU RAM, the HF model is loaded in `weights_dtype`
    (float16 = the checkpoint's own dtype, so the fp32 upcast is exact and matches the fp32 model that
    labels and trains in NB5; "bfloat16" matches the RAFT harness for NB6; a given `hf_model` is used in
    its own dtype), the HookedTransformer is built in that dtype WITHOUT TransformerLens' weight
    processing (fold_ln / centering would be computed in reduced precision; EAP-IG does not need it),
    and only then converted to `dtype` on the device. Pythia: unchanged (built directly in `dtype`).
    The Llama path is unverified locally (no 7B model / GPU here)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformer_lens import HookedTransformer
    from lib import models
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    target = getattr(torch, dtype)
    build = target
    if models.family(model_id) == "llama":
        if hf_model is None:
            hf_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=getattr(torch, weights_dtype)).to(device)
        build = next(hf_model.parameters()).dtype
    # Llama: never process weights (also when build == target, e.g. bf16), so fp32 and bf16 scores come from the same model.
    no_processing = (dict(fold_ln=False, center_writing_weights=False, center_unembed=False,
                          fold_value_biases=False, refactor_factored_attn_matrices=False)
                     if models.family(model_id) == "llama" else {})
    model = HookedTransformer.from_pretrained(model_id, hf_model=hf_model, tokenizer=tok,
                                              device=device, dtype=build, **no_processing)
    if build != target:
        hf_model = None
        model = model.to(target)
        model.cfg.dtype = target
    for setter in ["set_use_split_qkv_input", "set_use_attn_result", "set_use_hook_mlp_in"]:
        getattr(model, setter)(True)
    # Attribution needs gradients w.r.t. activations only; weight gradients would just cost memory.
    for p in model.parameters():
        p.requires_grad_(False)
    if models.family(model_id) == "llama":
        enable_block_checkpointing(model)   # R2: without it EAP-IG on ~870-token RAFT prompts ran out of 80 GB even in bf16
    return model


# Adapted from Martin's `enable_block_checkpointing` (RAFT/circuit_analysis/raft_circuitlora_eap.ipynb cell 4,
# commit 6f5cae2): during EAP-IG's backward passes each block keeps only its input and recomputes the rest, instead
# of storing every per-head activation of every layer. Same scores (tests/test_attribution.py), much less memory.
def enable_block_checkpointing(model):
    from torch.utils.checkpoint import checkpoint
    for blk in model.blocks:
        def fwd(*a, _orig=blk.forward, **k):
            if torch.is_grad_enabled():
                return checkpoint(_orig, *a, use_reentrant=False, **k)
            return _orig(*a, **k)
        blk.forward = fwd


# ---------------------------------------------------------------- metric and inputs

@lru_cache(maxsize=None)
def _hf_adds_bos(tokenizer_name: str) -> bool:
    """Does the HF tokenizer prepend BOS by default (what `evaluate.py` feeds the model)?"""
    from transformers import AutoTokenizer
    t = AutoTokenizer.from_pretrained(tokenizer_name)
    return t.bos_token_id is not None and t("1")["input_ids"][0] == t.bos_token_id


# Adapted from eap/attribute.py `tokenize_plus` (Xu0615/FinetuneCircuits @ fdaeeaa): same right
# padding and mask, but BOS only if the HF tokenizer adds it by default (eap always prepends it).
def _tokenize(model, inputs):
    from transformer_lens.utils import get_attention_mask
    bos = _hf_adds_bos(model.cfg.tokenizer_name)
    tokens = model.to_tokens(inputs, prepend_bos=bos, padding_side="right")
    attention_mask = get_attention_mask(model.tokenizer, tokens, bos)
    return tokens, attention_mask, attention_mask.sum(1), attention_mask.size(1)


@contextlib.contextmanager
def _hf_tokenization():
    """Make `eap`'s own attribute/evaluate functions tokenize like `_tokenize`."""
    import eap.attribute
    import eap.evaluate
    orig = eap.attribute.tokenize_plus
    eap.attribute.tokenize_plus = eap.evaluate.tokenize_plus = _tokenize
    try:
        yield
    finally:
        eap.attribute.tokenize_plus = eap.evaluate.tokenize_plus = orig


def _target_ids(tok, prompt: str, target: str, corrupt_prompt: str) -> list[int]:
    """Target token ids as they appear after the prompt (and after the corrupted prompt)."""
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    full = tok(prompt + target, add_special_tokens=False)["input_ids"]
    assert full[:len(p)] == p, f"prompt tokens change when the target is appended: {prompt!r} + {target!r}"
    t = full[len(p):]
    cp = tok(corrupt_prompt, add_special_tokens=False)["input_ids"]
    cfull = tok(corrupt_prompt + target, add_special_tokens=False)["input_ids"]
    assert len(cp) == len(p), f"corrupted prompt has a different token count: {prompt!r} vs {corrupt_prompt!r}"
    assert cfull == cp + t, f"target tokenizes differently after the corrupted prompt: {corrupt_prompt!r}"
    return t


def _inputs(tok, df: pd.DataFrame, corrupt_col: str):
    """(clean strings, corrupted strings, target-id tensors) in eap's (clean, corrupted, label) form."""
    clean, corrupted, labels = [], [], []
    for r in df.itertuples(index=False):
        prompt, target, cprompt = getattr(r, "prompt"), getattr(r, "target"), getattr(r, corrupt_col)
        labels.append(torch.tensor(_target_ids(tok, prompt, target, cprompt)))
        clean.append(prompt + target)
        corrupted.append(cprompt + target)
    return clean, corrupted, labels


def target_logprob(logits, clean_logits, input_lengths, labels, mean=False, loss=False):
    """eap metric signature. Sum of log p(target tokens) per problem; the target fills the last
    len(label) input positions, each predicted from the position before it."""
    out = []
    for i, lab in enumerate(labels):
        T, end = len(lab), int(input_lengths[i])
        lp = torch.log_softmax(logits[i, end - 1 - T:end - 1].float(), dim=-1)
        out.append(lp[torch.arange(T), lab.to(lp.device)].sum())
    out = torch.stack(out)
    if loss:
        out = -out
    return out.mean() if mean else out


# ---------------------------------------------------------------- per-problem EAP-IG

# Adapted from eap/attribute.py `make_hooks_and_matrices` (Xu0615/FinetuneCircuits @ fdaeeaa):
# identical except that `scores` has a leading batch axis, the einsum keeps it, and the
# activation-difference matrix lives on the model's device instead of 'cuda'.
def _make_hooks_and_matrices(model, graph, batch_size, n_pos, scores):
    from eap.graph import AttentionNode, InputNode, LogitNode
    from einops import einsum
    activation_difference = torch.zeros((batch_size, n_pos, graph.n_forward, model.cfg.d_model),
                                        device=model.cfg.device, dtype=model.cfg.dtype)
    processed_attn_layers = set()
    fwd_hooks_clean, fwd_hooks_corrupted, bwd_hooks = [], [], []

    def activation_hook(index, activations, hook, add=True):
        acts = activations.detach()
        activation_difference[:, :, index] += acts if add else -acts

    def gradient_hook(prev_index, bwd_index, gradients, hook):
        grads = gradients.detach()
        if grads.ndim == 3:
            grads = grads.unsqueeze(2)
        s = einsum(activation_difference[:, :, :prev_index], grads,
                   "batch pos forward hidden, batch pos backward hidden -> batch forward backward")
        if isinstance(bwd_index, int):   # MLP / logits: a single backward column
            s = s[:, :, 0]
        scores[:, :prev_index, bwd_index] += s.float()

    for node in graph.nodes.values():
        if isinstance(node, AttentionNode):
            if node.layer in processed_attn_layers:
                continue
            processed_attn_layers.add(node.layer)
        if not isinstance(node, LogitNode):
            fwd_index = graph.forward_index(node)
            fwd_hooks_corrupted.append((node.out_hook, partial(activation_hook, fwd_index)))
            fwd_hooks_clean.append((node.out_hook, partial(activation_hook, fwd_index, add=False)))
        if not isinstance(node, InputNode):
            prev_index = graph.prev_index(node)
            if isinstance(node, AttentionNode):
                for i, letter in enumerate("qkv"):
                    bwd_index = graph.backward_index(node, qkv=letter)
                    bwd_hooks.append((node.qkv_inputs[i], partial(gradient_hook, prev_index, bwd_index)))
            else:
                bwd_hooks.append((node.in_hook, partial(gradient_hook, prev_index, graph.backward_index(node))))
    return (fwd_hooks_corrupted, fwd_hooks_clean, bwd_hooks), activation_difference


# Adapted from eap/attribute.py `get_scores_eap_ig` (Xu0615/FinetuneCircuits @ fdaeeaa): same
# interpolation of the input embedding from corrupted (k=0) to clean (k=steps), same hooks; scores
# are kept per problem (float32 accumulation) and the metric is summed over the batch.
def _eap_ig_batch(model, graph, clean, corrupted, labels, steps):
    clean_tokens, attention_mask, input_lengths, n_pos = _tokenize(model, clean)
    corrupted_tokens, _, _, _ = _tokenize(model, corrupted)
    assert clean_tokens.shape == corrupted_tokens.shape
    B = len(clean)
    scores = torch.zeros((B, graph.n_forward, graph.n_backward), device=model.cfg.device, dtype=torch.float32)
    (fwd_corr, fwd_clean, bwd_hooks), act_diff = _make_hooks_and_matrices(model, graph, B, n_pos, scores)
    inp = graph.forward_index(graph.nodes["input"])
    with torch.inference_mode():
        with model.hooks(fwd_hooks=fwd_corr):
            model(corrupted_tokens, attention_mask=attention_mask)
        input_corrupted = act_diff[:, :, inp].clone()
        with model.hooks(fwd_hooks=fwd_clean):
            clean_logits = model(clean_tokens, attention_mask=attention_mask)
        input_clean = input_corrupted - act_diff[:, :, inp]

    def interpolation_hook(k):
        def hook_fn(activations, hook):
            new_input = input_corrupted + (k / steps) * (input_clean - input_corrupted)
            new_input.requires_grad = True
            return new_input
        return hook_fn

    for step in range(1, steps + 1):
        with model.hooks(fwd_hooks=[(graph.nodes["input"].out_hook, interpolation_hook(step))], bwd_hooks=bwd_hooks):
            logits = model(clean_tokens, attention_mask=attention_mask)
            target_logprob(logits, clean_logits, input_lengths, labels, loss=True).sum().backward()
    return scores / steps


def _edge_index(graph):
    """Edge names (graph order) and their (forward, backward) positions in the score matrix."""
    names = list(graph.edges)
    fi = [graph.forward_index(e.parent, attn_slice=False) for e in graph.edges.values()]
    bi = [graph.backward_index(e.child, qkv=e.qkv, attn_slice=False) for e in graph.edges.values()]
    return names, torch.tensor(fi), torch.tensor(bi)


def _raw_scores(hooked, graph, df, ig_steps=IG_STEPS, corrupt_col="corrupt_prompt", batch_size=8):
    """Raw per-problem edge scores, float32 [len(df), n_edges], rows in df order.
    Problems are batched only with others of the same token length (no padding)."""
    _, fi, bi = _edge_index(graph)
    clean, corrupted, labels = _inputs(hooked.tokenizer, df, corrupt_col)
    lengths = []
    for c, lab in zip(clean, labels):
        toks = _tokenize(hooked, [c])[0][0].cpu()
        assert torch.equal(toks[-len(lab):], lab), f"hooked tokenization does not end with the target: {c!r}"
        lengths.append(len(toks))
    out = np.zeros((len(df), len(fi)), dtype=np.float32)
    for L in sorted(set(lengths)):
        rows = [i for i, n in enumerate(lengths) if n == L]
        for j in range(0, len(rows), batch_size):
            b = rows[j:j + batch_size]
            s = _eap_ig_batch(hooked, graph, [clean[i] for i in b], [corrupted[i] for i in b],
                              [labels[i] for i in b], ig_steps)
            out[b] = s[:, fi, bi].cpu().numpy()
    return out


def _save_npy(path, arr):
    tmp = path + ".tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


def _add_cell_sums(sums, rows, df_chunk, col="success", abs_sums=None):
    """Add `rows` (shares, float32) to the per-(category, group, success) sums; `col` is the success
    column. With `abs_sums` (a dict), also add the sums of |share| over all edges there."""
    for key, idx in df_chunk.reset_index(drop=True).groupby(["category", "group", col]).indices.items():
        key = (key[0], key[1], bool(key[2]))
        s, n = sums.get(key, (0.0, 0))
        sums[key] = (s + rows[idx].astype(np.float32).sum(0), n + len(idx))
        if abs_sums is not None:
            a, _ = abs_sums.get(key, (0.0, 0))
            abs_sums[key] = (a + np.abs(rows[idx].astype(np.float32)).sum(0), n + len(idx))


def per_problem_scores(hooked, df: pd.DataFrame, out_dir: str, ig_steps: int = IG_STEPS, chunk: int = 256,
                       corrupt_cols=("corrupt_prompt", "corrupt_answer"), metric: str = "logprob",
                       tmp_dir: str | None = None, cell_sums: bool = False, batch_size: int = 8,
                       abs_sums: bool = False):
    """EAP-IG shares for every edge on every problem of `df` (contract 1.3), written in chunks; resumes.

    Writes to `tmp_dir` if given (Llama-2, contract 1.5; follow with `subset_scores`), else `out_dir`.
    `corrupt_cols[0]` is the corrupted prompt; the correct target is teacher-forced on both runs, so
    `corrupt_cols[1]` (the corrupted answer) is not used by the logprob metric.
    Returns the directory written; with `cell_sums=True`, `(dir, sums)` with
    `sums = {(category, group, success): (float32 sum of shares over problems, count)}` (unchanged);
    with `cell_sums=True, abs_sums=True`, `(dir, sums, abs_sums)` where `abs_sums` has the same keys and
    holds `(float32 sum of |share| over problems, count)` for ALL edges (`scoring.attrsize_from_sums`).
    """
    assert metric == "logprob", "only the logprob metric is implemented"
    ensure_eap()
    from eap.graph import Graph
    d = tmp_dir or out_dir
    os.makedirs(d, exist_ok=True)
    graph = Graph.from_model(hooked)
    names, _, _ = _edge_index(graph)
    ids = list(df["id"])
    ids_path = os.path.join(d, "problem_ids.json")
    if os.path.exists(ids_path):
        assert json.load(open(ids_path)) == ids, f"{d} holds scores for a different problem list"
    meta_path = os.path.join(d, "meta.json")
    if os.path.exists(meta_path):   # resuming: the chunks on disk must come from the same settings
        old = json.load(open(meta_path))
        for k, v in (("model_id", hooked.cfg.tokenizer_name), ("ig_steps", ig_steps), ("metric", metric)):
            assert old.get(k) == v, f"{d} holds scores made with {k}={old.get(k)!r}, not {v!r}; delete it to redo"
    json.dump(names, open(os.path.join(d, "edges.json"), "w"))
    json.dump(ids, open(ids_path, "w"))
    json.dump({"model_id": hooked.cfg.tokenizer_name, "ig_steps": ig_steps, "metric": metric,
               "normalization": "abs_sum", "scale": SHARE_SCALE, "edge_subset": None, "corrupt_cols": list(corrupt_cols),
               "sign": "positive = raises log p(target)", "source": SOURCE},
              open(os.path.join(d, "meta.json"), "w"), indent=1)

    sums, asums = {}, ({} if abs_sums else None)
    for k, start in enumerate(range(0, len(df), chunk)):
        part = df.iloc[start:start + chunk]
        path = os.path.join(d, f"chunk_{k:04d}.npy")
        if os.path.exists(path):
            rows = np.load(path).astype(np.float32) / SHARE_SCALE
        else:
            raw = _raw_scores(hooked, graph, part, ig_steps, corrupt_cols[0], batch_size)
            rows = raw / np.abs(raw).sum(1, keepdims=True)
            _save_npy(path, (rows * SHARE_SCALE).astype(np.float16))
        if cell_sums:
            _add_cell_sums(sums, rows, part, abs_sums=asums)
    if not cell_sums:
        return d
    return (d, sums, asums) if abs_sums else (d, sums)


def cell_sums_from_chunks(dir: str, df: pd.DataFrame, col: str = "success"):
    """Per-(category, group, success) sums of shares re-read from a scores directory's chunks (e.g. under
    a second success rule `col`, no new attribution); same form as `per_problem_scores(..., cell_sums=True)`.
    Stored values are divided by meta.json "scale"."""
    chunks = sorted(f for f in os.listdir(dir) if f.startswith("chunk_") and f.endswith(".npy") and ".tmp" not in f)
    scale = json.load(open(os.path.join(dir, "meta.json"))).get("scale", 1)
    sums, start = {}, 0
    for f in chunks:
        rows = np.load(os.path.join(dir, f)).astype(np.float32) / scale
        _add_cell_sums(sums, rows, df.iloc[start:start + len(rows)], col)
        start += len(rows)
    assert start == len(df), f"{dir} holds {start} problems, df has {len(df)}"
    return sums


def load_scores(dir: str):
    """(S float32 [n_problems, n_edges] of shares, edges, ids) from a scores directory."""
    edges = json.load(open(os.path.join(dir, "edges.json")))
    ids = json.load(open(os.path.join(dir, "problem_ids.json")))
    chunks = sorted(f for f in os.listdir(dir) if f.startswith("chunk_") and f.endswith(".npy") and ".tmp" not in f)
    scale = json.load(open(os.path.join(dir, "meta.json"))).get("scale", 1)
    S = np.concatenate([np.load(os.path.join(dir, f)) for f in chunks]).astype(np.float32)
    S /= scale   # in place: avoids a third full-size copy (Llama-2 circuit-only scores can be tens of GB)
    assert S.shape == (len(ids), len(edges)), f"incomplete scores in {dir}: {S.shape} vs {(len(ids), len(edges))}"
    return S, edges, ids


def subset_scores(src_dir: str, keep_idx, out_dir: str) -> str:
    """Copy only the columns `keep_idx` (e.g. the circuit union) of every chunk to `out_dir`, then
    delete `src_dir` (contract 1.5). Rows keep their full-graph shares, so they no longer sum to 1.
    Stored values are copied unchanged, so meta.json keeps the source's "scale"."""
    assert os.path.abspath(src_dir) != os.path.abspath(out_dir)
    keep = np.unique(np.asarray(keep_idx))
    os.makedirs(out_dir, exist_ok=True)
    edges = json.load(open(os.path.join(src_dir, "edges.json")))
    meta = json.load(open(os.path.join(src_dir, "meta.json")))
    chunks = sorted(f for f in os.listdir(src_dir) if f.startswith("chunk_") and f.endswith(".npy") and ".tmp" not in f)
    for f in chunks:
        _save_npy(os.path.join(out_dir, f), np.load(os.path.join(src_dir, f))[:, keep])
    json.dump([edges[i] for i in keep], open(os.path.join(out_dir, "edges.json"), "w"))
    shutil.copy(os.path.join(src_dir, "problem_ids.json"), os.path.join(out_dir, "problem_ids.json"))
    meta.update(edge_subset="circuit_union", n_edges_full=len(edges), scale=meta.get("scale", 1))
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
    shutil.rmtree(src_dir)
    return out_dir


# ---------------------------------------------------------------- CircuitLoRA's own circuit (step 4.1)

# From the replication notebook (cell 4) `kl_divergence`, unchanged.
def kl_divergence(logits, clean_logits, input_length, labels, mean=True, loss=True):
    idx = torch.arange(logits.size(0), device=logits.device)
    probs = torch.softmax(logits[idx, input_length - 1], dim=-1)
    clean_probs = torch.softmax(clean_logits[idx, input_length - 1], dim=-1)
    res = torch.nn.functional.kl_div(probs.log(), clean_probs.log(), log_target=True, reduction="none").mean(-1)
    return res.mean() if mean else res


class _EAPDataset(torch.utils.data.Dataset):
    def __init__(self, clean, corrupted, labels):
        self.items = list(zip(clean, corrupted, labels))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def _collate(xs):
    clean, corrupted, labels = zip(*xs)
    return list(clean), list(corrupted), list(labels)


def _cl_prompts(df: pd.DataFrame, family: str):
    """(clean prompts, `cl_corrupt_prompt`s) for `circuitlora_circuit`.

    Required adaptation for Llama's digit tokenizer: our prompts end at "=" (or ","), and the target is
    " " + answer. Pythia emits the space-prefixed number as one token, so the KL at the last prompt
    position is taken over the answer. Llama tokenizes " 47" as "▁", "4", "7": after "▁=" the next
    token is a bare "▁" with p~1 in both runs, so the KL would be ~0. For Llama the target's leading
    space is therefore appended to both prompts (equal token counts kept), and the KL is taken at the
    first digit. Function prompts (bare target, e.g. "y=80,85,90," + "95") already precede a digit
    and are left unchanged."""
    clean, corrupt = list(df["prompt"]), list(df["cl_corrupt_prompt"])
    if family == "llama":
        sp = [" " if t.startswith(" ") else "" for t in df["target"]]
        clean = [p + s for p, s in zip(clean, sp)]
        corrupt = [p + s for p, s in zip(corrupt, sp)]
    return clean, corrupt


def _balanced_sample(df, n, seed=0):
    per = max(1, n // df["category"].nunique())
    return pd.concat([g.sample(min(len(g), per), random_state=seed) for _, g in df.groupby("category")])


# Adapted from the replication's `find_circuit` + `collapse` (cell 4), which follow the authors'
# circuit notebooks: EAP-IG with the KL metric, top 5% of edges, prune, faithfulness, collapse q/k/v.
# Deliberately keeps eap's own tokenization (BOS always prepended), i.e. the authors' convention,
# because this function reproduces their recipe unchanged; ContrastLoRA's attribution uses `_tokenize`.
def circuitlora_circuit(hooked, df: pd.DataFrame, name: str, out_dir: str, n: int = 1000, seed: int = 0):
    """The authors' dataset-level circuit on a category-balanced subsample of `n` problems, with the
    authors' corruption (`cl_corrupt_prompt`). Returns (collapsed graph JSON path, faithfulness %)."""
    ensure_eap()
    from eap.attribute import attribute
    from eap.evaluate import evaluate_baseline, evaluate_graph
    from eap.graph import Graph
    from collapse_qkv import collapse_qkv_nodes
    from lib import models
    sub = _balanced_sample(df, n, seed)
    clean, corrupt = _cl_prompts(sub, models.family(hooked.cfg.tokenizer_name))
    dl = torch.utils.data.DataLoader(_EAPDataset(clean, corrupt, [0] * len(sub)),
                                     batch_size=EAP_BATCH_SIZE, collate_fn=_collate)
    g = Graph.from_model(hooked)
    with _eap_device(hooked.cfg.device):
        attribute(hooked, g, dl, partial(kl_divergence, loss=True, mean=True), method="EAP-IG",
                  ig_steps=IG_STEPS, quiet=True)
        g.apply_topn(int(len(g.edges) * CIRCUIT_EDGE_FRAC), absolute=True)
        g.prune_dead_nodes()
        raw_dir, col_dir = os.path.join(out_dir, "raw"), os.path.join(out_dir, "collapsed")
        os.makedirs(raw_dir, exist_ok=True)
        raw_path = os.path.join(raw_dir, f"{name}.json")
        g.to_json(raw_path)
        metric = partial(kl_divergence, loss=False, mean=False)   # faithfulness exactly as the authors'
        base = evaluate_baseline(hooked, dl, metric, quiet=True).mean().item()
        circ = evaluate_graph(hooked, g, dl, metric, quiet=True).mean().item()
    faith = (1 - abs(base - circ) / base) * 100
    tmp = os.path.join(out_dir, f"_collapse_{name}")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    shutil.copy(raw_path, tmp)
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        collapse_qkv_nodes(tmp, tmp)
    os.makedirs(col_dir, exist_ok=True)
    col_path = os.path.join(col_dir, f"{name}.json")
    shutil.move(os.path.join(tmp, f"{name}.json"), col_path)
    shutil.rmtree(tmp)
    return col_path, faith
