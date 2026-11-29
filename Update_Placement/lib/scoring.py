"""From per-problem edge shares to module scores (ROADMAP §3 `scoring.py`, steps 2.5–2.8, 4.1, 5.4).

`S` is the share matrix from `attribution.load_scores` [n_problems, n_edges]; `meta` is the problem
table (contract 1.1) with rows in the same order, using its `category`, `group` and `success` columns.

Averaging rule everywhere: mean over problems within a (category, group, success) cell, then the
answer-size groups weighted equally, then the categories weighted equally. Only groups that have
both successes and failures enter the contrast (the comparison is made within a group).

Speed: every cell mean is one matrix product W @ S (W: cells x problems). `null_z` and
`bootstrap_topk` move S to the GPU when one is available (torch) and stay in numpy otherwise; the
rest works on per-cell vectors and stays in numpy. Bootstrap resamples enter W as repeated rows, so
S is never copied.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from lib import models

DEFINITIONS = ("differ", "underused", "missing", "misleading", "attrsize")
RULES = ("source", "destination", "half")

# ---------------------------------------------------------------- edges -> modules (contract 1.4)

_NODE = re.compile(r"^(?:a(\d+)\.h\d+|m(\d+)|input|logits)$")


def _node(name: str):
    qkv = None
    m = re.match(r"^(.*)<([qkv])>$", name)
    if m:
        name, qkv = m.group(1), m.group(2)
    m = _NODE.match(name)
    if not m:
        raise ValueError(f"unknown eap node name {name!r}")
    if m.group(1) is not None:
        return ("attn", int(m.group(1)), qkv)
    if m.group(2) is not None:
        return ("mlp", int(m.group(2)), None)
    return (name, None, None)


def parse_edge(name: str):
    """eap edge name -> ((kind, layer, None), (kind, layer, qkv)); kinds 'attn', 'mlp', 'input', 'logits'.
    E.g. 'a0.h3->a2.h1<q>' -> (('attn', 0, None), ('attn', 2, 'q'))."""
    src, dst = name.split("->")
    return _node(src), _node(dst)


def _endpoint_modules(end, as_source: bool, fam: str):
    """[(kind, weight)] of the module(s) an endpoint maps to; [] for input / logits."""
    kind, _, qkv = end
    if kind in ("input", "logits"):
        return []
    if as_source:
        return [(({"attn": "attn_out", "mlp": "mlp_out"} if fam == "neox" else {"attn": "o", "mlp": "down"})[kind], 1.0)]
    if kind == "attn":
        return [("qkv" if fam == "neox" else qkv, 1.0)]
    return [("mlp_in", 1.0)] if fam == "neox" else [("gate", 0.5), ("up", 0.5)]


def edge_module_matrix(edges, model_id: str, rule: str = "half"):
    """scipy.sparse CSR [n_edges, n_modules] (columns in `models.adapter_modules` order).
    rule: 'source' (all to the source module), 'destination' (all to the destination), 'half'.
    Weight that lands on input / logits is dropped. module_scores = edge_scores @ M."""
    w_src, w_dst = {"source": (1.0, 0.0), "destination": (0.0, 1.0), "half": (0.5, 0.5)}[rule]
    fam = models.family(model_id)
    col = {(m.layer, m.kind): j for j, m in enumerate(models.adapter_modules(model_id))}
    rows, cols, vals = [], [], []
    for i, name in enumerate(edges):
        src, dst = parse_edge(name)
        for end, w, as_source in ((src, w_src, True), (dst, w_dst, False)):
            if w == 0:
                continue
            for kind, wk in _endpoint_modules(end, as_source, fam):
                rows.append(i)
                cols.append(col[(end[1], kind)])
                vals.append(w * wk)
    n_mod = len(models.adapter_modules(model_id))
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(edges), n_mod))


def module_scores(edge_scores, M) -> np.ndarray:
    return np.asarray(M.T @ np.asarray(edge_scores, dtype=np.float64)).ravel()


# ---------------------------------------------------------------- cells and circuits

def _on_device(S):
    """S as a CUDA tensor when a GPU is available, else unchanged (numpy)."""
    return torch.as_tensor(np.asarray(S, dtype=np.float32)).cuda() if torch.cuda.is_available() else S


def _abs(S):
    return S.abs() if isinstance(S, torch.Tensor) else np.abs(S)


def _cell_index(meta: pd.DataFrame, success=None, rows=None):
    """{(category, group, success): row positions} over the draws `rows` (default: every row once;
    a bootstrap passes repeated rows). `success` overrides the labels, one per draw."""
    rows = np.arange(len(meta)) if rows is None else np.asarray(rows)
    s = np.asarray(meta["success"], dtype=bool)[rows] if success is None else np.asarray(success, dtype=bool)
    m = pd.DataFrame({"c": meta["category"].to_numpy()[rows], "g": meta["group"].to_numpy()[rows], "s": s})
    return {(c, g, bool(s_)): rows[idx] for (c, g, s_), idx in m.groupby(["c", "g", "s"]).indices.items()}


def _means(S, cells):
    keys = list(cells)
    W = np.zeros((len(keys), S.shape[0]), dtype=np.float32)
    for k, key in enumerate(keys):
        np.add.at(W[k], cells[key], 1.0 / len(cells[key]))
    if isinstance(S, torch.Tensor):
        out = (torch.from_numpy(W).to(S.device) @ S).cpu().numpy()
    else:
        out = W @ S
    return dict(zip(keys, out))


def cell_means(S, meta, success=None, rows=None) -> dict:
    """{(category, group, success): mean share vector}; `success` overrides meta['success'] (null)."""
    return _means(S, _cell_index(meta, success, rows))


def means_from_sums(sums: dict) -> dict:
    """Cell means from `attribution.per_problem_scores(..., cell_sums=True)` output (contract 1.5)."""
    return {k: s / n for k, (s, n) in sums.items()}


def _groups(means, cat):
    """Answer-size groups of `cat` that have both successes and failures."""
    gs = {g for (c, g, _) in means if c == cat}
    return sorted(g for g in gs if (cat, g, True) in means and (cat, g, False) in means)


def _categories(means):
    return sorted({c for (c, _, _) in means})


def circuits_from_means(means: dict, frac: float = 0.05) -> dict:
    """{category: {'success': idx, 'failure': idx}}: top `frac` of edges by |mean share|, groups equal."""
    out = {}
    for cat in _categories(means):
        gs = _groups(means, cat)
        if not gs:
            continue
        circ = {}
        for name, s in (("success", True), ("failure", False)):
            v = np.abs(np.mean([means[(cat, g, s)] for g in gs], axis=0))
            k = int(len(v) * frac)
            circ[name] = np.sort(np.argpartition(-v, k - 1)[:k])
        out[cat] = circ
    return out


def circuits(S, meta, frac: float = 0.05) -> dict:
    return circuits_from_means(cell_means(S, meta), frac)


def remap_circuits(circ: dict, keep_idx) -> dict:
    """Express full-graph circuit indices as column indices of a subset (`attribution.subset_scores`)."""
    pos = {e: i for i, e in enumerate(np.unique(np.asarray(keep_idx)))}
    return {c: {k: np.array([pos[i] for i in v]) for k, v in d.items()} for c, d in circ.items()}


# ---------------------------------------------------------------- definitions (step 2.6)

def _edge_scores_from_means(definition, means, circ, n_edges):
    per_cat = []
    for cat, c in circ.items():
        if not _groups(means, cat):   # no group with both successes and failures: no contrast
            continue
        s_mask = np.zeros(n_edges, bool)
        f_mask = np.zeros(n_edges, bool)
        s_mask[c["success"]] = True
        f_mask[c["failure"]] = True
        union, s_only, f_only = s_mask | f_mask, s_mask & ~f_mask, f_mask & ~s_mask
        per_group = []
        for g in _groups(means, cat):
            ms, mf = means[(cat, g, True)], means[(cat, g, False)]
            d = ms - mf
            if definition == "differ":
                v = np.where(union, np.abs(d), 0.0)
            elif definition == "underused":
                v = np.where(union, np.maximum(0.0, d), 0.0)
            elif definition == "missing":
                v = np.where(s_only, np.abs(d), 0.0)
            elif definition == "misleading":
                v = np.where(f_only, np.maximum(0.0, -mf), 0.0)
            else:
                raise ValueError(f"unknown definition {definition!r}")
            per_group.append(v)
        per_cat.append(np.mean(per_group, axis=0))
    if not per_cat:
        raise ValueError(f"{definition!r}: no category has an answer-size group with both successes and "
                         f"failures (and a circuit); nothing to contrast")
    return np.mean(per_cat, axis=0)


def _attrsize(S, meta, rows=None):
    """Mean |share| over each (category, group) cell's problems; groups, then categories equal."""
    n = len(meta) if rows is None else len(rows)
    cells = {(c, g): idx for (c, g, _), idx in _cell_index(meta, np.zeros(n, bool), rows).items()}
    m = _means(_abs(S), cells)
    per_cat = [np.mean([v for (c, _), v in m.items() if c == cat], axis=0) for cat in sorted({c for c, _ in m})]
    return np.mean(per_cat, axis=0)


def attrsize_from_sums(abs_cell_sums: dict) -> np.ndarray:
    """AttrSize [n_edges] from `attribution.per_problem_scores(..., cell_sums=True, abs_sums=True)`'s
    `abs_sums` {(category, group, success): (sum of |share|, count)}; equals `edge_scores('attrsize', ...)`:
    per (category, group) (A_success + A_failure) / (n_success + n_failure), groups, then categories equal."""
    cg = {}
    for (c, g, _), (a, n) in abs_cell_sums.items():
        a0, n0 = cg.get((c, g), (0.0, 0))
        cg[(c, g)] = (a0 + np.asarray(a, dtype=np.float64), n0 + n)
    cats = sorted({c for c, _ in cg})
    return np.mean([np.mean([a / n for (c, _), (a, n) in cg.items() if c == cat], axis=0) for cat in cats], axis=0)


def edge_scores(definition: str, S, meta, circuits_: dict | None = None, success=None) -> np.ndarray:
    """Edge scores [n_edges] under 'differ' | 'underused' | 'missing' | 'misleading' | 'attrsize'.
    `circuits_` (from `circuits`) is required for the four contrast definitions."""
    if definition == "attrsize":
        return _attrsize(S, meta)
    return _edge_scores_from_means(definition, cell_means(S, meta, success), circuits_, S.shape[1])


def _module_scores_for(definition, S, meta, M, success=None, circ=None, frac=0.05, rows=None):
    if definition == "attrsize":
        return module_scores(_attrsize(S, meta, rows), M)
    means = cell_means(S, meta, success, rows)
    circ = circ if circ is not None else circuits_from_means(means, frac)
    return module_scores(_edge_scores_from_means(definition, means, circ, S.shape[1]), M)


# ---------------------------------------------------------------- null and bootstrap (steps 2.6, 2.7)

def _shuffle_success(meta, rows, rng):
    """Success labels of the draws `rows`, permuted within each (category, group) cell."""
    s = np.asarray(meta["success"], dtype=bool)[rows]
    cg = pd.DataFrame({"c": meta["category"].to_numpy()[rows], "g": meta["group"].to_numpy()[rows]})
    for idx in cg.groupby(["c", "g"]).indices.values():
        s[idx] = s[rng.permutation(idx)]
    return s


def _z(definition, S, meta, M, rows, n, rng, circ, frac):
    real = _module_scores_for(definition, S, meta, M, circ=circ, frac=frac, rows=rows)
    null = np.stack([_module_scores_for(definition, S, meta, M, _shuffle_success(meta, rows, rng), circ, frac, rows)
                     for _ in range(n)])
    sd = null.std(0)
    return (real - null.mean(0)) / np.where(sd > 0, sd, np.inf)


def null_z(S, meta, definition, M, n: int = 200, seed: int = 0, circuits_: dict | None = None,
           frac: float = 0.05) -> np.ndarray:
    """Per-module z-score of the real score against `n` within-cell shuffles of the success labels.
    Circuits are recomputed for each shuffle unless `circuits_` is given (then held fixed, step 5.4)."""
    if definition == "attrsize":
        raise ValueError("attrsize does not use success labels; it has no shuffled-label null")
    return _z(definition, _on_device(S), meta, M, np.arange(len(meta)), n, np.random.default_rng(seed), circuits_, frac)


def _top_set(scores, model_id, budget, unit, rank=32):
    """Module set chosen by `budget.fill_budget` from module scores (layers: summed per layer)."""
    from lib import budget as B   # Agent B's module; imported lazily
    mods = models.adapter_modules(model_id)
    if unit == "module":
        ranked = [mods[i].name for i in np.argsort(-scores, kind="stable")]
    else:
        L = models.n_layers(model_id)
        per_layer = np.zeros(L)
        np.add.at(per_layer, [m.layer for m in mods], scores)
        ranked = [int(i) for i in np.argsort(-per_layer, kind="stable")]
    b = models.budgets(model_id, rank)[budget] if isinstance(budget, str) else budget
    return set(B.fill_budget(ranked, b, model_id, rank=rank, unit=unit).placement)


def _jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0


def bootstrap_topk(S, meta, definition, M, model_id, budget, unit, n: int | None = None, seed: int = 0,
                   circuits_: dict | None = None, frac: float = 0.05, null: bool = False,
                   n_null: int = 50, ref_null_n: int = 200) -> float:
    """Mean Jaccard between the full-data selection and selections from `n` bootstrap resamples of
    the problems (resampled with replacement within each (category, group, success) cell).
    `budget` is an int or 'small'/'medium'/'large'; `unit` is 'module' or 'layer'.
    null=False: selection from module scores (n defaults to 100).
    null=True: selection from null z-scores (step 2.7 "null on"); n defaults to 20 resamples, each
    scored against `n_null` label shuffles; the full-data reference uses `ref_null_n` shuffles (200 =
    `null_z`'s default; pass `ref_null_n=n_null` for NB2 step 2.7's equally-noisy reference)."""
    n = n or (20 if null else 100)
    S = _on_device(S)
    rng = np.random.default_rng(seed)
    if null:
        ref = _z(definition, S, meta, M, np.arange(len(meta)), ref_null_n, rng, circuits_, frac)
    else:
        ref = _module_scores_for(definition, S, meta, M, circ=circuits_, frac=frac)
    full = _top_set(ref, model_id, budget, unit)
    cells = list(_cell_index(meta).values())
    out = []
    for _ in range(n):
        rows = np.concatenate([rng.choice(c, len(c)) for c in cells])
        if null:
            sc = _z(definition, S, meta, M, rows, n_null, rng, circuits_, frac)
        else:
            sc = _module_scores_for(definition, S, meta, M, circ=circuits_, frac=frac, rows=rows)
        out.append(_jaccard(full, _top_set(sc, model_id, budget, unit)))
    return float(np.mean(out))


# ---------------------------------------------------------------- faithfulness (step 2.5)

def faithfulness(hooked, df: pd.DataFrame, edge_idx, edges, batch_size: int = 8,
                 corrupt_col: str = "corrupt_prompt") -> float:
    """How much of the full model's effect the circuit keeps, in %, with our logprob metric:
    100 * (m_circuit - m_corrupted) / (m_clean - m_corrupted), means over `df`. Edges outside the
    circuit carry the corrupted activations (`eap` `evaluate_graph`); `evaluate_baseline` gives
    the clean and corrupted values. (The authors' KL formula does not apply to a logprob metric.)"""
    import torch
    from lib import attribution as A
    A.ensure_eap()
    from eap.evaluate import evaluate_baseline, evaluate_graph
    from eap.graph import Graph
    g = Graph.from_model(hooked)
    keep = {edges[i] for i in np.asarray(edge_idx)}
    for node in g.nodes.values():
        node.in_graph = False
    for name, e in g.edges.items():
        e.in_graph = name in keep
        if e.in_graph:
            e.parent.in_graph = e.child.in_graph = True
    clean, corrupted, labels = A._inputs(hooked.tokenizer, df, corrupt_col)
    dl = torch.utils.data.DataLoader(A._EAPDataset(clean, corrupted, labels), batch_size=batch_size,
                                     collate_fn=A._collate)
    with A._eap_device(hooked.cfg.device), A._hf_tokenization():   # same tokens as per_problem_scores
        clean_m = evaluate_baseline(hooked, dl, A.target_logprob, quiet=True).mean().item()
        corr_m = evaluate_baseline(hooked, dl, A.target_logprob, run_corrupted=True, quiet=True).mean().item()
        circ_m = evaluate_graph(hooked, g, dl, A.target_logprob, quiet=True).mean().item()
    return 100.0 * (circ_m - corr_m) / (clean_m - corr_m)


# ---------------------------------------------------------------- CircuitLoRA's layer choice (step 4.1)

# Adapted from Circuit_LoRa/changecircuit_edge_keylayer.py (Xu0615/FinetuneCircuits @ fdaeeaa) via the
# replication's `critical_layers_from_circuits`: |after - before| per edge, summed per layer by the
# authors' own edge->layer map; returns every layer ranked (their top_k = the first k).
def circuitlora_layer_ranking(before_json: str, after_json: str, model_id: str) -> list[int]:
    from lib import attribution as A
    A.ensure_eap()
    from changecircuit_edge_keylayer import aggregate_diffs_per_layer, compute_edge_differences, load_circuit_json
    diffs = compute_edge_differences(load_circuit_json(before_json), load_circuit_json(after_json))
    layer_scores = aggregate_diffs_per_layer(diffs)
    L = models.n_layers(model_id)
    return sorted(range(L), key=lambda l: (-layer_scores.get(l, 0.0), l))
