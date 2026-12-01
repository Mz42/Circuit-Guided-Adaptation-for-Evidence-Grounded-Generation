import json
import os
import time
import random

import numpy as np
import pandas as pd
import pytest
import torch

from conftest import LLAMA_TOKENIZER, TINY_NEOX
from lib import attribution, scoring

pytestmark = pytest.mark.slow   # loads pythia-14m and runs real EAP-IG (CPU, ~15 s total)

PROBLEMS = [  # (category, group, prompt, answer, corrupt_prompt, success); hand-made, contract 1.1 columns
    ("addsub/add", "small", "12 + 7 =", "19", "13 + 7 =", True),
    ("addsub/add", "small", "8 + 8 =", "16", "8 + 9 =", False),
    ("addsub/add", "large", "95 + 60 =", "155", "95 + 61 =", True),
    ("addsub/add", "large", "70 + 45 =", "115", "71 + 45 =", False),
    ("addsub/sub", "small", "95 - 60 =", "35", "95 - 61 =", True),
    ("addsub/sub", "small", "50 - 25 =", "25", "50 - 24 =", False),
    ("addsub/sub", "large", "300 - 45 =", "255", "300 - 46 =", True),
    ("addsub/sub", "large", "400 - 100 =", "300", "400 - 101 =", False),
]


def _df(rows=PROBLEMS):
    df = pd.DataFrame(rows, columns=["category", "group", "prompt", "answer", "corrupt_prompt", "success"])
    df["id"] = [f"p{i}" for i in range(len(df))]
    df["task"] = "addsub"
    df["target"] = " " + df["answer"]
    df["corrupt_answer"] = df["answer"].astype(int).add(1).astype(str)
    df["cl_corrupt_prompt"] = [p.replace("+", "#").replace("-", "+").replace("#", "-") for p in df["prompt"]]
    df["cl_corrupt_answer"] = "0"
    return df


@pytest.fixture(scope="module")
def hooked():
    return attribution.load_hooked(TINY_NEOX, device="cpu")


@pytest.fixture(scope="module")
def graph(hooked):
    attribution.ensure_eap()
    from eap.graph import Graph
    return Graph.from_model(hooked)


def test_edge_names_on_pythia14m(graph):
    edges = list(graph.edges)
    assert len(edges) == 1084
    assert edges[0] == "input->a0.h0<q>" and edges[-1] == "m5->logits"
    assert {"a0.h1->m1", "m0->a1.h0<v>", "input->logits"} <= set(edges)
    for e in edges:
        scoring.parse_edge(e)


def test_attribution_sees_the_hf_tokenizer_default_ids(hooked):
    """Attribution input = exactly what evaluate.py labels: HF default tokenization (Pythia: no BOS)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TINY_NEOX)
    for r in _df().itertuples():
        for text in (r.prompt + r.target, r.corrupt_prompt + r.target):
            assert attribution._tokenize(hooked, [text])[0][0].tolist() == tok(text)["input_ids"]
    assert not attribution._hf_adds_bos(TINY_NEOX) and attribution._hf_adds_bos(LLAMA_TOKENIZER)


def test_batched_scores_equal_single_problem_scores():
    """Batching is exact: in float64 a batch gives each problem's batch-of-1 scores to rounding."""
    h = attribution.load_hooked(TINY_NEOX, device="cpu", dtype="float64")
    from eap.graph import Graph
    g = Graph.from_model(h)
    df = _df()[:4]
    batched = attribution._raw_scores(h, g, df, ig_steps=3, batch_size=8)
    single = np.concatenate([attribution._raw_scores(h, g, df.iloc[[i]], ig_steps=3) for i in range(len(df))])
    np.testing.assert_allclose(batched, single, rtol=0, atol=1e-10)


def test_block_checkpointing_gives_the_same_scores():
    """Block checkpointing (used for Llama-2, R2) recomputes activations in the backward pass; scores are unchanged."""
    from eap.graph import Graph
    df = _df()[:3]
    h = attribution.load_hooked(TINY_NEOX, device="cpu", dtype="float64")
    g = Graph.from_model(h)
    plain = attribution._raw_scores(h, g, df, ig_steps=3)
    attribution.enable_block_checkpointing(h)
    ckpt = attribution._raw_scores(h, g, df, ig_steps=3)
    np.testing.assert_allclose(ckpt, plain, rtol=0, atol=1e-10)


def test_per_problem_sum_matches_eap_batch(hooked, graph):
    """Mean of our raw per-problem scores == the `eap` package's own batch result (same metric)."""
    from eap.attribute import attribute
    from eap.graph import Graph
    df = _df()[:4]   # mixed token lengths: eap pads them into one batch, we batch by length
    raw = attribution._raw_scores(hooked, graph, df, ig_steps=5)
    clean, corrupted, labels = attribution._inputs(hooked.tokenizer, df, "corrupt_prompt")
    dl = torch.utils.data.DataLoader(attribution._EAPDataset(clean, corrupted, labels), batch_size=4,
                                     collate_fn=attribution._collate)
    g = Graph.from_model(hooked)
    with attribution._eap_device("cpu"), attribution._hf_tokenization():
        attribute(hooked, g, dl, lambda *a: attribution.target_logprob(*a, loss=True).sum(),
                  method="EAP-IG", ig_steps=5, quiet=True)
    eap = np.array([e.score for e in g.edges.values()])   # eap divides its batch sum by n_problems
    np.testing.assert_allclose(raw.mean(0), eap, rtol=0, atol=1e-6 * np.abs(eap).max())


def test_per_problem_scores_files_and_resume(hooked, graph, tmp_path):
    df = _df()
    out = str(tmp_path / "scores")
    t0 = time.time()
    assert attribution.per_problem_scores(hooked, df, out, ig_steps=5, chunk=3) == out
    print(f"\n{(time.time() - t0) / len(df):.3f} s per problem (pythia-14m, CPU, 5 IG steps)")
    assert sorted(os.listdir(out)) == ["chunk_0000.npy", "chunk_0001.npy", "chunk_0002.npy",
                                       "edges.json", "meta.json", "problem_ids.json"]
    assert np.load(os.path.join(out, "chunk_0000.npy")).dtype == np.float16
    meta = json.load(open(os.path.join(out, "meta.json")))
    assert meta["normalization"] == "abs_sum" and meta["edge_subset"] is None and meta["ig_steps"] == 5
    assert meta["scale"] == attribution.SHARE_SCALE
    S, edges, ids = attribution.load_scores(out)
    assert S.dtype == np.float32 and S.shape == (len(df), len(graph.edges))
    assert edges == list(graph.edges) and ids == list(df["id"])
    np.testing.assert_allclose(np.abs(S).sum(1), 1.0, atol=2e-3)          # shares (fp16 storage)
    raw = attribution._raw_scores(hooked, graph, df, ig_steps=5)
    shares = raw / np.abs(raw).sum(1, keepdims=True)
    # signs kept; atol covers fp32 noise between the two runs (batched differently), not storage
    np.testing.assert_allclose(S, shares, rtol=1e-3, atol=5e-5)
    stored = np.load(os.path.join(out, "chunk_0000.npy")).astype(np.float32)
    np.testing.assert_array_equal(stored / attribution.SHARE_SCALE, S[:3])   # exact power-of-two scale
    normal = lambda x: np.mean(np.abs(x) >= 6.1e-5)                          # share of values fp16 stores at full precision
    assert normal(stored) > 0.9 and normal(stored) > normal(S[:3]) + 0.2   # scaled vs unscaled (62% here)
    # resume: only the missing chunk is recomputed
    mtime = os.path.getmtime(os.path.join(out, "chunk_0000.npy"))
    os.remove(os.path.join(out, "chunk_0002.npy"))
    attribution.per_problem_scores(hooked, df, out, ig_steps=5, chunk=3)
    assert os.path.getmtime(os.path.join(out, "chunk_0000.npy")) == mtime
    np.testing.assert_array_equal(attribution.load_scores(out)[0], S)


def test_circuit_only_storage_path(hooked, tmp_path):
    """Contract 1.5 (Llama-2), with pythia-14m standing in: cell sums -> circuits -> union -> subset."""
    df = _df()
    tmp, out = str(tmp_path / "tmp_scores"), str(tmp_path / "scores")
    d, sums = attribution.per_problem_scores(hooked, df, out, ig_steps=3, chunk=4, tmp_dir=tmp, cell_sums=True)
    assert d == tmp and not os.path.exists(out)
    S_full, edges_full, _ = attribution.load_scores(tmp)
    means = scoring.means_from_sums(sums)
    ref = scoring.cell_means(S_full, df)
    assert set(means) == set(ref)
    for k in ref:
        np.testing.assert_allclose(means[k], ref[k], rtol=1e-3, atol=1e-7)   # in-pass sums use fp32 rows; ref the fp16 files
    circ = scoring.circuits_from_means(means, frac=0.05)
    keep = np.unique(np.concatenate([c[s] for c in circ.values() for s in ("success", "failure")]))
    attribution.subset_scores(tmp, keep, out)
    assert not os.path.exists(tmp)
    S, edges, ids = attribution.load_scores(out)
    assert edges == [edges_full[i] for i in keep] and ids == list(df["id"])
    np.testing.assert_array_equal(S, S_full[:, keep])
    meta = json.load(open(os.path.join(out, "meta.json")))
    assert meta["edge_subset"] == "circuit_union" and meta["scale"] == attribution.SHARE_SCALE
    # scoring on the subset with circuits held fixed gives the full-graph scores restricted to `keep`
    sub_circ = scoring.remap_circuits(circ, keep)
    full_scores = scoring.edge_scores("differ", S_full, df, circ)
    np.testing.assert_allclose(scoring.edge_scores("differ", S, df, sub_circ), full_scores[keep], atol=1e-7)
    assert np.all(full_scores[np.setdiff1d(np.arange(len(edges_full)), keep)] == 0)


def test_faithfulness(hooked, graph):
    df = _df()
    S = attribution._raw_scores(hooked, graph, df, ig_steps=3)
    edges = list(graph.edges)
    order = np.argsort(-np.abs(S.mean(0)))
    all_edges = scoring.faithfulness(hooked, df, np.arange(len(edges)), edges)
    top = scoring.faithfulness(hooked, df, order[:300], edges)
    assert abs(all_edges - 100) < 1e-3          # the full graph is the full model
    assert np.isfinite(top)


def test_circuitlora_circuit(hooked, tmp_path):
    path, faith = attribution.circuitlora_circuit(hooked, _df(), "before", str(tmp_path), n=8)
    g = json.load(open(path))
    assert all("<" not in e for e in g["edges"])        # q/k/v collapsed, as in the authors' pipeline
    assert os.path.exists(tmp_path / "raw" / "before.json") and np.isfinite(faith)
    ranking = scoring.circuitlora_layer_ranking(path, path, TINY_NEOX)
    assert sorted(ranking) == list(range(6))


def test_circuitlora_llama_prompts_end_before_a_digit():
    """Llama: after the adapted prompt the next token of prompt + target is a digit (not a bare '▁')."""
    from transformers import AutoTokenizer
    from lib import data
    tok = AutoTokenizer.from_pretrained(LLAMA_TOKENIZER)
    df = pd.concat([data.generate(c, 3, random.Random(0), tokenizer=tok)
                    for c in ["addsub/add/carry/1-100", "muldiv/mul/ge100", "sequence", "lcm", "function/slope1-10"]])
    clean, corrupt = attribution._cl_prompts(df, "llama")
    for p, c, (_, r) in zip(clean, corrupt, df.iterrows()):
        assert p.startswith(r["prompt"]) and c.startswith(r["cl_corrupt_prompt"])
        full = r["prompt"] + r["target"]
        assert full.startswith(p)
        ids = tok(p)["input_ids"]
        nxt = tok(full)["input_ids"][len(ids)]
        assert tok(full)["input_ids"][:len(ids)] == ids
        assert tok.convert_ids_to_tokens(nxt).isdigit(), (p, tok.convert_ids_to_tokens(nxt))
        assert len(tok(p)["input_ids"]) == len(tok(c)["input_ids"])
    # neox: unchanged
    assert attribution._cl_prompts(df, "neox") == (list(df["prompt"]), list(df["cl_corrupt_prompt"]))


def test_abs_sums_and_chunk_sums(hooked, tmp_path):
    df = _df()
    out = str(tmp_path / "scores")
    d, sums, asums = attribution.per_problem_scores(hooked, df, out, ig_steps=3, chunk=3, cell_sums=True, abs_sums=True)
    S, _, _ = attribution.load_scores(d)
    np.testing.assert_allclose(scoring.attrsize_from_sums(asums), scoring.edge_scores("attrsize", S, df),
                               rtol=1e-3, atol=1e-7)
    # re-read from the (scaled) chunks under another success rule
    df["other"] = ~df["success"]
    re = attribution.cell_sums_from_chunks(d, df, "other")
    ref = scoring.cell_means(S, df.assign(success=df["other"]))
    for k, v in scoring.means_from_sums(re).items():
        np.testing.assert_allclose(v, ref[k], rtol=1e-5, atol=1e-8)
    assert attribution.per_problem_scores(hooked, df, out, ig_steps=3, chunk=3, cell_sums=True)[0] == d   # 2-tuple kept
