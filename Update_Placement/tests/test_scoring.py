import json

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from conftest import LLAMA2, TINY_NEOX
from lib import models, scoring

# ---------------------------------------------------------------- edge -> module mapping

EDGES = ["input->a0.h0<q>", "a0.h0->a1.h1<k>", "a0.h1->m1", "m0->a1.h0<v>", "m1->logits", "input->m0"]
# Per edge: {(layer, kind): weight} for all-to-source and all-to-destination.
SRC = {
    "neox": [{}, {(0, "attn_out"): 1}, {(0, "attn_out"): 1}, {(0, "mlp_out"): 1}, {(1, "mlp_out"): 1}, {}],
    "llama": [{}, {(0, "o"): 1}, {(0, "o"): 1}, {(0, "down"): 1}, {(1, "down"): 1}, {}],
}
DST = {
    "neox": [{(0, "qkv"): 1}, {(1, "qkv"): 1}, {(1, "mlp_in"): 1}, {(1, "qkv"): 1}, {}, {(0, "mlp_in"): 1}],
    "llama": [{(0, "q"): 1}, {(1, "k"): 1}, {(1, "gate"): .5, (1, "up"): .5}, {(1, "v"): 1}, {},
              {(0, "gate"): .5, (0, "up"): .5}],
}


def _dense(spec, model_id):
    col = {(m.layer, m.kind): j for j, m in enumerate(models.adapter_modules(model_id))}
    out = np.zeros((len(spec), len(col)))
    for i, d in enumerate(spec):
        for k, w in d.items():
            out[i, col[k]] += w
    return out


def test_parse_edge():
    assert scoring.parse_edge("a0.h3->a2.h1<q>") == (("attn", 0, None), ("attn", 2, "q"))
    assert scoring.parse_edge("m4->logits") == (("mlp", 4, None), ("logits", None, None))
    assert scoring.parse_edge("input->m10") == (("input", None, None), ("mlp", 10, None))
    with pytest.raises(ValueError):
        scoring.parse_edge("x1->m2")


@pytest.mark.parametrize("model_id,fam", [(TINY_NEOX, "neox"), (LLAMA2, "llama")])
def test_edge_module_matrix_exact(model_id, fam):
    src, dst = _dense(SRC[fam], model_id), _dense(DST[fam], model_id)
    M = {r: scoring.edge_module_matrix(EDGES, model_id, r) for r in scoring.RULES}
    assert all(sp.issparse(m) for m in M.values())
    np.testing.assert_array_equal(M["source"].toarray(), src)
    np.testing.assert_array_equal(M["destination"].toarray(), dst)
    np.testing.assert_array_equal(M["half"].toarray(), 0.5 * (src + dst))
    # module scores are edge_scores @ M
    v = np.arange(1, 7, dtype=float)
    np.testing.assert_allclose(scoring.module_scores(v, M["half"]), v @ (0.5 * (src + dst)))


def test_mapping_on_real_eap_graph():
    """Every edge name of the real eap Graph (pythia-14m shape) parses; weights per edge are as
    expected: 1 when both endpoints are modules, 0.5 under 'half' when one end is input/logits."""
    from lib import attribution
    attribution.ensure_eap()
    from eap.graph import Graph
    g = Graph.from_model({"n_layers": 6, "n_heads": 4, "parallel_attn_mlp": True})
    edges = list(g.edges)
    M = scoring.edge_module_matrix(edges, TINY_NEOX, "half")
    rows = np.asarray(M.sum(1)).ravel()
    n_io = np.array([e.startswith("input->") + e.endswith("->logits") for e in edges])
    assert "input->logits" in edges and n_io.max() == 2
    np.testing.assert_allclose(rows, 1.0 - 0.5 * n_io)


# ---------------------------------------------------------------- definitions on a hand-made example

MS = {"small": [0.4, 0.3, 0.2, 0.05, 0.03, 0.02], "large": [0.2, 0.3, 0.2, 0.15, 0.07, 0.08]}
MF = {"small": [0.2, 0.1, 0.05, 0.4, -0.2, 0.05], "large": [0.2, 0.1, 0.05, 0.2, -0.4, 0.05]}
EXPECTED = {
    # success circuit {0,1,2}, failure circuit {0,3,4} (frac 0.5 -> 3 of 6 edges)
    "differ": [0.1, 0.2, 0.15, 0.2, 0.35, 0],
    "underused": [0.1, 0.2, 0.15, 0, 0.35, 0],
    "missing": [0, 0.2, 0.15, 0, 0, 0],
    "misleading": [0, 0, 0, 0, 0.3, 0],
}


def _example(cat="c", scale=1.0):
    """small/success has 3 problems (noise cancels in the mean), the other cells 1 each."""
    rows, meta = [], []
    noise = 0.01 * np.array([1, -1, 1, -1, 1, -1])
    for g in ("small", "large"):
        succ = [np.array(MS[g])] if g == "large" else [np.array(MS[g]) + noise, np.array(MS[g]) - noise, np.array(MS[g])]
        for r in succ:
            rows.append(scale * r)
            meta.append((cat, g, True))
        rows.append(scale * np.array(MF[g]))
        meta.append((cat, g, False))
    return np.array(rows, dtype=np.float32), pd.DataFrame(meta, columns=["category", "group", "success"])


def _attrsize_expected():
    small = (3 * np.abs(MS["small"]) + np.abs(MF["small"])) / 4
    large = (np.abs(MS["large"]) + np.abs(MF["large"])) / 2
    return (small + large) / 2


def test_circuits_and_definitions_hand_computed():
    S, meta = _example()
    circ = scoring.circuits(S, meta, frac=0.5)
    assert list(circ["c"]["success"]) == [0, 1, 2]
    assert list(circ["c"]["failure"]) == [0, 3, 4]
    for d, exp in EXPECTED.items():
        np.testing.assert_allclose(scoring.edge_scores(d, S, meta, circ), exp, atol=1e-6, err_msg=d)
    np.testing.assert_allclose(scoring.edge_scores("attrsize", S, meta), _attrsize_expected(), atol=1e-6)


def test_categories_weighted_equally():
    S1, m1 = _example("c1")
    S2, m2 = _example("c2", scale=2.0)
    S2, m2 = np.concatenate([S2] * 3), pd.concat([m2] * 3)   # 3x more problems in c2: must not matter
    S, meta = np.concatenate([S1, S2]), pd.concat([m1, m2], ignore_index=True)
    circ = scoring.circuits(S, meta, frac=0.5)
    for d, exp in EXPECTED.items():
        np.testing.assert_allclose(scoring.edge_scores(d, S, meta, circ), 1.5 * np.array(exp), atol=1e-6)
    np.testing.assert_allclose(scoring.edge_scores("attrsize", S, meta), 1.5 * _attrsize_expected(), atol=1e-6)


def test_means_from_sums_and_remap():
    S, meta = _example()
    means = scoring.cell_means(S, meta)
    sums = {k: (v * n, n) for k, v, n in [(k, v, (meta[["category", "group", "success"]].apply(tuple, axis=1) == k).sum())
                                          for k, v in means.items()]}
    circ = scoring.circuits_from_means(scoring.means_from_sums(sums), frac=0.5)
    assert list(circ["c"]["failure"]) == [0, 3, 4]
    sub = scoring.remap_circuits({"c": {"success": np.array([2, 5]), "failure": np.array([5])}}, [9, 5, 2])
    assert sub["c"]["success"].tolist() == [0, 1] and sub["c"]["failure"].tolist() == [1]   # columns of [2, 5, 9]


# ---------------------------------------------------------------- null and bootstrap

def _random_problems(n_edges=60, per_cell=25, seed=0):
    rng = np.random.default_rng(seed)
    meta = pd.DataFrame([(c, g) for c in ("c1", "c2") for g in ("small", "large") for _ in range(2 * per_cell)],
                        columns=["category", "group"])
    meta["success"] = rng.permutation(np.tile([True, False], len(meta) // 2))
    S = rng.normal(size=(len(meta), n_edges)).astype(np.float32)
    return S, meta


def _random_M(n_edges, model_id=TINY_NEOX, seed=0):
    n_mod = len(models.adapter_modules(model_id))
    cols = np.random.default_rng(seed).integers(0, n_mod, n_edges)
    return sp.csr_matrix((np.ones(n_edges), (np.arange(n_edges), cols)), shape=(n_edges, n_mod))


def test_null_z_is_standard_under_random_labels():
    S, meta = _random_problems(n_edges=240)
    M = _random_M(240)
    z = scoring.null_z(S, meta, "differ", M, n=200, seed=1, frac=0.2)
    assert abs(z.mean()) < 0.5 and 0.6 < z.std() < 1.5, (z.mean(), z.std())
    with pytest.raises(ValueError):
        scoring.null_z(S, meta, "attrsize", M)


def test_null_z_detects_planted_signal():
    S, meta = _random_problems(n_edges=240)
    M = _random_M(240)
    planted = M.toarray()[:, 5].astype(bool)          # every edge into module 5
    S[np.ix_(meta["success"].to_numpy(), planted)] += 1.0
    z = scoring.null_z(S, meta, "differ", M, n=100, seed=1, frac=0.2)
    assert z.argmax() == 5 and z[5] > 5


def test_bootstrap_null_on_is_stable_for_a_planted_layer():
    """null=True path (step 2.7 'null on'), CPU: a strong signal on every module of layer 2 is chosen
    in every resample at the 1-layer budget."""
    S, meta = _random_problems(n_edges=240)
    M = _random_M(240)
    layer2 = [j for j, m in enumerate(models.adapter_modules(TINY_NEOX)) if m.layer == 2]
    planted = M.toarray()[:, layer2].any(1)
    S[np.ix_(meta["success"].to_numpy(), planted)] += 1.0
    j = scoring.bootstrap_topk(S, meta, "differ", M, TINY_NEOX, "small", "layer", n=3, n_null=10,
                               frac=0.2, null=True)
    assert j == 1.0


@pytest.mark.parametrize("unit", ["module", "layer"])
def test_bootstrap_is_one_when_problems_identical(unit):
    S, meta = _random_problems(n_edges=120)
    keys = meta[["category", "group", "success"]].apply(tuple, axis=1)
    for k in keys.unique():                            # every problem identical to the others in its cell
        idx = np.flatnonzero(keys == k)
        S[idx] = S[idx[0]]
    M = _random_M(120)
    for d in ("differ", "attrsize"):
        assert scoring.bootstrap_topk(S, meta, d, M, TINY_NEOX, "medium", unit, n=10, frac=0.2) == 1.0


def test_bootstrap_below_one_for_noise():
    S, meta = _random_problems(n_edges=120)
    assert scoring.bootstrap_topk(S, meta, "differ", _random_M(120), TINY_NEOX, "small", "module", n=10, frac=0.2) < 1.0


# ---------------------------------------------------------------- CircuitLoRA layer ranking

def test_circuitlora_layer_ranking(tmp_path):
    before = {"edges": {"a0.h0->m1": {"score": 1.0, "in_graph": True}, "m2->logits": {"score": 0.5, "in_graph": True}}}
    after = {"edges": {"a0.h0->m1": {"score": 1.5, "in_graph": True}, "m2->logits": {"score": 2.0, "in_graph": True},
                       "input->a1.h0": {"score": 0.2, "in_graph": True}}}
    b, a = tmp_path / "b.json", tmp_path / "a.json"
    b.write_text(json.dumps(before))
    a.write_text(json.dumps(after))
    # layer 2: |2.0-0.5| = 1.5; layer 0: |1.5-1.0| + 0.2 (input counts as layer 0, authors' map) = 0.7
    assert scoring.circuitlora_layer_ranking(str(b), str(a), TINY_NEOX) == [2, 0, 1, 3, 4, 5]


def test_attrsize_from_sums_equals_edge_scores():
    rng = np.random.default_rng(0)
    n, E = 60, 9
    S = rng.normal(size=(n, E)).astype(np.float32)
    meta = pd.DataFrame({"category": rng.choice(["a", "b", "c"], n), "group": rng.choice(["small", "large"], n),
                         "success": rng.random(n) < 0.4})
    abs_sums = {}
    for (c, g, s), idx in meta.groupby(["category", "group", "success"]).indices.items():
        abs_sums[(c, g, bool(s))] = (np.abs(S[idx]).sum(0), len(idx))
    np.testing.assert_allclose(scoring.attrsize_from_sums(abs_sums), scoring.edge_scores("attrsize", S, meta), rtol=1e-5)


def test_categories_without_contrast_are_skipped():
    S1, m1 = _example("c1")
    S2, m2 = _example("c2", scale=2.0)
    S, meta = np.concatenate([S1, S2]), pd.concat([m1, m2], ignore_index=True)
    circ = scoring.circuits(S, meta, frac=0.5)
    meta_no_c2_fail = meta.copy()
    meta_no_c2_fail.loc[meta.category == "c2", "success"] = True   # c2: no failures in any group
    for d, exp in EXPECTED.items():
        np.testing.assert_allclose(scoring.edge_scores(d, S, meta_no_c2_fail, circ), exp, atol=1e-6)
    with pytest.raises(ValueError, match="no category"):
        scoring.edge_scores("differ", S, meta.assign(success=True), circ)
