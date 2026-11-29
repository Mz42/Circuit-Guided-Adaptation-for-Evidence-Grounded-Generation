import importlib.util
import json
import os

import numpy as np
import pytest

from conftest import LLAMA2, PYTHIA
from lib import budget, models, select

HARNESS = os.path.join(os.path.dirname(__file__), "..", "..", "RAFT", "raft_circuitlora_train_eval.py")


def _cost(placement, model_id):
    idx = models.module_index(model_id)
    return sum(idx[n].cost(r) for n, r in placement.items())


def test_known_budget_numbers():
    assert models.budgets(PYTHIA)["medium"] == 2_097_152
    assert models.layer_cost(LLAMA2) == 2_498_560


@pytest.mark.parametrize("model_id", [PYTHIA, LLAMA2])
def test_module_fill_error_is_small_and_unbiased(model_id):
    max_cost = max(m.cost(32) for m in models.adapter_modules(model_id))
    for name, b in models.budgets(model_id).items():
        errors = []
        for seed in range(300):
            sel = budget.fill_budget(budget.random_ranking(model_id, "module", seed), b, model_id)
            assert sel.params == _cost(sel.placement, model_id)
            assert set(sel.placement) == set(sel.units)
            errors.append(sel.params - b)
        errors = np.array(errors)
        assert np.abs(errors).max() <= max_cost / 2, name
        assert abs(errors.mean()) < 0.1 * max_cost, (name, errors.mean())
        assert (errors > 0).any() and (errors < 0).any(), name


def test_fill_rule_closest_to_budget():
    # Pythia costs at rank 32: qkv 262144, attn_out 131072, mlp_in = mlp_out = 327680.
    q, o, i = "gpt_neox.layers.0.attention.query_key_value", "gpt_neox.layers.0.attention.dense", \
        "gpt_neox.layers.0.mlp.dense_h_to_4h"
    # 262144 then +327680 = 589824: over by 189824 vs under by 137856 -> stop without it
    assert budget.fill_budget([q, i, o], 400_000, PYTHIA).units == [q]
    # budget 500000: over by 89824 vs under by 237856 -> add it, then stop (o is never added)
    assert budget.fill_budget([q, i, o], 500_000, PYTHIA).units == [q, i]


@pytest.mark.parametrize("model_id", [PYTHIA, LLAMA2])
def test_layer_unit_hits_budgets_exactly(model_id):
    n_per_layer = len(models.adapter_modules(model_id)) // models.n_layers(model_id)
    for (name, b), k in zip(models.budgets(model_id).items(), (1, 2, 5)):
        ranking = budget.random_ranking(model_id, "layer", seed=k)
        sel = budget.fill_budget(ranking, b, model_id, unit="layer")
        assert sel.params == b, name
        assert sel.units == ranking[:k]
        assert len(sel.placement) == k * n_per_layer
        assert {models.module_index(model_id)[n].layer for n in sel.placement} == set(ranking[:k])


def test_random_ranking_deterministic():
    a = budget.random_ranking(PYTHIA, "module", 3)
    assert a == budget.random_ranking(PYTHIA, "module", 3)
    assert a != budget.random_ranking(PYTHIA, "module", 4)
    assert sorted(a) == sorted(m.name for m in models.adapter_modules(PYTHIA))
    assert sorted(budget.random_ranking(PYTHIA, "layer", 0)) == list(range(models.n_layers(PYTHIA)))


def test_rank_layer_scores_mixed_jaccard():
    names = [m.name for m in models.adapter_modules(PYTHIA)]
    scores = {n: 0.0 for n in names}
    scores[names[5]] = 2.0
    scores[names[9]] = 1.0
    scores[names[3]] = 1.0
    r = select.rank(scores)
    assert r[:3] == [names[5], names[3], names[9]]  # tie broken by module order
    assert r[3:] == [n for n in names if n not in r[:3]]

    ls = select.layer_scores(scores, PYTHIA)
    assert ls[0] == 1.0 and ls[1] == 2.0 and ls[2] == 1.0 and ls[3] == 0.0 and len(ls) == models.n_layers(PYTHIA)

    mp = select.mixed_placement([1, 4], PYTHIA)
    assert set(mp) == set(names)
    assert {n for n, r in mp.items() if r == 32} == {m.name for m in models.adapter_modules(PYTHIA)
                                                     if m.layer in (1, 4)}
    assert set(mp.values()) == {32, 8}

    assert select.jaccard([1, 2, 3], [2, 3, 4]) == 0.5
    assert select.jaccard(set(), set()) == 1.0
    assert select.shared(range(10), list(range(7)) + [10, 11, 12]) == 0.7   # Jaccard would be 7/13
    assert select.shared(set(), set()) == 1.0


def _read_manifest():
    pytest.importorskip("peft")
    spec = importlib.util.spec_from_file_location("raft_harness", HARNESS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.read_manifest


@pytest.mark.parametrize("model_id", [PYTHIA, LLAMA2])
def test_manifest_round_trip(tmp_path, model_id):
    from pathlib import Path
    read_manifest = _read_manifest()
    sel = budget.fill_budget(budget.random_ranking(model_id, "module", 0),
                             models.budgets(model_id)["medium"], model_id)
    path = tmp_path / "m.json"
    select.write_manifest(sel, str(path), model_id, "contrastlora", notes="test")
    m = read_manifest(Path(path))
    assert m["target_modules"] == list(sel.placement)
    assert m["rank"] == 32 and m["alpha"] == 64 and m["dropout"] == 0.0
    assert m["expected_trainable_parameters"] == sel.params == _cost(sel.placement, model_id)
    assert m["model_id"] == model_id and m["method"] == "contrastlora"
    assert "rank_pattern" not in m
    assert set(m["target_modules"]) <= set(models.module_index(model_id))


def test_manifest_mixed_ranks(tmp_path):
    from pathlib import Path
    read_manifest = _read_manifest()
    mp = select.mixed_placement([0, 3, 7, 10, 20], PYTHIA)
    path = tmp_path / "mixed.json"
    select.write_manifest(mp, str(path), PYTHIA, "circuitlora")
    m = read_manifest(Path(path))
    assert m["rank"] == 8 and m["alpha"] == 16
    assert m["expected_trainable_parameters"] == _cost(mp, PYTHIA)
    assert all(mp[n] == r == 32 for n, r in m["rank_pattern"].items())
    assert len(m["rank_pattern"]) == 5 * 4
    assert m["alpha_pattern"] == {n: 64 for n in m["rank_pattern"]}
    assert json.loads(path.read_text())["target_modules"] == list(mp)
