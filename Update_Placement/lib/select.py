"""Scores -> ranking -> placement, and manifests for the RAFT harness (ROADMAP §3 `select.py`).

Manifest format: IMPLEMENTATION_PLAN.md contract 1.7, read by `RAFT/raft_circuitlora_train_eval.py`
(`read_manifest`, then PEFT `LoraConfig(r=rank, lora_alpha=alpha, rank_pattern, alpha_pattern)`).
"""

from __future__ import annotations

import json
import os
from collections import Counter

from lib import models


def rank(scores: dict) -> list:
    """Keys sorted by descending score; ties keep the dict's order (module order if built that way)."""
    return sorted(scores, key=lambda k: -scores[k])


def layer_scores(module_scores: dict[str, float], model_id: str) -> dict[int, float]:
    """Sum of module scores per layer (every layer present)."""
    idx = models.module_index(model_id)
    out = {i: 0.0 for i in range(models.n_layers(model_id))}
    for name, s in module_scores.items():
        out[idx[name].layer] += float(s)
    return out


def mixed_placement(chosen_layers: list[int], model_id: str, r_c: int = 32, r_o: int = 8) -> dict[str, int]:
    """CircuitLoRA's mixed-rank setup: rank r_c on every module of the chosen layers, r_o elsewhere."""
    chosen = set(chosen_layers)
    return {m.name: r_c if m.layer in chosen else r_o for m in models.adapter_modules(model_id)}


def write_manifest(selection, path: str, model_id: str, method: str, alpha=None,
                   dropout: float = 0.0, notes: str = "") -> dict:
    """Write a manifest (contract 1.7). `selection` is a budget.Selection or a {module: rank} dict.

    `rank` is the most common rank; modules at other ranks go to `rank_pattern`/`alpha_pattern`.
    `alpha` defaults to 2*rank (the replication's convention); other ranks keep the same alpha/rank ratio.
    """
    placement = getattr(selection, "placement", selection)
    idx = models.module_index(model_id)
    r = Counter(placement.values()).most_common(1)[0][0]
    alpha = 2 * r if alpha is None else alpha
    manifest = {"method": method, "model_id": model_id, "target_modules": list(placement),
                "rank": r, "alpha": alpha, "dropout": dropout,
                "expected_trainable_parameters": sum(idx[n].cost(k) for n, k in placement.items()),
                "selection_source": "Update_Placement/lib/select.py", "notes": notes}
    other = {n: k for n, k in placement.items() if k != r}
    if other:
        manifest["rank_pattern"] = other
        manifest["alpha_pattern"] = {n: k * alpha // r for n, k in other.items()}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def shared(a, b) -> float:
    """"Overlap"/"agreement" of two module sets (steps 2.3, 2.7, 5.3, 5.4): fraction shared,
    |A∩B| / max(|A|, |B|). Not Jaccard (that is stability's measure)."""
    a, b = set(a), set(b)
    return 1.0 if not a and not b else len(a & b) / max(len(a), len(b))
