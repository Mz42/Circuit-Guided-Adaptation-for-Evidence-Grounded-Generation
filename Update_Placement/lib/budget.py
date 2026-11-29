"""Budget filler (ROADMAP §3 `budget.py`).

Adds units (modules, or whole layers) from the top of a ranking. When the next unit would
push the total past the budget, it is added only if that lands closer to the budget than
stopping; then filling stops. So a set misses the budget by at most half a unit's cost,
sometimes over and sometimes under.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lib import models


@dataclass
class Selection:
    placement: dict[str, int]   # {module_name: rank}
    params: int                 # exact trainable-parameter count
    units: list                 # chosen units in ranking order (module names or layer ints)


def _unit_modules(model_id: str, unit: str, u) -> list[models.ModuleInfo]:
    if unit == "module":
        return [models.module_index(model_id)[u]]
    if unit == "layer":
        return [m for m in models.adapter_modules(model_id) if m.layer == u]
    raise ValueError(f"unit must be 'module' or 'layer', got {unit!r}")


def fill_budget(ranked: list[str] | list[int], budget: int, model_id: str, rank: int = 32,
                unit: str = "module") -> Selection:
    placement, total, units = {}, 0, []
    for u in ranked:
        mods = _unit_modules(model_id, unit, u)
        c = sum(m.cost(rank) for m in mods)
        crossing = total + c > budget
        over, under = total + c - budget, budget - total
        # Exact ties are common on Pythia (all module costs are multiples of 131,072). Breaking
        # them always the same way would bias sets under (or over) budget, so alternate
        # deterministically on the number of units already chosen.
        if crossing and (over > under or (over == under and len(units) % 2 == 0)):
            break
        placement.update({m.name: rank for m in mods})
        total += c
        units.append(u)
        if crossing:
            break
    return Selection(placement, total, units)


def random_ranking(model_id: str, unit: str, seed: int) -> list:
    """Deterministic random permutation of all modules (names) or all layers (ints)."""
    if unit == "module":
        items = [m.name for m in models.adapter_modules(model_id)]
    elif unit == "layer":
        items = list(range(models.n_layers(model_id)))
    else:
        raise ValueError(f"unit must be 'module' or 'layer', got {unit!r}")
    order = np.random.default_rng(seed).permutation(len(items))
    return [items[i] for i in order]
