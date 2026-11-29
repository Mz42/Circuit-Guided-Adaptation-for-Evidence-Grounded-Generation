"""LoRA adapters on an arbitrary placement {module_name: rank}, or full fine-tuning (placement=None).

Choice: the CircuitLoRA authors' LoRA layer, not PEFT. `LoRALinear` below is copied from
Xu0615/FinetuneCircuits @ fdaeeaac63d555aa4bfcae1d4d0cf25e30b8c70f, Circuit_LoRa/circuit_weighted_lora.py
(same init and scaling as our replication's `build_lora_model`), but applied only to the listed modules
instead of every nn.Linear. It has exactly rank * (d_in + d_out) trainable parameters per module (no bias),
so the trainable count equals sum(models.ModuleInfo.cost(rank)). The authors' EnhancedLoRALinear is the
same layer at a higher rank, so CircuitLoRA's mixed setting is just a placement with ranks 32 and 8.

The update method is one entry of UPDATE_METHODS: a constructor (linear, rank, alpha, dropout) -> nn.Module.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.init as init


# Copied from Circuit_LoRa/circuit_weighted_lora.py (commit above), unchanged except for comments.
class LoRALinear(nn.Module):
    def __init__(self, original_linear, r=4, alpha=1.0, dropout=0.0):
        super().__init__()
        self.original_linear = original_linear
        self.r = r
        self.alpha = alpha
        self.scaling = self.alpha / self.r
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(r, original_linear.in_features))
        self.lora_B = nn.Parameter(torch.empty(original_linear.out_features, r))
        init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        init.zeros_(self.lora_B)
        for param in self.original_linear.parameters():
            param.requires_grad = False

    def forward(self, x):
        return self.original_linear(x) + self.dropout(x) @ self.lora_A.t() @ self.lora_B.t() * self.scaling


UPDATE_METHODS = {"lora": LoRALinear}


def apply(model, placement: dict[str, int] | None, alpha_ratio: float = 2.0, dropout: float = 0.0,
          method: str = "lora"):
    """Wrap exactly the modules in `placement` (alpha = alpha_ratio * rank) and freeze everything else.
    placement=None: full fine-tuning (every weight trainable)."""
    if placement is None:
        for p in model.parameters():
            p.requires_grad = True
        return model
    for p in model.parameters():
        p.requires_grad = False
    make = UPDATE_METHODS[method]
    for name, r in placement.items():
        parent_name, child = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        linear = getattr(parent, child)
        assert isinstance(linear, nn.Linear), f"{name} is {type(linear).__name__}, not nn.Linear"
        setattr(parent, child, make(linear, r, alpha_ratio * r, dropout))
    return model


def n_trainable(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def merge(model):
    """Fold each LoRALinear into its base weight so the model is a plain HF model again
    (e.g. for HookedTransformer in CircuitLoRA's "after" circuit). Adapted from the replication's `merge_lora`."""
    for name, mod in list(model.named_modules()):
        if isinstance(mod, LoRALinear):
            lin = mod.original_linear
            lin.weight += ((mod.lora_B @ mod.lora_A) * mod.scaling).to(lin.weight.dtype)
            parent_name, child = name.rsplit(".", 1)
            setattr(model.get_submodule(parent_name), child, lin)
    return model
