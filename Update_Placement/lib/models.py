"""Adapter-capable modules and their parameter costs, for Pythia (GPT-NeoX) and Llama.

Module names are the full Hugging Face module paths (e.g.
``gpt_neox.layers.5.attention.query_key_value`` or ``model.layers.5.self_attn.q_proj``),
which is also what PEFT ``target_modules`` and the RAFT harness manifest expect.
Dimensions come from the model config, so nothing here loads weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

# Fallback dims for gated configs (Llama-2 needs an HF token to fetch its config).
_KNOWN = {
    "meta-llama/Llama-2-7b-hf": dict(family="llama", n_layers=32, hidden=4096, inter=11008, n_heads=32, n_kv_heads=32),
    "EleutherAI/pythia-1.4b-deduped": dict(family="neox", n_layers=24, hidden=2048, inter=8192, n_heads=16, n_kv_heads=16),
    "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T": dict(family="llama", n_layers=22, hidden=2048, inter=5632, n_heads=32, n_kv_heads=4),
}

NEOX_KINDS = ("qkv", "attn_out", "mlp_in", "mlp_out")
LLAMA_KINDS = ("q", "k", "v", "o", "gate", "up", "down")


@dataclass(frozen=True)
class ModuleInfo:
    name: str    # full HF module path
    layer: int
    kind: str    # one of NEOX_KINDS or LLAMA_KINDS
    d_in: int
    d_out: int

    def cost(self, rank: int) -> int:
        """Trainable parameters of a rank-`rank` LoRA adapter on this module."""
        return rank * (self.d_in + self.d_out)


@lru_cache(maxsize=None)
def _dims(model_id: str) -> dict:
    try:
        from transformers import AutoConfig
        c = AutoConfig.from_pretrained(model_id)
    except Exception:
        if model_id in _KNOWN:
            return _KNOWN[model_id]
        raise
    if c.model_type == "gpt_neox":
        return dict(family="neox", n_layers=c.num_hidden_layers, hidden=c.hidden_size,
                    inter=c.intermediate_size, n_heads=c.num_attention_heads,
                    n_kv_heads=c.num_attention_heads)
    if c.model_type == "llama":
        return dict(family="llama", n_layers=c.num_hidden_layers, hidden=c.hidden_size,
                    inter=c.intermediate_size, n_heads=c.num_attention_heads,
                    n_kv_heads=getattr(c, "num_key_value_heads", None) or c.num_attention_heads)
    raise ValueError(f"unsupported model_type {c.model_type!r} for {model_id}")


def family(model_id: str) -> str:
    """'neox' (Pythia) or 'llama'."""
    return _dims(model_id)["family"]


def n_layers(model_id: str) -> int:
    return _dims(model_id)["n_layers"]


@lru_cache(maxsize=None)
def adapter_modules(model_id: str) -> tuple[ModuleInfo, ...]:
    """Every module that can hold an adapter, ordered by layer then kind."""
    d = _dims(model_id)
    h, f, L = d["hidden"], d["inter"], d["n_layers"]
    kv = h * d["n_kv_heads"] // d["n_heads"]
    out = []
    for i in range(L):
        if d["family"] == "neox":
            p = f"gpt_neox.layers.{i}"
            spec = [("qkv", f"{p}.attention.query_key_value", h, 3 * h),
                    ("attn_out", f"{p}.attention.dense", h, h),
                    ("mlp_in", f"{p}.mlp.dense_h_to_4h", h, f),
                    ("mlp_out", f"{p}.mlp.dense_4h_to_h", f, h)]
        else:
            p = f"model.layers.{i}"
            spec = [("q", f"{p}.self_attn.q_proj", h, h),
                    ("k", f"{p}.self_attn.k_proj", h, kv),
                    ("v", f"{p}.self_attn.v_proj", h, kv),
                    ("o", f"{p}.self_attn.o_proj", h, h),
                    ("gate", f"{p}.mlp.gate_proj", h, f),
                    ("up", f"{p}.mlp.up_proj", h, f),
                    ("down", f"{p}.mlp.down_proj", f, h)]
        out += [ModuleInfo(name, i, kind, di, do) for kind, name, di, do in spec]
    return tuple(out)


def module_index(model_id: str) -> dict[str, ModuleInfo]:
    return {m.name: m for m in adapter_modules(model_id)}


def layer_cost(model_id: str, rank: int = 32) -> int:
    """Parameters of rank-`rank` adapters on every module of one layer."""
    return sum(m.cost(rank) for m in adapter_modules(model_id) if m.layer == 0)


def budgets(model_id: str, rank: int = 32) -> dict[str, int]:
    """The three budgets: 1 / 2 / 5 layers' worth at `rank` (ROADMAP §1)."""
    c = layer_cost(model_id, rank)
    return {"small": c, "medium": 2 * c, "large": 5 * c}
