# ContrastInit: LoRA whose starting directions come from the base model's loss gradient on ContrastLoRA's
# calibration FAILURES (LoRA-One-style spectral init). Same forward and same parameter count as plain LoRA:
# only the starting values of A and B change. W0 is never modified.
#
#   -G = U S V^T  (top-R SVD of the averaged negative gradient of one placed module),  S_bar = S / S[0]
#   B0 = c * U[:, :r] * sqrt(S_bar[:r])      A0 = c * sqrt(S_bar[:r])[:, None] * V[:, :r]^T
#   s * B0 @ A0 = kappa * U_r S_bar_r V_r^T  ->  c = sqrt(kappa / s);  kappa = 1/s is LoRA-One's rule (gamma = 1/s)
#
# Variants (one UPDATE_METHODS entry each, so cached run_ids never mix):
#   ginit_fail : G from failures only (ContrastInit)
#   ginit_all  : G from a random calibration sample (successes + failures), the LoRA-One control
#   ginit_proj : failure gradient with the success gradient's top-k INPUT directions removed,
#                G_F (I - V_S V_S^T), so the first step leaves outputs on already-solved inputs nearly unchanged
#
# The UPDATE_METHODS constructor only receives the nn.Linear, so the precomputed factors are looked up by a
# fingerprint of the frozen weight (exact fp32 values; every load of the same checkpoint gives the same ones).
import math

import torch
import torch.nn as nn

from lib import lora, train

FACTORS = {}          # variant -> {fingerprint: (U[:, :R], S_bar[:R], V[:, :R])}, CPU float32
KAPPA = {}            # variant -> kappa (None: 1/s, LoRA-One)


def fingerprint(w: torch.Tensor):
    f = w.detach().reshape(-1)
    idx = torch.linspace(0, f.numel() - 1, 16).long()
    return (tuple(w.shape),) + tuple(f[idx.to(f.device)].cpu().tolist())


def make_class(variant: str):
    class GradInitLoRA(lora.LoRALinear):          # subclass: lora.merge() and the forward stay plain LoRA
        def __init__(self, original_linear, r=4, alpha=1.0, dropout=0.0):
            super().__init__(original_linear, r, alpha, dropout)
            key = fingerprint(original_linear.weight)
            assert key in FACTORS[variant], f"{variant}: no gradient factors for a {tuple(original_linear.weight.shape)} module; run the factor cell for this placement"
            U, S_bar, V = FACTORS[variant][key]
            assert r <= U.shape[1], f"rank {r} > stored factors {U.shape[1]}"
            kappa = KAPPA.get(variant) or 1.0 / self.scaling
            c = math.sqrt(kappa / self.scaling)
            root = S_bar[:r].sqrt()
            dev = self.lora_A.device
            with torch.no_grad():
                self.lora_B.copy_((c * U[:, :r] * root).to(dev))
                self.lora_A.copy_((c * root[:, None] * V[:, :r].T).to(dev))
    GradInitLoRA.__name__ = f"GradInitLoRA_{variant}"
    return GradInitLoRA


def module_gradients(model, tok, df, modules, batch_size=16):
    """Average gradient of the mean target-token loss over the rows of df, for each module in `modules`.
    model: fp32 HF model already on the GPU. Returns {name: G (d_out x d_in), on the model's device}."""
    dev = next(model.parameters()).device
    model.requires_grad_(False)
    lins = {n: model.get_submodule(n) for n in modules}
    for l in lins.values():
        l.weight.requires_grad_(True)
        l.weight.grad = None
    ds = train.preprocess(df, tok, None, add_eos=False)       # Pythia: no EOS, as in train.run
    model.eval()                                               # no dropout in the gradient
    n = len(ds)
    for i in range(0, n, batch_size):
        b = ds[i:i + batch_size]
        enc = {k: torch.tensor(v, device=dev) for k, v in b.items()}
        loss = model(**enc).loss * (len(enc["input_ids"]) / n)
        loss.backward()
    G = {k: l.weight.grad.detach().clone() for k, l in lins.items()}
    for l in lins.values():
        l.weight.grad = None
        l.weight.requires_grad_(False)
    return G


def top_factors(G: torch.Tensor, R: int):
    U, S, Vh = torch.linalg.svd(-G.float(), full_matrices=False)
    return U[:, :R].cpu(), (S[:R] / S[0]).cpu(), Vh[:R].T.cpu()


def subspace_overlap(Ua: torch.Tensor, Ub: torch.Tensor, r: int) -> float:
    """||Ua_r^T Ub_r||_F^2 / r in [0, 1]: 1 = same r-dim subspace, ~r/d = unrelated."""
    return float((Ua[:, :r].T @ Ub[:, :r]).pow(2).sum() / r)
