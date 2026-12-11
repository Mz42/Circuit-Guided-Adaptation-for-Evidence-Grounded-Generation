# Martin's update rule "dora_bm": budget-matched DoRA (Liu et al. 2024), for lib/lora.UPDATE_METHODS.
# Paste into Cell 3 of martin_update.ipynb, then: lora.UPDATE_METHODS["dora_bm"] = DoRABM
#
# W' = m * (W0 + s*B@A) / ||W0 + s*B@A||_row       (s = alpha / r; norm per output row; norm detached, as in the paper)
# m starts at ||W0||_row and B at 0, so the model starts exactly at the base model.
#
# Budget: DoRA adds a magnitude vector m (d_out numbers) per module. To keep the plain-LoRA count, the rank drops
# by 1 in modules where d_out > d_in (one rank unit there costs d_in + d_out > 2*d_out, so it pays for m).
#   Pythia-1.4B: qkv (2048->6144) and MLP up (2048->8192) use r-1; dense and MLP down keep r.
#   Per whole layer the change is exactly 0 (-8192 +6144 -10240 +8192 +2048 +2048); per single module |change| <= 2048.
#   Llama q_proj/v_proj (4096->4096) keep r: +4096 per module, 16 modules = +65,536 (RAFT tolerance 131,072).
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init


class DoRABM(nn.Module):
    def __init__(self, original_linear, r=32, alpha=64.0, dropout=0.0):
        super().__init__()
        self.original_linear = original_linear
        d_in, d_out = original_linear.in_features, original_linear.out_features
        self.r = r - 1 if d_out > d_in else r
        self.scaling = alpha / r                       # same scale as plain LoRA at the nominal rank
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        w = original_linear.weight
        self.lora_A = nn.Parameter(torch.empty(self.r, d_in, dtype=torch.float32, device=w.device))
        self.lora_B = nn.Parameter(torch.zeros(d_out, self.r, dtype=torch.float32, device=w.device))
        init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.magnitude = nn.Parameter(w.detach().float().norm(dim=1))
        for p in original_linear.parameters():
            p.requires_grad = False

    def forward(self, x):
        w = self.original_linear.weight
        delta = (self.lora_B @ self.lora_A) * self.scaling                 # d_out x d_in, fp32
        norm = (w.float() + delta).norm(dim=1).detach()                     # d_out
        scale = (self.magnitude / norm).to(x.dtype)
        out = F.linear(x, w) + (self.dropout(x).to(self.lora_A.dtype) @ self.lora_A.t() @ self.lora_B.t()
                                * self.scaling).to(x.dtype)
        out = out * scale
        b = self.original_linear.bias
        return out if b is None else out + b
