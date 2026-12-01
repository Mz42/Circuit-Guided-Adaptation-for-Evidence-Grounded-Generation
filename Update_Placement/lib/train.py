"""One training run: train, evaluate, append a row to runs.csv, log to W&B (ROADMAP §2.4, plan contract 1.6).

Adapted from `preprocess` and `train` in CircuitLoRA_Replication/circuitlora_replication_Gen_Ai.ipynb (cell 4):
AdamW with two param groups, HF Trainer, warmup 50 (capped at 6% of the steps for small sets), weight decay 0.01, batch 8 x accum 4.
Changes required by the roadmap: prompt format `prompt + target` (no newline), loss only on target tokens
(the replication also put loss on the padding tokens), EOS appended to targets for Llama, arbitrary placements
via lora.apply, full fine-tuning when placement is None, run caching via runs.csv, W&B logging.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field

import pandas as pd
import torch
import wandb
from datasets import Dataset as HFDataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments,
                          set_seed, PrinterCallback)

from . import evaluate, lora, models


@dataclass
class RunConfig:
    notebook: str            # "nb3"
    step: str                # "3.2_pilot"
    method: str              # "random07", "contrast", "attrsize", "circuitlora", "lora_r16", "full_ft", ...
    model_id: str
    placement: dict[str, int] | None   # {module_name: rank}; None = full fine-tuning
    lr: float                # lr for rank-32 / selected modules
    lr_other: float | None   # lr for rank-8 "other" modules in the mixed setting (else None)
    seed: int
    budget: str | None       # "small"/"medium"/"large"/None
    train_csv: str
    eval_csv: str
    eval_split: str          # "validation" / "test" / "screen_eval"
    epochs: int = 4
    batch_size: int = 8
    grad_accum: int = 4
    warmup: int | None = None   # None: min(50, ceil(0.06 * optimizer steps)); an int is used as is
    weight_decay: float = 0.01
    max_len: int | None = None   # None: pad to the longest example in the training set (LCM/Function prompts exceed 32 tokens)
    checkpoints_at: list[int] | None = None   # evaluate after this many training examples (NB1 step 1.5)
    data_tag: str = ""      # short hash of the data the run used (e.g. of D['cells']), so cached runs never cross datasets
    tags: list[str] = field(default_factory=list)
    update: str = "lora"     # entry of lora.UPDATE_METHODS (Martin's update rule, D73); left out of run_id when "lora"

    @property
    def run_id(self) -> str:
        d = asdict(self)
        d.pop("tags")
        if d["update"] == "lora":   # runs before the update field existed keep their ids
            d.pop("update")
        for k in ("train_csv", "eval_csv"):   # hash the path below outputs/, so cached runs survive a move to another host (D62)
            d[k] = d[k].split("/outputs/", 1)[-1]
        return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


def read_problems(path: str) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"prompt": str, "answer": str, "target": str}, keep_default_na=False)


def preprocess(df: pd.DataFrame, tok, max_len: int | None, add_eos: bool) -> HFDataset:
    """`prompt + target` (+ EOS), right-padded to max_len (None = longest example); labels are -100
    except on the target (and EOS)."""
    pairs = []
    for p, t in zip(df["prompt"], df["target"]):
        p_ids, t_ids = evaluate.target_ids(tok, p, t)
        pairs.append((p, t, p_ids, t_ids + ([tok.eos_token_id] if add_eos else [])))
    if max_len is None:
        max_len = max(len(pi) + len(ti) for _, _, pi, ti in pairs)
    ids, masks, labels = [], [], []
    for p, t, p_ids, t_ids in pairs:
        n, pad = len(p_ids) + len(t_ids), max_len - len(p_ids) - len(t_ids)
        assert pad >= 0, f"example longer than max_len={max_len}: {p!r} + {t!r}"
        ids.append(p_ids + t_ids + [tok.pad_token_id] * pad)
        masks.append([1] * n + [0] * pad)
        labels.append([-100] * len(p_ids) + t_ids + [-100] * pad)
    return HFDataset.from_dict({"input_ids": ids, "attention_mask": masks, "labels": labels})


def param_groups(model, placement: dict[str, int] | None, lr: float, lr_other: float | None) -> list[dict]:
    """Modules at the placement's highest rank (or every weight, for full fine-tuning) get `lr`;
    lower-rank modules (CircuitLoRA's rank-8 "other" layers) get `lr_other`."""
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if placement is None or lr_other is None:
        return [{"params": [p for _, p in trainable], "lr": lr}]
    top = max(placement.values())
    main = [p for n, p in trainable if placement[n.rsplit(".", 1)[0]] == top]
    other = [p for n, p in trainable if placement[n.rsplit(".", 1)[0]] != top]
    return [g for g in ({"params": main, "lr": lr}, {"params": other, "lr": lr_other}) if g["params"]]


class _Callback(TrainerCallback):
    """Logs training loss to W&B; evaluates after `checkpoints_at` training examples."""

    def __init__(self, cfg, wb, model, tok, eval_df, max_new):
        self.cfg, self.wb, self.model, self.tok, self.eval_df, self.max_new = cfg, wb, model, tok, eval_df, max_new
        self.todo = sorted(cfg.checkpoints_at or [])
        self.checkpoint_acc = {}

    def on_log(self, args, state, control, logs=None, **kw):
        if logs and "loss" in logs:
            self.wb.log({"train/loss": logs["loss"], "train/lr": logs.get("learning_rate")}, step=state.global_step)

    def on_step_end(self, args, state, control, **kw):
        seen = state.global_step * self.cfg.batch_size * self.cfg.grad_accum
        while self.todo and seen >= self.todo[0]:
            n = self.todo.pop(0)
            preds = evaluate.predict(self.model, self.tok, list(self.eval_df["prompt"]), self.max_new)
            self.checkpoint_acc[n] = evaluate.accuracy(self.eval_df, preds)   # {acc, acc_<category>}
            self.wb.log({f"checkpoint/{k}": v for k, v in self.checkpoint_acc[n].items()} | {"checkpoint/examples": n},
                        step=state.global_step)
            self.model.train()


def warmup_steps(cfg: RunConfig, n_train: int) -> int:
    """cfg.warmup if set, else min(50, ceil(6% of the optimizer steps)) so small sets are not all warmup."""
    if cfg.warmup is not None:
        return cfg.warmup
    steps = cfg.epochs * math.ceil(math.ceil(n_train / cfg.batch_size) / cfg.grad_accum)
    return min(50, math.ceil(0.06 * steps))


def _fit(cfg: RunConfig, model, tok, train_ds, callback, out_dir: str) -> float:
    optimizer = torch.optim.AdamW(param_groups(model, cfg.placement, cfg.lr, cfg.lr_other),
                                  weight_decay=cfg.weight_decay)
    cuda = torch.cuda.is_available()
    bf16 = cuda and models.family(cfg.model_id) == "llama" and torch.cuda.is_bf16_supported()
    args = TrainingArguments(
        output_dir=os.path.join(out_dir, "trainer_tmp"), num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size, gradient_accumulation_steps=cfg.grad_accum,
        warmup_steps=warmup_steps(cfg, len(train_ds)), weight_decay=cfg.weight_decay, learning_rate=cfg.lr,
        fp16=cuda and not bf16, bf16=bf16, logging_steps=1, save_strategy="no",
        report_to="none", seed=cfg.seed, data_seed=cfg.seed, disable_tqdm=True)
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, optimizers=(optimizer, None),
                      callbacks=[callback])
    trainer.remove_callback(PrinterCallback)   # else one printed dict per optimizer step floods the notebook
    return trainer.train().training_loss


def wb_init(**kw):
    """wandb.init that falls back to offline logging if W&B is unreachable or the key is bad, so a W&B
    problem never kills an overnight Run all (sync offline runs later with `wandb sync`)."""
    try:
        return wandb.init(**kw, settings=wandb.Settings(init_timeout=300))
    except Exception as e:
        print(f"W&B init failed ({e!r}); logging this run offline")
        return wandb.init(**kw, mode="offline")


def read_runs(runs_csv: str) -> pd.DataFrame:
    return pd.read_csv(runs_csv, dtype={"run_id": str, "step": str})


def _append_row(runs_csv: str, row: dict) -> None:
    df = pd.DataFrame([row])
    if os.path.exists(runs_csv):
        df = pd.concat([read_runs(runs_csv), df], ignore_index=True)
    os.makedirs(os.path.dirname(os.path.abspath(runs_csv)), exist_ok=True)
    df.to_csv(runs_csv + ".tmp", index=False)
    os.replace(runs_csv + ".tmp", runs_csv)


def run(cfg: RunConfig, runs_csv: str, out_dir: str) -> dict:
    """Train, evaluate on eval_csv rows of eval_split, append one row to runs_csv, and return it.
    A run whose run_id is already in runs_csv is returned without training.
    LoRA weights are saved to <out_dir>/<run_id>.pt (not for full fine-tuning). Per-problem
    predictions are saved to <out_dir>/<run_id>_preds.csv (id, category, answer, pred, correct),
    for paired comparisons between methods (ROADMAP step 4.6)."""
    run_id = cfg.run_id
    if os.path.exists(runs_csv):
        done = read_runs(runs_csv)
        if run_id in set(done["run_id"]):
            return done[done["run_id"] == run_id].iloc[0].to_dict()

    t0 = time.time()
    fam = models.family(cfg.model_id)
    tok = AutoTokenizer.from_pretrained(cfg.model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    train_df = read_problems(cfg.train_csv)
    eval_df = read_problems(cfg.eval_csv)
    eval_df = eval_df[eval_df["split"] == cfg.eval_split]
    train_ds = preprocess(train_df, tok, cfg.max_len, add_eos=(fam == "llama"))
    max_new = evaluate.max_new_tokens_for(tok, eval_df)

    set_seed(cfg.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(cfg.model_id, torch_dtype=torch.float32)
    model = lora.apply(model, cfg.placement, method=cfg.update).to(dev)
    n_params = lora.n_trainable(model)

    # ROADMAP 2.4: group = notebook dir (e.g. nb3_dev), name = nb3-3.2-method-budget-seed, model tag pythia/llama.
    wb_kw = dict(group=cfg.notebook, job_type=f"step{cfg.step}",
                 name=f"{cfg.notebook.split('_')[0]}-{cfg.step}-{cfg.method}-{cfg.budget}-s{cfg.seed}",
                 tags=[{"neox": "pythia"}.get(fam, fam), cfg.method, str(cfg.budget), cfg.eval_split] + cfg.tags,
                 config=asdict(cfg) | {"run_id": run_id}, reinit="finish_previous")
    wb = wb_init(**wb_kw)
    try:
        callback = _Callback(cfg, wb, model, tok, eval_df, max_new)
        os.makedirs(out_dir, exist_ok=True)
        train_loss = _fit(cfg, model, tok, train_ds, callback, out_dir)
    except BaseException:
        wb.finish(exit_code=1)   # don't leave a crashed run marked "running" in W&B
        raise
    preds = evaluate.predict(model, tok, list(eval_df["prompt"]), max_new)
    acc = evaluate.accuracy(eval_df, preds)
    pd.DataFrame({"id": eval_df["id"].values, "category": eval_df["category"].values,
                  "answer": eval_df["answer"].values, "pred": preds,
                  "correct": [evaluate.parse_number(p) == int(a) for p, a in zip(preds, eval_df["answer"])]}
                 ).to_csv(os.path.join(out_dir, f"{run_id}_preds.csv"), index=False)
    if cfg.placement is not None:
        torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
                   os.path.join(out_dir, f"{run_id}.pt"))

    row = {"run_id": run_id}
    for k, v in asdict(cfg).items():
        row[k] = json.dumps(v) if isinstance(v, (dict, list)) or k == "placement" else v
    row |= {"n_params": n_params, "train_loss": train_loss} | acc | {"minutes": (time.time() - t0) / 60,
                                                         "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    if cfg.checkpoints_at:
        row["checkpoint_acc"] = json.dumps(callback.checkpoint_acc)
    wb.log({f"final/{k}": v for k, v in acc.items()} | {"n_params": n_params, "minutes": row["minutes"]})
    wb.summary.update({k: v for k, v in row.items() if isinstance(v, (int, float))})
    wb.finish()
    _append_row(runs_csv, row)

    del model, callback
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row
