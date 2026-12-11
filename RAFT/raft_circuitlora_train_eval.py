#!/usr/bin/env python3
"""Train/evaluate a RAFT-style Llama-2 LoRA variant from a module manifest.

The circuit-selection method remains outside this script. It writes a JSON
manifest containing Llama-2 module names; this harness consumes that manifest
and applies the same training/evaluation procedure to circuit and random
controls. It uses standard, unquantized LoRA.

Input example files must contain rows with: id, prompt, target, answer.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import random
import re
import string
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

DEFAULT_MODEL_REVISION = "01c7f73d771dfac7d292323805ebc428287df4f9"


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--train-examples", type=Path, required=True)
    p.add_argument("--eval-examples", type=Path, required=True)
    p.add_argument("--module-manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model-id", default="meta-llama/Llama-2-7b-hf")
    p.add_argument("--model-revision", default=DEFAULT_MODEL_REVISION)
    p.add_argument("--seed", type=int, default=423)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=int, default=16)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--gradient-accumulation-steps", type=int, default=8)
    p.add_argument("--max-seq-len", type=int, default=1024)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--trainable-parameter-tolerance", type=float, default=0.20)
    p.add_argument("--update-method", choices=["lora", "dora_bm"], default="lora",
                   help="lora: plain LoRA. dora_bm: DoRA (PEFT use_dora); on q/v (d_in = d_out) the rank stays and "
                        "the magnitude vectors add d_out per module (+65,536 for 16 Llama q/v modules)")
    return p.parse_args()


def read_rows(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text())
    if isinstance(value, list):
        rows = value
    elif isinstance(value, dict):
        rows = next((value[k] for k in ("examples", "train", "eval", "rows", "data")
                     if isinstance(value.get(k), list)), None)
        if rows is None:
            raise ValueError(f"{path} has no recognized example list")
    else:
        raise ValueError(f"{path} must contain a JSON list or object")
    required = {"id", "prompt", "target", "answer"}
    if rows and required - set(rows[0]):
        raise ValueError(f"{path} missing fields: {sorted(required - set(rows[0]))}")
    ids = [str(row["id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path} contains duplicate IDs")
    return rows


def read_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text())
    modules = manifest.get("target_modules") or manifest.get("module_names")
    if not modules or not isinstance(modules, list):
        raise ValueError("Manifest must contain a non-empty target_modules list")
    manifest["target_modules"] = modules
    return manifest


def tokenize(rows, tokenizer, max_seq_len):
    kept, encoded = [], []
    for row in rows:
        prompt_ids = tokenizer(row["prompt"], add_special_tokens=True)["input_ids"]
        target_ids = tokenizer(row["target"], add_special_tokens=False)["input_ids"]
        target_ids += [tokenizer.eos_token_id]
        if len(prompt_ids) + len(target_ids) > max_seq_len:
            continue
        kept.append(row)
        encoded.append({
            "input_ids": prompt_ids + target_ids,
            "attention_mask": [1] * (len(prompt_ids) + len(target_ids)),
            "labels": [-100] * len(prompt_ids) + target_ids,
        })
    if not encoded:
        raise ValueError("No examples fit within max sequence length")
    return kept, encoded


class EncodedRows(torch.utils.data.Dataset):
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, index): return self.rows[index]


def collator(tokenizer):
    def make(rows):
        max_len = ((max(len(x["input_ids"]) for x in rows) + 7) // 8) * 8
        ids = torch.full((len(rows), max_len), tokenizer.pad_token_id, dtype=torch.long)
        masks = torch.zeros((len(rows), max_len), dtype=torch.long)
        labels = torch.full((len(rows), max_len), -100, dtype=torch.long)
        for i, row in enumerate(rows):
            n = len(row["input_ids"])
            ids[i, :n] = torch.tensor(row["input_ids"])
            masks[i, :n] = 1
            labels[i, :n] = torch.tensor(row["labels"])
        return {"input_ids": ids, "attention_mask": masks, "labels": labels}
    return make


def resolve_modules(model, requested):
    names = [name for name, _ in model.named_modules()]
    resolved = []
    for item in requested:
        if item in names:
            resolved.append(item)
            continue
        matches = [name for name in names if name.endswith(item)]
        if len(matches) != 1:
            raise ValueError(f"Could not uniquely resolve {item!r}: {matches[:10]}")
        resolved.append(matches[0])
    if len(set(resolved)) != len(resolved):
        raise ValueError("Manifest resolves to duplicate modules")
    return resolved


def normalize(text):
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def f1(pred, gold):
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g: return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if not common: return 0.0
    return 2 * (common / len(p)) * (common / len(g)) / ((common / len(p)) + (common / len(g)))


def parse_answer(text):
    matches = re.findall(r"Final answer\s*:\s*([^\n]+)", text, flags=re.I)
    return matches[-1].strip() if matches else ""


@torch.inference_mode()
def evaluate(model, tokenizer, rows, out, max_new_tokens):
    model.eval()
    model.config.use_cache = True
    records = []
    start = time.perf_counter()
    for row in rows:
        encoded = tokenizer(row["prompt"], return_tensors="pt", add_special_tokens=True)
        encoded = {k: v.to(model.device) for k, v in encoded.items()}
        generated = model.generate(**encoded, do_sample=False, max_new_tokens=max_new_tokens,
                                   pad_token_id=tokenizer.eos_token_id,
                                   eos_token_id=tokenizer.eos_token_id)
        text = tokenizer.decode(generated[0, encoded["input_ids"].shape[-1]:],
                                skip_special_tokens=True)
        pred = parse_answer(text)
        records.append({"id": row["id"], "gold": row["answer"], "pred": pred,
                        "generated_text": text, "em": int(normalize(pred) == normalize(row["answer"])),
                        "f1": f1(pred, row["answer"]), "parsed": bool(pred)})
    metrics = {"n": len(records), "em": sum(x["em"] for x in records) / len(records),
               "f1": sum(x["f1"] for x in records) / len(records),
               "parse_rate": sum(x["parsed"] for x in records) / len(records),
               "seconds": time.perf_counter() - start}
    (out / "eval_predictions.jsonl").write_text("\n".join(json.dumps(x) for x in records) + "\n")
    (out / "eval_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main():
    cfg = args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    random.seed(cfg.seed); torch.manual_seed(cfg.seed); torch.cuda.manual_seed_all(cfg.seed)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    train, evaluation = read_rows(cfg.train_examples), read_rows(cfg.eval_examples)
    overlap = {str(x["id"]) for x in train} & {str(x["id"]) for x in evaluation}
    if overlap: raise ValueError(f"Train/evaluation overlap: {sorted(overlap)[:5]}")
    manifest = read_manifest(cfg.module_manifest)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, revision=cfg.model_revision, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(cfg.model_id, revision=cfg.model_revision,
                                                 torch_dtype=dtype, device_map="auto",
                                                 low_cpu_mem_usage=True)
    model.config.use_cache = False
    modules = resolve_modules(model, manifest["target_modules"])
    train, train_encoded = tokenize(train, tokenizer, cfg.max_seq_len)
    evaluation, _ = tokenize(evaluation, tokenizer, cfg.max_seq_len)
    unit = min(model.get_submodule(n).in_features + model.get_submodule(n).out_features for n in modules) \
        * int(manifest.get("rank", cfg.rank))   # one module's plain-LoRA cost (q/v at rank 32: 262,144)
    lora = LoraConfig(r=int(manifest.get("rank", cfg.rank)),
                      lora_alpha=int(manifest.get("alpha", cfg.alpha)),
                      lora_dropout=float(manifest.get("dropout", cfg.dropout)),
                      bias="none", task_type=TaskType.CAUSAL_LM, target_modules=modules,
                      rank_pattern=manifest.get("rank_pattern") or {},
                      alpha_pattern=manifest.get("alpha_pattern") or {},
                      use_dora=cfg.update_method == "dora_bm")
    model = get_peft_model(model, lora)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    expected = manifest.get("expected_trainable_parameters")
    if expected and cfg.update_method != "lora":   # D71: an update rule must match plain LoRA within half a module
        half = unit // 2
        if abs(trainable - expected) > half:
            raise ValueError(f"{cfg.update_method} budget: actual={trainable}, expected={expected}, limit +-{half}")
    if expected and abs(trainable - expected) / expected > cfg.trainable_parameter_tolerance:
        raise ValueError(f"Parameter budget mismatch: actual={trainable}, expected={expected}")
    model.print_trainable_parameters()
    training = TrainingArguments(output_dir=str(cfg.output_dir / "trainer_logs"),
                                 num_train_epochs=cfg.epochs, per_device_train_batch_size=1,
                                 gradient_accumulation_steps=cfg.gradient_accumulation_steps,
                                 learning_rate=cfg.learning_rate, lr_scheduler_type="cosine",
                                 warmup_ratio=0.03, logging_steps=2, save_strategy="no",
                                 optim="adamw_torch", bf16=dtype == torch.bfloat16,
                                 fp16=dtype == torch.float16, report_to="none",
                                 remove_unused_columns=False, gradient_checkpointing=True,
                                 gradient_checkpointing_kwargs={"use_reentrant": False},
                                 seed=cfg.seed, dataloader_num_workers=0)
    trainer = Trainer(model=model, args=training, train_dataset=EncodedRows(train_encoded),
                      data_collator=collator(tokenizer))
    start = time.perf_counter(); result = trainer.train(); seconds = time.perf_counter() - start
    adapter = cfg.output_dir / "adapter"; model.save_pretrained(adapter); tokenizer.save_pretrained(adapter)
    model.config.use_cache = True
    metrics = evaluate(model, tokenizer, evaluation, cfg.output_dir, cfg.max_new_tokens)
    provenance = {"model_id": cfg.model_id, "model_revision": cfg.model_revision,
                  "train_examples": str(cfg.train_examples), "eval_examples": str(cfg.eval_examples),
                  "module_manifest": str(cfg.module_manifest), "resolved_modules": modules,
                  "seed": cfg.seed, "num_train": len(train), "num_eval": len(evaluation),
                  "dtype": str(dtype), "quantization": None, "trainable_parameters": trainable, "update_method": cfg.update_method,
                  "total_parameters": total, "training_seconds": seconds,
                  "training_metrics": result.metrics, "evaluation_metrics": metrics,
                  "gpu": torch.cuda.get_device_name(0),
                  "packages": {n: importlib.metadata.version(n)
                               for n in ("transformers", "peft", "accelerate", "datasets")}}
    (cfg.output_dir / "run_config_and_provenance.json").write_text(json.dumps(provenance, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
