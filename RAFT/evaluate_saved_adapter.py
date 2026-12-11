#!/usr/bin/env python3
"""Progressive evaluation for an already-saved PEFT adapter.

Writes partial predictions every N examples so remote jobs do not appear idle
while generation is running and can be diagnosed or resumed safely.
"""
from __future__ import annotations

import argparse
import json
import string
import time
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from raft_circuitlora_train_eval import read_rows, normalize, f1, parse_answer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter-dir", type=Path, default=None)
    p.add_argument("--base-only", action="store_true",
                   help="Evaluate the untuned base model without loading an adapter")
    p.add_argument("--tokenizer-dir", type=Path, default=None,
                   help="Optional tokenizer directory; otherwise use adapter or model ID")
    p.add_argument("--eval-examples", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model-id", default="meta-llama/Llama-2-7b-hf")
    p.add_argument("--model-revision", default="01c7f73d771dfac7d292323805ebc428287df4f9")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--progress-every", type=int, default=5)
    cfg = p.parse_args()

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_rows(cfg.eval_examples)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if not cfg.base_only and cfg.adapter_dir is None:
        p.error("--adapter-dir is required unless --base-only is set")
    tokenizer_source = cfg.tokenizer_dir or cfg.adapter_dir or cfg.model_id
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, use_fast=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained(
        cfg.model_id, revision=cfg.model_revision, torch_dtype=dtype,
        device_map="auto", low_cpu_mem_usage=True,
    )
    model = (base if cfg.base_only else
             PeftModel.from_pretrained(base, str(cfg.adapter_dir), is_trainable=False))
    model.eval()
    model.config.use_cache = True

    partial = cfg.output_dir / "eval_predictions.partial.jsonl"
    records = []
    completed_ids = set()
    if partial.exists():
        for line in partial.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                records.append(record)
                completed_ids.add(str(record["id"]))
        print(f"RESUME existing={len(records)}", flush=True)
    start = time.perf_counter()
    with partial.open("a") as fh:
        for i, row in enumerate(rows, 1):
            if str(row["id"]) in completed_ids:
                continue
            encoded = tokenizer(row["prompt"], return_tensors="pt", add_special_tokens=True)
            encoded = {k: v.to(model.device) for k, v in encoded.items()}
            with torch.inference_mode():
                generated = model.generate(
                    **encoded, do_sample=False, max_new_tokens=cfg.max_new_tokens,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            text = tokenizer.decode(
                generated[0, encoded["input_ids"].shape[-1]:], skip_special_tokens=True
            )
            pred = parse_answer(text)
            record = {
                "id": row["id"], "gold": row["answer"], "pred": pred,
                "generated_text": text,
                "em": int(normalize(pred) == normalize(row["answer"])),
                "f1": f1(pred, row["answer"]), "parsed": bool(pred),
            }
            records.append(record)
            fh.write(json.dumps(record) + "\n")
            fh.flush()
            if i == 1 or i % cfg.progress_every == 0 or i == len(rows):
                elapsed = time.perf_counter() - start
                print(f"EVAL_PROGRESS {i}/{len(rows)} elapsed={elapsed:.1f}s", flush=True)

    metrics = {
        "n": len(records),
        "em": sum(x["em"] for x in records) / len(records),
        "f1": sum(x["f1"] for x in records) / len(records),
        "parse_rate": sum(x["parsed"] for x in records) / len(records),
        "seconds": time.perf_counter() - start,
        "adapter_dir": None if cfg.base_only else str(cfg.adapter_dir),
        "base_only": cfg.base_only,
        "tokenizer_dir": str(cfg.tokenizer_dir) if cfg.tokenizer_dir else None,
        "eval_examples": str(cfg.eval_examples),
        "dtype": str(dtype),
        "gpu": torch.cuda.get_device_name(0),
    }
    (cfg.output_dir / "eval_predictions.jsonl").write_text(partial.read_text())
    (cfg.output_dir / "eval_metrics.json").write_text(json.dumps(metrics, indent=2))
    (cfg.output_dir / "evaluation_provenance.json").write_text(json.dumps({
        "model_id": cfg.model_id, "model_revision": cfg.model_revision,
        "adapter_dir": None if cfg.base_only else str(cfg.adapter_dir),
        "base_only": cfg.base_only, "tokenizer_dir": str(cfg.tokenizer_dir) if cfg.tokenizer_dir else None,
        "max_new_tokens": cfg.max_new_tokens, "progress_every": cfg.progress_every,
        "metrics": metrics,
    }, indent=2))
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
