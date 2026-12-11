#!/usr/bin/env python3
"""Evaluate a saved PubMedQA placement adapter with a robust label parser."""
from __future__ import annotations
import argparse, json, re, time
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_label(text: str):
    matches = re.findall(r"Final answer\s*:\s*(yes|no|maybe)\b", text, re.I)
    if matches:
        return matches[-1].lower()
    stripped = text.strip().lower()
    if stripped in {"yes", "no", "maybe"}:
        return stripped
    matches = re.findall(r"\b(yes|no|maybe)\b", stripped)
    return matches[-1] if matches else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    rows = json.loads(args.test.read_text())
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tok = AutoTokenizer.from_pretrained(args.adapter, use_fast=True)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Llama-2-7b-hf", torch_dtype=dtype,
        device_map="auto", low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(model, args.adapter)
    model.config.use_cache = True
    records = []
    start = time.perf_counter()
    for row in rows:
        encoded = tok(row["prompt"], return_tensors="pt").to(model.device)
        generated = model.generate(
            **encoded, do_sample=False, max_new_tokens=128,
            pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
        )
        text = tok.decode(generated[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True)
        pred = parse_label(text)
        records.append({"id": row["id"], "gold": row["answer"], "pred": pred,
                        "generated_text": text, "parsed": pred is not None,
                        "correct": pred == row["answer"]})
    metrics = {
        "n": len(records),
        "accuracy": sum(x["correct"] for x in records) / len(records),
        "parse_rate": sum(x["parsed"] for x in records) / len(records),
        "seconds": time.perf_counter() - start,
        "parser": "Final answer label, standalone label, or final yes/no/maybe token",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "eval_predictions_corrected.jsonl").write_text(
        "\n".join(json.dumps(x) for x in records) + "\n"
    )
    (args.output / "eval_metrics_corrected.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
