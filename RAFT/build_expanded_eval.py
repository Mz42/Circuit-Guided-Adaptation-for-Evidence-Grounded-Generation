#!/usr/bin/env python3
"""Build the deterministic 1,000-example RAFT-style HotpotQA test set.

This reproduces the selection logic used for the frozen 200-example set. Run
in Colab or the pinned project environment with Hugging Face access for the
tokenizer and the public HotpotQA dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
REV = json.loads((ROOT / "RAFT/configs/source_revisions.json").read_text())
CFG = json.loads((ROOT / "RAFT/configs/dataset_config.json").read_text())


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--repo-root", type=Path, default=ROOT,
                   help="Repository root containing pinned RAFT configs and manifests")
    p.add_argument("--tokenizer-path", type=Path, default=None,
                   help="Optional local/Drive copy of the pinned Llama tokenizer")
    p.add_argument("--pilot-json", type=Path, required=True,
                   help="Drive raft_examples.json containing train/eval lists")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--frozen-200-manifest", type=Path,
                   default=ROOT / "RAFT/results/raft/expanded_eval_200_v1.manifest.json")
    p.add_argument("--calibration-json", type=Path,
                   default=ROOT / "RAFT/calibration/raft_calibration_train32.json")
    p.add_argument("--n", type=int, default=1000)
    return p.parse_args()


def construct_example(row, seed, num_distractors):
    titles = list(row["context"]["title"])
    by_doc = {t: list(s) for t, s in zip(titles, row["context"]["sentences"])}
    sf_titles = list(row["supporting_facts"]["title"])
    sf_ids = list(row["supporting_facts"]["sent_id"])
    gold_titles = list(dict.fromkeys(sf_titles))
    if not gold_titles or not all(t in by_doc for t in gold_titles):
        return None
    evidence, important = [], {}
    for title, index in zip(sf_titles, sf_ids):
        index = int(index)
        if title not in by_doc or not (0 <= index < len(by_doc[title])):
            return None
        important.setdefault(title, set()).add(index)
        evidence.append((title, by_doc[title][index].strip()))
    evidence = list(dict.fromkeys(evidence))
    if not evidence or any(not sentence for _, sentence in evidence):
        return None
    docs = []
    for title in gold_titles:
        sentences = by_doc[title]
        keep = sorted(important[title] | set(range(min(2, len(sentences)))))
        docs.append((title, " ".join(sentences[j].strip() for j in keep)))
    rng = random.Random(f"{seed}-{row['id']}")
    distractors = [t for t in titles if t not in gold_titles]
    if not distractors:
        return None
    rng.shuffle(distractors)
    for title in distractors[:num_distractors]:
        docs.append((title, " ".join(s.strip() for s in by_doc[title][:2])))
    rng.shuffle(docs)
    block = "\n\n".join(
        f"Document {i} ({title}): {text}" for i, (title, text) in enumerate(docs, 1)
    )
    prompt = (
        "Use the provided documents to answer the question. Quote relevant evidence, "
        "then write \"Final answer:\" followed by a concise answer.\n\n"
        f"{block}\n\nQuestion: {row['question']}\nEvidence:\n"
    )
    target = "\n".join(f'- "{sentence}" ({title})' for title, sentence in evidence)
    target += f"\nFinal answer: {row['answer']}"
    return {"id": row["id"], "question": row["question"], "answer": row["answer"],
            "prompt": prompt, "target": target, "gold_titles": gold_titles,
            "n_docs": len(docs)}


def main():
    cfg = args()
    repo_root = cfg.repo_root.resolve()
    revisions = json.loads((repo_root / "RAFT/configs/source_revisions.json").read_text())
    experiment_cfg = json.loads((repo_root / "RAFT/configs/dataset_config.json").read_text())
    pilot = json.loads(cfg.pilot_json.read_text())
    if not isinstance(pilot, dict) or not isinstance(pilot.get("train"), list) or not isinstance(pilot.get("eval"), list):
        raise ValueError("--pilot-json must contain train and eval lists")
    excluded = {x["id"] for x in pilot["train"]} | {x["id"] for x in pilot["eval"]}
    calibration = json.loads(cfg.calibration_json.read_text())
    calibration_ids = {x["id"] for x in calibration}
    if not calibration_ids.issubset({x["id"] for x in pilot["train"]}):
        raise ValueError("Calibration IDs must be a subset of the original training IDs")

    tokenizer_source = cfg.tokenizer_path or revisions["model_id"]
    tokenizer_kwargs = {} if cfg.tokenizer_path else {"revision": revisions["model_sha"]}
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, use_fast=True, **tokenizer_kwargs)
    max_seq_len = experiment_cfg["max_seq_len"]
    max_new_tokens = experiment_cfg["max_new_tokens"]
    stream = load_dataset(revisions["dataset_id"], revisions["dataset_config"], split="validation",
                          streaming=True, revision=revisions["dataset_sha"])
    stream = stream.shuffle(seed=experiment_cfg["seed"], buffer_size=1000)
    selected, seen = [], set()
    max_scan = max(5000, 25 * cfg.n)
    for index, row in enumerate(stream):
        if index >= max_scan or len(selected) >= cfg.n:
            break
        if row["id"] in excluded or row["id"] in seen:
            continue
        example = construct_example(row, experiment_cfg["seed"], experiment_cfg["num_distractors"])
        if example is None:
            continue
        prompt_len = len(tokenizer(example["prompt"], add_special_tokens=True)["input_ids"])
        target_len = len(tokenizer(example["target"], add_special_tokens=False)["input_ids"]) + 1
        inference_len = prompt_len + max_new_tokens
        if prompt_len + target_len > max_seq_len or inference_len > max_seq_len:
            continue
        selected.append(example)
        seen.add(row["id"])
    if len(selected) != cfg.n:
        raise RuntimeError(f"Only found {len(selected)} valid examples after scanning {max_scan} rows")
    if len({x["id"] for x in selected}) != cfg.n:
        raise AssertionError("Expanded evaluation IDs are not unique")
    if {x["id"] for x in selected} & (excluded | calibration_ids):
        raise AssertionError("Expanded evaluation overlaps excluded or calibration IDs")

    old_manifest = json.loads(cfg.frozen_200_manifest.read_text())
    old_ids = old_manifest.get("new_eval_ids") or old_manifest.get("eval_ids")
    if not old_ids or len(old_ids) != 200:
        raise ValueError("Frozen manifest does not contain exactly 200 IDs")
    if [x["id"] for x in selected[:200]] != old_ids:
        raise RuntimeError("First 200 expanded IDs do not match the frozen 200 in identity/order")

    cfg.output.parent.mkdir(parents=True, exist_ok=True)
    cfg.output.write_text(json.dumps(selected, indent=2, ensure_ascii=False))
    digest = hashlib.sha256(cfg.output.read_bytes()).hexdigest()
    manifest = {
        "n_eval": cfg.n, "seed": experiment_cfg["seed"], "dataset_id": revisions["dataset_id"],
        "dataset_sha": revisions["dataset_sha"], "dataset_config": revisions["dataset_config"],
        "model_id": revisions["model_id"], "model_sha": revisions["model_sha"],
        "source_examples_sha256": hashlib.sha256(cfg.pilot_json.read_bytes()).hexdigest(),
        "expanded_examples_sha256": digest,
        "num_distractors": experiment_cfg["num_distractors"], "max_seq_len": max_seq_len,
        "max_new_tokens": max_new_tokens,
        "selection": "HotpotQA validation streaming shuffle seed 423; exclude train/pilot/calibration IDs; require prompt+target and prompt+max_new_tokens fit",
        "first_200_match": True, "new_eval_ids": [x["id"] for x in selected]
    }
    cfg.manifest.parent.mkdir(parents=True, exist_ok=True)
    cfg.manifest.write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"n": cfg.n, "sha256": digest, "first_200_match": True,
                      "output": str(cfg.output), "manifest": str(cfg.manifest)}, indent=2))


if __name__ == "__main__":
    main()
