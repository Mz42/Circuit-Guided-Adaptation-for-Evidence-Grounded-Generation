#!/usr/bin/env python3
"""Derive transparent content/behavior labels for the HotpotQA calibration pool.

These labels are analysis strata, not replacements for HotpotQA's native
``bridge``/``comparison`` labels.  They are deliberately heuristic and
deterministic so that a later EAP-IG run can be reproduced and audited.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path


STOP = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "the", "to", "was", "were",
    "what", "when", "where", "which", "who", "whom", "with", "that",
    "this", "these", "those", "how", "did", "do", "does", "has", "have",
}


def words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP}


def parse_prompt(prompt: str):
    match = re.search(r"\n\nQuestion: (.*?)\nEvidence:", prompt, flags=re.S)
    if not match:
        raise ValueError("Could not find question in prompt")
    question = match.group(1).strip()
    prefix = prompt[: match.start()]
    docs = []
    pattern = re.compile(
        r"Document \d+ \((.*?)\): (.*?)(?=\n\nDocument \d+ \(|\Z)",
        flags=re.S,
    )
    for title, text in pattern.findall(prefix):
        docs.append((title, text.strip()))
    return question, docs


def question_form(question: str) -> str:
    q = question.lower().strip()
    if q.startswith(("are ", "is ", "was ", "were ", "did ", "do ", "does ", "has ", "have ", "can ")):
        return "yes_no"
    comparison_words = (
        "both ", "either ", "which is more", "which is less", "which was more",
        "which was less", "older", "younger", "larger", "smaller", "higher",
        "lower", "longer", "shorter", "closer", "farther", "more than",
        "less than", "compared",
    )
    if any(x in q for x in comparison_words):
        return "comparison_like"
    return "multi_hop_lookup"


def answer_shape(answer: str) -> str:
    a = answer.strip().lower()
    if a in {"yes", "no"}:
        return "yes_no"
    if re.search(r"\b\d{4}\b", a) or re.search(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", a):
        return "date_or_year"
    if re.fullmatch(r"[\s$€£]*[-+]?\d[\d,]*(?:\.\d+)?%?", a):
        return "number"
    n = len(a.split())
    if n <= 3:
        return "short_entity"
    if n <= 8:
        return "medium_phrase"
    return "long_phrase"


def evidence_complexity(target: str) -> str:
    n = len(re.findall(r"(?m)^- ", target))
    if n <= 2:
        return "two_evidence_sentences"
    if n <= 4:
        return "three_to_four_evidence_sentences"
    return "five_plus_evidence_sentences"


def distractor_overlap(question: str, docs, gold_titles) -> tuple[str, float]:
    q = words(question)
    scores = []
    for title, text in docs:
        if title in set(gold_titles):
            continue
        d = words(text)
        if not q or not d:
            scores.append(0.0)
        else:
            scores.append(len(q & d) / len(q | d))
    score = max(scores, default=0.0)
    if score < 0.05:
        bucket = "low"
    elif score < 0.15:
        bucket = "medium"
    else:
        bucket = "high"
    return bucket, round(score, 6)


def label(row: dict) -> dict:
    question, docs = parse_prompt(row["prompt"])
    form = question_form(question)
    shape = answer_shape(row["answer"])
    evidence = evidence_complexity(row["target"])
    overlap, overlap_score = distractor_overlap(question, docs, row["gold_titles"])
    # A compact primary stratum with enough expected support, while retaining
    # every independent dimension for more targeted follow-up analyses.
    if form == "yes_no":
        primary = "yes_no"
    elif form == "comparison_like":
        primary = "comparison_like"
    elif shape in {"number", "date_or_year"}:
        primary = "lookup_numeric_or_date"
    else:
        primary = "lookup_entity_or_phrase"
    out = dict(row)
    out["content_categories"] = {
        "primary": primary,
        "question_form": form,
        "answer_shape": shape,
        "evidence_complexity": evidence,
        "distractor_overlap": overlap,
        "distractor_overlap_score": overlap_score,
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--balanced-output", type=Path)
    ap.add_argument("--balanced-manifest", type=Path)
    ap.add_argument("--per-primary", type=int, default=128)
    ap.add_argument("--seed", type=int, default=423)
    args = ap.parse_args()
    rows = json.loads(args.input.read_text())
    labeled = [label(row) for row in rows]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(labeled, indent=2))

    dimensions = {
        "native_type": Counter(r["category"] for r in labeled),
        "primary": Counter(r["content_categories"]["primary"] for r in labeled),
        "question_form": Counter(r["content_categories"]["question_form"] for r in labeled),
        "answer_shape": Counter(r["content_categories"]["answer_shape"] for r in labeled),
        "evidence_complexity": Counter(r["content_categories"]["evidence_complexity"] for r in labeled),
        "distractor_overlap": Counter(r["content_categories"]["distractor_overlap"] for r in labeled),
    }
    manifest = {
        "source": str(args.input),
        "n": len(labeled),
        "method": "deterministic regex and lexical-overlap heuristics; no model-generated labels",
        "dimensions": {k: dict(sorted(v.items())) for k, v in dimensions.items()},
        "caveat": "Labels are analysis strata and must be validated before being interpreted as mechanisms.",
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2))

    if args.balanced_output or args.balanced_manifest:
        if not (args.balanced_output and args.balanced_manifest):
            ap.error("--balanced-output and --balanced-manifest must be provided together")
        groups = {}
        for row in labeled:
            groups.setdefault(row["content_categories"]["primary"], []).append(row)
        rng = random.Random(args.seed)
        balanced = []
        for name in sorted(groups):
            if len(groups[name]) < args.per_primary:
                raise ValueError(f"{name} has only {len(groups[name])} rows")
            candidates = list(groups[name])
            rng.shuffle(candidates)
            balanced.extend(candidates[: args.per_primary])
        args.balanced_output.parent.mkdir(parents=True, exist_ok=True)
        args.balanced_output.write_text(json.dumps(balanced, indent=2))
        balanced_manifest = {
            "source": str(args.output),
            "n": len(balanced),
            "seed": args.seed,
            "per_primary": args.per_primary,
            "primary_counts": dict(sorted(Counter(r["content_categories"]["primary"] for r in balanced).items())),
            "selection": "uniform deterministic sample within each primary content stratum",
            "caveat": "Heuristic analysis strata; validate faithfulness before using for model conclusions.",
        }
        args.balanced_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.balanced_manifest.write_text(json.dumps(balanced_manifest, indent=2))
        print(json.dumps(balanced_manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
