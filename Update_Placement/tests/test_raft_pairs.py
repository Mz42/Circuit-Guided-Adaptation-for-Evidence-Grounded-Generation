import json
import os

from transformers import AutoTokenizer

from conftest import LLAMA_TOKENIZER
from lib import attribution, data

CALIB32 = os.path.join(os.path.dirname(__file__), "..", "..", "RAFT", "calibration", "raft_calibration_train32.json")


def test_gold_docs_corruption_matches_library_checks():
    tok = AutoTokenizer.from_pretrained(LLAMA_TOKENIZER)
    rows = json.load(open(CALIB32))[:6]
    for r in rows:   # split/join round trip on the RAFT prompt
        assert data.join_prompt(*data.split_prompt(r["prompt"])) == r["prompt"]
    prompts = [data.to_attr_prompt(*data.split_prompt(r["prompt"])[:3]) for r in rows]
    assert all(p.endswith("\nFinal answer:") for p in prompts)
    cps = data.gold_docs_corruptions(tok, prompts, [r["answer"] for r in rows], [r["gold_titles"] for r in rows])
    assert sum(c is not None for c in cps) >= 5
    for p, cp, r in zip(prompts, cps, rows):
        if cp is None:
            continue
        attribution._target_ids(tok, p, " " + r["answer"], cp)   # same token count, target tokenized the same
        _, docs, q, _ = data.split_prompt(p)
        _, cdocs, cq, _ = data.split_prompt(cp)
        assert cq == q and [d["title"] for d in cdocs] == [d["title"] for d in docs]
        for d, c in zip(docs, cdocs):
            if d["title"] in r["gold_titles"]:
                assert c["text"] != d["text"] and r["answer"].lower() not in c["text"].lower()
            else:
                assert c["text"] == d["text"]
