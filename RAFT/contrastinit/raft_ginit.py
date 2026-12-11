#!/usr/bin/env python3
"""ContrastInit on RAFT HotpotQA (Llama-2-7B). Placement = standard LoRA: q_proj and v_proj in all 32 layers,
rank 8, alpha 16 (Jaden's baseline, 4,194,304 trainable parameters). Training and evaluation = Jaden's harness
(raft_circuitlora_train_eval.py), unchanged except for one hook that sets the adapters' starting values.

Steps (run_all.sh runs them in order; each one skips work it already saved):
  data     rebuild the 128 training and 200 frozen evaluation examples from HotpotQA by ID (the RAFT notebook's
           construct_example, which is deterministic per question)
  label    base-model answers on the 1,500-question calibration pool; success = token F1 >= 0.5 (NB6's rule:
           attribution prompt ending at "Final answer:", greedy 32 tokens, first line)
  factors  gradients of the training loss on calibration failures / successes / a random sample -> top singular
           directions per module, overlap check, starting-step (kappa) sweep on held-out failures.
           STOPS (non-zero exit) if no step lowers held-out failure loss below the base model's.
  train    one harness run: --method lora | primary | all, --seed S
  compare  paired bootstrap of EM and F1 over the 200 questions x seeds

ContrastInit (LoRA-One form):  -G = U S V^T,  S_bar = S / S[0],
  B0 = c U_r sqrt(S_bar_r),  A0 = c sqrt(S_bar_r) V_r^T,  s B0 A0 = kappa U_r S_bar_r V_r^T,  c = sqrt(kappa / s).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
W = Path(os.environ.get("RAFT_GINIT_DIR", Path.home() / "raft_ginit_work"))
MANIFEST = HERE / "standard_lora_qv_r8.json"
MODEL_ID, MODEL_REV = "meta-llama/Llama-2-7b-hf", "01c7f73d771dfac7d292323805ebc428287df4f9"
DATASET_ID, DATASET_REV = "hotpotqa/hotpot_qa", "1908d6afbbead072334abe2965f91bd2709910ab"
SEED, NUM_DISTRACTORS = 423, 3                 # as the RAFT notebook
F1_MIN, LABEL_TOKENS = 0.5, 32                  # NB6's success rule
N_GRAD, N_HOLD, K_PROJ, R_STORE = 256, 64, 8, 32
KAPPA_GRID = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
SEEDS = [423, 424, 425]

sys.path.insert(0, str(HERE))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- data (copied from RAFT_HotpotQA_QLoRA_Colab.ipynb)
def construct_example(row):
    titles = list(row['context']['title'])
    sentences_by_doc = list(row['context']['sentences'])
    doc_lookup = {t: list(s) for t, s in zip(titles, sentences_by_doc)}
    sf_titles = list(row['supporting_facts']['title'])
    sf_ids = list(row['supporting_facts']['sent_id'])
    gold_titles = list(dict.fromkeys(sf_titles))
    if not gold_titles or not all(t in doc_lookup for t in gold_titles):
        return None
    evidence, support_indices = [], {}
    for t, j in zip(sf_titles, sf_ids):
        if t not in doc_lookup or not (0 <= int(j) < len(doc_lookup[t])):
            return None
        support_indices.setdefault(t, set()).add(int(j))
        evidence.append((t, doc_lookup[t][int(j)].strip()))
    evidence = list(dict.fromkeys(evidence))
    if not evidence or any(not sentence for _, sentence in evidence):
        return None
    docs = []
    for title in gold_titles:
        all_sentences = doc_lookup[title]
        idxs = sorted(support_indices[title] | set(range(min(2, len(all_sentences)))))
        docs.append((title, ' '.join(all_sentences[j].strip() for j in idxs)))
    rng = random.Random(f"{SEED}-{row['id']}")
    distracting = [t for t in titles if t not in gold_titles]
    rng.shuffle(distracting)
    for title in distracting[:NUM_DISTRACTORS]:
        docs.append((title, ' '.join(s.strip() for s in doc_lookup[title][:2])))
    if not distracting:
        return None
    rng.shuffle(docs)
    document_block = '\n\n'.join(f"Document {i} ({title}): {text}" for i, (title, text) in enumerate(docs, 1))
    prompt = ("Use the provided documents to answer the question. Quote relevant evidence, "
              "then write 'Final answer:' followed by a concise answer.\n\n"
              f"{document_block}\n\nQuestion: {row['question']}\nEvidence:\n")
    evidence_lines = [f'- "{sentence}" ({title})' for title, sentence in evidence]
    target = '\n'.join(evidence_lines) + f"\nFinal answer: {row['answer']}"
    return {"id": row['id'], "question": row['question'], "answer": row['answer'],
            "prompt": prompt, "target": target, "gold_titles": gold_titles, "document_count": len(docs)}


def step_data():
    from datasets import load_dataset
    W.mkdir(parents=True, exist_ok=True)
    for split, ids_file, out in [("train", "train128_ids.json", "train128.json"),
                                 ("validation", "test200_ids.json", "eval200.json")]:
        if (W / out).exists():
            log(f"data: {out} exists"); continue
        ids = json.load(open(HERE / ids_file)); want = set(ids)
        ds = load_dataset(DATASET_ID, "distractor", split=split, revision=DATASET_REV)
        ds = ds.filter(lambda r: r["id"] in want)
        rows = {x["id"]: x for x in (construct_example(r) for r in ds) if x is not None}
        missing = [i for i in ids if i not in rows]
        assert not missing, f"{out}: {len(missing)} IDs could not be rebuilt, e.g. {missing[:3]}"
        json.dump([rows[i] for i in ids], open(W / out, "w"), indent=1)
        log(f"data: wrote {out} ({len(ids)} examples)")


# ---------------------------------------------------------------- model helpers
def load_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV, use_fast=True)
    tok.pad_token = tok.eos_token
    dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REV, torch_dtype=dt,
                                                 device_map={"": 0}, low_cpu_mem_usage=True)
    model.requires_grad_(False)
    return tok, model


def attr_prompt(prompt):
    """NB6's attribution prompt: documents + question, ending at "Final answer:" (no evidence)."""
    head_docs, rest = prompt.rsplit("\n\nQuestion: ", 1)
    question = rest.split("\n", 1)[0]
    return f"{head_docs}\n\nQuestion: {question}\nFinal answer:"


@torch.inference_mode()
def predict_first_line(model, tok, prompts, max_new_tokens=LABEL_TOKENS, batch_size=8):
    old, out = tok.padding_side, []
    tok.padding_side = "left"
    try:
        for i in range(0, len(prompts), batch_size):
            enc = tok(prompts[i:i + batch_size], return_tensors="pt", padding=True).to(model.device)
            enc.pop("token_type_ids", None)
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
            for g in gen[:, enc["input_ids"].shape[1]:]:
                out.append(tok.decode(g, skip_special_tokens=True).strip().split("\n")[0].strip())
    finally:
        tok.padding_side = old
    return out


# ---------------------------------------------------------------- label
def step_label():
    import pandas as pd
    import raft_circuitlora_train_eval as H
    path = W / "calibration_labelled.csv"
    pool = json.load(open(HERE / "calibration_pool_1500.json"))
    done = pd.read_csv(path, dtype={"id": str}, keep_default_na=False) if path.exists() else pd.DataFrame()
    have = set(done["id"]) if len(done) else set()
    todo = [r for r in pool if str(r["id"]) not in have]
    if not todo:
        log("label: all labelled")
    else:
        tok, model = load_model()
        for i in range(0, len(todo), 200):
            chunk = todo[i:i + 200]
            preds = predict_first_line(model, tok, [attr_prompt(r["prompt"]) for r in chunk])
            new = pd.DataFrame({"id": [str(r["id"]) for r in chunk], "category": [r["category"] for r in chunk],
                                "answer": [r["answer"] for r in chunk], "pred": preds})
            done = pd.concat([done, new], ignore_index=True)
            done.to_csv(path, index=False)
            log(f"label: {len(done)} / {len(pool)}")
        del model; torch.cuda.empty_cache()
    done["f1"] = [H.f1(str(p), str(a)) for p, a in zip(done["pred"], done["answer"])]
    done["success"] = done["f1"] >= F1_MIN
    done.to_csv(path, index=False)
    log(f"label: success rate {done['success'].mean():.1%} ({int(done['success'].sum())} of {len(done)});",
        done.groupby("category")["success"].mean().round(3).to_dict())


# ---------------------------------------------------------------- factors
def encode_rows(rows, tok):
    import raft_circuitlora_train_eval as H
    tok.padding_side = "right"
    kept, enc = H.tokenize(rows, tok, 1024)
    return enc


def mean_loss(model, enc):
    tot = 0.0
    with torch.inference_mode():
        for e in enc:
            b = {k: torch.tensor([v], device=model.device) for k, v in e.items()}
            tot += model(**b).loss.float().item()
    return tot / len(enc)


def module_gradients(model, enc, chunk):
    """Average gradient of the target-token loss over the rows in `enc`, for each module in `chunk`
    (fp32, on the GPU). One set at a time keeps memory to two sets of accumulators."""
    lins = {n: model.get_submodule(n) for n in chunk}
    for l in lins.values():
        l.weight.requires_grad_(True)
    acc = {n: torch.zeros(l.weight.shape, dtype=torch.float32, device=l.weight.device) for n, l in lins.items()}
    for e in enc:
        b = {k: torch.tensor([v], device=model.device) for k, v in e.items()}
        model(**b).loss.backward()
        for n, l in lins.items():
            acc[n].add_(l.weight.grad.float(), alpha=1.0 / len(enc))
            l.weight.grad = None
    for l in lins.values():
        l.weight.requires_grad_(False)
    return acc


def top_factors(G, R):
    U, S, Vh = torch.linalg.svd(-G, full_matrices=False)
    return U[:, :R].cpu(), (S[:R] / S[0]).cpu(), Vh[:R].T.contiguous().cpu()


def overlap(Ua, Ub, r):
    return float((Ua[:, :r].T @ Ub[:, :r]).pow(2).sum() / r)


class InitHooks:
    """Adds kappa * U_r S_bar_r V_r^T to each module's output (what the init applies through the LoRA path, in fp32),
    without touching the bf16 weights (a delta this small would round away in bf16)."""
    def __init__(self, model, factors, r, kappa):
        self.handles = []
        dev = next(model.parameters()).device
        for n, (U, Sb, V) in factors.items():
            U_, S_, V_ = U[:, :r].to(dev), (kappa * Sb[:r]).to(dev), V[:, :r].to(dev)
            def hook(mod, inp, out, U_=U_, S_=S_, V_=V_):
                return out + (((inp[0].float() @ V_) * S_) @ U_.T).to(out.dtype)
            self.handles.append(model.get_submodule(n).register_forward_hook(hook))
    def remove(self):
        for h in self.handles:
            h.remove()


def step_factors():
    import pandas as pd
    if (W / "init.json").exists():
        log("factors: done"); return
    manifest = json.load(open(MANIFEST)); modules, r = manifest["target_modules"], int(manifest["rank"])
    lab = pd.read_csv(W / "calibration_labelled.csv", dtype={"id": str}, keep_default_na=False)
    ok = lab["success"].astype(str).str.lower().isin(["true", "1"]).to_numpy()
    pool = {str(x["id"]): x for x in json.load(open(HERE / "calibration_pool_1500.json"))}
    rng = np.random.default_rng(0)
    fail_ids, succ_ids = list(lab["id"][~ok]), list(lab["id"][ok])
    rng.shuffle(fail_ids); rng.shuffle(succ_ids)
    hold_fail, hold_succ = fail_ids[:N_HOLD], succ_ids[:N_HOLD]
    g_fail, g_succ = fail_ids[N_HOLD:N_HOLD + N_GRAD], succ_ids[N_HOLD:N_HOLD + N_GRAD]
    rest = [i for i in lab["id"] if i not in set(hold_fail) | set(hold_succ)]
    g_rand = list(rng.choice(rest, size=min(N_GRAD, len(rest)), replace=False))
    log(f"factors: {len(fail_ids)} failures, {len(succ_ids)} successes; gradient sets fail {len(g_fail)}, "
        f"succ {len(g_succ)}, random {len(g_rand)} ({np.mean([i in set(succ_ids) for i in g_rand]):.1%} successes)")
    can_proj = len(g_succ) >= 64

    tok, model = load_model()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()                                   # checkpointing is active only in train mode; Llama has no dropout
    enc = {k: encode_rows([pool[i] for i in ids], tok) for k, ids in
           [("fail", g_fail), ("all", g_rand)] + ([("succ", g_succ)] if can_proj else [])}
    enc_hold_fail = encode_rows([pool[i] for i in hold_fail], tok)
    enc_hold_succ = encode_rows([pool[i] for i in hold_succ], tok) if hold_succ else []
    gib = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0
    n_chunks = 1 if gib > 40 else 4
    chunks = [modules[i::n_chunks] for i in range(n_chunks)]
    F = {"fail": {}, "all": {}, "proj": {}}
    rows = []
    for ci, chunk in enumerate(chunks):
        t0 = time.time()
        Gf = module_gradients(model, enc["fail"], chunk)
        crow = {n: {"module": n} for n in chunk}
        for n in chunk:
            F["fail"][n] = top_factors(Gf[n], R_STORE)
        if can_proj:
            Gs = module_gradients(model, enc["succ"], chunk)
            for n in chunk:
                Vs = top_factors(Gs[n], K_PROJ)[2].to(Gf[n].device)
                F["proj"][n] = top_factors(Gf[n] - (Gf[n] @ Vs) @ Vs.T, R_STORE)
                crow[n]["norm_succ/fail"] = float(Gs[n].norm() / Gf[n].norm())
            del Gs; torch.cuda.empty_cache()
        Ga = module_gradients(model, enc["all"], chunk)
        for n in chunk:
            F["all"][n] = top_factors(Ga[n], R_STORE)
            crow[n].update({"overlap_out": overlap(F["fail"][n][0], F["all"][n][0], r),
                            "overlap_in": overlap(F["fail"][n][2], F["all"][n][2], r),
                            "cos_fail_all": float(torch.nn.functional.cosine_similarity(Gf[n].flatten(), Ga[n].flatten(), dim=0))})
            rows.append(crow[n])
        del Gf, Ga; torch.cuda.empty_cache()
        log(f"factors: chunk {ci + 1}/{n_chunks} done in {time.time() - t0:.0f}s")
    model.eval()
    diag = pd.DataFrame(rows)
    diag.to_csv(W / "diagnostic.csv", index=False)
    ov = float(diag[["overlap_out", "overlap_in"]].median().min())
    primary = "proj" if (ov > 0.9 and can_proj) else "fail"
    log(f"factors: median top-{r} overlap(failures, all) = {ov:.3f} -> primary {primary}"
        + ("" if can_proj or ov <= 0.9 else " (too few successes for the projected variant)"))
    print(diag.describe().round(3).to_string(), flush=True)

    base_fail = mean_loss(model, enc_hold_fail)
    base_succ = mean_loss(model, enc_hold_succ) if enc_hold_succ else float("nan")
    s = float(manifest["alpha"]) / r
    sweep = []
    for v in (primary, "all"):
        for kap in KAPPA_GRID:
            h = InitHooks(model, F[v], r, kap)
            try:
                sweep.append({"init": v, "kappa": kap, "loss_heldout_fail": mean_loss(model, enc_hold_fail)})
            finally:
                h.remove()
            log(f"sweep: {v} kappa {kap}: {sweep[-1]['loss_heldout_fail']:.4f} (base {base_fail:.4f})")
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(W / "kappa_sweep.csv", index=False)
    best = sweep.loc[sweep.groupby("init")["loss_heldout_fail"].idxmin()].reset_index(drop=True)
    succ_loss = []
    for _, b in best.iterrows():
        h = InitHooks(model, F[b["init"]], r, b["kappa"])
        try:
            succ_loss.append(mean_loss(model, enc_hold_succ) if enc_hold_succ else float("nan"))
        finally:
            h.remove()
    best["loss_heldout_succ"], best["base_fail"], best["base_succ"] = succ_loss, base_fail, base_succ
    best.to_csv(W / "sanity.csv", index=False)
    print(best.round(4).to_string(index=False), flush=True)
    tiny = sweep[sweep["kappa"] == KAPPA_GRID[0]]
    log("direction check (smallest step lowers failure loss):", bool((tiny["loss_heldout_fail"] < base_fail).all()))
    torch.save({v: F[v] for v in (primary, "all")}, W / "factors.pt")
    if not (best["loss_heldout_fail"] < base_fail).all():
        log("STOP: no starting step lowers held-out failure loss below the base model's; not training. See kappa_sweep.csv")
        sys.exit(2)
    json.dump({"primary": primary, "overlap_median": ov, "rank": r, "scaling": s,
               "kappa": {row["init"]: float(row["kappa"]) for _, row in best.iterrows()},
               "n_fail": len(fail_ids), "n_succ": len(succ_ids)}, open(W / "init.json", "w"), indent=1)
    log("factors: wrote init.json")


# ---------------------------------------------------------------- train
def step_train(method, seed):
    init = json.load(open(W / "init.json")) if (W / "init.json").exists() else None
    variant = None if method == "lora" else (init["primary"] if method == "primary" else method)
    name = "lora" if variant is None else f"ginit_{variant}"
    out = W / "runs" / f"{name}_s{seed}"
    if (out / "eval_metrics.json").exists():
        log(f"train: {out.name} done"); return
    import raft_circuitlora_train_eval as H
    from peft import LoraConfig as _LoraConfig
    def lora_config(**kw):                               # Jaden's `or None` -> {} fix (PEFT 0.17 needs dicts)
        kw["rank_pattern"] = kw.get("rank_pattern") or {}
        kw["alpha_pattern"] = kw.get("alpha_pattern") or {}
        return _LoraConfig(**kw)
    H.LoraConfig = lora_config
    H._real_get_peft_model = getattr(H, "_real_get_peft_model", H.get_peft_model)
    H.get_peft_model = H._real_get_peft_model           # no init hook left over from an earlier run in this process
    if variant is not None:
        F = torch.load(W / "factors.pt")[variant]
        kappa = float(init["kappa"][variant])
        real_get = H._real_get_peft_model
        def get_peft_model_with_init(model, cfg):
            m = real_get(model, cfg)
            done = 0
            for mname, mod in m.named_modules():
                if hasattr(mod, "lora_A") and hasattr(mod.lora_A, "keys") and "default" in mod.lora_A:
                    key = mname.replace("base_model.model.", "", 1)
                    U, Sb, V = F[key]
                    rr, s = mod.r["default"], mod.scaling["default"]
                    c, root = math.sqrt(kappa / s), Sb[:rr].sqrt()
                    A, B = mod.lora_A["default"].weight, mod.lora_B["default"].weight
                    with torch.no_grad():
                        B.copy_((c * U[:, :rr] * root).to(B.device, B.dtype))
                        A.copy_((c * root[:, None] * V[:, :rr].T).to(A.device, A.dtype))
                    done += 1
            assert done == len(F), f"initialized {done} modules, expected {len(F)}"
            print(f"ContrastInit: {variant}, kappa {kappa}, {done} modules", flush=True)
            return m
        H.get_peft_model = get_peft_model_with_init
    sys.argv = ["raft_circuitlora_train_eval.py", "--train-examples", str(W / "train128.json"),
                "--eval-examples", str(W / "eval200.json"), "--module-manifest", str(MANIFEST),
                "--output-dir", str(out), "--seed", str(seed)]
    log(f"train: {out.name}")
    H.main()
    json.dump({"method": name, "variant": variant, "seed": seed,
               "kappa": None if variant is None else float(init["kappa"][variant])}, open(out / "ginit.json", "w"))


# ---------------------------------------------------------------- compare
def _boot(a, b, n=10_000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (a - b).mean(0)
    rng = np.random.default_rng(seed)
    boots = np.concatenate([d[rng.integers(0, len(d), (min(1000, n - i), len(d)))].mean(1) for i in range(0, n, 1000)]) * 100
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff": float(100 * d.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "per_seed_diff": [float(100 * (x.mean() - y.mean())) for x, y in zip(a, b)]}


def step_compare():
    init = json.load(open(W / "init.json"))
    pv = init["primary"]
    names = {"lora": "lora", pv: f"ginit_{pv}", "all": "ginit_all"}
    ids = [str(x["id"]) for x in json.load(open(W / "eval200.json"))]
    data, table = {}, []
    for key, nm in names.items():
        per = {"em": [], "f1": [], "parsed": []}
        for s in SEEDS:
            p = W / "runs" / f"{nm}_s{s}" / "eval_predictions.jsonl"
            recs = {str(r["id"]): r for r in (json.loads(l) for l in p.read_text().splitlines() if l.strip())} if p.exists() else None
            if recs is None:
                raise SystemExit(f"missing {p}")
            for m in per:
                per[m].append([float(recs[i][m]) for i in ids if i in recs])
        data[key] = per
        table.append({"method": nm, **{m: round(100 * float(np.mean(per[m])), 2) for m in per}})
    res = {}
    for metric in ("em", "f1"):
        for label, x, y in [(f"ginit_{pv} - lora", pv, "lora"), ("ginit_all - lora", "all", "lora"),
                            (f"ginit_{pv} - ginit_all", pv, "all")]:
            res[f"{label} [{metric}]"] = _boot(data[x][metric], data[y][metric])
    import pandas as pd
    print(pd.DataFrame(table).to_string(index=False))
    for k, v in res.items():
        print(f"{k}: {v['diff']:+.2f} [{v['ci_low']:+.2f}, {v['ci_high']:+.2f}] per seed {[round(z, 2) for z in v['per_seed_diff']]}")
    json.dump({"init": init, "seeds": SEEDS, "n_eval": len(ids), "accuracy": table, "results": res},
              open(W / "raft_ginit_comparisons.json", "w"), indent=1)
    log("compare: wrote raft_ginit_comparisons.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["data", "label", "factors", "train", "compare"])
    ap.add_argument("--method", default="lora", choices=["lora", "primary", "all", "fail", "proj"])
    ap.add_argument("--seed", type=int, default=423)
    a = ap.parse_args()
    if not torch.cuda.is_available() and a.step not in ("data", "compare"):
        raise SystemExit("CUDA GPU required")
    {"data": step_data, "label": step_label, "factors": step_factors, "compare": step_compare,
     "train": lambda: step_train(a.method, a.seed)}[a.step]()
