#!/usr/bin/env python
"""RAFT CircuitLoRA: EAP-IG circuits and layer selection on Llama-2-7B (AWS version of the Colab notebook).

Usage (on the GPU machine, after setup_aws.sh):
    export HF_TOKEN=hf_...
    python raft_eap_aws.py --adapter ~/adapter_in --calibration raft_calibration_train32.json --out ~/eap_out
Finished steps are saved in OUT/results.json and skipped if you run it again.
"""
import argparse, glob, json, os, sys, subprocess, types, random, math, contextlib, io, shutil, importlib.util
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from functools import partial

ap = argparse.ArgumentParser()
ap.add_argument('--adapter', required=True, help="folder that contains Jaden's adapter_config.json (searched recursively)")
ap.add_argument('--calibration', required=True, help='raft_calibration_train32.json (or calibration_clean_corrupt_pairs.json)')
ap.add_argument('--out', required=True)
ap.add_argument('--corruption', default='gold_docs', choices=['gold_docs', 'question'])
ap.add_argument('--max-tokens', type=int, default=900)
ap.add_argument('--top-k', type=int, default=8)
ap.add_argument('--per-category', type=int, default=64,
                help='number of bridge and comparison examples to use; 0 keeps the supplied file unchanged')
ap.add_argument('--selection', choices=['raw', 'normalized'], default='normalized',
                help='layer score used for the revised selection')
args = ap.parse_args()

# ---- TransformerLens memory fix (must run before transformer_lens is imported) ----
_f = os.path.join(importlib.util.find_spec('transformer_lens').submodule_search_locations[0], 'components', 'abstract_attention.py')
_s = open(_f).read()
_old = 'unhooked_result = (z * w).sum(-2)'
_new = "unhooked_result = torch.einsum('bphd,hdm->bphm', z.squeeze(-1), w[0, 0])  # patched: same math, no huge temporary"
if _old in _s:
    open(_f, 'w').write(_s.replace(_old, _new)); print('Patched TransformerLens attention (memory fix).')
elif _new not in _s:
    print('WARNING: could not apply the TransformerLens memory fix')

import torch
import numpy as np, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
assert torch.cuda.is_available(), 'No GPU found'
GPU_GB = torch.cuda.get_device_properties(0).total_memory / 1e9
print(torch.cuda.get_device_name(0), f'{GPU_GB:.0f} GB')
assert GPU_GB > 40, 'This needs a GPU with more than 40 GB (e.g. g6e.xlarge, L40S 48 GB).'
assert os.environ.get('HF_TOKEN'), 'Set your Hugging Face token first:  export HF_TOKEN=hf_...'

# ---- authors' EAP-IG code, pinned ----
REPO_DIR, REPO_COMMIT = os.path.expanduser('~/FinetuneCircuits'), 'fdaeeaac63d555aa4bfcae1d4d0cf25e30b8c70f'
if not os.path.isdir(REPO_DIR):
    subprocess.run(['git', 'clone', '-q', 'https://github.com/Xu0615/FinetuneCircuits.git', REPO_DIR], check=True)
subprocess.run(['git', '-C', REPO_DIR, 'checkout', '-q', REPO_COMMIT], check=True)
sys.path[:0] = [REPO_DIR, os.path.join(REPO_DIR, 'Circuit_LoRa')]
try:
    import pygraphviz
except ImportError:
    _m = types.ModuleType('pygraphviz'); _m.AGraph = object; sys.modules['pygraphviz'] = _m

# ---- configuration (same as the notebook) ----
OUT = os.path.abspath(os.path.expanduser(args.out))
for sub in ['circuits/raw', 'circuits/collapsed', 'manifests']:
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)
RESULTS = os.path.join(OUT, 'results.json')
MODEL_ID = 'meta-llama/Llama-2-7b-hf'
MODEL_REVISION = '01c7f73d771dfac7d292323805ebc428287df4f9'   # same revision as Jaden's runs
_cfgs = glob.glob(os.path.join(os.path.expanduser(args.adapter), '**', 'adapter_config.json'), recursive=True)
assert len(_cfgs) == 1, f'expected one adapter_config.json under {args.adapter}, found {_cfgs}'
ADAPTER = os.path.dirname(_cfgs[0])
CORRUPTION, IG_STEPS, EDGE_FRAC = args.corruption, 5, 0.05
EAP_DTYPE = torch.float16
MAX_TOKENS = args.max_tokens
TOP_K_LAYERS = args.top_k
TARGETS = ['q_proj', 'v_proj']
RANK, ALPHA, DROPOUT = 32, 64, 0.05
RANDOM_SEEDS = [0, 1, 2]
N_LAYERS, N_HEADS, D_MODEL = 32, 32, 4096
LABEL_TOKEN_IDS = {}
print('Adapter:', ADAPTER, '| outputs:', OUT)

CALIB_IDS = ["5abb18fc5542996cc5e49fa5", "5a87494b5542996432c5724f", "5abeaa165542990832d3a084", "5ae6710855429908198fa5dd", "5ae13ef9554299422ee9963c", "5a7e1b6b55429965cec5ea6b", "5ac2d3cf554299218029db7e", "5ae605aa55429929b0807a63", "5a762c6e5542994ccc9186fd", "5ab98f9e554299131ca4237b", "5a875a755542994846c1cd71", "5abfcefb5542994516f454fa", "5a73345a5542994cef4bc4ba", "5ab70d5f554299110f219aa3", "5ab7ecc85542993667794050", "5ae5eb2f554299546bf82fd4", "5a7a459d5542994f819ef1a9", "5a7c6fd15542990527d554a7", "5ae14c5755429901ffe4ae46", "5ac51be85542994611c8b3a1", "5ac191785542994ab5c67d81", "5a82007b554299676cceb1cc", "5add565a5542992200553abb", "5a81b2bc5542995ce29dcc33", "5a862de255429960ec39b641", "5ab56378554299494045ef8e", "5ac172bf5542994ab5c67d43", "5aba57b55542994dbf0198e7", "5ab5c86d554299488d4d9a1e", "5a80a88f5542996402f6a5d4", "5ae7f20e554299540e5a56d1", "5a7b45745542995eb53be8e0"]

# ================================================================ pairs
# Building clean / corrupted pairs for EAP-IG on RAFT-style HotpotQA prompts.
# Pure Python + a Hugging Face tokenizer, so it can be tested without a GPU.
import random, re

HEAD_RE = re.compile(r'^Document (\d+) \((.*)\): ', re.S)

def split_prompt(prompt):
    # "<instruction>\n\nDocument 1 (T): text\n\n...Document 5 (T): text\n\nQuestion: Q\nEvidence:\n"
    head, rest = prompt.split('\n\nDocument 1 (', 1)
    body, tail = ('Document 1 (' + rest).rsplit('\n\nQuestion: ', 1)
    blocks = body.split('\n\nDocument ')
    blocks = [blocks[0]] + ['Document ' + b for b in blocks[1:]]
    docs = []
    for b in blocks:
        m = HEAD_RE.match(b)
        assert m, b[:80]
        docs.append({'title': m.group(2), 'text': b[m.end():]})
    question, ending = tail.split('\n', 1)
    return head, docs, question, ending

def join_prompt(head, docs, question, ending):
    body = '\n\n'.join(f"Document {i} ({d['title']}): {d['text']}" for i, d in enumerate(docs, 1))
    return f"{head}\n\n{body}\n\nQuestion: {question}\n{ending}"

def to_attr_prompt(head, docs, question):
    # Attribution prompt: skip the evidence and ask for the answer directly, so the next token is the answer.
    # (Feeding the gold evidence quotes first would leak the answer.)
    # The trailing space makes the next logit the answer label token.
    return join_prompt(head, docs, question, 'Final answer: ')

def n_tokens(tok, text, specials=True):
    return len(tok(text, add_special_tokens=specials)['input_ids'])

def first_answer_token(tok, prompt, answer):
    ids = tok(answer, add_special_tokens=False)['input_ids']
    if len(ids) != 1:
        raise ValueError(f'Expected one token for answer {answer!r}, got {ids}')
    return ids[0]

def contains(text, answer):
    return answer.strip().lower() in text.lower()

def _swap_gold_docs(tok, head, docs, q, gold, answer, src_ids, rng, target_len, tries=40):
    # Replace each gold document's text with a window of distractor tokens of the same length.
    # Retry with new windows until the whole prompt has exactly the clean prompt's token count.
    def window(n):
        for _ in range(50):
            start = rng.randrange(0, max(1, len(src_ids) - n - 1))
            cand = tok.decode(src_ids[start:start + n]).strip().replace('\n', ' ')
            if n_tokens(tok, cand, specials=False) == n and not contains(cand, answer):
                return cand
        return None
    gold_idx = [i for i, d in enumerate(docs) if d['title'] in gold]
    for _ in range(tries):
        new_docs = [dict(d) for d in docs]
        lens = {i: n_tokens(tok, docs[i]['text'], specials=False) for i in gold_idx}
        for i in gold_idx:
            new_docs[i]['text'] = window(lens[i]) or new_docs[i]['text']
        # boundary effects can shift the total by a token or two: resize the last gold document to fix it
        for _ in range(6):
            diff = n_tokens(tok, to_attr_prompt(head, new_docs, q)) - target_len
            if diff == 0:
                break
            j = gold_idx[-1]
            lens[j] -= diff
            cand = window(lens[j]) if lens[j] > 0 else None
            if cand is None:
                break
            new_docs[j]['text'] = cand
        corrupted = to_attr_prompt(head, new_docs, q)
        if n_tokens(tok, corrupted) == target_len and all(new_docs[i]['text'] != docs[i]['text'] for i in gold_idx):
            return corrupted
    return None

def build_pairs(rows, tok, mode='gold_docs', seed=0, max_tokens=None, question_pool=None):
    """rows: dicts with id, prompt (or clean), answer, gold_titles.
    mode='gold_docs': replace the text of each gold document with distractor text of the same token length
                      (tests whether the model USES the gold evidence; titles are kept).
    mode='question':  replace the question with another question of the same token length (Jaden's design).
    Returns (pairs, skipped). Every pair has clean and corrupted prompts with identical token counts."""
    rng = random.Random(seed)
    parsed = []
    for r in rows:
        head, docs, q, ending = split_prompt(r.get('prompt') or r['clean'])
        assert ending.startswith('Evidence:'), ending[:30]
        parsed.append((r, head, docs, q))
    pairs, skipped = [], []
    questions = question_pool or [q for _, _, _, q in parsed]
    for r, head, docs, q in parsed:
        clean = to_attr_prompt(head, docs, q)
        L = n_tokens(tok, clean)
        if max_tokens and L > max_tokens:
            skipped.append((r['id'], f'too long ({L} tokens)')); continue
        answer, note = r['answer'], ''
        if mode == 'gold_docs':
            # distractor text from OTHER calibration examples (training data only), without the answer
            others = [d['text'].replace('\n', ' ') for r2, _, docs2, _ in parsed if r2['id'] != r['id']
                      for d in docs2 if d['title'] not in r2['gold_titles'] and not contains(d['text'], answer)]
            src_ids = tok(' '.join(others), add_special_tokens=False)['input_ids']
            corrupted = _swap_gold_docs(tok, head, docs, q, set(r['gold_titles']), answer, src_ids, rng, L)
            if corrupted is None:
                skipped.append((r['id'], 'could not match token length')); continue
            if contains(corrupted, answer):
                note = 'answer also appears outside the gold documents'
        else:
            corrupted = None
            cands = [x for x in questions if x != q]
            rng.shuffle(cands)
            for x in cands:
                c = to_attr_prompt(head, docs, x)
                if n_tokens(tok, c) == L:
                    corrupted = c; break
            if corrupted is None:
                skipped.append((r['id'], 'no question of equal token length')); continue
        pairs.append({'id': r['id'], 'clean': clean, 'corrupted': corrupted, 'answer': answer,
                      'label': first_answer_token(tok, clean, answer), 'n_tokens': L, 'note': note})
    return pairs, skipped

# ---------------------------------------------------------------- results registry
def load_results():
    return json.load(open(RESULTS)) if os.path.exists(RESULTS) else {}
def save_result(key, value):
    res = load_results(); res[key] = value
    json.dump(res, open(RESULTS, 'w'), indent=2)
def free_gpu():
    import gc; gc.collect(); torch.cuda.empty_cache()

# ---------------------------------------------------------------- models
def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, use_fast=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = 'right'
    return tok

def load_hf(with_adapter):
    # fp32 on the GPU for the merge (so a small LoRA update is not rounded away), then cast to EAP_DTYPE
    dtype = torch.float32 if with_adapter else EAP_DTYPE
    hf = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION, torch_dtype=dtype,
                                              low_cpu_mem_usage=True, device_map={'': 0})
    info = {}
    if with_adapter:
        from peft import PeftModel
        pm = PeftModel.from_pretrained(hf, ADAPTER)
        kept, total = 0.0, 0.0
        for name, mod in pm.named_modules():
            if hasattr(mod, 'lora_A') and 'default' in getattr(mod, 'lora_A', {}):
                W = mod.base_layer.weight.data
                delta = (mod.lora_B['default'].weight @ mod.lora_A['default'].weight) * mod.scaling['default']
                err = ((W + delta).to(EAP_DTYPE).float() - W.to(EAP_DTYPE).float() - delta).norm()
                kept += float(1 - err / delta.norm()); total += 1
        info['lora_modules'] = int(total)
        info['lora_update_kept_after_cast'] = kept / max(total, 1)
        hf = pm.merge_and_unload().to(EAP_DTYPE)
        torch.cuda.empty_cache()
    return hf, info

def load_hooked(hf, tok):
    from transformer_lens import HookedTransformer
    model = HookedTransformer.from_pretrained(MODEL_ID, hf_model=hf, tokenizer=tok, device='cuda', dtype=EAP_DTYPE)
    for setter in ['set_use_split_qkv_input', 'set_use_attn_result', 'set_use_hook_mlp_in']:
        getattr(model, setter)(True)
    model.requires_grad_(False)   # gradients flow from the interpolated input; no weight .grad needed
    enable_block_checkpointing(model)
    return model

def enable_block_checkpointing(model):
    # Gradient checkpointing: during EAP-IG's backward passes, keep only each block's input and recompute the
    # rest, instead of storing every per-head activation of all 32 layers. Same scores (tested: identical),
    # roughly half the GPU memory.
    from torch.utils.checkpoint import checkpoint
    for blk in model.blocks:
        orig = blk.forward
        def fwd(*a, _orig=orig, **k):
            if torch.is_grad_enabled():
                return checkpoint(_orig, *a, use_reentrant=False, **k)
            return _orig(*a, **k)
        blk.forward = fwd

# ---------------------------------------------------------------- EAP-IG
class PairDataset(Dataset):
    def __init__(self, pairs): self.pairs = pairs
    def __len__(self): return len(self.pairs)
    def __getitem__(self, i):
        p = self.pairs[i]; return p['clean'], p['corrupted'], p['label']
def collate(xs):
    c, k, l = zip(*xs); return list(c), list(k), list(l)

def _last_pos(logits, input_length):
    return logits[torch.arange(logits.size(0), device=logits.device), input_length - 1].float()

def answer_logprob(logits, clean_logits, input_length, labels, mean=True, loss=True):
    # Gold-label logit margin after "Final answer: ".
    lp = F.log_softmax(_last_pos(logits, input_length), dim=-1)
    labels_t = torch.tensor(labels, device=lp.device)
    gold = lp[torch.arange(lp.size(0), device=lp.device), labels_t]
    answer_ids = torch.tensor(list(LABEL_TOKEN_IDS.values()), device=lp.device)
    alternatives = lp[:, answer_ids]
    alternatives = alternatives.masked_fill(answer_ids[None, :] == labels_t[:, None], float('-inf'))
    v = gold - alternatives.max(dim=1).values
    v = -v if loss else v
    return v.mean() if mean else v

def eap_ig_scores(model, graph, dl, metric, steps):
    # Same as the authors' get_scores_eap_ig, but the score matrix is kept in fp32 (safer with an fp16 model).
    from eap.attribute import make_hooks_and_matrices, tokenize_plus
    from tqdm.auto import tqdm
    scores = torch.zeros((graph.n_forward, graph.n_backward), device='cuda', dtype=torch.float32)
    n = 0
    for clean, corrupted, label in tqdm(dl):
        n += len(clean)
        clean_t, mask, lengths, n_pos = tokenize_plus(model, clean)
        corr_t, _, _, _ = tokenize_plus(model, corrupted)
        assert clean_t.shape == corr_t.shape, 'clean and corrupted token lengths differ'
        (fwd_corr, fwd_clean, bwd), act_diff = make_hooks_and_matrices(model, graph, len(clean), n_pos, scores)
        with torch.inference_mode():
            with model.hooks(fwd_hooks=fwd_corr):
                model(corr_t, attention_mask=mask)
            in_corr = act_diff[:, :, graph.forward_index(graph.nodes['input'])].clone()
            with model.hooks(fwd_hooks=fwd_clean):
                clean_logits = model(clean_t, attention_mask=mask)
            in_clean = in_corr - act_diff[:, :, graph.forward_index(graph.nodes['input'])]
        def interp(k):
            def fn(acts, hook):
                x = in_corr + (k / steps) * (in_clean - in_corr); x.requires_grad = True; return x
            return fn
        for k in range(1, steps + 1):
            with model.hooks(fwd_hooks=[(graph.nodes['input'].out_hook, interp(k))], bwd_hooks=bwd):
                m = metric(model(clean_t, attention_mask=mask), clean_logits, lengths, label)
                m.backward()
        del act_diff; torch.cuda.empty_cache()
    scores /= (n * steps)
    s = scores.cpu().numpy()
    for e in graph.edges.values():
        e.score = float(s[graph.forward_index(e.parent, attn_slice=False),
                          graph.backward_index(e.child, qkv=e.qkv, attn_slice=False)])

def find_circuit(hooked, pairs, name):
    from eap.graph import Graph
    from eap.evaluate import evaluate_graph, evaluate_baseline
    dl = DataLoader(PairDataset(pairs), batch_size=1, collate_fn=collate)
    g = Graph.from_model(hooked)
    eap_ig_scores(hooked, g, dl, partial(answer_logprob, loss=True, mean=True), IG_STEPS)
    assert all(math.isfinite(e.score) for e in g.edges.values()), 'non-finite edge scores'
    n_keep = int(len(g.edges) * EDGE_FRAC)
    g.apply_topn(n_keep, absolute=True)
    g.prune_dead_nodes()
    raw = os.path.join(OUT, 'circuits/raw', f'{name}.json')
    g.to_json(raw)
    # normalized faithfulness: f = (m(circuit) - m(corrupted)) / (m(full model) - m(corrupted))
    met = partial(answer_logprob, loss=False, mean=False)
    full = evaluate_baseline(hooked, dl, met, quiet=True).mean().item()
    corr = evaluate_baseline(hooked, dl, met, run_corrupted=True, quiet=True).mean().item()
    circ = evaluate_graph(hooked, g, dl, met, quiet=True).mean().item()
    info = {'total_edges': len(g.edges), 'kept_edges': n_keep, 'edges_in_circuit': g.count_included_edges(),
            'logp_full': full, 'logp_corrupted': corr, 'logp_circuit': circ,
            'faithfulness': (circ - corr) / (full - corr) if full != corr else float('nan')}
    print(name, json.dumps(info, indent=1))
    return raw, info

def collapse(raw_path):
    from collapse_qkv import collapse_qkv_nodes
    tmp = os.path.join(OUT, 'tmp_collapse', os.path.basename(raw_path)[:-5])
    shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
    shutil.copy(raw_path, tmp)
    with contextlib.redirect_stdout(io.StringIO()):
        collapse_qkv_nodes(tmp, tmp)
    dst = os.path.join(OUT, 'circuits/collapsed', os.path.basename(raw_path))
    shutil.copy(os.path.join(tmp, os.path.basename(raw_path)), dst)
    return dst

def layer_scores(before_json, after_json):
    # CircuitLoRA's rule: |score change| of each edge, summed by the edge's source layer
    from changecircuit_edge_keylayer import load_circuit_json, compute_edge_differences, aggregate_diffs_per_layer
    diffs = compute_edge_differences(load_circuit_json(before_json), load_circuit_json(after_json))
    s = dict(aggregate_diffs_per_layer(diffs, 'model.layers'))
    return {l: float(s.get(l, 0.0)) for l in range(N_LAYERS)}

def possible_edges_per_layer():
    # how many edges can leave each source layer (early layers have far more), for a bias check
    from eap.graph import Graph
    from changecircuit_edge_keylayer import map_edge_to_layer
    g = Graph.from_model({'n_layers': N_LAYERS, 'n_heads': N_HEADS, 'parallel_attn_mlp': False})
    cnt = {l: 0 for l in range(N_LAYERS)}
    for name in g.edges:
        l = map_edge_to_layer(name)
        if l is not None: cnt[l] += 1
    return cnt

def manifest(layers, method, source):
    mods = [f'model.layers.{l}.self_attn.{t}' for l in sorted(layers) for t in TARGETS]
    return {'method': method, 'selection_source': source, 'layers': sorted(layers), 'target_modules': mods,
            'rank': RANK, 'alpha': ALPHA, 'dropout': DROPOUT,
            'expected_trainable_parameters': len(mods) * RANK * (D_MODEL + D_MODEL)}
print('Helpers loaded.')
# ================================================================ steps
# 1. pairs
rows = json.load(open(os.path.expanduser(args.calibration)))
rows = rows if isinstance(rows, list) else next(v for v in rows.values() if isinstance(v, list))
if args.per_category:
    buckets = {}
    for row in rows:
        category = row.get('category') or row.get('type')
        if category in ('bridge', 'comparison'):
            buckets.setdefault(category, []).append(row)
    assert len(buckets.get('bridge', [])) >= args.per_category and len(buckets.get('comparison', [])) >= args.per_category, \
        f'need {args.per_category} examples in both bridge and comparison categories'
    rng = random.Random(423)
    rows = (sorted(rng.sample(buckets['bridge'], args.per_category), key=lambda x: x['id']) +
            sorted(rng.sample(buckets['comparison'], args.per_category), key=lambda x: x['id']))
    print('Balanced calibration categories:', {c: sum((r.get('category') or r.get('type')) == c for r in rows) for c in ('bridge', 'comparison')}, flush=True)
tok = load_tokenizer()
for _label in ('yes', 'no', 'maybe'):
    _ids = tok(_label, add_special_tokens=False)['input_ids']
    if len(_ids) != 1:
        raise ValueError(f'Expected one token for {_label!r}, got {_ids}')
    LABEL_TOKEN_IDS[_label] = _ids[0]
pairs, skipped = build_pairs(rows, tok, mode=CORRUPTION, seed=0, max_tokens=MAX_TOKENS)
json.dump({'corruption': CORRUPTION, 'pairs': pairs, 'skipped': skipped},
          open(os.path.join(OUT, f'pairs_{CORRUPTION}.json'), 'w'), indent=1)
lens = [p['n_tokens'] for p in pairs]
print(f'[1/4] {len(pairs)} pairs ({CORRUPTION}), {len(skipped)} skipped; {min(lens)}-{max(lens)} tokens', flush=True)
for s in skipped: print('   skipped', s)

# 2. circuit before (base model)
if 'circuit_before' not in load_results():
    hf, info = load_hf(with_adapter=False)
    hooked = load_hooked(hf, tok); del hf; free_gpu()
    bad = [p['id'] for p in pairs if hooked.to_tokens(p['clean']).shape != hooked.to_tokens(p['corrupted']).shape]
    assert not bad, f'token lengths differ under the model tokenizer: {bad}'
    raw, info2 = find_circuit(hooked, pairs, 'circuit_before')
    info.update(info2); info['collapsed_path'] = collapse(raw)
    save_result('circuit_before', info)
    del hooked; free_gpu()
print('[2/4] circuit before done', flush=True)

# 3. circuit after (base + Jaden's LoRA, merged)
if 'circuit_after' not in load_results():
    hf, info = load_hf(with_adapter=True)
    print(f"   LoRA update kept after casting to fp16: {100 * info['lora_update_kept_after_cast']:.1f}% ({info['lora_modules']} modules)")
    hooked = load_hooked(hf, tok); del hf; free_gpu()
    raw, info2 = find_circuit(hooked, pairs, 'circuit_after')
    info.update(info2); info['collapsed_path'] = collapse(raw)
    save_result('circuit_after', info)
    del hooked; free_gpu()
print('[3/4] circuit after done', flush=True)

# 4. layers + manifests + plot
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
res = load_results()
scores = layer_scores(res['circuit_before']['collapsed_path'], res['circuit_after']['collapsed_path'])
possible = possible_edges_per_layer()
norm = {l: scores[l] / possible[l] for l in scores}
top_norm = sorted(sorted(norm, key=norm.get, reverse=True)[:TOP_K_LAYERS])
top_raw = sorted(sorted(scores, key=scores.get, reverse=True)[:TOP_K_LAYERS])
top = top_norm if args.selection == 'normalized' else top_raw
save_result('critical_layers', {'layers': top, 'selection': args.selection, 'layer_scores': scores, 'layers_raw': top_raw, 'layers_if_normalized_per_possible_edge': top_norm, 'calibration_n': len(rows)})
m = manifest(top, 'circuitlora', f'EAP-IG before vs after standard LoRA, {args.selection} layer score')
json.dump(m, open(os.path.join(OUT, 'manifests', 'circuitlora.json'), 'w'), indent=2)
for s in RANDOM_SEEDS:
    layers = random.Random(1000 + s).sample(range(N_LAYERS), TOP_K_LAYERS)
    json.dump(manifest(layers, 'random_layers', f'random.Random({1000 + s}).sample(range(32), {TOP_K_LAYERS})'),
              open(os.path.join(OUT, 'manifests', f'random_seed{s}.json'), 'w'), indent=2)
fig, ax = plt.subplots(figsize=(7, 2.4))
ax.bar(range(N_LAYERS), [scores[l] for l in range(N_LAYERS)], color=['#D55E00' if l in top else '#bdbdbd' for l in range(N_LAYERS)])
ax.set_xlabel('layer'); ax.set_ylabel(r'$\Delta_\ell$'); ax.set_title('CircuitLoRA layer scores on RAFT (selected in orange)')
for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'layer_scores.pdf')); fig.savefig(os.path.join(OUT, 'layer_scores.png'), dpi=200)
shutil.rmtree(os.path.join(OUT, 'tmp_collapse'), ignore_errors=True)

b, a = res['circuit_before'], res['circuit_after']
print('[4/4] done\n')
print(f"Pairs: {len(pairs)} ({CORRUPTION})")
print(f"Faithfulness (top 5% of edges): before {b['faithfulness']:.2f}, after {a['faithfulness']:.2f}  (target >= 0.7)")
print(f"Gold-evidence effect on answer log-prob: before {b['logp_full'] - b['logp_corrupted']:.2f}, after {a['logp_full'] - a['logp_corrupted']:.2f}")
print(f"Answer log-prob, base -> LoRA: {b['logp_full']:.3f} -> {a['logp_full']:.3f}")
print('Critical layers:', top, '| raw:', top_raw, '| normalized:', top_norm, f'(overlap {len(set(top_raw) & set(top_norm))}/{TOP_K_LAYERS})')
print('Budget per manifest:', f"{m['expected_trainable_parameters']:,}", '(standard LoRA: 4,194,304)')
print('Outputs in', OUT)
