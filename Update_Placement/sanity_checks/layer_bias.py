# Checks 1/2: (1) placement sensitivity in the replication; (2) structural bias of CircuitLoRA's
# source-layer sum, and whether frozen-model attribution alone already reproduces its layer choice.
# Usage: python layer_bias.py   (run from repo root; no GPU needed)
import json, re, collections, statistics as st
R = 'CircuitLoRA_Replication/addsub300/'
res = json.load(open(R + 'results.json'))
for m in ['lora_r16', 'random_8_32', 'circuit_8_32']:
    accs = [v['acc'] for k, v in res.items() if k.startswith(m + '_seed')]
    print(f'{m:14s} {st.mean(accs):.2f} ± {st.stdev(accs):.2f}  {accs}')

before = json.load(open(R + 'circuits/raw/circuit_before.json'))['edges']
after = json.load(open(R + 'circuits/raw/circuit_after.json'))['edges']
layer = lambda n: int(re.match(r'[am](\d+)', n).group(1)) if n != 'input' else -1   # -1 = embeddings
src = lambda e: layer(e.split('->')[0])
n_possible = collections.Counter(src(e) for e in before)
print('possible outgoing edges by source layer:', dict(sorted(n_possible.items())))
in_g = lambda E, e: E.get(e, {}).get('in_graph', False)
frac_neg = sum(v['score'] < 0 for v in before.values() if v['in_graph']) / sum(v['in_graph'] for v in before.values())
print(f'fraction of top-5% (by |score|) edges with negative score: {frac_neg:.3f}')

def top5(scores, normalize):
    key = (lambda l: scores[l] / n_possible[l]) if normalize else scores.get
    return sorted(sorted((l for l in scores if l >= 0), key=key, reverse=True)[:5])

circ = collections.Counter()   # CircuitLoRA layer score (authors' rule)
for e in set(before) | set(after):
    ib, ia = in_g(before, e), in_g(after, e)
    if ib and ia: circ[src(e)] += abs(after[e]['score'] - before[e]['score'])
    elif ib or ia: circ[src(e)] += abs((after if ia else before)[e]['score'])
frozen = collections.Counter()  # base model only, no fine-tuning
for e, v in before.items(): frozen[src(e)] += abs(v['score'])
print('CircuitLoRA rule      top-5 layers: sum', top5(circ, False), '| per-possible-edge', top5(circ, True))
print('frozen |score| only   top-5 layers: sum', top5(frozen, False), '| per-possible-edge', top5(frozen, True))

# Fix: give half of each edge to its source layer and half to its destination layer.
# Edges touching each transformer layer then become exactly equal, so no layer is favored by position.
dst = lambda e: (lambda n: 24 if n == 'logits' else layer(n.split('<')[0]))(e.split('->')[1])  # 24 = logits
touch = collections.Counter()
for e in before: touch[src(e)] += .5; touch[dst(e)] += .5
print('edges touching each layer (half src + half dst):', {l: touch[l] for l in sorted(touch)})
half = collections.Counter()
for e, v in before.items(): half[src(e)] += abs(v['score']) / 2; half[dst(e)] += abs(v['score']) / 2
print('frozen |score|, half src + half dst  top-5 layers:', top5({l: s for l, s in half.items() if l < 24}, False))
