# Check 3/4: base Pythia-1.4B-deduped per-example eval on addsub300, in both prompt formats.
#   nl   = '<prompt>\n' -> '154'   (fine-tuning format used in the replication)
#   nonl = '<prompt>'    -> ' 154'  (EAP-IG format; note the leading space)
# Usage: python base_eval.py <addsub300_all.csv> <out.csv>   (runs on Apple MPS; change 'mps' to 'cuda' on Colab)
import sys, torch, numpy as np, pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
csv, out = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained('EleutherAI/pythia-1.4b-deduped'); tok.pad_token = tok.eos_token; tok.padding_side = 'left'
model = AutoModelForCausalLM.from_pretrained('EleutherAI/pythia-1.4b-deduped', dtype=torch.float16).to('mps').eval()
df = pd.read_csv(csv)
p = df.clean.str.extract(r'(\d+) ([+-]) (\d+) =$'); df['a'] = p[0].astype(int); df['op'] = p[1]; df['b'] = p[2].astype(int)
df['alt'] = [a - b if o == '+' else a + b for a, o, b in zip(df.a, df.op, df.b)]  # answer to corrupted prompt
tid = lambda n, sp='': (lambda t: t[0] if len(t) == 1 else -1)(tok.encode(sp + str(n)))
for fmt, suf, sp in [('nl', '\n', ''), ('nonl', '', ' ')]:
    df['lab_id'] = df.label.map(lambda n: tid(n, sp)); df['alt_id'] = df.alt.map(lambda n: tid(n, sp))
    print(fmt, 'single-token label frac', (df.lab_id >= 0).mean(), flush=True)
    rows = []
    for i in range(0, len(df), 64):
        bt = df.iloc[i:i+64]
        enc = tok([c + suf for c in bt.clean], return_tensors='pt', padding=True).to('mps')
        with torch.no_grad():
            lg = model(**enc).logits[:, -1].float()
        lp = lg.log_softmax(-1)
        lab = torch.tensor(bt.lab_id.clip(lower=0).values, device='mps'); alt = torch.tensor(bt.alt_id.clip(lower=0).values, device='mps')
        pred = lg.argmax(-1)
        ar = torch.arange(len(bt), device='mps')
        # correctness = decoded argmax matches label string (same as replication eval)
        corr = [tok.decode([q]).strip() == str(l) for q, l in zip(pred.tolist(), bt.label)]
        rank = (lg > lg[ar, lab][:, None]).sum(-1)
        rows += list(zip(corr, lp[ar, lab].tolist(), rank.tolist(), (lg[ar, lab] - lg[ar, alt]).tolist()))
    df[[f'{fmt}_correct', f'{fmt}_logp', f'{fmt}_rank', f'{fmt}_ld']] = pd.DataFrame(rows, index=df.index)
    df.loc[df.alt_id < 0, f'{fmt}_ld'] = float('nan'); df.loc[df.lab_id < 0, [f'{fmt}_logp', f'{fmt}_rank', f'{fmt}_ld']] = float('nan')
    print(fmt, 'acc', df[f'{fmt}_correct'].mean(), flush=True)
df.to_csv(out, index=False)

# Summary by difficulty stratum (op x units carry/borrow x answer size), no-newline format.
df['carry'] = np.where(df.op == '+', (df.a % 10 + df.b % 10) >= 10, (df.a % 10) < (df.b % 10))
df['ans_bin'] = pd.cut(df.label, [-1, 9, 99, 199, 600], labels=['1d', '2d', '100-199', '200+'])
print('frac nonl_ld > 0 (prefers correct over operator-flipped answer):', round((df.nonl_ld > 0).mean(), 3))
print(df.groupby('nonl_correct')[['nonl_ld', 'nonl_logp', 'nonl_rank']].median().round(2))
print(df.groupby(['op', 'carry', 'ans_bin'], observed=True).agg(
    acc=('nonl_correct', 'mean'), n_succ=('nonl_correct', 'sum'), n=('nonl_correct', 'size'),
    med_ld=('nonl_ld', 'median')).round(2).to_string())
