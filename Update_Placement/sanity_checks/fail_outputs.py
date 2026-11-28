# Check 5: what does base Pythia-1.4B output on addsub300 (no-newline format)? Saves greedy prediction per example.
# Usage: python fail_outputs.py <addsub300_all.csv> <out.csv>; summary analysis in DESIGN_LOG.md facts.
import sys, torch, pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM
csv, out = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained('EleutherAI/pythia-1.4b-deduped'); tok.pad_token = tok.eos_token; tok.padding_side = 'left'
model = AutoModelForCausalLM.from_pretrained('EleutherAI/pythia-1.4b-deduped', dtype=torch.float16).to('mps').eval()
df = pd.read_csv(csv); preds = []
for i in range(0, len(df), 64):
    enc = tok(list(df.clean[i:i+64]), return_tensors='pt', padding=True).to('mps')
    with torch.no_grad():
        preds += [tok.decode([t]) for t in model(**enc).logits[:, -1].argmax(-1).tolist()]
df['pred'] = preds; df.to_csv(out, index=False)
