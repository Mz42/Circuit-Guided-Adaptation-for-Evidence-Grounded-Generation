import os
import sys

# Make `import lib` work when running `python -m pytest Update_Placement/tests` from the repo root.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Tiny public models used in tests (no GPU, no HF token):
TINY_NEOX = "EleutherAI/pythia-14m"                     # GPT-NeoX architecture, like Pythia-1.4B
PYTHIA = "EleutherAI/pythia-1.4b-deduped"               # tokenizer/config only (cached locally)
LLAMA_TOKENIZER = "hf-internal-testing/llama-tokenizer"  # same tokenizer as Llama-2, ungated
LLAMA2 = "meta-llama/Llama-2-7b-hf"                      # dims from the fallback table in lib/models.py
