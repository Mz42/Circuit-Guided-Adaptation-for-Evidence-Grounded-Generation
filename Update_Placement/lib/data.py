"""Arithmetic problems: the 24 categories, the six data sets, corrupted twins, answer-size groups.

Generators follow the CircuitLoRA authors' code (repo Xu0615/FinetuneCircuits, commit
fdaeeaac63d555aa4bfcae1d4d0cf25e30b8c70f): same number ranges, prompt formats and
single-token answer filter (Pythia tokenizer). Instead of sampling at random until a target
count is reached, every category's whole space of valid problems is enumerated once (all spaces
are small), so distinct-problem counts are exact and sets are drawn without replacement.

Label-token convention (checked against the replication notebook
`CircuitLoRA_Replication/circuitlora_replication_Gen_Ai.ipynb`, cell 4, and the authors'
`2_arithmetic_operations_100/find_circuit_100/100_2arithmetic_opeartions_circuit.ipynb`):
the EAP-IG dataset's `label` is the bare integer and is never tokenized: the KL metric ignores it,
and the authors' exact-match check compares `to_string(argmax).strip()` with `str(label)`.
The prompt ends at `=` (or `,`) with no trailing space, so the token the model actually emits
is the space-prefixed number (`" 35"`, Pythia token `Ġ35`); `eval_accuracy(newline=False)`
also strips before comparing. Hence `target = " " + answer`, and the single-token filter is
applied to `" " + answer`. (The authors filtered `str(label)` without the space; for Pythia the
two differ above ~530, e.g. `558` is one token but `" 558"` is two, so their filter let some
two-token answers through.) Exception: Function prompts list values without spaces
(`y=80,85,90,`), so there the continuation and `target` are the bare number (`"95"`).
Numbers inside prompts are filtered (where the authors filter them) in the form they appear in
the text, by the same reasoning.

Problems are always defined with Pythia's vocabulary, also when building Llama-2 sets; the
`tokenizer` argument of `generate`/`build_sets`/`corrupt*` only sets the tokenizer whose token
count a corrupted twin must match.
"""

from __future__ import annotations

import hashlib
import os
import random
import re
from dataclasses import dataclass, field
from functools import lru_cache
from math import gcd

import numpy as np
import pandas as pd

PYTHIA = "EleutherAI/pythia-1.4b-deduped"
COLUMNS = ["id", "task", "category", "prompt", "answer", "target", "group",
           "corrupt_prompt", "corrupt_answer", "cl_corrupt_prompt", "cl_corrupt_answer",
           "split", "success"]

INSTRUCTION = "Calculate the result of the following arithmetic expression and provide only the final answer:"
LCM_INSTRUCTION = "Calculate the least common multiple (LCM) of two numbers."
_MAX_NUM = 40000   # largest number any filter needs (Mul/Div dividend 200*200)


@dataclass(frozen=True)
class Category:
    name: str
    task: str
    params: dict = field(default_factory=dict, hash=False)


def _categories():
    out = []
    for op, carry in [("+", "carry"), ("+", "nocarry"), ("-", "borrow"), ("-", "noborrow")]:
        for lo, hi in [(1, 100), (101, 300), (301, 500)]:
            word = "add" if op == "+" else "sub"
            out.append(Category(f"addsub/{word}/{carry}/{lo}-{hi}", "addsub",
                                dict(op=op, carry=carry in ("carry", "borrow"), lo=lo, hi=hi)))
    for op, word in [("*", "mul"), ("/", "div")]:
        out.append(Category(f"muldiv/{word}/lt100", "muldiv", dict(op=op, lo=0, hi=99)))
        out.append(Category(f"muldiv/{word}/ge100", "muldiv", dict(op=op, lo=100, hi=_MAX_NUM)))
    out.append(Category("sequence", "sequence"))
    out.append(Category("lcm", "lcm"))
    out.append(Category("function/slope1-10", "function", dict(lo=1, hi=10)))
    out.append(Category("function/slope11-20", "function", dict(lo=11, hi=20)))
    for o1, w1 in [("+", "add"), ("-", "sub")]:
        for o2, w2 in [("*", "mul"), ("/", "div")]:
            out.append(Category(f"compositional/{w1}-{w2}", "compositional", dict(op1=o1, op2=o2)))
    return out


CATEGORIES: list[Category] = _categories()
CATEGORY: dict[str, Category] = {c.name: c for c in CATEGORIES}


def _cat(c) -> Category:
    return CATEGORY[c] if isinstance(c, str) else c


# ---------- tokenizer helpers ----------
@lru_cache(maxsize=None)
def _load_tok(name):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name)


def _tok(tokenizer):
    return tokenizer if tokenizer is not None else _load_tok(PYTHIA)


def _ntok(tok, text):
    return len(tok(text, add_special_tokens=False)["input_ids"])


@lru_cache(maxsize=None)
def _single(tok_name, space):
    """Numbers 0.._MAX_NUM that are one token, written with (space=True) or without a leading space."""
    tok = _load_tok(tok_name)
    pre = " " if space else ""
    ids = tok([pre + str(n) for n in range(_MAX_NUM + 1)], add_special_tokens=False)["input_ids"]
    return frozenset(n for n, x in enumerate(ids) if len(x) == 1)


# ---------- problems: p is a tuple of numbers/operators per task ----------
#   addsub/muldiv (a, op, b) | compositional (x, op1, y, op2, z) | sequence (t1, t2, t3, t4)
#   lcm (demo1, demo2, demo_lcm, m, n) | function (a, b)
def _apply(a, op, b):
    return {"+": a + b, "-": a - b, "*": a * b, "/": a // b}[op]


def _answer(task, p):
    if task in ("addsub", "muldiv"):
        return _apply(*p)
    if task == "compositional":
        return _apply(_apply(p[0], p[1], p[2]), p[3], p[4])
    if task == "sequence":
        d = p[1] - p[0]
        if p[2] - p[1] == d and p[3] - p[2] == d:
            return p[3] + d
        return p[3] * (p[1] // p[0])
    if task == "lcm":
        return p[3] * p[4] // gcd(p[3], p[4])
    if task == "function":
        return 4 * p[0] + p[1]
    raise ValueError(task)


def _prompt(task, p):
    if task in ("addsub", "muldiv"):
        return f"{INSTRUCTION} {p[0]} {p[1]} {p[2]} ="
    if task == "compositional":
        return f"{INSTRUCTION} ({p[0]} {p[1]} {p[2]}) {p[3]} {p[4]} ="
    if task == "sequence":
        return "Derive the following sequence: " + ", ".join(map(str, p)) + ","
    if task == "lcm":
        return f"{LCM_INSTRUCTION} LCM({p[0]}, {p[1]}) = {p[2]}, LCM({p[3]}, {p[4]}) ="
    if task == "function":
        a, b = p
        return f"There is a function y={a}x+{b}. Given x=1,2,3,4, y={a + b},{2 * a + b},{3 * a + b},"
    raise ValueError(task)


def _parse(task, prompt):
    nums = [int(x) for x in re.findall(r"\d+", prompt.split(":", 1)[-1] if task != "lcm" else prompt)]
    ops = re.findall(r" ([-+*/]) ", prompt)
    if task in ("addsub", "muldiv"):
        return (nums[-2], ops[-1], nums[-1])
    if task == "compositional":
        return (nums[0], ops[0], nums[1], ops[1], nums[2])
    if task == "function":
        return (nums[0], nums[1])
    return tuple(nums)   # sequence: 4 terms; lcm: demo1, demo2, demo_lcm, m, n


def _target(task, answer):
    return str(answer) if task == "function" else f" {answer}"


# ---------- spaces (every valid clean problem of a category) ----------
def _carry(a, op, b):
    """Any carry (addition) / borrow (subtraction) in column arithmetic."""
    for k in (10, 100, 1000):
        if (op == "+" and a % k + b % k >= k) or (op == "-" and a % k < b % k):
            return True
    return False


# Adapted from FinetuneCircuits@fdaeeaac 2_arithmetic_operations_100/2_arithmetic_operations_100_data/create_math_data.py
# (a, b drawn from 1..max and swapped so a >= b; max raised to 500 for the paper's subtasks)
def _space_addsub(c, S, N):
    q = c.params
    return [(a, q["op"], b) for a in range(q["lo"], q["hi"] + 1) for b in range(1, a + 1)
            if _apply(a, q["op"], b) in S and _carry(a, q["op"], b) == q["carry"]]


# Adapted from FinetuneCircuits@fdaeeaac 2_arithmetic_operations_100/2_arithmetic_operations_100_data/create_math_mul_div.py
# (mul: a in 2..200, b in 2..180; div: b in 2..200, a = b*x with x in 2..200; dividend a single-token)
def _space_muldiv(c, S, N):
    q = c.params
    if q["op"] == "*":
        ps = [(a, "*", b) for a in range(2, 201) for b in range(2, 181)]
    else:
        ps = [(b * x, "/", b) for b in range(2, 201) for x in range(2, 201)]
    return [p for p in ps if p[0] in S and _answer("muldiv", p) in S and q["lo"] <= _answer("muldiv", p) <= q["hi"]]


# Adapted from FinetuneCircuits@fdaeeaac 2_arithmetic_operations_100/2_arithmetic_operations_100_data/create_sequence_data.py
# (arithmetic: start 1..500, step 1..100; geometric: start 1..10, ratio 2..10; all 5 terms single-token)
def _space_sequence(c, S, N):
    seqs = [[s + i * d for i in range(5)] for s in range(1, 501) for d in range(1, 101)]
    seqs += [[s * r ** i for i in range(5)] for s in range(1, 11) for r in range(2, 11)]
    return sorted({tuple(t[:4]) for t in seqs if all(x in S for x in t)})


# Adapted from FinetuneCircuits@fdaeeaac 2_arithmetic_operations_100/2_arithmetic_operations_100_data/create_lcm_data.py
# Union of the three generators (multiple: base 1..50 x 2..10; coprime: 1..100; common factor:
# base 2..50 times distinct factors 2..10), deduplicated on the unordered final pair as the authors
# do. The one-shot demo pair and the displayed order (the authors' CSV shows both orders) are
# drawn from an rng seeded by the pair, so each pair maps to exactly one prompt.
def _lcm_pairs(S):
    pairs = {tuple(sorted((b, b * m))) for b in range(1, 51) for m in range(2, 11)}
    pairs |= {(x, y) for x in range(1, 101) for y in range(x, 101) if gcd(x, y) == 1}
    pairs |= {tuple(sorted((b * f, b * g))) for b in range(2, 51) for f in range(2, 11) for g in range(2, 11) if f != g}
    return sorted(p for p in pairs if p[0] * p[1] // gcd(*p) in S)


def _space_lcm(c, S, N):
    pairs = _lcm_pairs(S)
    out = []
    for m, n in pairs:
        rng = random.Random(f"lcm|{m}|{n}")
        d1, d2 = rng.choice([q for q in pairs if q != (m, n)])
        if rng.random() < 0.5:
            m, n = n, m
        out.append((d1, d2, d1 * d2 // gcd(d1, d2), m, n))
    return out


# Adapted from FinetuneCircuits@fdaeeaac 2_arithmetic_operations_100/2_arithmetic_operations_100_data/create_function_data.py
# (a in 1..20, b in 1..500; y1..y4 single-token as written, i.e. without a leading space)
def _space_function(c, S, N):
    q = c.params
    return [(a, b) for a in range(q["lo"], q["hi"] + 1) for b in range(1, 501)
            if all(a * x + b in N for x in range(1, 5))]


# Adapted from FinetuneCircuits@fdaeeaac add_sub_mul_div/4_arithmetic_data/steps/combine_data.py
# (x in 2..100, y in 1..100, swapped for '-' so x >= y; '*': z in 2..100; '/': z a divisor >= 2 of
# the bracket value). Kept only where the authors' corruption can give a different answer:
# '/' needs a second divisor (their corrupt_expression returns None otherwise); '*' with a zero
# bracket (x == y) is dropped because every z gives 0.
def _space_compositional(c, S, N):
    o1, o2 = c.params["op1"], c.params["op2"]
    if o1 == "+":
        xy = [(x, y) for x in range(2, 101) for y in range(1, 101)]
    else:
        xy = [(x, y) for x in range(2, 101) for y in range(1, x + 1)]
    out = []
    for x, y in xy:
        v = _apply(x, o1, y)
        if o2 == "*":
            out += [(x, o1, y, "*", z) for z in range(2, 101) if v != 0 and v * z in S]
        else:
            divs = [z for z in range(2, v + 1) if v % z == 0]
            if len(divs) >= 2:
                out += [(x, o1, y, "/", z) for z in divs if v // z in S]
    return out


_SPACES = {"addsub": _space_addsub, "muldiv": _space_muldiv, "sequence": _space_sequence,
           "lcm": _space_lcm, "function": _space_function, "compositional": _space_compositional}


@lru_cache(maxsize=None)
def _pool(name, tok_name=PYTHIA):
    c = CATEGORY[name]
    return _SPACES[c.task](c, _single(tok_name, True), _single(tok_name, False))


@lru_cache(maxsize=None)
def median_answer(category) -> float:
    """Median answer over the category's full pool; group = 'small' if answer <= median else 'large'."""
    c = _cat(category)
    return float(np.median([_answer(c.task, p) for p in _pool(c.name)]))


def enumerate_space(category, tokenizer=None) -> int:
    """Exact number of distinct valid problems (single-token filter with `tokenizer`, default Pythia).

    A few of these can still be dropped by `generate` when no equal-length corruption exists.
    """
    return len(_pool(_cat(category).name, _tok(tokenizer).name_or_path))


# ---------- corruption ----------
def _pick(task, prompt, answer, cands, tok, rng, answer_fn=None, ok=lambda a: True):
    """First candidate (in random order) with a different answer and the same token count."""
    answer_fn = answer_fn or (lambda p: _answer(task, p))
    n = _ntok(tok, prompt)
    cands = list(cands)
    rng.shuffle(cands)
    for p in cands:
        a = answer_fn(p)
        if a != answer and ok(a):
            cp = _prompt(task, p)
            if _ntok(tok, cp) == n:
                return cp, str(a)
    return None


def _row(row):
    return row["task"], row["prompt"], int(row["answer"]), random.Random(row["id"])


def _seq_corrupt_answer(p):
    return 2 * p[3] - p[2]   # continue the last step of the corrupted sequence


def corrupt(row, tokenizer=None):
    """ContrastLoRA twin: one input number changed, same token count, different answer.

    Add/Sub, Mul/Div, LCM, Compositional: one operand changed (integer division and a >= b kept).
    Sequence, Function: the authors' rule (same as `corrupt_circuitlora`).
    Returns (corrupt_prompt, corrupt_answer) or None if impossible.
    """
    task, prompt, ans, rng = _row(row)
    if task in ("sequence", "function"):
        return corrupt_circuitlora(row, tokenizer)
    tok, p = _tok(tokenizer), _parse(task, prompt)
    if task == "addsub":
        a, op, b = p
        cands = [(x, op, b) for x in range(b, 501) if x != a] + [(a, op, x) for x in range(1, a + 1) if x != b]
    elif task == "muldiv":
        a, op, b = p
        if op == "*":
            cands = [(x, op, b) for x in range(2, 201) if x != a] + [(a, op, x) for x in range(2, 181) if x != b]
        else:
            cands = [(b * x, op, b) for x in range(2, 201) if b * x != a]
            cands += [(a, op, x) for x in range(2, 201) if x != b and a % x == 0 and 2 <= a // x <= 200]
    elif task == "lcm":
        d1, d2, dl, m, n = p
        cands = [(d1, d2, dl, x, n) for x in range(1, 501) if x not in (m, n)]
        cands += [(d1, d2, dl, m, x) for x in range(1, 501) if x not in (m, n)]
    else:   # compositional
        x, o1, y, o2, z = p
        cands = [(v, o1, y, o2, z) for v in range(1, 101) if v != x]
        cands += [(x, o1, v, o2, z) for v in range(1, 101) if v != y]
        cands += [(x, o1, y, o2, v) for v in range(2, 101 if o2 == "*" else 201) if v != z]
        cands = [q for q in cands if _apply(q[0], o1, q[2]) >= 0 and
                 (o2 == "*" or (_apply(q[0], o1, q[2]) > 0 and _apply(q[0], o1, q[2]) % q[4] == 0))]
    return _pick(task, prompt, ans, cands, tok, rng)


def corrupt_circuitlora(row, tokenizer=None):
    """CircuitLoRA twin: the authors' corruption per task, plus an equal-token-count check.

    Add/Sub: flip + and - (create_math_data.py). Mul/Div: new first number, a multiple of the
    divisor for '/' (create_math_mul_div.py). Sequence: one of the last two terms + 1..100
    (create_sequence_data.py). LCM: a different final pair from the same generators
    (create_lcm_data.py). Function: a different constant b, values recomputed
    (create_function_data.py). Compositional: a different outer number z (combine_data.py).
    Returns (cl_corrupt_prompt, cl_corrupt_answer) or None if impossible.

    Our addition (for Llama, whose digit-level tokens make the authors' replacement often change
    the token count): if no value allowed by the authors' rule keeps the token count, the same
    number is resampled from its full generator range under the same validity constraints. For
    Pythia the authors' rule always fits, so the fallback is never used there.
    """
    task, prompt, ans, rng = _row(row)
    tok, p = _tok(tokenizer), _parse(task, prompt)
    S, N = _single(PYTHIA, True), _single(PYTHIA, False)
    if task == "addsub":
        a, op, b = p
        return _pick(task, prompt, ans, [(a, "-" if op == "+" else "+", b)], tok, rng)
    if task == "muldiv":
        a, op, b = p
        # Fallback (ours): num1 over its clean range, without the authors' Pythia single-token
        # checks on num1 and the corrupted label (Llama splits every number into digits anyway).
        if op == "*":
            cands = [(x, op, b) for x in range(2, 100) if x != a]
            wider = [(x, op, b) for x in range(2, 201) if x != a]
        else:
            cands = [(x, op, b) for x in range(b, 200, b) if x != a and x in S]
            wider = [(b * x, op, b) for x in range(1, 201) if b * x != a]
            if not cands:
                cands = [(b * x, op, b) for x in range(2, 201) if b * x != a and b * x in S]
        return (_pick(task, prompt, ans, cands, tok, rng, ok=lambda v: v in S)
                or _pick(task, prompt, ans, wider, tok, rng))
    if task == "sequence":
        cands = []
        for i in (2, 3):
            for d in range(1, 101):
                v = p[i] + d
                if v in S and v not in p:
                    cands.append(p[:i] + (v,) + p[i + 1:])
        return _pick(task, prompt, ans, cands, tok, rng, answer_fn=_seq_corrupt_answer)
    if task == "lcm":
        d1, d2, dl = p[:3]
        cands = [(d1, d2, dl, m, n) for m, n in _lcm_pairs(S)]
        return _pick(task, prompt, ans, cands, tok, rng)
    if task == "function":
        a, b = p
        cands = [(a, x) for x in range(1, 501) if x != b and all(a * k + x in N for k in range(1, 5))]
        return _pick(task, prompt, ans, cands, tok, rng)
    x, o1, y, o2, z = p   # compositional
    v = _apply(x, o1, y)
    zs = range(2, 101) if o2 == "*" else [d for d in range(2, v + 1) if v % d == 0]
    return _pick(task, prompt, ans, [(x, o1, y, o2, d) for d in zs if d != z], tok, rng)


# ---------- generation and sets ----------
def _id(category, prompt):
    return hashlib.sha1(f"{category}|{prompt}".encode()).hexdigest()[:12]


def generate(category, n, rng, exclude_ids=frozenset(), tokenizer=None) -> pd.DataFrame:
    """`n` distinct problems of `category`, sampled without replacement (order from `rng`).

    Skips ids in `exclude_ids` and problems without an equal-length twin under `tokenizer`.
    Columns: COLUMNS without `split` and `success`.
    """
    c, tok = _cat(category), _tok(tokenizer)
    pool, med = _pool(c.name), median_answer(c.name)
    order = list(range(len(pool)))
    rng.shuffle(order)
    rows = []
    for i in order:
        if len(rows) == n:
            break
        prompt = _prompt(c.task, pool[i])
        ans = _answer(c.task, pool[i])
        row = dict(id=_id(c.name, prompt), task=c.task, category=c.name, prompt=prompt, answer=str(ans),
                   target=_target(c.task, ans), group="small" if ans <= med else "large")
        if row["id"] in exclude_ids:
            continue
        cc, cl = corrupt(row, tok), corrupt_circuitlora(row, tok)
        if cc is None or cl is None:
            continue
        row.update(corrupt_prompt=cc[0], corrupt_answer=cc[1], cl_corrupt_prompt=cl[0], cl_corrupt_answer=cl[1])
        rows.append(row)
    if len(rows) < n:
        raise ValueError(f"{c.name}: only {len(rows)} of {n} problems available")
    return pd.DataFrame(rows, columns=COLUMNS[:-2])


def _shares(total, categories):
    k, r = divmod(total, len(categories))
    return {c.name: k + (i < r) for i, c in enumerate(categories)}


def build_sets(categories, sizes, seed, tokenizer=None, exclude_ids=frozenset()) -> dict[str, pd.DataFrame]:
    """Disjoint sets, deterministic in `seed`.

    sizes: {split: total (split equally over categories, remainder to the first ones)
                   or {category_name: n}}. Splits are filled in the order given.
    """
    cats = [_cat(c) for c in categories]
    rngs = {c.name: random.Random(f"{seed}|{c.name}") for c in cats}
    excl = set(exclude_ids)
    out = {}
    for split, size in sizes.items():
        per = size if isinstance(size, dict) else _shares(size, cats)
        dfs = []
        for c in cats:
            if per.get(c.name, 0):
                df = generate(c, per[c.name], rngs[c.name], excl, tokenizer)
                excl |= set(df.id)
                dfs.append(df)
        out[split] = pd.concat(dfs, ignore_index=True).assign(split=split, success=np.nan)
    return out


def top_up(df_calibration, category, n, seed, exclude_ids=frozenset(), tokenizer=None) -> pd.DataFrame:
    """`df_calibration` plus `n` fresh problems of `category` (not in it or in `exclude_ids`)."""
    c = _cat(category)
    rng = random.Random(f"{seed}|top_up|{c.name}|{len(df_calibration)}")
    new = generate(c, n, rng, set(exclude_ids) | set(df_calibration.id), tokenizer)
    new = new.assign(split="calibration", success=np.nan)
    return pd.concat([df_calibration, new], ignore_index=True)


def save_sets(sets, dir):
    os.makedirs(dir, exist_ok=True)
    for split, df in sets.items():
        df.to_csv(os.path.join(dir, f"{split}.csv"), index=False)


def load_set(dir, split) -> pd.DataFrame:
    dtype = {c: str for c in COLUMNS if c != "success"}
    return pd.read_csv(os.path.join(dir, f"{split}.csv"), dtype=dtype)


# ---------- merged categories ("cells", ROADMAP step 1.1) ----------
# A cell is one category or a merge of sibling categories: {cell name: [category names]}. Rows keep
# their ids; `category` becomes the cell name and `group` is re-split at the merged pool's median.
# (Moved here from the notebooks' CELL_HELPERS, unchanged in behaviour.)

@lru_cache(maxsize=None)
def _merged_median(members: tuple) -> float:
    return float(np.median([_answer(CATEGORY[m].task, p) for m in members for p in _pool(m)]))


def merged_median(members) -> float:
    """Median answer over the union of the members' full pools."""
    return _merged_median(tuple(members))


def relabel_cells(df: pd.DataFrame, cells: dict) -> pd.DataFrame:
    """Copy of `df` with member categories renamed to their cell; `group` of merged cells (> 1 member)
    re-split at `merged_median` ('small' if answer <= median). Other rows are unchanged."""
    to_cell = {m: c for c, ms in cells.items() for m in ms}
    df = df.copy()
    df["category"] = df["category"].map(lambda c: to_cell.get(c, c))
    for c, ms in cells.items():
        if len(ms) > 1:
            rows = df["category"] == c
            df.loc[rows, "group"] = np.where(df.loc[rows, "answer"].astype(int) <= merged_median(ms), "small", "large")
    return df


def member_sizes(members, n) -> dict:
    """Split `n` problems over `members` in proportion to their spaces (largest remainders get the rest),
    i.e. uniform over the merged pool."""
    members = list(members)
    sp = np.array([enumerate_space(m) for m in members], float)
    raw = n * sp / sp.sum()
    k = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - k))[: n - k.sum()]:
        k[i] += 1
    return dict(zip(members, k.tolist()))


def build_cell_sets(cells: dict, sizes, seed, tokenizer=None, exclude_ids=frozenset()) -> dict[str, pd.DataFrame]:
    """`build_sets` over the cells' members, relabelled to cells.
    sizes: {split: total (split equally over cells, remainder to the first ones) or {cell: n}};
    a cell's n is split over its members by `member_sizes`."""
    per = {}
    for split, size in sizes.items():
        if isinstance(size, dict):
            cs = size
        else:
            k, r = divmod(size, len(cells))
            cs = {c: k + (i < r) for i, c in enumerate(cells)}
        per[split] = {m: x for c, n in cs.items() for m, x in member_sizes(cells[c], n).items()}
    members = [m for ms in cells.values() for m in ms]
    sets = build_sets(members, per, seed, tokenizer=tokenizer, exclude_ids=set(exclude_ids))
    return {s: relabel_cells(df, cells) for s, df in sets.items()}


def top_up_cell(df_cal: pd.DataFrame, cell_name: str, members, n, seed, exclude_ids=frozenset(),
                tokenizer=None) -> pd.DataFrame:
    """`df_cal` plus up to `n` fresh problems of cell `cell_name` (members' shares by `member_sizes`, one
    `top_up` per member in order), relabelled to the cell. A member whose space is exhausted is skipped
    with a printed message; the caller sees it as fewer than `n` new rows."""
    members = list(members)
    for m, k in member_sizes(members, n).items():
        if k:
            try:
                df_cal = top_up(df_cal, m, k, seed, exclude_ids, tokenizer)
            except ValueError as e:
                print("space exhausted:", e)
    return relabel_cells(df_cal, {cell_name: members})


# ---------- RAFT / HotpotQA prompts (NB6) ----------
# Adapted from Martin's RAFT/circuit_analysis/raft_circuitlora_eap.ipynb, cell 4 (commit 6f5cae2):
# `split_prompt`, `join_prompt`, `to_attr_prompt`, `_swap_gold_docs` and `build_pairs(mode="gold_docs")`.
# Changes: token counts without special tokens (the check in `attribution._target_ids`); no gold document
# found -> None (the original returned the clean prompt); distractor documents are tokenized once and their
# token lists concatenated, instead of tokenizing the joined text once per question (speed on large sets).

_HEAD_RE = re.compile(r'^Document (\d+) \((.*)\): ', re.S)


def split_prompt(prompt):
    """"<instruction>\n\nDocument 1 (T): text\n\n...\n\nQuestion: Q\n<ending>" -> (head, docs, question, ending)."""
    head, rest = prompt.split('\n\nDocument 1 (', 1)
    body, tail = ('Document 1 (' + rest).rsplit('\n\nQuestion: ', 1)
    blocks = body.split('\n\nDocument ')
    blocks = [blocks[0]] + ['Document ' + b for b in blocks[1:]]
    docs = []
    for b in blocks:
        m = _HEAD_RE.match(b)
        assert m, b[:80]
        docs.append({'title': m.group(2), 'text': b[m.end():]})
    question, ending = tail.split('\n', 1)
    return head, docs, question, ending


def join_prompt(head, docs, question, ending):
    body = '\n\n'.join(f"Document {i} ({d['title']}): {d['text']}" for i, d in enumerate(docs, 1))
    return f"{head}\n\n{body}\n\nQuestion: {question}\n{ending}"


def to_attr_prompt(head, docs, question):
    """Attribution prompt: no evidence, ends at "Final answer:", so the next tokens are the answer."""
    return join_prompt(head, docs, question, 'Final answer:')


def _ntok(tok, text):
    return len(tok(text, add_special_tokens=False)['input_ids'])


def _contains(text, answer):
    return answer.strip().lower() in text.lower()


def _swap_gold_docs(tok, head, docs, q, gold, answer, src_ids, rng, target_len, tries=40):
    # Replace each gold document's text with a window of distractor tokens of the same length.
    # Retry with new windows until the whole prompt has exactly the clean prompt's token count.
    def window(n):
        for _ in range(50):
            start = rng.randrange(0, max(1, len(src_ids) - n - 1))
            cand = tok.decode(src_ids[start:start + n]).strip().replace('\n', ' ')
            if _ntok(tok, cand) == n and not _contains(cand, answer):
                return cand
        return None
    gold_idx = [i for i, d in enumerate(docs) if d['title'] in gold]
    if len(gold_idx) < len(gold):   # a gold title not found (e.g. a Unicode mismatch): don't half-corrupt
        return None
    for _ in range(tries):
        new_docs = [dict(d) for d in docs]
        lens = {i: _ntok(tok, docs[i]['text']) for i in gold_idx}
        for i in gold_idx:
            new_docs[i]['text'] = window(lens[i]) or new_docs[i]['text']
        # boundary effects can shift the total by a token or two: resize the last gold document to fix it
        for _ in range(6):
            diff = _ntok(tok, to_attr_prompt(head, new_docs, q)) - target_len
            if diff == 0:
                break
            j = gold_idx[-1]
            lens[j] -= diff
            cand = window(lens[j]) if lens[j] > 0 else None
            if cand is None:
                break
            new_docs[j]['text'] = cand
        corrupted = to_attr_prompt(head, new_docs, q)
        if _ntok(tok, corrupted) == target_len and all(new_docs[i]['text'] != docs[i]['text'] for i in gold_idx):
            return corrupted
    return None


def gold_docs_corruptions(tok, prompts, answers, gold_titles, seed=0) -> list:
    """Martin's "gold_docs" rule for attribution prompts (`to_attr_prompt` form): each gold document's text is
    replaced by distractor text of the same token length (titles kept), taken from OTHER questions' non-gold
    documents that don't contain this answer. The answer stays the same. Returns one corrupted prompt (same
    token count as the clean one) or None per question."""
    rng = random.Random(seed)
    parsed = [split_prompt(p) for p in prompts]
    dis = []   # per question: (lower-cased text, token ids) of its non-gold documents
    for (_, docs, _, _), gold in zip(parsed, gold_titles):
        texts = [d['text'].replace('\n', ' ') for d in docs if d['title'] not in gold]
        dis.append([(t.lower(), tok(t, add_special_tokens=False)['input_ids']) for t in texts])
    out = []
    for i, ((head, docs, q, _), ans, gold) in enumerate(zip(parsed, answers, gold_titles)):
        a = ans.strip().lower()
        src = [x for j, ds in enumerate(dis) if j != i for t, ids in ds if a not in t for x in ids]
        out.append(_swap_gold_docs(tok, head, docs, q, set(gold), ans, src, rng, _ntok(tok, to_attr_prompt(head, docs, q))))
    return out
