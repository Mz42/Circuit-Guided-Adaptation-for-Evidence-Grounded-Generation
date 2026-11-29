import random
from math import gcd

import numpy as np
import pandas as pd
import pytest
from transformers import AutoTokenizer

from conftest import LLAMA_TOKENIZER, PYTHIA
from lib import data


@pytest.fixture(scope="module")
def pythia():
    return AutoTokenizer.from_pretrained(PYTHIA)


@pytest.fixture(scope="module")
def llama():
    return AutoTokenizer.from_pretrained(LLAMA_TOKENIZER)


def ntok(tok, s):
    return len(tok(s, add_special_tokens=False)["input_ids"])


def one_tok(tok, s):
    return ntok(tok, s) == 1


def test_24_categories():
    names = [c.name for c in data.CATEGORIES]
    assert len(names) == 24 == len(set(names))
    tasks = pd.Series([c.task for c in data.CATEGORIES]).value_counts().to_dict()
    assert tasks == {"addsub": 12, "muldiv": 4, "sequence": 1, "lcm": 1, "function": 2, "compositional": 4}


def test_enumerate_space_brute_force(pythia):
    # function/slope1-10: y = a x + b, a in 1..10, b in 1..500, y1..y4 single tokens as written (no space)
    want = sum(all(one_tok(pythia, str(a * x + b)) for x in range(1, 5))
               for a in range(1, 11) for b in range(1, 501))
    assert data.enumerate_space(data.CATEGORY["function/slope1-10"], pythia) == want

    # addsub/add/carry/1-100: column-by-column carry, answer " a+b" single token
    def has_carry(a, b):
        da, db = str(a)[::-1], str(b)[::-1]
        c = 0
        for i in range(max(len(da), len(db))):
            s = int(da[i] if i < len(da) else 0) + int(db[i] if i < len(db) else 0) + c
            c = s // 10
            if c:
                return True
        return False
    want = sum(has_carry(a, b) and one_tok(pythia, f" {a + b}")
               for a in range(1, 101) for b in range(1, a + 1))
    assert data.enumerate_space(data.CATEGORY["addsub/add/carry/1-100"], pythia) == want


def test_geometric_sequences_at_most_90():
    geo = [p for p in data._pool("sequence") if p[1] - p[0] != p[2] - p[1]]
    assert 0 < len(geo) <= 90


def test_lcm_pool_matches_answers():
    for p in data._pool("lcm")[:200]:
        m, n = p[3], p[4]
        assert data._answer("lcm", p) == m * n // gcd(m, n)


@pytest.fixture(scope="module")
def sample(pythia):
    rng = random.Random(0)
    return pd.concat([data.generate(c, 15, rng, tokenizer=pythia) for c in data.CATEGORIES], ignore_index=True)


def test_answers_single_token_and_boundary(sample, pythia):
    for r in sample.itertuples():
        assert one_tok(pythia, r.target), r
        assert r.target.strip() == r.answer
        # target tokenizes the same on its own as appended to the prompt
        assert ntok(pythia, r.prompt + r.target) == ntok(pythia, r.prompt) + 1, r
        assert not r.prompt.endswith((" ", "\n"))


def test_columns_and_ids(sample):
    assert list(sample.columns) == data.COLUMNS[:-2]
    assert sample.id.is_unique
    assert set(sample.category) == {c.name for c in data.CATEGORIES}


@pytest.mark.parametrize("which", ["pythia", "llama"])
def test_corruptions_equal_length_different_answer(which, request):
    tok = request.getfixturevalue(which)
    rng = random.Random(1)
    for c in data.CATEGORIES:
        df = data.generate(c, 10, rng, tokenizer=tok)
        for r in df.itertuples():
            for p, a in [(r.corrupt_prompt, r.corrupt_answer), (r.cl_corrupt_prompt, r.cl_corrupt_answer)]:
                assert ntok(tok, p) == ntok(tok, r.prompt), (c.name, r.prompt, p)
                assert a != r.answer, (c.name, r.prompt, p)
                assert p != r.prompt


# With digit-level tokens, '/' compositional problems often have no other divisor of the bracket
# value with the same digit count (e.g. (63 + 96) / 159), so no valid twin exists (~13-20% dropped).
# '*' compositional with z = 100 has no other 3-digit z in the authors' range 2..100 (1.02% of
# sub-mul's pool; 0.47% of add-mul's, which passes).
_NO_TWIN = {"compositional/add-div", "compositional/sub-div", "compositional/sub-mul"}


@pytest.mark.parametrize("name", [
    pytest.param(c.name, marks=pytest.mark.xfail(strict=True, reason="no valid same-length divisor"))
    if c.name in _NO_TWIN else c.name for c in data.CATEGORIES])
def test_llama_drop_rate_at_most_1pct(name, llama):
    c, pool = data.CATEGORY[name], data._pool(name)
    idx = random.Random(0).sample(range(len(pool)), min(1000, len(pool)))
    drops = 0
    for i in idx:
        prompt = data._prompt(c.task, pool[i])
        row = dict(id=data._id(name, prompt), task=c.task, prompt=prompt, answer=str(data._answer(c.task, pool[i])))
        drops += data.corrupt(row, llama) is None or data.corrupt_circuitlora(row, llama) is None
    assert drops / len(idx) <= 0.01


def test_contrast_changes_one_number_and_cl_flips_addsub(sample):
    import re
    for r in sample[sample.task.isin(["addsub", "muldiv", "lcm", "compositional"])].itertuples():
        a = re.findall(r"\d+", r.prompt)
        b = re.findall(r"\d+", r.corrupt_prompt)
        assert len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1, (r.prompt, r.corrupt_prompt)
    for r in sample[sample.task == "addsub"].itertuples():
        flipped = r.prompt.replace(" + ", " # ").replace(" - ", " + ").replace(" # ", " - ")
        assert r.cl_corrupt_prompt == flipped


def test_groups_split_at_median(sample):
    for cat, g in sample.groupby("category"):
        med = data.median_answer(cat)
        ans = g.answer.astype(int)
        assert (ans[g.group == "small"] <= med).all() and (ans[g.group == "large"] > med).all()
    # the median is over the full pool: roughly half the pool on each side
    pool = data._pool("addsub/sub/borrow/101-300")
    ans = np.array([data._answer("addsub", p) for p in pool])
    assert 0.4 < (ans <= data.median_answer("addsub/sub/borrow/101-300")).mean() < 0.6


CATS = [data.CATEGORY[n] for n in ["addsub/add/carry/1-100", "lcm", "function/slope11-20", "muldiv/div/lt100"]]
SIZES = {"screen_eval": {c.name: 6 for c in CATS}, "train": 10, "validation": 8, "calibration": {"lcm": 5}}


def test_build_sets_disjoint_and_equal_share(pythia):
    sets = data.build_sets(CATS, SIZES, seed=3, tokenizer=pythia)
    assert set(sets) == set(SIZES)
    ids = [set(df.id) for df in sets.values()]
    assert sum(map(len, ids)) == len(set().union(*ids))
    assert sets["train"].category.value_counts().tolist() == [3, 3, 2, 2]
    assert sets["validation"].category.value_counts().tolist() == [2, 2, 2, 2]
    assert sets["calibration"].category.tolist() == ["lcm"] * 5
    for split, df in sets.items():
        assert list(df.columns) == data.COLUMNS and (df.split == split).all() and df.success.isna().all()

    excl = set(sets["train"].id)
    more = data.build_sets(CATS, {"test": 8}, seed=3, tokenizer=pythia, exclude_ids=excl)
    assert not excl & set(more["test"].id)


def test_build_sets_deterministic(pythia):
    a = data.build_sets(CATS, SIZES, seed=3, tokenizer=pythia)
    b = data.build_sets(CATS, SIZES, seed=3, tokenizer=pythia)
    c = data.build_sets(CATS, SIZES, seed=4, tokenizer=pythia)
    for s in SIZES:
        pd.testing.assert_frame_equal(a[s], b[s])
    assert list(a["train"].id) != list(c["train"].id)


def test_top_up_and_save_load(tmp_path, pythia):
    sets = data.build_sets(CATS, SIZES, seed=3, tokenizer=pythia)
    others = set(sets["train"].id) | set(sets["validation"].id)
    cal = data.top_up(sets["calibration"], data.CATEGORY["lcm"], 7, seed=3, exclude_ids=others, tokenizer=pythia)
    assert len(cal) == 12 and cal.id.is_unique and not set(cal.id) & others
    assert (cal.split == "calibration").all()
    sets["calibration"] = cal
    data.save_sets(sets, tmp_path)
    back = data.load_set(tmp_path, "calibration")
    pd.testing.assert_frame_equal(back, cal)
    assert back.target.iloc[0].startswith(" ")


# ---------- merged cells: compared with a copy of the notebooks' former CELL_HELPERS ----------

def _old_merged_median(members):
    return float(np.median([data._answer(data.CATEGORY[m].task, p) for m in members for p in data._pool(m)]))


def _old_relabel(df, cells):
    to_cell = {m: c for c, ms in cells.items() for m in ms}
    df = df.copy()
    df['category'] = df['category'].map(lambda c: to_cell.get(c, c))
    for c, ms in cells.items():
        if len(ms) > 1:
            rows = df['category'] == c
            df.loc[rows, 'group'] = np.where(df.loc[rows, 'answer'].astype(int) <= _old_merged_median(tuple(ms)), 'small', 'large')
    return df


def _old_member_sizes(cells, cell, n):
    ms = cells[cell]
    sp = np.array([data.enumerate_space(m) for m in ms], float)
    raw = n * sp / sp.sum()
    k = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - k))[: n - k.sum()]:
        k[i] += 1
    return dict(zip(ms, k.tolist()))


def _old_build_cell_sets(cells, sizes, seed, exclude_ids=(), tokenizer=None):
    per = {}
    for split, size in sizes.items():
        k, r = divmod(size, len(cells)) if not isinstance(size, dict) else (0, 0)
        cs = size if isinstance(size, dict) else {c: k + (i < r) for i, c in enumerate(cells)}
        per[split] = {m: x for c, n in cs.items() for m, x in _old_member_sizes(cells, c, n).items()}
    members = [m for ms in cells.values() for m in ms]
    sets = data.build_sets(members, per, seed, tokenizer=tokenizer, exclude_ids=set(exclude_ids))
    return {s_: _old_relabel(df, cells) for s_, df in sets.items()}


CELLS = {"addsub/add/carry": ["addsub/add/carry/1-100", "addsub/add/carry/101-300"], "lcm": ["lcm"],
         "muldiv/div": ["muldiv/div/lt100", "muldiv/div/ge100"]}


def test_cell_helpers_match_old_notebook_helpers(pythia):
    for ms in CELLS.values():
        assert data.merged_median(ms) == _old_merged_median(tuple(ms))
    for c, ms in CELLS.items():
        for n in (1, 7, 10):
            assert data.member_sizes(ms, n) == _old_member_sizes(CELLS, c, n)
    sizes = {"train": 10, "calibration": {"addsub/add/carry": 7, "muldiv/div": 5}}
    new = data.build_cell_sets(CELLS, sizes, seed=3, tokenizer=pythia, exclude_ids={"x"})
    old = _old_build_cell_sets(CELLS, sizes, seed=3, exclude_ids={"x"}, tokenizer=pythia)
    for s in sizes:
        pd.testing.assert_frame_equal(new[s], old[s])
    assert set(new["train"].category) == set(CELLS)
    # top-up: same as the notebooks' loop (data.top_up per member, then relabel)
    other = set(new["train"].id)
    cal = new["calibration"]
    ref = cal
    for m, k in _old_member_sizes(CELLS, "muldiv/div", 6).items():
        if k:
            ref = data.top_up(ref, m, k, 3, other, pythia)
    ref = _old_relabel(ref, CELLS)
    pd.testing.assert_frame_equal(data.top_up_cell(cal, "muldiv/div", CELLS["muldiv/div"], 6, 3, other, pythia), ref)
