import json
import os

import pandas as pd
import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from conftest import LLAMA_TOKENIZER, TINY_NEOX
from lib import evaluate, lora, models, train

os.environ["WANDB_MODE"] = "disabled"


@pytest.fixture(scope="module")
def tok():
    t = AutoTokenizer.from_pretrained(TINY_NEOX)
    t.pad_token = t.eos_token
    return t


@pytest.fixture
def model():
    return AutoModelForCausalLM.from_pretrained(TINY_NEOX, torch_dtype=torch.float32)


def problems(n, split, seed=0):
    """Hand-made add/sub problems in the contract-1.1 columns used here (answers single-token for Pythia)."""
    g = torch.Generator().manual_seed(seed)
    rows = []
    for i in range(n):
        a, b = (torch.randint(1, 50, (2,), generator=g) + 10).tolist()
        op = "+" if i % 2 == 0 else "-"
        a, b = max(a, b), min(a, b)
        ans = a + b if op == "+" else a - b
        rows.append({"id": f"{split}{i}", "task": "addsub", "category": f"addsub/{'add' if op == '+' else 'sub'}",
                     "prompt": f"{a} {op} {b} =", "answer": str(ans), "target": f" {ans}", "split": split})
    return pd.DataFrame(rows)


# ---------- lora ----------

def test_placement_param_count_and_modules(model):
    mods = models.adapter_modules(TINY_NEOX)
    placement = {mods[0].name: 32, mods[5].name: 8, mods[11].name: 16}
    lora.apply(model, placement)
    idx = models.module_index(TINY_NEOX)
    assert lora.n_trainable(model) == sum(idx[n].cost(r) for n, r in placement.items())
    wrapped = {n for n, m in model.named_modules() if isinstance(m, lora.LoRALinear)}
    assert wrapped == set(placement)
    assert all("lora_" in n for n, p in model.named_parameters() if p.requires_grad)


def test_full_finetuning(model):
    total = sum(p.numel() for p in model.parameters())
    for p in model.parameters():
        p.requires_grad = False
    lora.apply(model, None)
    assert lora.n_trainable(model) == total


def test_merge_matches_adapter(model, tok):
    name = models.adapter_modules(TINY_NEOX)[2].name
    lora.apply(model, {name: 4})
    torch.manual_seed(0)   # init is unseeded otherwise: the fp32 tolerance below depends on the draw
    torch.nn.init.normal_(model.get_submodule(name).lora_B)
    x = tok(["12 + 7 ="], return_tensors="pt")
    before = model(**x).logits
    lora.merge(model)
    assert not any(isinstance(m, lora.LoRALinear) for m in model.modules())
    assert torch.allclose(before, model(**x).logits, atol=1e-3, rtol=1e-4)  # fp32 rounding after merging


def test_mixed_placement_param_groups(model):
    mods = models.adapter_modules(TINY_NEOX)
    placement = {m.name: (32 if m.layer in (1, 3) else 8) for m in mods}
    lora.apply(model, placement)
    groups = train.param_groups(model, placement, lr=4e-4, lr_other=3e-4)
    assert [g["lr"] for g in groups] == [4e-4, 3e-4]
    idx = models.module_index(TINY_NEOX)
    n = [sum(p.numel() for p in g["params"]) for g in groups]
    assert n[0] == sum(idx[k].cost(32) for k, r in placement.items() if r == 32)
    assert n[1] == sum(idx[k].cost(8) for k, r in placement.items() if r == 8)
    assert len(train.param_groups(model, placement, 4e-4, None)) == 1


# ---------- evaluate ----------

@pytest.mark.parametrize("text,expected", [
    (" 35", 35), ("35", 35), ("-12", -12), (" 7\n8", 7), ("42.", 42), ("12 + 3", 12),
    ("", None), ("   ", None), ("abc 5", None), ("-", None),
])
def test_parse_number(text, expected):
    assert evaluate.parse_number(text) == expected


def test_answer_logprob_manual(model, tok):
    prompts, targets = ["12 + 7 =", "45 - 30 ="], [" 19", " 15"]
    got = evaluate.answer_logprob(model, tok, prompts, targets)
    for g, p, t in zip(got, prompts, targets):
        ids = tok(p + t, return_tensors="pt")["input_ids"]
        n_p = len(tok(p)["input_ids"])
        with torch.no_grad():
            logp = torch.log_softmax(model(ids).logits[0], -1)
        manual = sum(logp[i - 1, ids[0, i]].item() for i in range(n_p, ids.shape[1]))
        assert g == pytest.approx(manual, abs=1e-4)


def test_answer_logprob_multitoken_sums_tokens(model, tok):
    # A two-token target equals the sum of its two teacher-forced steps.
    lp = evaluate.answer_logprob(model, tok, ["12 + 7 =", "12 + 7 = 1"], [" 1 9", " 9"])
    first = evaluate.answer_logprob(model, tok, ["12 + 7 ="], [" 1"])
    assert lp[0] == pytest.approx(first[0] + lp[1], abs=1e-4)


def test_predict_batched_equals_single(model, tok):
    prompts = ["12 + 7 =", "45 - 30 =", "3 + 4 + 5 + 6 =", "9 ="]
    for k in (1, 3):
        batched = evaluate.predict(model, tok, prompts, k, batch_size=4)
        single = [evaluate.predict(model, tok, [p], k)[0] for p in prompts]
        assert batched == single
    assert tok.padding_side == "right"


def test_accuracy_and_label_success(model, tok):
    df = problems(6, "validation")
    preds = [f" {a}" if i < 3 else " x" for i, a in enumerate(df["answer"])]
    acc = evaluate.accuracy(df, preds)
    assert acc["acc"] == pytest.approx(50.0)
    assert acc["acc_addsub/add"] == pytest.approx(200 / 3) and acc["acc_addsub/sub"] == pytest.approx(100 / 3)
    s = evaluate.label_success(model, tok, df)
    assert s.dtype == bool and list(s.index) == list(df.index)


def test_max_new_tokens_llama():
    lt = AutoTokenizer.from_pretrained(LLAMA_TOKENIZER)
    df = pd.DataFrame({"prompt": ["95 - 60 ="], "target": [" 35"]})
    p, t = evaluate.target_ids(lt, "95 - 60 =", " 35")
    assert lt.decode(t).strip() == "35"
    assert evaluate.max_new_tokens_for(lt, df) == len(t) + 2 > 1


# ---------- train ----------

def test_preprocess_masks_prompt_and_padding(tok):
    df = problems(3, "train")
    ds = train.preprocess(df, tok, max_len=16, add_eos=True)
    for r, (p, t) in zip(ds, zip(df["prompt"], df["target"])):
        p_ids, t_ids = evaluate.target_ids(tok, p, t)
        lab = [x for x in r["labels"] if x != -100]
        assert lab == t_ids + [tok.eos_token_id]
        assert r["labels"][:len(p_ids)] == [-100] * len(p_ids)
        assert sum(r["attention_mask"]) == len(p_ids) + len(t_ids) + 1
    no_eos = train.preprocess(df, tok, max_len=16, add_eos=False)
    assert [x for x in no_eos[0]["labels"] if x != -100] == evaluate.target_ids(tok, df.prompt[0], df.target[0])[1]


def test_run_and_cache(tmp_path, monkeypatch):
    train_csv, eval_csv, runs_csv = tmp_path / "train.csv", tmp_path / "eval.csv", tmp_path / "runs.csv"
    problems(48, "train").to_csv(train_csv, index=False)
    pd.concat([problems(16, "validation", seed=1), problems(8, "test", seed=2)]).to_csv(eval_csv, index=False)
    mods = models.adapter_modules(TINY_NEOX)
    placement = {mods[0].name: 8, mods[6].name: 8}
    cfg = train.RunConfig(notebook="nbtest", step="0.0", method="random", model_id=TINY_NEOX,
                          placement=placement, lr=4e-4, lr_other=None, seed=0, budget="small",
                          train_csv=str(train_csv), eval_csv=str(eval_csv), eval_split="validation",
                          epochs=1, grad_accum=1, warmup=0, checkpoints_at=[16], tags=["t"])
    row = train.run(cfg, str(runs_csv), str(tmp_path / "out"))

    idx = models.module_index(TINY_NEOX)
    assert row["n_params"] == sum(idx[n].cost(r) for n, r in placement.items())
    df = pd.read_csv(runs_csv)
    assert len(df) == 1
    for col in ["run_id", "notebook", "step", "method", "model_id", "placement", "lr", "lr_other", "seed",
                "budget", "train_csv", "eval_csv", "eval_split", "epochs", "n_params", "train_loss", "acc",
                "acc_addsub/add", "acc_addsub/sub", "minutes", "gpu", "checkpoint_acc"]:
        assert col in df.columns, col
    assert json.loads(df.placement[0]) == placement
    ck = json.loads(df.checkpoint_acc[0])
    assert list(ck) == ["16"] and set(ck["16"]) == {"acc", "acc_addsub/add", "acc_addsub/sub"}
    assert 0 <= df.acc[0] <= 100
    assert os.path.exists(tmp_path / "out" / f"{cfg.run_id}.pt")

    # Second call: cached, no training.
    monkeypatch.setattr(train, "_fit", lambda *a, **k: pytest.fail("cached run was retrained"))
    again = train.run(cfg, str(runs_csv), str(tmp_path / "out"))
    assert again["run_id"] == row["run_id"] and len(pd.read_csv(runs_csv)) == 1
    # Tags don't change the run id; other fields do.
    assert train.RunConfig(**{**cfg.__dict__, "tags": []}).run_id == cfg.run_id
    assert train.RunConfig(**{**cfg.__dict__, "seed": 1}).run_id != cfg.run_id


def test_update_field_keeps_old_run_ids():
    """update="lora" (the default) is left out of run_id, so runs from before the field keep their ids (D73)."""
    import dataclasses, hashlib, json
    base = dict(notebook="n", step="s", method="m", model_id=TINY_NEOX, placement={"a": 32}, lr=1e-4, lr_other=None,
                seed=0, budget="medium", train_csv="x/outputs/t.csv", eval_csv="x/outputs/v.csv", eval_split="validation")
    cfg = train.RunConfig(**base)
    old = dataclasses.asdict(cfg)
    for k in ("tags", "update"):
        old.pop(k)
    old["train_csv"], old["eval_csv"] = "t.csv", "v.csv"
    assert cfg.run_id == hashlib.sha1(json.dumps(old, sort_keys=True).encode()).hexdigest()[:12]
    assert train.RunConfig(**base, update="mine").run_id != cfg.run_id


def test_warmup_default():
    base = dict(notebook="n", step="s", method="m", model_id=TINY_NEOX, placement=None, lr=1e-4, lr_other=None,
                seed=0, budget=None, train_csv="", eval_csv="", eval_split="validation")
    cfg = train.RunConfig(**base)
    assert cfg.warmup is None
    assert train.warmup_steps(cfg, 128) == 1        # 4 epochs x 4 steps (16 batches / 4 accum): ceil(0.96)
    assert train.warmup_steps(cfg, 500) == 4        # 4 x 16 steps (63 batches / 4, ceil): ceil(3.84)
    assert train.warmup_steps(cfg, 1000) == 8       # 4 x 32 steps: ceil(7.68)
    assert train.warmup_steps(cfg, 100_000) == 50   # capped
    assert train.warmup_steps(train.RunConfig(**base, warmup=7), 128) == 7
