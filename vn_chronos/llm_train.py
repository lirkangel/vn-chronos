"""Teach a local LLM the questions of training_set, and grade it. Rules: docs/2026-12-26-training-data-design.md

    python -m vn_chronos.llm_train train MODEL OUT      # needs a GPU, bitsandbytes and peft; writes a LoRA adapter to OUT
    python -m vn_chronos.llm_train score MODEL OUT      # answers the 2025 questions -> OUT/check.csv
    python -m vn_chronos.llm_train grade OUT CUTOFF     # against the ridge; CUTOFF = last day the model can have read about
"""

import gzip
import json
import math
import os
import random
import sys

import pandas as pd
import torch
from torch.nn.functional import cross_entropy

from vn_chronos import rank_test as rt
from vn_chronos import training_set as ts

ANSWERS = ("better", "middle", "worse")


def _prompt(tok, question: str) -> list[int]:
    # enable_thinking=False: Qwen3 answers at once; other templates ignore it
    text = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(text, add_special_tokens=False)["input_ids"]


def _answer(tok, answer: str) -> list[int]:
    return tok(answer, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]


def encode(tok, line: dict) -> dict:
    q, a = _prompt(tok, line["question"]), _answer(tok, line["answer"])
    return {"ids": q + a, "labels": [-100] * len(q) + a, "weight": line.get("weight", 1.0)}


def batch(rows: list[dict], pad: int) -> dict[str, torch.Tensor]:
    n = max(len(r["ids"]) for r in rows)
    fill = lambda key, v: torch.tensor([r[key] + [v] * (n - len(r[key])) for r in rows])
    return {"input_ids": fill("ids", pad), "labels": fill("labels", -100), "weight": torch.tensor([float(r["weight"]) for r in rows]),
            "attention_mask": torch.tensor([[1] * len(r["ids"]) + [0] * (n - len(r["ids"])) for r in rows])}


def _line_loss(model, b: dict) -> torch.Tensor:
    b = {k: v.to(model.device) for k, v in b.items()}
    out = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits[:, :-1].float()
    y = b["labels"][:, 1:]
    each = cross_entropy(out.transpose(1, 2), y, ignore_index=-100, reduction="none")
    return each.sum(1) / (y != -100).sum(1)


def loss(model, b: dict) -> torch.Tensor:
    w = b["weight"].to(model.device)
    return (_line_loss(model, b) * w).sum() / w.sum()


def fit(model, tok, lines: list[dict], epochs: int = 2, rate: float = 1e-4, size: int = 16, every: int = 50) -> None:
    rows = [encode(tok, x) for x in lines]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=rate, weight_decay=0.01)
    total = epochs * math.ceil(len(rows) / size)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / max(1, total // 20)) * 0.5 * (1 + math.cos(math.pi * i / total)))
    rng, step = random.Random(0), 0
    model.train()
    for _ in range(epochs):
        rng.shuffle(rows)
        for i in range(0, len(rows), size):
            now = loss(model, batch(rows[i:i + size], tok.pad_token_id))
            now.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            plan.step()
            opt.zero_grad()
            step += 1
            if every and step % every == 0:
                print(f"{step}/{total} loss {now.item():.4f}", flush=True)


@torch.no_grad()
def scores(model, tok, lines: list[dict], size: int = 16) -> list[float]:
    """How much more likely the model finds `better` than `worse`."""
    model.eval()
    out = []
    for i in range(0, len(lines), size):
        part = lines[i:i + size]
        up, down = (_line_loss(model, batch([encode(tok, {**x, "answer": a}) for x in part], tok.pad_token_id)) *
                    len(_answer(tok, a)) for a in ("better", "worse"))
        out += (down - up).tolist()
    return out


def grade(llm: pd.DataFrame, simple: pd.DataFrame, known_until: str, block: int = rt.HORIZONS[21]) -> dict:
    after = pd.Timestamp(known_until)
    a, b = (rt.weekly_ic(t[t["day"] > after]) for t in (llm, simple))
    g = ts.gain(b, a, block, level=0.95)
    return {"llm_ic": round(float(a.mean()), 4), "simple_ic": round(float(b.mean()), 4), **g}


def _lines(part: str) -> list[dict]:
    with gzip.open(os.path.join(ts.SET_DIR, f"{part}.jsonl.gz"), "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def _load(name: str, adapter: str | None = None):
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(name)
    tok.pad_token = tok.pad_token or tok.eos_token
    small = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(name, quantization_config=small, device_map={"": 0})
    if adapter:
        return tok, PeftModel.from_pretrained(model, adapter)
    model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False
    return tok, get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM"))


def main(step: str, *args: str) -> None:
    if step == "train":
        tok, model = _load(args[0])
        fit(model, tok, _lines("train"))
        model.save_pretrained(args[1])
        tok.save_pretrained(args[1])
    elif step == "score":
        tok, model = _load(*args)
        lines = _lines("check")
        pd.DataFrame({"sym": [x["sym"] for x in lines], "day": [x["day"] for x in lines],
                      "score": scores(model, tok, lines)}).to_csv(os.path.join(args[1], "check.csv"), index=False)
    elif step == "grade":
        from sklearn.linear_model import Ridge

        t = pd.read_csv(os.path.join(ts.SET_DIR, "table.csv.gz"), parse_dates=["day"])
        with open(os.path.join(ts.SET_DIR, "about.json")) as f:
            cols = [c for k in json.load(f)["kinds"] for c in ts.KINDS[k]]
        train, check = t[t["part"] == "train"], t[t["part"] == "check"]
        ridge = Ridge(alpha=100).fit(train[cols].fillna(0), rt._target(train), sample_weight=train["w"])
        llm = check.merge(pd.read_csv(os.path.join(args[0], "check.csv"), parse_dates=["day"]), on=["sym", "day"], validate="one_to_one")
        if len(llm) != len(check):
            sys.exit(f"{len(check) - len(llm)} questions have no answer")
        res = grade(llm, check.assign(score=ridge.predict(check[cols].fillna(0))), args[1])
        rt.save_once(os.path.join(args[0], "grade.json"), res)
        print(json.dumps(res, indent=1))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(*sys.argv[1:])
