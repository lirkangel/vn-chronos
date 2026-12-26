import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from vn_chronos import llm_train as lt


@pytest.fixture
def tiny():
    from tokenizers import Tokenizer, models, pre_tokenizers

    words = ["<pad>", "<end>", "<unk>", "user", "assistant", "up", "down", "flat", "better", "middle", "worse"]
    raw = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", eos_token="<end>", unk_token="<unk>")
    tok.chat_template = "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}{% if add_generation_prompt %}assistant {% endif %}"
    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM(transformers.Qwen3Config(vocab_size=len(words), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                                                   num_attention_heads=2, num_key_value_heads=2, head_dim=16, max_position_embeddings=64))
    return tok, model


LINES = [{"question": q, "answer": a, "weight": 1.0} for q, a in (("up", "better"), ("flat", "middle"), ("down", "worse"))]


def test_only_the_answer_is_learned(tiny):
    x = lt.encode(tiny[0], {"question": "up flat", "answer": "better", "weight": 2.0})
    learned = [t for t, y in zip(x["ids"], x["labels"]) if y != -100]
    assert tiny[0].decode(learned) == "better <end>"
    assert x["labels"][: -len(learned)] == [-100] * (len(x["ids"]) - len(learned))


def test_a_line_with_weight_zero_changes_nothing(tiny):
    tok, model = tiny
    a = lt.batch([lt.encode(tok, LINES[0]), lt.encode(tok, {**LINES[2], "question": "down down down", "weight": 0.0})], tok.pad_token_id)
    b = lt.batch([lt.encode(tok, LINES[0])], tok.pad_token_id)
    assert lt.loss(model, a).item() == pytest.approx(lt.loss(model, b).item(), abs=1e-5)


def test_training_teaches_the_order(tiny):
    tok, model = tiny
    lt.fit(model, tok, LINES * 40, epochs=6, rate=5e-3, size=8, every=0)
    s = lt.scores(model, tok, LINES)
    assert s[0] > s[1] > s[2] and s[0] > 0 > s[2]


def test_grade_compares_with_the_simple_model_on_the_same_weeks_after_the_cutoff():
    g, days = np.random.default_rng(0), pd.date_range("2025-01-03", periods=50, freq="W-FRI")
    t = pd.DataFrame([{"sym": f"S{i}", "day": d, "y": g.normal()} for d in days for i in range(30)])
    r = lt.grade(t.assign(score=t["y"]), t.assign(score=g.normal(size=len(t))), known_until="2025-06-30")
    assert r["llm_ic"] == 1.0 and r["pass"] is True and r["weeks"] == int((days > "2025-06-30").sum())
    assert lt.grade(t.assign(score=0.5 * t["y"]), t.assign(score=t["y"]), "2025-06-30")["pass"] is False
