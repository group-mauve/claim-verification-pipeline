"""Tests for the improvement step: verifier fine-tuned on FEVER and the before / after table."""
import json
import logging
import random
import re

import numpy as np
import pandas as pd
import pytest

from src.experiments import improve as IM
from src.utils import load_config
from src.verify import finetune_nli as FN
from fakes import FakeNLIScorer
from test_phase3 import run_phase3
from test_phase4 import claim

LOG = logging.getLogger("test_improve")


# ----------------------------------------------------------------- helpers
def test_training_evidence_puts_in_the_smallest_missing_set():
    texts = {("P", i): f"s{i}" for i in range(8)}
    hits = [("P", i, 1.0) for i in range(5)]
    rng = random.Random(0)
    assert FN.training_evidence(claim(1, "SUPPORTS", [[("P", 2)]]), hits, texts, 5, rng) == ([("P", i) for i in range(5)], False)
    assert FN.training_evidence(claim(2, "NOT ENOUGH INFO", None), hits, texts, 5, rng)[1] is False
    keys, put_in = FN.training_evidence(claim(3, "REFUTES", [[("P", 5), ("P", 6), ("P", 7)], [("P", 4), ("P", 6)]]), hits, texts, 5, rng)
    assert put_in and len(keys) == 5 == len(set(keys)) and {("P", 4), ("P", 6)} <= set(keys) and ("P", 5) not in keys


def test_overlap_weights_and_batches():
    a = [{"claim": "X is a film ."}, {"claim": "Y is a band ."}]
    assert FN.without_overlap(a, [[{"claim": "x is a film ."}]]) == a[1:]
    w = FN.class_weights(np.array([0, 0, 0, 0, 1, 2]))
    assert np.allclose(w, [0.5, 2.0, 2.0])
    b = FN.batches_by_length([5, 1, 9, 3, 7], 2, random.Random(1))
    assert sorted(i for x in b for i in x) == [0, 1, 2, 3, 4] and max(map(len, b)) == 2


def test_balanced_temperature_and_swapped_evidence():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(6000, 3))
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    y = np.array([rng.choice(3, p=q) for q in p])
    assert abs(IM.fit_temperature_balanced(z * 3, y) - 3) < 0.3
    claims = [{"id": i} for i in range(9)]
    evid = {i: [("P", i)] for i in range(9)}
    s = IM.swapped_evidence(evid, claims, 42)
    assert all(s[i] != evid[i] for i in range(9)) and sorted(v[0][1] for v in s.values()) == list(range(9))


# ----------------------------------------------------------------- the real training loop on a tiny random RoBERTa
def test_train_model_learns_and_reloads(tmp_path):
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    words = ["<s>", "<pad>", "</s>", "<unk>", "<mask>", "yes", "no", "maybe", "claim", "filler", "other"]
    t = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    t.post_processor = processors.RobertaProcessing(("</s>", 2), ("<s>", 0))
    base = tmp_path / "base"
    tr.PreTrainedTokenizerFast(tokenizer_object=t, bos_token="<s>", eos_token="</s>", cls_token="<s>", sep_token="</s>", unk_token="<unk>",
                               pad_token="<pad>", mask_token="<mask>", model_input_names=["input_ids", "attention_mask"]).save_pretrained(base)
    torch.manual_seed(0)
    cfg = tr.RobertaConfig(vocab_size=len(words), hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64,
                           max_position_embeddings=70, type_vocab_size=1, pad_token_id=1, bos_token_id=0, eos_token_id=2, num_labels=3,
                           id2label={0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT"}, label2id={"CONTRADICTION": 0, "NEUTRAL": 1, "ENTAILMENT": 2})
    tr.RobertaForSequenceClassification(cfg).save_pretrained(base)

    rng = random.Random(0)
    def make(n):  # the evidence word decides the label: yes = SUPPORTS, no = REFUTES, maybe = NEI
        return [(" ".join(["filler"] * rng.randint(1, 6) + [["yes", "no", "maybe"][y]]), "claim", y) for y in (i % 3 for i in range(n))]

    val = make(30)
    fc = {"base_model": str(base), "max_length": 64, "batch_size": 8, "accumulation": 2, "learning_rate": 1e-3, "epochs": 10, "warmup_ratio": 0.1, "fp16": True}
    res = FN.train_model(make(301), val, fc, 42, tmp_path / "out", LOG)
    assert res["best_val_macro_f1"] > 0.95 and len(res["history"]) == 10

    # the saved model, read by the pipeline's own scorer, gives the labels in S, R, NEI = E, C, N order
    from src.verify.evidence import NLIScorer

    logits = NLIScorer(str(tmp_path / "out"), False, 64, 8, LOG).logits([v[0] for v in val], [v[1] for v in val])
    assert (logits.argmax(1) == np.array([v[2] for v in val])).mean() > 0.95


# ----------------------------------------------------------------- end to end with fake models
def test_improve_end_to_end(tiny, monkeypatch):
    from src.experiments import engine as EN
    from src.verify.evidence import INDEX_OF

    root, write_cfg, _ = run_phase3(tiny, monkeypatch)
    out = root / "outputs"

    class Scorer(FakeNLIScorer):
        """The fake fine-tuned model says REFUTES when the claim's topic number is 1 mod 3 (the tiny corpus's rule)."""

        def logits(self, premises, hypotheses):
            z = super().logits(premises, hypotheses)
            if "fever" in self.name:
                for i, h in enumerate(hypotheses):
                    if int(re.search(r"topic(\d+)", h).group(1)) % 3 == 1:
                        z[i] = [0, 4, 0]
            return z

    monkeypatch.setattr(EN, "NLIScorer", Scorer)

    cfg = load_config("configs/improve.yaml")
    cfg["verifiers"]["roberta"].update(model="fake/nli-other")
    cfg["pipeline"]["threshold_grid"] = [0.2, 0.4, 0.6, 0.8]
    cfg["rerank"].update(model="fake", top_n=10, fp16=False)
    cfg["chain"]["dense_model"] = str(root / "models" / "minilm_ft")
    cfg["finetune_nli"].update(output_model=str(root / "models" / "roberta_fever_seed{seed}"), dense_top_k=20, k=3)
    cfg.pop("paths")
    path = write_cfg("improve", cfg)

    seen = {}
    def fake_train(examples, val, fc, seed, out_dir, log):
        seen[seed] = (examples, val)
        (out_dir / "config.json").write_text("{}")
        return {"history": [], "best_epoch": 1, "best_val_macro_f1": 0.5}

    monkeypatch.setattr(FN, "train_model", fake_train)
    assert FN.main(["--config", path]) == 0
    examples, val = seen[42]
    assert len(examples) == 30 and len(val) == 15 and all(e[0] and e[1] for e in examples + val)
    assert all(f"topic{i}" in examples[i][0] for i in range(30) if i % 3 != 2)  # S/R examples hold their annotated sentence
    assert (out / "finetune_nli" / "run_train.jsonl").exists()

    # notebook 07's outputs: the best configuration and its predictions
    best = {"source": "chain", "k": 5, "verifier": "roberta", "aggregation": "rule", "calibration": True}
    (out / "ablations").mkdir()
    (out / "ablations" / "best_config.json").write_text(json.dumps(best))
    c2 = load_config(path)
    eng = EN.Engine(c2, LOG)
    r = eng.evaluate(best, keep=True)
    with open(out / "ablations" / "predictions_best_test.jsonl", "w") as f:
        f.writelines(json.dumps(p) + "\n" for p in r["_preds"])
    (out / "claim_only").mkdir()
    with open(out / "claim_only" / "predictions_test.jsonl", "w") as f:
        f.writelines(json.dumps({"id": c["id"], "predicted_label": "SUPPORTS"}) + "\n" for c in eng.claims["test"])

    def check(n_seeds):
        assert IM.main(["--config", path]) == 0
        m = json.loads((out / "improve" / "metrics.json").read_text())
        assert m["labels_differing_from_notebook_07"] == 0 and len(m["seeds"]) == n_seeds
        assert m["results"]["Before"]["test_5k"]["fever_score"] == pytest.approx(r["fever_score"])
        assert m["results"]["Before"]["test_5k"]["ece"] == pytest.approx(r["ece"])
        assert m["validation"]["Before"]["macro_f1"] == pytest.approx(r["val_macro_f1"])
        a, b = (m["results"][n]["test_full"] for n in list(m["results"])[1:])
        assert a["macro_f1"] == b["macro_f1"]  # temperature scaling never changes a label
        g, res = m["gaps"]["test_full"], m["results"]
        net = g["changes"]["fixed"] - g["changes"]["broken"]
        assert net == pytest.approx((b["fever_score"] - res["Before"]["test_full"]["fever_score"]) * 15)
        assert net > 0 and g["changes"]["fixed_REFUTES"] == 5
        md = (out / "tables" / "improvements.md").read_text(encoding="utf-8")
        assert "**Change**" in md and "claim-only model gets wrong" in md and ("Fine-tuning seeds" in md) == (n_seeds > 1)
        return m

    check(1)
    assert FN.main(["--config", path, "--seed", "43"]) == 0
    assert check(2)["seed_std"]["test_5k"]["macro_f1"] == 0  # the same fake model twice
    assert len(pd.read_csv(out / "tables" / "improvements.csv")) == 6

    # "before" must reproduce notebook 07, otherwise the comparison stops
    flipped = [{**p, "predicted_label": "REFUTES" if INDEX_OF[p["predicted_label"]] != 1 else "SUPPORTS"} for p in r["_preds"]]
    with open(out / "ablations" / "predictions_best_test.jsonl", "w") as f:
        f.writelines(json.dumps(p) + "\n" for p in flipped)
    with pytest.raises(AssertionError, match="does not reproduce"):
        IM.main(["--config", path])
