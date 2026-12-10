"""Phase 4 tests: claim-only baseline (Prompt 15), ablations (Prompt 16), error analysis (Prompt 17).

Unit tests for the small helpers, then one end-to-end run on the tiny corpus with fake models, built on the
Phase 3 outputs. The end-to-end run loads the real configs/*.yaml and only swaps models and sizes, so a key
missing from a config fails here and not on Kaggle.
"""
import json
import logging
import re

import numpy as np
import pandas as pd
import pytest

from src.analysis.errors import attribute, stratified_sample
from src.experiments.ablations import takeaway
from src.experiments.claim_only import refutes_words
from src.experiments.engine import stratified_subset
from src.utils import load_config
from fakes import FakeNLIScorer, overlap
from test_phase3 import run_phase3


def claim(cid, label, sets):
    """FEVER-format claim; sets = [[(page, sent), ...], ...]."""
    ev = [[[0, 0, p, s] for p, s in g] for g in sets] if sets else [[[0, None, None, None]]]
    return {"id": cid, "label": label, "claim": f"claim {cid}", "evidence": ev}


# ----------------------------------------------------------------- helpers
def test_takeaway_uses_twice_the_seed_std():
    rows = [{"setting": "a", "fever_score": 0.50}, {"setting": "b", "fever_score": 0.45}, {"setting": "c", "fever_score": None}]
    assert "a is best" in takeaway(rows, "fever_score", {"fever_score": 0.01}) and "larger than twice" in takeaway(rows, "fever_score", {"fever_score": 0.01})
    assert "within twice" in takeaway(rows, "fever_score", {"fever_score": 0.03})
    assert "twice" not in takeaway(rows, "fever_score", {})
    ece = [{"setting": "off", "ece": 0.3}, {"setting": "on", "ece": 0.07}]
    assert takeaway(ece, "ece", {}, higher_is_better=False).startswith("on is best")
    assert takeaway(rows[:1], "fever_score", {}) == ""
    assert "tie" in takeaway([{"setting": "x", "m": 0.5}, {"setting": "y", "m": 0.5}], "m", {"m": 0.01})


def test_bootstrap_decides_real_gaps():
    from src.experiments.ablations import bootstrap_gap

    rng = np.random.default_rng(0)
    ids, gold = np.arange(2000), rng.integers(0, 3, 2000)

    def res(p_correct, seed):
        correct = np.random.default_rng(seed).random(2000) < p_correct
        return {"_ids": ids, "_gold": gold, "_correct": correct, "_labels": np.where(correct, gold, (gold + 1) % 3)}

    big, small, same = res(0.70, 1), res(0.60, 2), res(0.70, 1)
    lo, hi = bootstrap_gap("fever_score", big, small)
    assert lo > 0.05 and hi < 0.15
    assert bootstrap_gap("ece", big, small) is None
    assert bootstrap_gap("fever_score", big, {**small, "_ids": ids + 1}) is None  # different claims
    rows = [{"setting": "a", "fever_score": 0.70, "_res": big}, {"setting": "b", "fever_score": 0.60, "_res": small}]
    assert takeaway(rows, "fever_score", {"fever_score": 0.001}).endswith("Real difference: yes.")
    # tiny seed std but a gap of one claim in 2,000: the bootstrap interval includes 0, so not real
    near = {**same, "_correct": same["_correct"].copy()}
    near["_correct"][np.argmin(near["_correct"])] = True
    rows = [{"setting": "a", "fever_score": float(near["_correct"].mean()), "_res": near},
            {"setting": "b", "fever_score": float(same["_correct"].mean()), "_res": same}]
    assert takeaway(rows, "fever_score", {"fever_score": 0.0001}).endswith("Real difference: no.")


def test_stratified_sample_moves_unused_quota():
    items = [{"id": i, "g": g} for i, g in enumerate(["A"] * 10 + ["B"] * 2 + ["C"] * 10)]
    out = stratified_sample(items, "g", 12, seed=42)
    assert len(out) == 12 and len({o["id"] for o in out}) == 12
    assert sum(o["g"] == "B" for o in out) == 2
    assert out == stratified_sample(items, "g", 12, seed=42)
    assert len(stratified_sample(items, "g", 50, seed=1)) == 22


def test_stratified_subset_is_balanced_and_keeps_order():
    claims = [{"id": i, "label": ["S", "R", "N"][i % 3] if i < 30 else "S"} for i in range(60)]
    sub = stratified_subset(claims, 9, seed=42)
    assert [c["id"] for c in sub] == sorted(c["id"] for c in sub)
    assert {lab: sum(c["label"] == lab for c in sub) for lab in "SRN"} == {"S": 3, "R": 3, "N": 3}


def test_attribute_first_stage_whose_correct_input_fixes_the_error():
    one = claim(1, "SUPPORTS", [[("P", 1)]])
    assert attribute(claim(0, "NOT ENOUGH INFO", None), "SUPPORTS", [], set(), None) == "calibration"
    assert attribute(one, "REFUTES", [("P", 1)], {"P"}, "REFUTES") == "verifier"           # evidence right, label wrong
    assert attribute(one, "REFUTES", [("X", 0)], {"P"}, "REFUTES") == "verifier"           # wrong even on gold evidence
    assert attribute(one, "REFUTES", [("X", 0)], {"X"}, "SUPPORTS") == "retriever"         # gold page never retrieved
    assert attribute(one, "REFUTES", [("X", 0)], {"P", "X"}, "SUPPORTS") == "fusion / rerank"
    assert attribute(one, "SUPPORTS", [("X", 0)], {"X"}, "SUPPORTS") == "retriever"        # label right, evidence missing
    two = claim(2, "SUPPORTS", [[("P", 1), ("Q", 2)]])
    assert attribute(two, "SUPPORTS", [("P", 1), ("X", 0)], {"P", "Q"}, "SUPPORTS") == "evidence chain"
    assert attribute(two, "SUPPORTS", [("X", 0)], {"P", "Q"}, "SUPPORTS") == "fusion / rerank"


def test_refutes_words_finds_negation():
    train = ([{"claim": "X is not a film", "label": "REFUTES"}] * 30 + [{"claim": "X is a film", "label": "SUPPORTS"}] * 30
             + [{"claim": "Y was never born", "label": "REFUTES"}] * 5)
    tw = refutes_words(train, min_count=20, n=3)
    assert tw.iloc[0]["word"] == "not" and tw.iloc[0]["share_refutes"] == 1.0
    assert "never" not in set(tw["word"])  # below min_count


def test_demo_hop2_role_and_verdict_text():
    from src import demo as DM

    two = claim(1, "SUPPORTS", [[("P", 1), ("Q", 2)]])
    item = lambda hop, p, s: {"hop": hop, "page_id": p, "sent_id": s}  # noqa: E731
    assert DM.hop2_role(two, [("P", 1), ("X", 0)], [item(1, "P", 1), item(2, "Q", 2)]) == "completes"
    assert DM.hop2_role(two, [("P", 1), ("Q", 2)], [item(1, "P", 1), item(2, "Q", 2)]) == "adds"   # hop 1 had it already
    assert DM.hop2_role(two, [("P", 1), ("Q", 0)], [item(1, "P", 1), item(2, "Q", 2)]) == "adds"   # same page as hop 1
    assert DM.hop2_role(two, [("P", 1)], [item(1, "P", 1), item(2, "X", 0)]) is None

    # the Dan Brown case: p(contradiction) 0.98 is blocked by theta_c = 0.99
    params = {"theta_e": 0.85, "theta_c": 0.99, "T": 3.3, "tau": 0.3}
    v = DM.decide_one([{"p_e": 0.007, "p_c": 0.982, "p_n": 0.011}], params, True)
    assert v["label"] == "NOT ENOUGH INFO" and v["confidence"] < 0.3
    text = DM.view_verdict({"verdict": {**v, "evidence": [], "fever_correct": False}, "gold_label": "REFUTES"})
    assert "at or above" not in text and "Neither threshold is passed" in text
    err = {"stage": "verifier", "gold": "REFUTES", "pred": "NOT ENOUGH INFO", "oracle_pred": "NOT ENOUGH INFO"}
    assert "The threshold blocks this answer" in DM.diagnosis(err, v)
    P = np.array([[0.1, 0.8, 0.1], [0.1, 0.8, 0.1], [0.8, 0.1, 0.1]])
    eff = DM.threshold_effect({"P": P}, np.array([1, 2, 0]), np.array([2, 2, 0]))
    assert (eff["blocked"], eff["saved"], eff["n_wrong_label"]) == (1, 1, 1)


# ----------------------------------------------------------------- end to end: Prompts 15 -> 17
def test_phase4_end_to_end(tiny, monkeypatch):
    from src.analysis import errors as ER
    from src.experiments import ablations as AB
    from src.experiments import claim_only as CO
    from src.experiments import engine as EN
    from src.retrieval import finetune as F

    root, write_cfg, ft_cfg = run_phase3(tiny, monkeypatch)
    out = root / "outputs"
    assert F.main(["--config", ft_cfg, "--seed", "43"]) == 0  # second seed; seed 44 is missing on purpose
    assert (out / "dense_ft_seed43" / "run_test.jsonl").exists()

    monkeypatch.setattr(EN, "NLIScorer", FakeNLIScorer)
    monkeypatch.setattr(EN, "LLMScorer", FakeNLIScorer)
    monkeypatch.setattr(AB, "cross_encoder_scorer", lambda cfg: (lambda a, b: np.array([overlap(x, y) for x, y in zip(a, b)]), "cpu"))

    def fake_transformer(train, tests, cc, seed, run_dir, log):
        return {k: np.array([0 if "1" in c["claim"] else 2 for c in v]) for k, v in tests.items()}

    monkeypatch.setattr(CO, "train_transformer", fake_transformer)

    # ---- Prompt 16: real config, fake models, tiny sizes
    ab = load_config("configs/ablations.yaml")
    ab["verifiers"] = {"deberta": {**ab["verifiers"]["deberta"], "model": "fake/nli-main", "fp16": False, "max_length": 64, "batch_size": 8},
                       "roberta": {**ab["verifiers"]["roberta"], "model": "fake/nli-other", "fp16": False, "max_length": 64, "batch_size": 8},
                       "llm": {**ab["verifiers"]["llm"], "model": "fake/llm", "fp16": False, "max_length": 64, "batch_size": 8}}
    ab["pipeline"]["threshold_grid"] = [0.2, 0.4, 0.6, 0.8]
    ab["rerank"].update(model="fake", top_n=10, fp16=False)
    ab["ablation"].update(retrievers={"bm25": "BM25", "dense_ft": "Dense fine-tuned", "hybrid": "Hybrid RRF", "rerank": "Hybrid RRF + rerank"},
                          top_k=[3, 5], topk_subset=9, latency_claims=3, llm_claims=9)
    ab.pop("paths")
    assert AB.main(["--config", write_cfg("ab", ab)]) == 0
    table = pd.read_csv(out / "tables" / "ablations.csv")
    assert {"Retrieval method", "Top-K", "Hops", "Reranking", "Verifier", "Verifier (300-claim subset)", "Aggregation",
            "Calibration", "Seeds"} <= set(table["factor"])
    seeds = table[table["factor"] == "Seeds"]["setting"].tolist()
    assert seeds[:2] == ["seed42", "seed43"] and seeds[-1].endswith("std")      # seed 44 skipped, mean +/- std of 2
    assert table["fever_score"].dropna().between(0, 1).all()
    best = json.loads((out / "ablations" / "best_config.json").read_text())
    assert best["verifier"] in ("deberta", "roberta") and best["aggregation"] in ("rule", "concat")
    assert len((out / "ablations" / "predictions_best_test.jsonl").read_text().splitlines()) == 15
    assert "## Takeaways" in (out / "tables" / "ablations.md").read_text(encoding="utf-8")

    # ---- Prompt 17
    er = load_config("configs/errors.yaml")
    er["verifiers"], er["pipeline"] = ab["verifiers"], ab["pipeline"]
    er["errors"]["n_sample"] = 6
    er.pop("paths")
    assert ER.main(["--config", write_cfg("er", er)]) == 0
    em = json.loads((out / "analysis" / "metrics.json").read_text())
    assert sum(em["sample_counts"].values()) == min(6, em["n_wrong"]) and sum(em["all_counts"].values()) == em["n_wrong"]
    assert set(em["all_counts"]) <= set(ER.STAGES) and 0 <= em["oracle_accuracy"] <= 1
    assert "| Stage |" in (out / "tables" / "errors.md").read_text(encoding="utf-8")
    assert (out / "analysis" / "errors_examples.md").exists()

    # ---- Prompt 15
    co = load_config("configs/claim_only.yaml")
    co["claim_only"]["systems"] = [{"name": "best", "run": "ablations", "file": "predictions_best_test.jsonl"},
                                   {"name": "missing", "run": "pipeline/does_not_exist"},
                                   {"name": "bm25", "run": "pipeline/bm25_nli", "file": "predictions_test.jsonl"}]
    co["claim_only"].update(min_word_count=2, n_words=5, tfidf_min_df=1)
    co.pop("paths")
    assert CO.main(["--config", write_cfg("co", co)]) == 0
    cm = json.loads((out / "claim_only" / "metrics.json").read_text())
    assert [c["system"] for c in cm["comparison"]] == ["best", "bm25"] and all(0 <= c["agreement"] <= 1 for c in cm["comparison"])
    assert all(c["n"] == 15 for c in cm["comparison"])  # tiny test_5k = test_full, so both share one table
    assert {"Majority class", "TF-IDF + logistic regression"} <= set(cm["results"])
    assert "Full system" in (out / "claim_only" / "table.md").read_text(encoding="utf-8")

    # ---- Prompt 19: demo cache from the outputs above, live pipeline with fake models, rendering under 5 s
    from src import demo as DM
    from src.verify import evidence as EV

    monkeypatch.setattr(EV, "NLIScorer", FakeNLIScorer)
    monkeypatch.setattr(DM, "cross_encoder_scorer_for", lambda cfg: (lambda a, b: np.array([overlap(x, y) for x, y in zip(a, b)]), "cpu"))
    dm = load_config("configs/demo.yaml")
    dm["verifiers"], dm["pipeline"] = ab["verifiers"], ab["pipeline"]
    dm["live"].update(dense_model=str(root / "models" / "minilm_ft"), fp16=False, top_k=20, rerank_top_n=10)
    dm.pop("paths")
    assert DM.main(["--config", write_cfg("dm", dm), "--live-check"]) == 0
    cache = json.loads((out / "demo" / "cache.json").read_text(encoding="utf-8"))
    kinds = [e["kind"] for e in cache["entries"]]
    assert "known failure" in kinds and len(kinds) >= 2
    saved = {json.loads(l)["id"]: json.loads(l)["predicted_label"] for l in open(out / "ablations" / "predictions_best_test.jsonl")}
    for e in cache["entries"]:
        assert e["verdict"]["label"] == saved[e["id"]]          # recomputed verdict = the saved prediction
        assert len(e["bm25"]) <= 5 and len(e["nli"]["rows"]) >= 1
        shown = []
        took = DM.show(e, display=shown.append)
        assert set(took) == {"retrieval", "chain", "verifier", "verdict"} and "Step 4" in shown[-1]
    failure = next(e for e in cache["entries"] if e["kind"] == "known failure")
    assert failure["diagnosis"] and "Stage blamed" in failure["diagnosis"]
    assert len(cache["live_check"]) == len(cache["entries"]) and all("timings_s" in r for r in cache["live_check"])
    assert DM.find_cache(root) == out / "demo" / "cache.json"

    # ---- Notebook 10: the same scripts on the final system (fine-tuned verifier, joined evidence, most probable class)
    from src.utils import write_jsonl

    class Tuned(FakeNLIScorer):
        """Knows the tiny corpus's rule: topic number 1 mod 3 = REFUTES."""

        def logits(self, premises, hypotheses):
            z = super().logits(premises, hypotheses)
            for i, h in enumerate(hypotheses):
                if "fever42" in self.name and "topic" in h and int(re.search(r"topic(\d+)", h).group(1)) % 3 == 1:
                    z[i] = [0, 4, 0]
            return z

    monkeypatch.setattr(EN, "NLIScorer", Tuned)
    monkeypatch.setattr(EV, "NLIScorer", Tuned)
    model = root / "models" / "fever42"
    model.mkdir()
    ef = load_config("configs/errors_final.yaml")
    ef["verifiers"]["fever42"]["model"], ef["pipeline"] = str(model), ab["pipeline"]
    ef["errors"]["n_sample"] = 6
    ef.pop("paths")
    ef_path = write_cfg("ef", ef)
    r = EN.Engine(load_config(ef_path), logging.getLogger("t")).evaluate(ef["final_system"], keep=True)
    assert np.array_equal(r["_labels"], r["_agg"]["P"].argmax(1)) and r["params"]["decision"] == "argmax"
    write_jsonl(r["_preds"], out / "improve" / "predictions_after.jsonl")
    write_jsonl([{"id": i, "predicted_label": l} for i, l in saved.items()], out / "improve" / "predictions_before.jsonl")
    before_bytes = (out / "analysis" / "metrics.json").read_bytes(), (out / "tables" / "errors.md").read_bytes()
    assert ER.main(["--config", ef_path]) == 0
    assert before_bytes == ((out / "analysis" / "metrics.json").read_bytes(), (out / "tables" / "errors.md").read_bytes())
    fm = json.loads((out / "analysis_final" / "metrics.json").read_text())
    assert fm["n_wrong"] == int((~r["_correct"]).sum()) and [s["source"] for s in fm["sources"]] == ["bm25", "dense_ft", "hybrid", "rerank", "chain"]
    assert f"| {em['n_wrong']:,} | {fm['n_wrong']:,} |" in (out / "tables" / "errors_before_after.md").read_text(encoding="utf-8")

    df = load_config("configs/demo_final.yaml")
    df["verifiers"]["fever42"]["model"], df["pipeline"], df["live"] = str(model), ab["pipeline"], dm["live"]
    df.pop("paths")
    assert DM.main(["--config", write_cfg("df", df), "--live-check"]) == 0
    cache = json.loads((out / "demo" / "cache.json").read_text(encoding="utf-8"))
    after = {p["id"]: p["predicted_label"] for p in r["_preds"]}
    assert cache["params"]["decision"] == "argmax" and cache["entries"]
    for e in cache["entries"]:
        assert e["verdict"]["label"] == after[e["id"]] and e["label_before"] == saved[e["id"]]
        shown = []
        DM.show(e, display=shown.append)
        assert "All sentences read together" in shown[3] and "θ" not in shown[4] and "before fine-tuning answered" in shown[4]
        if e["kind"] == DM.FIXED:
            assert e["label_before"] != e["gold_label"] == e["verdict"]["label"]
    assert all(x["same_label"] for x in cache["live_check"] if x["hop1_overlap_of_5"] == 5)

    # labels that differ from notebook 09 stop the analysis
    write_jsonl([{**p, "predicted_label": "x"} for p in r["_preds"]], out / "improve" / "predictions_after.jsonl")
    with pytest.raises(AssertionError, match="does not reproduce"):
        ER.main(["--config", ef_path])
