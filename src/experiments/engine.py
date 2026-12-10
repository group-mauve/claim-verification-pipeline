"""Evaluate one pipeline setting from cached outputs (shared by Prompts 16 and 17).

A setting is a small dict, e.g.
    {"source": "rerank", "k": 5, "verifier": "roberta", "aggregation": "concat", "calibration": True}
- source: a retriever run name (bm25, dense_offshelf, dense_ft, hybrid, rerank, or a run injected with
  add_run) or "chain" (the two-hop chains of Prompt 11);
- k: evidence sentences given to the verifier (the FEVER prediction keeps the first 5);
- verifier: a key of cfg["verifiers"] (NLI cross-encoder or LLM);
- aggregation: "rule" = one NLI call per sentence + the max/min rule, "concat" = one call on all sentences
  joined (an LLM always reads the joined evidence);
- calibration: temperature scaling + NEI when unsure (Prompt 13);
- decision (optional): "argmax" = the label is the most probable class, only T is fitted (fine-tuned verifier).
Everything tunable is fitted on validation and applied once to test (src/pipeline.decide). NLI logits come
from the NLI cache, so only (claim, sentence) pairs never scored before need a GPU.
"""
from __future__ import annotations

import json
import random

import numpy as np

from src.chain.two_hop import evidence_quality
from src.eval.metrics import fever_score, is_strictly_correct
from src.pipeline import decide, end_to_end_metrics, predictions
from src.retrieval.common import (
    evaluate_run,
    find_corpus_dir,
    find_model_dir,
    find_output,
    find_splits_dir,
    load_claims,
    load_corpus,
    read_run,
    require_output,
    resolve_run,
    sentence_lookup,
)
from src.utils import read_jsonl
from src.verify.calibrate import decide_argmax
from src.verify.evidence import (
    NLICache,
    NLIScorer,
    aggregate,
    chain_evidence,
    concat_table,
    gold_indices,
    page_index,
    retrieved_evidence,
    sentence_table,
)
from src.verify.llm import LLMScorer


def stratified_subset(claims: list[dict], n: int, seed: int) -> list[dict]:
    """n claims with the labels as balanced as possible (seeded), in their original order."""
    by_label: dict = {}
    for c in claims:
        by_label.setdefault(c["label"], []).append(c)
    labels = sorted(by_label)
    rng = random.Random(seed)
    keep = set()
    for i, lab in enumerate(labels):
        want = n // len(labels) + (1 if i < n % len(labels) else 0)
        keep |= {c["id"] for c in rng.sample(by_label[lab], min(want, len(by_label[lab])))}
    return [c for c in claims if c["id"] in keep]


class Engine:
    def __init__(self, cfg: dict, log):
        self.cfg, self.log = cfg, log
        corpus = load_corpus(find_corpus_dir(cfg))
        self.texts, self.pages = sentence_lookup(corpus), page_index(corpus)
        splits_dir = find_splits_dir(cfg)
        self.test_split = cfg["ablation"]["test_split"]
        self.claims = {"val": load_claims(splits_dir, "val"), "test": load_claims(splits_dir, self.test_split)}
        self._runs, self._chains, self._caches, self.extra_runs = {}, {}, {}, {}
        pc = cfg["pipeline"]
        self.grid = pc["threshold_grid"]
        self.taus = np.round(np.arange(pc["tau_min"], pc["tau_max"] + 1e-9, pc["tau_step"]), 3)
        log.info(f"Engine: {len(self.claims['val']):,} validation claims, {len(self.claims['test']):,} test claims ({self.test_split})")

    # ------------------------------------------------------------------ inputs
    def add_run(self, name: str, runs: dict) -> None:
        """Register a run built in memory, e.g. {"val": run, "test": run} for one fine-tuning seed."""
        self.extra_runs[name] = runs

    def run(self, name: str, split: str) -> dict:
        if name in self.extra_runs:
            return self.extra_runs[name][split]
        name = resolve_run(self.cfg, name)
        if (name, split) not in self._runs:
            self._runs[(name, split)] = read_run(require_output(self.cfg, name, f"run_{split}.jsonl"))
        return self._runs[(name, split)]

    def chains(self, split: str) -> tuple[dict, dict]:
        if split not in self._chains:
            self._chains[split] = chain_evidence(read_jsonl(require_output(self.cfg, "chain", f"chains_{split}.jsonl")))
        return self._chains[split]

    def evidence(self, source: str, split: str, claims: list[dict], k: int) -> dict:
        if source == "chain":
            evid = self.chains(split)[0]
            return {c["id"]: evid.get(c["id"], [])[:k] for c in claims}
        return retrieved_evidence(self.run(source, split), claims, k)

    def cache(self, verifier: str) -> NLICache:
        if verifier not in self._caches:
            v = self.cfg["verifiers"][verifier]
            cls = LLMScorer if v["kind"] == "llm" else NLIScorer
            self._caches[verifier] = NLICache(self.cfg, cls(find_model_dir(self.cfg, v["model"]), v.get("fp16", True), v["max_length"], v["batch_size"], self.log), self.log)
        return self._caches[verifier]

    def table(self, evid: dict, claims: list[dict], verifier: str, aggregation: str):
        cache = self.cache(verifier)
        joined = aggregation == "concat" or self.cfg["verifiers"][verifier]["kind"] == "llm"
        return (concat_table if joined else sentence_table)(evid, claims, self.texts, cache)

    def retrieval_ms(self, source: str) -> float | None:
        """ms per query of the retriever, read from the metrics its own script wrote."""
        name = resolve_run(self.cfg, source)
        path = find_output(self.cfg, name, "metrics.json")
        if path is None:
            return None
        m = json.loads(path.read_text(encoding="utf-8"))
        lat = m.get("ms_per_query")
        if isinstance(lat, dict):  # hybrid and rerank store a breakdown
            return lat.get("hybrid_plus_rerank") or lat.get("hybrid_total")
        return lat

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, setting: dict, val: list[dict] | None = None, test: list[dict] | None = None, keep: bool = False) -> dict:
        val = val if val is not None else self.claims["val"]
        test = test if test is not None else self.claims["test"]
        k = setting.get("k", 5)
        ev = {"val": self.evidence(setting["source"], "val", val, k), "test": self.evidence(setting["source"], "test", test, k)}
        tab = {"val": self.table(ev["val"], val, setting["verifier"], setting["aggregation"]),
               "test": self.table(ev["test"], test, setting["verifier"], setting["aggregation"])}
        agg = {"val": aggregate(tab["val"], val), "test": aggregate(tab["test"], test)}
        gold_val = gold_indices(val)

        def fit(split):
            if setting.get("decision") == "argmax":
                return decide_argmax(agg["val"], gold_val, agg[split])
            return decide(agg["val"], gold_val, agg[split], setting["calibration"], self.grid, self.taus)

        labels, conf, params = fit("test")
        preds = predictions(test, labels, ev["test"])
        out = {"setting": dict(setting), "n_test": len(test), "n_val": len(val), **end_to_end_metrics(preds, labels, conf, test, self.log),
               "params": params}

        # validation scores (used only to choose the best configuration)
        val_labels, _, _ = fit("val")
        from src.verify.evidence import macro_f1_idx

        out["val_macro_f1"] = macro_f1_idx(gold_val, val_labels)
        out["val_fever_score"] = fever_score(predictions(val, val_labels, ev["val"]), val)["fever_score"]

        # retrieval quality of the evidence source on the same test claims
        if setting["source"] == "chain":
            out["retrieval"] = {"sentence": evidence_quality(ev["test"], test)}
        else:
            run = self.run(setting["source"], "test")
            out["retrieval"] = evaluate_run({c["id"]: run.get(c["id"], []) for c in test}, test, ks=(5, 10, 20, 50))
        out["retrieval_ms"] = self.retrieval_ms(setting["source"]) if setting["source"] != "chain" else self.retrieval_ms("auto")
        # per-claim results (small arrays), used for the paired bootstrap between ablation rows
        out.update({"_ids": np.array([c["id"] for c in test]), "_gold": gold_indices(test), "_labels": labels,
                    "_correct": np.array([is_strictly_correct(p["predicted_label"], p["predicted_evidence"], c["label"], c["evidence"])
                                          for p, c in zip(preds, test)])})
        if keep:
            out.update({"_conf": conf, "_evid": ev["test"], "_agg": agg["test"], "_table": tab["test"], "_preds": preds})
        self.log.info(f"{describe(setting)}: macro-F1 {out['macro_f1']:.4f} | FEVER {out['fever_score']:.4f} | ECE {out['ece']:.4f} | "
                      f"val macro-F1 {out['val_macro_f1']:.4f}")
        return out


def describe(setting: dict) -> str:
    s = setting
    return (f"{s['source']} top-{s.get('k', 5)} | {s['verifier']} {s['aggregation']} | "
            f"calibration {'on' if s['calibration'] else 'off'}" + (" | most probable class" if s.get("decision") == "argmax" else ""))
