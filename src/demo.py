"""Prompt 19: demo of the whole pipeline on one claim, step by step.

Build the cache (Kaggle notebook 08; CPU is enough, the live check needs a GPU and Internet):
    python -m src.demo --config configs/demo.yaml
Show it: notebooks/demo.ipynb (offline: it reads only outputs/demo/cache.json).

For each demo claim, four steps are shown:
1. retrieval: BM25 top 5 and fine-tuned dense top 5 side by side (annotated evidence marked);
2. evidence chain: hop 1 (hybrid + rerank), the bridge entities, and the hop-2 sentences they found;
3. verifier: NLI probabilities (entailment / contradiction / neutral) for each evidence sentence;
4. verdict: the aggregation rule, calibrated confidence, NOT ENOUGH INFO when unsure, and the (page, sentence)
   evidence, with the gold label and the FEVER-score outcome.
Five claims are cached: a SUPPORTS, a REFUTES and a NOT ENOUGH INFO claim the system gets right, a claim where hop 2
completes the evidence, and a known failure with its diagnosis from the error analysis (Prompt 17). A SUPPORTS or
REFUTES success is shown only if the sentence that decides it is annotated evidence (right for the right reason).

The cache is built from the saved outputs of the best configuration (Prompt 16): retriever runs, chains, the NLI
cache, and the fitted thresholds / temperature / tau. Every verdict is recomputed from those parts and checked
against the saved prediction. LivePipeline runs the same steps on a new claim with the models themselves.

configs/demo_final.yaml (notebook 10) builds the same demo for the final system: the verifier fine-tuned on FEVER reads
the 5 sentences together, and its most probable class is the label. The per-sentence probabilities are then shown only
as an explanation. A sixth claim is added: one that fine-tuning fixed.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

LABELS = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]
FIXED = "fixed by fine-tuning"  # only with configs/demo_final.yaml
KINDS = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO", "two-hop", FIXED, "known failure"]

STAGE_TEXT = {
    "retriever": "no annotated evidence page was among the first-stage candidates (hybrid top 50)",
    "fusion / rerank": "an annotated page was among the candidates, but no complete evidence set reached the top 5",
    "evidence chain": "hop 1 found one evidence page, but hop 2 did not bring the second one",
    "verifier": "the verifier gives the wrong label",
    "calibration": "a NOT ENOUGH INFO claim was answered with a SUPPORTS / REFUTES label (abstention did not fire)",
}


# --------------------------------------------------------------------------- shared decision step
def decide_one(rows: list[dict], params: dict, use_tau: bool) -> dict:
    """Verdict for one claim from its per-sentence NLI probabilities (same rule as the pipeline)."""
    from src.verify.calibrate import abstain, claim_logits, confidence
    from src.verify.evidence import rule_labels, softmax

    if rows:
        max_pe, max_pc, min_pn = max(r["p_e"] for r in rows), max(r["p_c"] for r in rows), min(r["p_n"] for r in rows)
    else:
        max_pe, max_pc, min_pn = 0.0, 0.0, 1.0
    P = np.array([[max_pe, max_pc, min_pn]]) / max(max_pe + max_pc + min_pn, 1e-12)
    raw = rule_labels(np.array([max_pe]), np.array([max_pc]), params["theta_e"], params["theta_c"])
    T = params.get("T") or 1.0
    P_T = softmax(claim_logits(P) / T)  # the same transformation as src/pipeline.decide
    label = abstain(raw, confidence(P_T, raw), params["tau"]) if use_tau and params.get("tau") is not None else raw
    return {"label": LABELS[int(label[0])], "raw_label": LABELS[int(raw[0])], "abstained": bool(label[0] != raw[0]),
            "raw_confidence": round(float(confidence(P_T, raw)[0]), 4),
            "confidence": round(float(confidence(P_T, label)[0]), 4), "P": [round(float(x), 4) for x in P[0]],
            "P_calibrated": [round(float(x), 4) for x in P_T[0]], "max_pe": round(float(max_pe), 4), "max_pc": round(float(max_pc), 4),
            "theta_e": params["theta_e"], "theta_c": params["theta_c"], "T": round(float(T), 4), "tau": params.get("tau") if use_tau else None}


def decide_joined(probs, params: dict) -> dict:
    """Verdict of the final system for one claim, from the verifier's probabilities on all its sentences joined."""
    from src.verify.calibrate import apply, claim_logits
    from src.verify.evidence import softmax

    P = np.array([probs if probs is not None else (0.0, 0.0, 1.0)], dtype=float)  # no evidence: NOT ENOUGH INFO
    labels, conf, _ = apply({"P": P}, params)
    label, c = LABELS[int(labels[0])], round(float(conf[0]), 4)
    return {"decision": "argmax", "label": label, "raw_label": label, "abstained": False, "raw_confidence": c, "confidence": c,
            "P": [round(float(x), 4) for x in P[0]], "P_calibrated": [round(float(x), 4) for x in softmax(claim_logits(P) / params["T"])[0]],
            "T": round(float(params["T"]), 4), "tau": None}


def hit_rows(hits, texts: dict, gold: set, n: int = 5) -> list[dict]:
    return [{"page": p, "sent": int(s), "score": round(float(sc), 4), "text": texts.get((p, int(s)), ""), "gold": (p, int(s)) in gold}
            for p, s, sc in hits[:n]]


def make_entry(claim: dict, kind: str, bm25, dense, hop1, chain_row: dict, nli_rows: list[dict], verdict: dict,
               texts: dict, gold_sets: list, threshold, nli_model: str, evidence_source: str) -> dict:
    gold = {x for g in gold_sets for x in g}
    evid = [(r["page"], r["sent"]) for r in nli_rows][:5]
    from src.eval.metrics import is_strictly_correct

    verdict = {**verdict, "evidence": [list(e) for e in evid],
               "fever_correct": bool(is_strictly_correct(verdict["label"], evid, claim["label"], claim["evidence"]))}
    return {
        "id": claim["id"], "kind": kind, "claim": claim["claim"], "gold_label": claim["label"],
        "gold_evidence": [{"page": p, "sent": s, "text": texts.get((p, s), "")} for p, s in sorted(gold)][:6],
        "bm25": hit_rows(bm25, texts, gold), "dense": hit_rows(dense, texts, gold), "hybrid_rerank": hit_rows(hop1, texts, gold),
        "chain": {"threshold": threshold, "missing_link": chain_row["missing_link"], "bridges": chain_row["bridges"],
                  "items": [{**it, "gold": (it["page_id"], it["sent_id"]) in gold} for it in chain_row["chain"]]},
        "nli": {"model": nli_model, "evidence_source": evidence_source,
                "rows": [{**r, "gold": (r["page"], r["sent"]) in gold} for r in nli_rows]},
        "verdict": verdict, "diagnosis": None,
    }


# --------------------------------------------------------------------------- cache from saved outputs
class _CachedOnly:
    """Scorer for NLICache that refuses to compute: the demo cache must come from saved NLI logits."""

    def __init__(self, name):
        self.name = name

    def logits(self, premises, hypotheses):
        raise RuntimeError(f"{len(premises)} (claim, sentence) pairs are not in the NLI cache of {self.name}. "
                           "Attach the output of notebook 07 (outputs/nli_cache).")


def nli_rows_from(table) -> list[dict]:
    return [{"page": p, "sent": int(s), "p_e": round(float(e), 4), "p_c": round(float(c), 4), "p_n": round(float(n), 4)}
            for p, s, e, c, n in zip(table["page_id"], table["sent_id"], table["p_e"], table["p_c"], table["p_n"])]


def hop2_role(claim: dict, hop1: list, chain: list[dict]) -> str | None:
    """What hop 2 did for this claim: 'completes' = the chain holds a full annotated evidence set that the hop-1 top 5
    does not, using a hop-2 sentence from a page hop 1 did not reach; 'adds' = some hop-2 sentence is annotated."""
    from src.utils import evidence_sets

    sets = [{tuple(x) for x in g} for g in evidence_sets(claim)]
    one, pages = set(hop1[:5]), {p for p, _ in hop1[:5]}
    full = {(it["page_id"], it["sent_id"]) for it in chain}
    two = {(it["page_id"], it["sent_id"]) for it in chain if it["hop"] == 2}
    if not any(g <= one for g in sets) and any(g <= full and any(k[0] not in pages for k in g & two) for g in sets):
        return "completes"
    return "adds" if any(g & two for g in sets) else None


def pick_claims(test: list[dict], ids_override: dict, correct: dict, grounded: set, hop1: dict, chains: dict, errors: list[dict],
                failure_stage: str, max_words: int, seed: int, before: dict | None = None) -> dict:
    """kind -> claim id (see the module docstring); ids_override wins where given.
    grounded = ids of claims whose deciding sentence is annotated evidence; before = claim id -> label of the system
    before fine-tuning (final system only)."""
    from src.chain.two_hop import spans_pages

    order = list(test)
    random.Random(seed).shuffle(order)
    short = [c for c in order if len(c["claim"].split()) <= max_words]
    out = {}
    for lab in LABELS:
        out[lab] = next((c["id"] for c in short if c["label"] == lab and correct.get(c["id"])
                         and (lab == LABELS[2] or (not spans_pages(c) and c["id"] in grounded))), None)
    # best available two-hop claim: hop 2 completes the evidence and the answer is right for the right reason
    def rank(c):
        role = hop2_role(c, hop1.get(c["id"], []), chains[c["id"]]["chain"])
        return (role == "completes", role is not None, bool(correct.get(c["id"])), c["id"] in grounded)
    two = [(rank(c), c["id"]) for c in order if c["id"] in chains and spans_pages(c)]
    two = [x for x in two if x[0][1]]
    out["two-hop"] = max(two, key=lambda x: x[0])[1] if two else None
    if before:
        used = set(out.values())
        out[FIXED] = next((c["id"] for c in short if c["label"] != LABELS[2] and correct.get(c["id"]) and c["id"] in grounded
                           and before[c["id"]] != c["label"] and c["id"] not in used), None)
    fail = [e for e in errors if e["stage"] == failure_stage and not e["label_right"]] or errors
    out["known failure"] = fail[0]["id"] if fail else None
    for k, v in (ids_override or {}).items():
        if v is not None:
            out[k] = v
    return out


def threshold_effect(agg: dict, gold: np.ndarray, pred: np.ndarray) -> dict:
    """The rule answers NEI unless a probability passes theta. Counts what that costs and what it buys:
    blocked = S/R claims answered NEI although the gold label has the highest claim-level probability;
    saved = NEI claims answered NEI although S or R has the highest claim-level probability."""
    top = agg["P"].argmax(1)
    return {"n_claims": int(len(gold)), "n_wrong_label": int((pred != gold).sum()),
            "blocked": int(((gold != 2) & (pred == 2) & (top == gold)).sum()),
            "saved": int(((gold == 2) & (pred == 2) & (top != 2)).sum())}


def diagnosis(err: dict, verdict: dict) -> str:
    stage = err["stage"]
    text = f"Stage blamed by the error analysis: **{stage}**, i.e. {STAGE_TEXT.get(stage, stage)}."
    if stage == "calibration" and verdict.get("decision") == "argmax":
        text = (f"The annotators found no evidence that decides this claim, but the verifier answered {err['pred']} "
                f"with calibrated confidence {verdict['confidence']}.")
    elif stage == "calibration":
        text += f" The answer {err['pred']} had calibrated confidence {verdict['confidence']}, above tau = {verdict['tau']}."
    else:
        text += f" Given the annotated evidence instead (oracle substitution), the verifier answers {err['oracle_pred']}"
        text += " - so the retrieval side is to blame." if err["oracle_pred"] == err["gold"] and stage != "verifier" else "."
    if verdict.get("decision") == "argmax":
        return text + (" A sentence outside the annotated set decides the label confidently: possibly missing annotation."
                       if err.get("possible_annotation_gap") else "")
    best_p, theta, name = ((verdict["max_pc"], verdict["theta_c"], "contradiction") if err["gold"] == "REFUTES"
                           else (verdict["max_pe"], verdict["theta_e"], "entailment"))
    if stage == "verifier" and err["gold"] != LABELS[2] and verdict["raw_label"] == LABELS[2] and 0.5 < best_p <= theta:
        text += (f" The NLI model itself does lean the right way: its highest p({name}) is {best_p}, but the decision threshold tuned on "
                 f"validation is {theta}, so the rule answers NOT ENOUGH INFO. The threshold blocks this answer, not the model's reading.")
    if err.get("possible_annotation_gap"):
        text += " A sentence outside the annotated set decides the label confidently: possibly missing annotation."
    return text


def build_cache(cfg: dict, log) -> dict:
    from src.experiments.engine import describe
    from src.retrieval.common import (find_corpus_dir, find_output, find_splits_dir, load_claims, load_corpus, read_run,
                                      require_output, resolve_run, sentence_lookup)
    from src.utils import evidence_sets, read_jsonl
    from src.verify.evidence import NLICache, aggregate, concat_table, gold_indices, sentence_table

    dc = cfg["demo"]
    corpus = load_corpus(find_corpus_dir(cfg))
    texts = sentence_lookup(corpus)
    test = load_claims(find_splits_dir(cfg), dc["test_split"])
    by_id = {c["id"]: c for c in test}
    final = cfg.get("final_system")
    if final:  # fitted parameters and error sample from the error analysis of the final system, predictions from notebook 09
        best = final
        params = json.loads(require_output(cfg, "analysis_final", "metrics.json").read_text(encoding="utf-8"))["params"]
        saved_path = require_output(cfg, "improve", "predictions_after.jsonl")
        before = {p["id"]: p["predicted_label"] for p in read_jsonl(require_output(cfg, "improve", "predictions_before.jsonl"))}
    else:
        best = json.loads(require_output(cfg, "ablations", "best_config.json").read_text(encoding="utf-8"))
        params = json.loads(require_output(cfg, "ablations", "metrics.json").read_text(encoding="utf-8"))["best_test"]["params"]
        saved_path, before = require_output(cfg, "ablations", "predictions_best_test.jsonl"), None
    if best["aggregation"] != "rule" and not final:
        log.warning("The best configuration reads a concatenated premise; the demo shows per-sentence probabilities "
                    "and the per-sentence rule, so its verdicts may differ from the saved predictions.")
    saved = {p["id"]: p for p in read_jsonl(saved_path)}
    from src.eval.metrics import is_strictly_correct

    correct = {cid: is_strictly_correct(p["predicted_label"], p["predicted_evidence"], by_id[cid]["label"], by_id[cid]["evidence"])
               for cid, p in saved.items() if cid in by_id}
    chains = {r["id"]: r for r in read_jsonl(require_output(cfg, "chain", "chains_test.jsonl"))}
    chain_m = json.loads(require_output(cfg, "chain", "metrics.json").read_text(encoding="utf-8"))
    err_path = find_output(cfg, "analysis_final" if final else "analysis", "errors_examples.jsonl")
    errors = read_jsonl(err_path) if err_path else []
    runs = {name: read_run(require_output(cfg, resolve_run(cfg, name), "run_test.jsonl")) for name in ("bm25", "dense_ft", "auto")}
    model = cfg["verifiers"][best["verifier"]]["model"]
    cache = NLICache(cfg, _CachedOnly(model), log)

    # per-sentence probabilities of the best configuration on every test claim (all from the NLI cache)
    hop1_keys = {c["id"]: [(p, s) for p, s, _ in runs["auto"].get(c["id"], [])[:5]] for c in test}
    evid_all = {c["id"]: [(it["page_id"], it["sent_id"]) for it in chains[c["id"]]["chain"]] if best["source"] == "chain" and c["id"] in chains
                else hop1_keys[c["id"]] for c in test}
    table = sentence_table(evid_all, test, texts, cache)
    grounded = set()
    for label, col in (("SUPPORTS", "p_e"), ("REFUTES", "p_c")):
        sub = table[table["id"].isin([c["id"] for c in test if c["label"] == label])]
        for r in sub.loc[sub.groupby("id")[col].idxmax()].itertuples():
            if (r.page_id, int(r.sent_id)) in {tuple(x) for g in evidence_sets(by_id[r.id]) for x in g}:
                grounded.add(r.id)
    pred = np.array([LABELS.index(saved[c["id"]]["predicted_label"]) for c in test])
    effect = None  # the final system has no thresholds
    if not final:
        effect = threshold_effect(aggregate(table, test), gold_indices(test), pred)
        log.info(f"Threshold effect: {effect['blocked']:,} S/R claims answered NEI although the gold label has the highest probability (of "
                 f"{effect['n_wrong_label']:,} wrong labels); {effect['saved']:,} NEI claims answered right only because of the thresholds")

    picks = pick_claims(test, dc.get("claim_ids"), correct, grounded, hop1_keys, chains, errors, dc["failure_stage"], dc["max_words"], cfg["seed"], before)
    log.info(f"Demo claims: {picks}")
    entries = []
    for kind in KINDS:
        if kind == FIXED and not final:
            continue
        cid = picks.get(kind)
        if cid is None:
            log.warning(f"No claim found for '{kind}'; skipped.")
            continue
        c = by_id[cid]
        hop1 = runs["auto"].get(cid, [])
        row = chains.get(cid) or {"missing_link": True, "bridges": [], "chain": [
            {"hop": 1, "page_id": p, "sent_id": s, "text": texts.get((p, s), ""), "score": sc, "bridge": None} for p, s, sc in hop1[:5]]}
        evid = [(it["page_id"], it["sent_id"]) for it in row["chain"]] if best["source"] == "chain" else [(p, s) for p, s, _ in hop1[: best.get("k", 5)]]
        nli = nli_rows_from(sentence_table({cid: evid}, [c], texts, cache))
        if final:
            joined = concat_table({cid: evid}, [c], texts, cache)
            verdict = decide_joined(joined[["p_e", "p_c", "p_n"]].to_numpy()[0] if len(joined) else None, params)
        else:
            verdict = decide_one(nli, params, best["calibration"])
        entry = make_entry(c, kind, runs["bm25"].get(cid, []), runs["dense_ft"].get(cid, []), hop1, row, nli, verdict, texts,
                           evidence_sets(c), chain_m.get("threshold"), model, best["source"])
        entry["saved_prediction"] = saved.get(cid, {}).get("predicted_label")
        if entry["saved_prediction"] is not None and entry["saved_prediction"] != verdict["label"]:
            log.warning(f"Claim {cid}: demo verdict {verdict['label']} differs from the saved prediction {entry['saved_prediction']}")
        entry["grounded"] = cid in grounded
        if before:
            entry["label_before"] = before[cid]
        entry["hop2_role"] = hop2_role(c, hop1_keys[cid], row["chain"]) if c["label"] != LABELS[2] else None
        err = next((e for e in errors if e["id"] == cid), None)
        if err is not None:
            entry["diagnosis"] = diagnosis(err, verdict)
        entries.append(entry)
        log.info(f"[{kind}] {c['claim']} | gold {c['label']} | verdict {verdict['label']} ({verdict['confidence']}) | "
                 f"FEVER-correct {entry['verdict']['fever_correct']} | decided by annotated evidence {entry['grounded']} | hop 2 {entry['hop2_role']}")
    return {"threshold_effect": effect, "config": describe(best), "best": best, "params": params, "chain_threshold": chain_m.get("threshold"),
            "test_split": dc["test_split"], "nli_model": model, "entries": entries}


# --------------------------------------------------------------------------- live pipeline (models needed)
class LivePipeline:
    """The same steps for a new claim: BM25 (sparse re-implementation) + fine-tuned dense -> RRF -> rerank -> chain
    -> NLI -> verdict. Needs the fine-tuned model and corpus embeddings (notebook 04 output) and downloads the
    cross-encoder and NLI checkpoints from the Hugging Face Hub (Internet on), unless they are cached locally."""

    def __init__(self, cfg: dict, settings: dict, log):
        import pandas as pd

        from src.chain.two_hop import EntityFinder
        from src.data.page_bm25 import SparseBM25
        from src.retrieval import dense as D
        from src.retrieval.common import doc_text, find_corpus_dir, find_model_dir, load_corpus, resolve_run, sentence_lookup
        from src.verify.evidence import NLIScorer

        self.cfg, self.s, self.log = cfg, settings, log
        lc = cfg["live"]
        t0 = time.time()
        corpus_dir = find_corpus_dir(cfg)
        corpus = load_corpus(corpus_dir)
        self.texts = sentence_lookup(corpus)
        self.keys = list(zip(corpus["page_id"], corpus["sent_id"].astype(int)))
        lk = pd.read_parquet(corpus_dir / "sentences.parquet", columns=["page_id", "sent_id", "links"])
        self.links = {(p, int(s)): list(l) for p, s, l in zip(lk["page_id"], lk["sent_id"], lk["links"]) if l is not None and len(l)}
        self.bm25 = SparseBM25(lc["bm25_k1"], lc["bm25_b"]).fit([doc_text(p, t, sep=" ") for p, t in zip(corpus["page_id"], corpus["text"])])
        model, self.device = D.load_bi_encoder(find_model_dir(cfg, lc["dense_model"]), lc.get("fp16", True))
        self.encode = D.st_encoder(model, 64)
        self.index = D.FlatIndex(D.load_embeddings(cfg, lc["dense_run"], len(corpus)))
        self.use_rerank = resolve_run(cfg, "auto") == "rerank"
        self.rerank = cross_encoder_scorer_for(cfg)[0] if self.use_rerank else None
        self.ner = EntityFinder(lc["spacy_model"], log)
        v = cfg["verifiers"][settings["best"]["verifier"]]
        self.nli = NLIScorer(find_model_dir(cfg, v["model"]), v.get("fp16", True), v["max_length"], v["batch_size"], log)
        self.nli.logits(["Warm-up sentence."], ["Warm-up."])  # loads the model now, so the first claim is not slow
        log.info(f"Live pipeline ready in {time.time() - t0:.0f}s (device {self.device})")

    def run(self, claim_text: str, gold: dict | None = None) -> dict:
        from src.chain.two_hop import assemble_chain, hop2_search, pick_bridges
        from src.retrieval.common import doc_text
        from src.retrieval.hybrid import fuse_runs
        from src.retrieval.rerank import rerank_run
        from src.utils import clean_text, evidence_sets
        from src.verify.evidence import joined_premise, softmax

        lc, best = self.cfg["live"], self.s["best"]
        c = gold or {"id": -1, "claim": claim_text, "label": "unknown", "evidence": []}
        c = {**c, "id": -1}
        timings = {}
        t = time.time()
        bm = [(self.keys[j][0], self.keys[j][1], sc) for j, sc in self.bm25.search([claim_text], lc["top_k"])[0]]
        scores, idx = self.index.search(self.encode([clean_text(claim_text)]), lc["top_k"])
        dn = [(self.keys[j][0], self.keys[j][1], float(sc)) for sc, j in zip(scores[0], idx[0]) if j >= 0]
        timings["retrieval"] = time.time() - t
        t = time.time()
        fused = fuse_runs({-1: bm}, {-1: dn}, "rrf", lc["top_k"], lc["rrf_k"])
        if self.use_rerank:
            fused = rerank_run(fused, [c], self.texts, self.rerank, lc["rerank_top_n"])
        hop1 = fused[-1]
        h1 = [((p, s), sc) for p, s, sc in hop1[: lc["budget"]]]
        need = [k for k, _ in h1[: lc["bridge_from"]] if k not in self.links]
        ents = dict(zip(need, self.ner([self.texts.get(k, "") for k in need]))) if need else {}
        bridges = pick_bridges(claim_text, h1[: lc["bridge_from"]], self.links, ents, lambda k: k[0], lc["max_bridges"])
        cands = hop2_search([c], {-1: bridges}, {-1: {k for k, _ in h1}}, self.encode, self.index, self.keys, lc["search_k"])[-1]
        chain, missing = assemble_chain(h1, cands, self.s["chain_threshold"], lc["budget"], lc["hop2_k"])
        row = {"missing_link": missing, "bridges": bridges,
               "chain": [{"hop": h, "page_id": k[0], "sent_id": int(k[1]), "text": self.texts.get(k, ""), "score": round(float(s), 4), "bridge": b}
                         for h, k, s, b in chain]}
        timings["chain"] = time.time() - t
        t = time.time()
        evid = [(it["page_id"], it["sent_id"]) for it in row["chain"]] if best["source"] == "chain" else [k for k, _ in h1[: best.get("k", 5)]]
        final = best.get("decision") == "argmax"
        premises = [doc_text(p, self.texts[(p, s)]) for p, s in evid] + ([joined_premise(evid, self.texts)] if final and evid else [])
        probs = softmax(self.nli.logits(premises, [clean_text(claim_text)] * len(premises))) if evid else np.zeros((0, 3))
        nli = [{"page": p, "sent": int(s), "p_e": round(float(r[0]), 4), "p_c": round(float(r[1]), 4), "p_n": round(float(r[2]), 4)}
               for (p, s), r in zip(evid, probs)]
        timings["verifier"] = time.time() - t
        if final:
            verdict = decide_joined(probs[-1] if evid else None, self.s["params"])
        else:
            verdict = decide_one(nli, self.s["params"], best["calibration"])
        entry = make_entry(c, "live", bm, dn, hop1, row, nli, verdict, self.texts, evidence_sets(c) if gold else [],
                           self.s["chain_threshold"], self.s["nli_model"], best["source"])
        entry["timings_s"] = {k: round(v, 3) for k, v in timings.items()}
        return entry


def cross_encoder_scorer_for(cfg: dict):
    from src.retrieval.rerank import cross_encoder_scorer

    return cross_encoder_scorer({"rerank": cfg["rerank"]})


# --------------------------------------------------------------------------- views (markdown; used by demo.ipynb)
def _title(p: str) -> str:
    from src.utils import readable_title

    return readable_title(p)


def _readable(text: str) -> str:
    """Display form of a dump sentence: brackets for -LRB- / -LSB- tokens, no spaces inside brackets or before punctuation."""
    import re

    from src.utils import clean_text

    text = clean_text(text)
    text = re.sub(r"([(\[{]) ", r"\1", text)
    text = re.sub(r" ([)\]},.;:!?%])", r"\1", text)
    return re.sub(r" ('s|'|n't)\b", r"\1", text)


def _cut(text: str, n: int = 140) -> str:
    text = _readable(text).replace("|", "/")
    return text if len(text) <= n else text[: n - 1] + "…"


def view_header(e: dict) -> str:
    return f"### [{e['kind']}] {e['claim']}\n\nGold label: **{e['gold_label']}**"


def view_retrieval(e: dict) -> str:
    lines = ["| Rank | BM25 | Dense (fine-tuned MiniLM) |", "|---|---|---|"]
    for i in range(max(len(e["bm25"]), len(e["dense"]))):
        cells = []
        for col in ("bm25", "dense"):
            if i < len(e[col]):
                h = e[col][i]
                cells.append(f"{'**[GOLD]** ' if h['gold'] else ''}({_title(h['page'])}, {h['sent']}) {_cut(h['text'], 110)}")
            else:
                cells.append("")
        lines.append(f"| {i + 1} | {cells[0]} | {cells[1]} |")
    return "#### Step 1 · Retrieval: BM25 vs dense, top 5\n\n" + "\n".join(lines)


def view_chain(e: dict) -> str:
    ch = e["chain"]
    br = ", ".join(f"{b['entity']} ({'hyperlink' if b['source'] == 'link' else 'named entity'})" for b in ch["bridges"]) or "none found"
    lines = ["| Hop | Sentence | Score | Found via |", "|---|---|---|---|"]
    for it in ch["items"]:
        lines.append(f"| {it['hop']} | {'**[GOLD]** ' if it['gold'] else ''}({_title(it['page_id'])}, {it['sent_id']}) {_cut(it['text'])} | "
                     f"{it['score']:.3f} | {it['bridge'] or 'hybrid + rerank'} |")
    note = ("No hop-2 sentence passed the threshold, so the chain is the hop-1 top 5." if ch["missing_link"]
            else "Hop-2 sentences replace the last hop-1 sentences, so the chain keeps 5 sentences.")
    note += {"completes": " **Hop 2 completes the evidence:** the hop-1 top 5 alone does not hold a full annotated evidence set.",
             "adds": " Hop 2 adds an annotated sentence, but is not what completes the evidence."}.get(e.get("hop2_role"), "")
    return (f"#### Step 2 · Evidence chain\n\nBridge entities (from the top hop-1 sentences): {br}. Hop-2 threshold "
            f"(cosine, tuned on validation): {ch['threshold']}. {note}\n\n" + "\n".join(lines))


def view_nli(e: dict) -> str:
    lines = ["| Evidence sentence | p(entailment) | p(contradiction) | p(neutral) |", "|---|---|---|---|"]
    for r in e["nli"]["rows"]:
        lines.append(f"| {'**[GOLD]** ' if r['gold'] else ''}({_title(r['page'])}, {r['sent']}) | {r['p_e']:.3f} | {r['p_c']:.3f} | {r['p_n']:.3f} |")
    src = ("the 2-hop chain of step 2" if e["nli"]["evidence_source"] == "chain"
           else f"the 1-hop top 5 ({e['nli']['evidence_source']}), the best configuration on validation")
    if e["verdict"].get("decision") == "argmax":
        P = e["verdict"]["P"]
        lines.insert(2, f"| **All sentences read together (this decides the label)** | **{P[0]:.3f}** | **{P[1]:.3f}** | **{P[2]:.3f}** |")
        return (f"#### Step 3 · Verifier: RoBERTa-large, fine-tuned on FEVER\n\nEvidence read: {src}. The rows below the first show "
                "each sentence on its own. They help to explain the answer but do not decide it.\n\n" + "\n".join(lines))
    return (f"#### Step 3 · Verifier: {e['nli']['model']}, one call per evidence sentence\n\nEvidence read: {src}.\n\n"
            + "\n".join(lines))


def view_verdict(e: dict) -> str:
    v = e["verdict"]
    if v.get("decision") == "argmax":
        rule = "The label is the most probable class when the verifier reads all sentences together."
        calib = (f" Confidence after temperature scaling (T = {v['T']}): SUPPORTS {v['P_calibrated'][0]:.3f}, REFUTES {v['P_calibrated'][1]:.3f}, "
                 f"NOT ENOUGH INFO {v['P_calibrated'][2]:.3f}.")
        if e.get("label_before"):
            calib += f" The system before fine-tuning answered **{e['label_before']}**."
        return _verdict_text(e, rule + calib)
    rule = (f"max p(contradiction) = {v['max_pc']} {'>' if v['max_pc'] > v['theta_c'] else '<='} θc = {v['theta_c']}; "
            f"max p(entailment) = {v['max_pe']} {'>' if v['max_pe'] > v['theta_e'] else '<='} θe = {v['theta_e']} → rule label {v['raw_label']}.")
    calib = f" Calibrated confidence of the final label (temperature T = {v['T']}): {v['confidence']}."
    if v.get("tau") is not None and v["raw_label"] != LABELS[2]:
        calib += (f" The rule label had confidence {v['raw_confidence']}, below τ = {v['tau']}, so the answer becomes NOT ENOUGH INFO."
                  if v["abstained"] else f" It is at or above τ = {v['tau']}, so the label is kept.")
    elif v["raw_label"] == LABELS[2]:
        calib += " Neither threshold is passed, so the answer is NOT ENOUGH INFO (τ only applies to SUPPORTS / REFUTES answers)."
        if v["confidence"] < max(v["P_calibrated"]):
            calib += " The confidence is low because the rule, not the highest probability, chose this label."
    return _verdict_text(e, rule + calib)


def _verdict_text(e: dict, how: str) -> str:
    v = e["verdict"]
    ev = "; ".join(f"({_title(p)}, {s})" for p, s in v["evidence"]) or "none"
    outcome = ""
    if e["gold_label"] in LABELS:
        outcome = (f"\n\nGold label {e['gold_label']}: label {'right' if v['label'] == e['gold_label'] else 'wrong'}; "
                   f"counts for the FEVER score: {'yes' if v['fever_correct'] else 'no'}.")
    diag = f"\n\n**Diagnosis.** {e['diagnosis']}" if e.get("diagnosis") else ""
    return (f"#### Step 4 · Verdict: **{v['label']}** (confidence {v['confidence']})\n\n{how}\n\nEvidence returned "
            f"(page, sentence): {ev}.{outcome}{diag}")


STEPS = [("retrieval", view_retrieval), ("chain", view_chain), ("verifier", view_nli), ("verdict", view_verdict)]


def show(e: dict, display=None, max_seconds: float = 5.0) -> dict:
    """Render the four steps; returns the seconds each took (each must stay under max_seconds from the cache)."""
    out = display or (lambda md: print(md + "\n"))
    out(view_header(e))
    took = {}
    for name, fn in STEPS:
        t = time.perf_counter()
        md = fn(e)
        out(md)
        took[name] = round(time.perf_counter() - t, 4)
        assert took[name] < max_seconds, f"step {name} took {took[name]:.2f}s (limit {max_seconds}s)"
    return took


def find_cache(start: Path | None = None) -> Path:
    """outputs/demo/cache.json here or in an attached Kaggle dataset (the output of notebook 08 or 10)."""
    roots = [Path(start or "."), Path("/kaggle/input")]
    for root in roots:
        for direct in (root / "outputs" / "demo" / "cache.json", root / "docs" / "demo_cache.json"):
            if direct.exists():
                return direct
    for root in roots:
        if root.exists():
            for hit in root.rglob("cache.json"):
                if hit.parent.name == "demo":
                    return hit
    raise FileNotFoundError("outputs/demo/cache.json not found. Run notebook 10 (or `python -m src.demo`) and attach its output.")


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    from src.utils import load_config, save_json, set_seed, start_run

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/demo.yaml")
    parser.add_argument("--live-check", action="store_true", help="also run the live pipeline on the cached claims")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    run_dir, log = start_run(cfg)
    cache = build_cache(cfg, log)
    if args.live_check:
        live = LivePipeline(cfg, cache, log)
        agree = []
        for e in cache["entries"]:
            claim = next(c for c in _claims(cfg) if c["id"] == e["id"])
            le = live.run(e["claim"], gold=claim)
            same_label = le["verdict"]["label"] == e["verdict"]["label"]
            overlap = len({(h["page"], h["sent"]) for h in le["hybrid_rerank"]} & {(h["page"], h["sent"]) for h in e["hybrid_rerank"]})
            agree.append({"id": e["id"], "kind": e["kind"], "cached": e["verdict"]["label"], "live": le["verdict"]["label"],
                          "same_label": same_label, "hop1_overlap_of_5": overlap, "timings_s": le["timings_s"]})
            log.info(f"[live check] {e['kind']}: cached {e['verdict']['label']} vs live {le['verdict']['label']} | "
                     f"hop-1 overlap {overlap}/5 | step seconds {le['timings_s']}")
        cache["live_check"] = agree
    save_json(cache, run_dir / "cache.json")
    log.info(f"Demo cache with {len(cache['entries'])} claims written to {run_dir / 'cache.json'}")
    return 0


def _claims(cfg: dict) -> list[dict]:
    from src.retrieval.common import find_splits_dir, load_claims

    return load_claims(find_splits_dir(cfg), cfg["demo"]["test_split"])


if __name__ == "__main__":
    sys.exit(main())
