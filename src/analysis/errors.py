"""Prompt 17 (all): error analysis by oracle substitution.

Run (after Prompt 16, which writes outputs/ablations/best_config.json; uses the NLI cache):
    python -m src.analysis.errors --config configs/errors.yaml

1. The best configuration is re-run on the test claims (from the cache). A prediction is wrong if it does
   not count for the FEVER score: wrong label, or right SUPPORTS/REFUTES label without a complete annotated
   evidence set in the first 5 sentences.
2. 50 wrong predictions are sampled, stratified by gold label, seed 42.
3. Each error is attributed to the FIRST stage whose correct input fixes it, in pipeline order:
   - retriever: no annotated evidence page among the first-stage candidates (hybrid top 50, the rerank pool);
   - fusion / rerank: an annotated page was among the candidates, but no complete evidence set reached the top 5;
   - evidence chain: the claim needs two pages, the top 5 hold annotated evidence from one of them (hop 1
     right) but not the other (hop 2 missing);
   - verifier: the label is wrong although the evidence was right, or the verifier is still wrong when given
     the annotated evidence instead (oracle substitution);
   - calibration: a confident SUPPORTS/REFUTES answer on a NOT ENOUGH INFO claim (abstention did not fire).
   For a SUPPORTS/REFUTES claim with missing evidence, the verifier is first re-run on the annotated evidence:
   if it is then right, the error is a retrieval-side error (retriever / fusion-rerank / chain); if not, it
   is a verifier error.
4. Possible annotation problems: label right, evidence "wrong", but the verifier found a sentence that
   decides the label with probability >= 0.9. Such sentences may be valid evidence the annotators did not list;
   they are flagged for reading by hand.
The same attribution is also applied to every wrong prediction, so the 50-claim shares can be compared with
the full distribution.
With configs/errors_final.yaml the same analysis runs on the final system (verifier fine-tuned on FEVER, notebook 10).
It must reproduce the predictions saved by notebook 09. Two tables are added: failures per stage before and after, and
the final verifier with each retrieval method. Outputs then go to outputs/analysis_final/ and tables/*_final.md.
Outputs: outputs/tables/errors.md, outputs/analysis/errors_examples.md and .jsonl, outputs/analysis/metrics.json.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter

import numpy as np

from src.eval.metrics import is_strictly_correct
from src.experiments.ablations import bootstrap_gap
from src.experiments.engine import Engine, describe
from src.retrieval.common import require_output
from src.utils import evidence_sets, load_config, read_jsonl, readable_title, resolve, save_json, set_seed, start_run, write_jsonl
from src.verify.calibrate import apply
from src.verify.evidence import INDEX_OF, LABEL_OF, aggregate, oracle_evidence

STAGES = ["retriever", "fusion / rerank", "evidence chain", "verifier", "calibration"]


def attribute(claim: dict, pred_label: str, evid: list, candidate_pages: set, oracle_label: str | None) -> str:
    """Stage blamed for one wrong prediction (see the module docstring)."""
    if claim["label"] == "NOT ENOUGH INFO":
        return "calibration"
    sets = evidence_sets(claim)
    top = {tuple(x) for x in evid[:5]}
    complete = any(all(tuple(s) in top for s in g) for g in sets)
    if complete:
        return "verifier"                       # evidence right, label wrong
    if pred_label != claim["label"] and oracle_label is not None and oracle_label != claim["label"]:
        return "verifier"                       # wrong even with the annotated evidence
    gold_pages = {p for g in sets for p, _ in g}
    if not gold_pages & candidate_pages:
        return "retriever"
    for g in sets:
        pages = {p for p, _ in g}
        found = {p for p, s in g if (p, s) in top}
        if len(pages) >= 2 and found and found != pages:
            return "evidence chain"
    return "fusion / rerank"


def stratified_sample(items: list[dict], key: str, n: int, seed: int) -> list[dict]:
    """n items, as equal as possible per value of item[key], seeded."""
    groups: dict = {}
    for it in items:
        groups.setdefault(it[key], []).append(it)
    labels = sorted(groups)
    rng = random.Random(seed)
    out = []
    quota = {lab: n // len(labels) + (1 if i < n % len(labels) else 0) for i, lab in enumerate(labels)}
    spare = 0
    for lab in labels:  # a short group gives its unused quota to the others
        take = min(quota[lab], len(groups[lab]))
        spare += quota[lab] - take
        out += rng.sample(groups[lab], take)
    rest = [it for lab in labels for it in groups[lab] if it not in out]
    out += rng.sample(rest, min(spare, len(rest)))
    return out


def check_reproduces(saved: list[dict], test: list[dict], labels: np.ndarray, max_share: float, log) -> None:
    """The recomputed labels must be the ones notebook 09 reported (a few fp16 borderline labels may differ)."""
    by_id = {p["id"]: p["predicted_label"] for p in saved}
    differ = sum(by_id[c["id"]] != LABEL_OF[l] for c, l in zip(test, labels))
    log.info(f"Check: {len(test) - differ:,} of {len(test):,} labels equal the predictions saved by notebook 09")
    assert differ <= max_share * len(test), f"the final system does not reproduce notebook 09 ({differ} labels differ)"


def stages_before_after(before: dict, counts: Counter, n_wrong: int, n_test: int) -> str:
    """Failures per stage for the system before and after the verifier was fine-tuned (all wrong predictions)."""
    b, nb = before["all_counts"], before["n_wrong"]
    assert before["n_test"] == n_test, "before and after were analysed on different claims"
    lines = [f"# Failures per stage, before and after fine-tuning the verifier ({n_test:,} claims)", "",
             "| Stage | Before | After | Change |", "|---|---|---|---|"]
    for st in STAGES:
        x, y = b.get(st, 0), counts[st]
        lines.append(f"| {st} | {x:,} ({x / max(nb, 1):.1%}) | {y:,} ({y / max(n_wrong, 1):.1%}) | {y - x:+,} |")
    lines.append(f"| **All wrong predictions** | {nb:,} | {n_wrong:,} | {n_wrong - nb:+,} |")
    return "\n".join(lines) + "\n\n\"calibration\" = a NOT ENOUGH INFO claim answered SUPPORTS or REFUTES, in both systems.\n"


def compare_sources(eng: Engine, best: dict, res: dict, sources: list[str]) -> tuple[str, list[dict]]:
    """The final verifier with the evidence of each retrieval method. The system itself is not chosen again here."""
    lines = [f"# Final verifier with each retrieval method ({res['n_test']:,} claims)", "",
             "| Evidence | Label accuracy | Macro-F1 | FEVER score | FEVER score, final system minus this row (95% interval) |", "|---|---|---|---|---|"]
    out = []
    for src in [*sources, best["source"]]:
        r = res if src == best["source"] else eng.evaluate({**best, "source": src})
        ci = None if r is res else bootstrap_gap("fever_score", res, r)
        gap = "final system" if ci is None else f"{res['fever_score'] - r['fever_score']:+.4f} ({ci[0]:+.4f} to {ci[1]:+.4f})"
        lines.append(f"| {src} top {best['k']} | {r['label_accuracy']:.4f} | {r['macro_f1']:.4f} | {r['fever_score']:.4f} | {gap} |")
        out.append({"source": src, **{m: r[m] for m in ("label_accuracy", "macro_f1", "fever_score", "ece")}, "final_minus_row_ci95": ci})
    return "\n".join(lines) + ("\n\nThe verifier was trained once, on reranked one-hop evidence, and is not retrained per row. "
                               "T is refitted on validation for each row.\n"), out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/errors.yaml")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    run_dir, log = start_run(cfg)
    ec = cfg["errors"]
    eng = Engine(cfg, log)
    final = cfg.get("final_system")  # configs/errors_final.yaml; otherwise the best configuration of Prompt 16
    best = final or json.loads(require_output(cfg, "ablations", "best_config.json").read_text(encoding="utf-8"))
    suffix = "_final" if final else ""
    log.info(f"Best configuration: {describe(best)}")
    res = eng.evaluate(best, keep=True)
    test = eng.claims["test"]
    labels, conf, evid, table = res["_labels"], res["_conf"], res["_evid"], res["_table"]
    if final:
        check_reproduces(read_jsonl(require_output(cfg, "improve", "predictions_after.jsonl")), test, labels, ec["max_label_differences"], log)

    # oracle substitution: same verifier, same fitted thresholds / T / tau, annotated evidence
    oracle_ev = oracle_evidence(test, eng.texts, eng.pages, eng.run("bm25", "test"), 5, 2, cfg["seed"])
    oracle_agg = aggregate(eng.table(oracle_ev, test, best["verifier"], best["aggregation"]), test)
    oracle_labels = apply(oracle_agg, res["params"], use_tau=best["calibration"])[0]
    # Per-sentence probabilities of the same verifier (already cached by Prompt 16), to find the decisive sentence
    # even when the best configuration reads the evidence as one concatenated premise.
    table = table if best["aggregation"] == "rule" else eng.table(evid, test, best["verifier"], "rule")

    candidates = eng.run(ec["candidates_run"], "test")
    wrong = []
    for i, c in enumerate(test):
        pred = LABEL_OF[labels[i]]
        if is_strictly_correct(pred, evid.get(c["id"], []), c["label"], c["evidence"]):
            continue
        cand_pages = {p for p, _, _ in candidates.get(c["id"], [])[: ec["candidates_k"]]}
        stage = attribute(c, pred, evid.get(c["id"], []), cand_pages, LABEL_OF[oracle_labels[i]])
        # decisive sentence for the predicted label (per-sentence verifier) and the annotation-gap flag
        decisive, p_dec = None, None
        col = {"SUPPORTS": "p_e", "REFUTES": "p_c"}.get(pred)
        if col:
            rows = table[table["id"] == c["id"]]
            if len(rows):
                top = rows.loc[rows[col].idxmax()]
                decisive, p_dec = (top["page_id"], int(top["sent_id"])), float(top[col])
        gold_sents = {x for g in evidence_sets(c) for x in g}
        flag = bool(pred == c["label"] and p_dec is not None and p_dec >= ec["annotation_flag_prob"] and decisive not in gold_sents)
        wrong.append({
            "id": c["id"], "claim": c["claim"], "gold": c["label"], "pred": pred, "label_right": pred == c["label"],
            "confidence": round(float(conf[i]), 4), "oracle_pred": LABEL_OF[oracle_labels[i]], "stage": stage,
            "possible_annotation_gap": flag,
            "evidence": [{"page": p, "sent": s, "text": eng.texts.get((p, s), ""), "gold": (p, s) in gold_sents} for p, s in evid.get(c["id"], [])[:5]],
            "gold_evidence": [{"page": p, "sent": s, "text": eng.texts.get((p, s), "")} for p, s in sorted(gold_sents)][:4],
            "decisive_sentence": {"page": decisive[0], "sent": decisive[1], "prob": round(p_dec, 4),
                                  "text": eng.texts.get(decisive, "")} if decisive else None,
        })
    log.info(f"Wrong predictions (not FEVER-correct): {len(wrong):,} of {len(test):,}; "
             f"label wrong {sum(not w['label_right'] for w in wrong):,}, label right but evidence incomplete {sum(w['label_right'] for w in wrong):,}")

    sample = stratified_sample(wrong, "gold", ec["n_sample"], cfg["seed"])
    counts, all_counts = Counter(w["stage"] for w in sample), Counter(w["stage"] for w in wrong)
    lines = [f"| Stage | Count (of {len(sample)}) | Share | Share of all wrong predictions | Example |", "|---|---|---|---|---|"]
    examples = {}
    for st in STAGES:
        ex = next((w for w in sample if w["stage"] == st), None)
        examples[st] = ex
        text = f"[{ex['gold']} → {ex['pred']}] {ex['claim']}" if ex else ""
        lines.append(f"| {st} | {counts[st]} | {counts[st] / max(len(sample), 1):.0%} | {all_counts[st] / max(len(wrong), 1):.1%} | {text} |")
    flagged = [w for w in sample if w["possible_annotation_gap"]]
    md = (f"# Error analysis by oracle substitution\n\nBest configuration: {describe(best)}. Test claims: {eng.test_split} ({len(test):,}); "
          f"wrong predictions: {len(wrong):,} ({len(wrong) / len(test):.1%}). Sample: {len(sample)} wrong predictions stratified by gold label "
          f"({dict(Counter(w['gold'] for w in sample))}), seed {cfg['seed']}.\n\n" + "\n".join(lines) +
          f"\n\nPossible annotation problems in the sample: {len(flagged)} (label right, a sentence outside the annotated set decides it with "
          f"probability >= {ec['annotation_flag_prob']}). In all wrong predictions: {sum(w['possible_annotation_gap'] for w in wrong):,}.\n")
    out_tables = resolve(cfg["paths"]["outputs_dir"]) / "tables"
    out_tables.mkdir(parents=True, exist_ok=True)
    (out_tables / f"errors{suffix}.md").write_text(md, encoding="utf-8")
    log.info("\n" + md)

    # examples file for the report
    ex_lines = [f"# Error examples ({len(sample)}-claim sample)\n"]
    for w in sorted(sample, key=lambda w: (STAGES.index(w["stage"]), w["gold"])):
        ex_lines.append(f"## {w['stage']}: [{w['gold']} → {w['pred']}] {w['claim']}\n")
        ex_lines.append(f"Confidence {w['confidence']}; verifier on annotated evidence: {w['oracle_pred']}"
                        + ("; **possible annotation gap**" if w["possible_annotation_gap"] else "") + "\n")
        ex_lines.append("Predicted evidence:")
        ex_lines += [f"- {'[GOLD] ' if e['gold'] else ''}({readable_title(e['page'])}, {e['sent']}) {e['text'][:200]}" for e in w["evidence"]]
        if w["gold_evidence"]:
            ex_lines.append("\nAnnotated evidence:")
            ex_lines += [f"- ({readable_title(e['page'])}, {e['sent']}) {e['text'][:200]}" for e in w["gold_evidence"]]
        ex_lines.append("")
    analysis_dir = resolve(cfg["paths"]["outputs_dir"]) / f"analysis{suffix}"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    (analysis_dir / "errors_examples.md").write_text("\n".join(ex_lines), encoding="utf-8")
    write_jsonl(sample, analysis_dir / "errors_examples.jsonl")
    extra = {}
    if final:
        before_path = require_output(cfg, "analysis", "metrics.json")
        stages = stages_before_after(json.loads(before_path.read_text(encoding="utf-8")), all_counts, len(wrong), len(test))
        sources, extra["sources"] = compare_sources(eng, best, res, ec["compare_sources"])
        (out_tables / "errors_before_after.md").write_text(stages, encoding="utf-8")
        (out_tables / "retrieval_final.md").write_text(sources, encoding="utf-8")
        log.info("\n" + stages + "\n" + sources)
    save_json({**extra, "params": res["params"], "best": best, "n_test": len(test), "n_wrong": len(wrong), "sample_counts": dict(counts), "all_counts": dict(all_counts),
               "n_flagged_sample": len(flagged), "n_flagged_all": sum(w["possible_annotation_gap"] for w in wrong),
               "oracle_accuracy": float(np.mean([INDEX_OF[c["label"]] == l for c, l in zip(test, oracle_labels)]))},
              analysis_dir / "metrics.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
