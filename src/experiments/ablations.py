"""Prompt 16 (all; M1 runs it): ablation tables, one factor changed at a time from the best configuration.

Run (GPU session; most NLI logits come from the cache of notebook 06):
    python -m src.experiments.ablations --config configs/ablations.yaml

1. Best configuration, chosen on VALIDATION only:
   retrieval = the Prompt 10 choice (reranked hybrid if the reranker was kept), top 5 sentences,
   verifier x aggregation = the pair with the best validation macro-F1 among {DeBERTa, RoBERTa-MNLI} x
   {rule, concatenated premise}; hops = 1 or 2, whichever has the higher validation FEVER score;
   calibration + NEI when unsure on.
2. From that configuration, change one factor at a time:
   retrieval method (BM25 / dense off the shelf / dense fine-tuned / hybrid / hybrid + rerank),
   top-K (5 / 10 / 20 / 50, on a fixed balanced subset because K = 50 means 50 NLI calls per claim),
   hops (1 / 2), reranking (off / on), verifier (DeBERTa / RoBERTa-MNLI, and an LLM vs the best NLI model
   on a 300-claim subset), aggregation (rule / concatenated premise), calibration (off / on).
3. Seeds: the best configuration rebuilt from dense models fine-tuned with seeds 42, 43 and 44 (hybrid
   fusion and rerank recomputed for each), reported as mean +/- std. A difference between two settings is
   called real only if it is larger than twice that std.
Test claims: the class-balanced 5k subset of shared-task dev (configs/ablations.yaml: ablation.test_split).
Outputs: outputs/tables/ablations.csv and .md, outputs/ablations/{metrics.json, best_config.json,
predictions_best_test.jsonl}.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

from src.experiments.engine import Engine, describe, stratified_subset
from src.retrieval.common import evaluate_run, find_output, resolve_run
from src.retrieval.hybrid import fuse_runs
from src.retrieval.rerank import cross_encoder_scorer, rerank_run
from src.utils import load_config, resolve, save_json, set_seed, start_run, write_jsonl
from src.verify.evidence import macro_f1_idx

METRICS = ["recall@10", "mrr", "sf_recall", "label_accuracy", "macro_f1", "fever_score", "ece", "ms_per_query"]


def row_from(factor: str, setting_name: str, res: dict, recall_k: int = 10, extra_ms: float | None = None) -> dict:
    sent = res["retrieval"].get("sentence", {})
    ms = res.get("retrieval_ms")
    return {
        "factor": factor, "setting": setting_name, "n_test": res["n_test"],
        "recall@10": sent.get(f"recall@{recall_k}"), "mrr": sent.get("mrr"),
        "sf_recall": res.get("sf_recall"), "label_accuracy": res["label_accuracy"], "macro_f1": res["macro_f1"],
        "fever_score": res["fever_score"], "ece": res["ece"],
        "ms_per_query": round(ms + (extra_ms or 0.0), 2) if ms is not None else None,
        "val_macro_f1": res["val_macro_f1"], "val_fever_score": res["val_fever_score"], "config": describe(res["setting"]),
    }


def bootstrap_gap(metric: str, ra: dict | None, rb: dict | None, n_boot: int = 1000, seed: int = 42):
    """95% paired-bootstrap interval of metric(a) - metric(b) over the test claims, or None when the two rows
    were not evaluated on the same claims (or the metric is not per-claim, e.g. ECE)."""
    if ra is None or rb is None or metric not in ("fever_score", "label_accuracy", "macro_f1"):
        return None
    if "_ids" not in ra or "_ids" not in rb or not np.array_equal(ra["_ids"], rb["_ids"]):
        return None
    n = len(ra["_ids"])
    idx = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    if metric == "fever_score":
        va, vb = ra["_correct"].astype(float), rb["_correct"].astype(float)
        diffs = va[idx].mean(1) - vb[idx].mean(1)
    elif metric == "label_accuracy":
        va, vb = (ra["_labels"] == ra["_gold"]).astype(float), (rb["_labels"] == rb["_gold"]).astype(float)
        diffs = va[idx].mean(1) - vb[idx].mean(1)
    else:
        g, la, lb = ra["_gold"], ra["_labels"], rb["_labels"]
        diffs = np.array([macro_f1_idx(g[i], la[i]) - macro_f1_idx(g[i], lb[i]) for i in idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)


def takeaway(rows: list[dict], metric: str, noise: dict, higher_is_better: bool = True) -> str:
    """One data-driven sentence: best setting, runner-up, and whether the gap is real.

    Real = larger than twice the std over fine-tuning seeds AND the 95% paired-bootstrap interval over test claims
    excludes 0. The seed std alone is not enough: the seeds change only the dense retriever, so it can be tiny
    while a gap of a few claims is still test-set noise."""
    vals = [r for r in rows if r.get(metric) is not None and not (isinstance(r[metric], float) and np.isnan(r[metric]))]
    if len(vals) < 2:
        return ""
    vals = sorted(vals, key=lambda r: r[metric], reverse=higher_is_better)
    best, second = vals[0], vals[1]
    gap = best[metric] - second[metric]
    if abs(gap) < 1e-9:
        return f"{best['setting']} and {second['setting']} tie on {metric} ({best[metric]:.4f})."
    text = (f"{best['setting']} is best on {metric} ({best[metric]:.4f}); next is {second['setting']} ({second[metric]:.4f}), "
            f"a gap of {abs(gap):.4f}")
    std = noise.get(metric)
    std = None if std is None or np.isnan(std) else std
    ci = bootstrap_gap(metric, best.get("_res"), second.get("_res"))
    parts = []
    if std is not None:
        parts.append(f"{'larger than' if abs(gap) > 2 * std else 'within'} twice the seed std ({2 * std:.4f})")
    if ci is not None:
        parts.append(f"95% bootstrap interval of the gap over test claims [{ci[0]:+.4f}, {ci[1]:+.4f}]")
    if not parts:
        return text + "."
    real = (std is None or abs(gap) > 2 * std) and (ci is None or ci[0] > 0 or ci[1] < 0)
    return text + "; " + "; ".join(parts) + f". Real difference: {'yes' if real else 'no'}."


def measure_verifier_ms(eng: Engine, verifier: str, aggregation: str, claims: list[dict], k: int, n: int) -> float:
    """Wall-clock ms per claim for the verifier on k sentences, bypassing the cache (scores are recomputed)."""
    from src.retrieval.common import doc_text
    from src.utils import clean_text

    scorer = eng.cache(verifier).scorer
    sample = claims[:n]
    evid = eng.evidence(resolve_run(eng.cfg, "auto"), "test", sample, k)
    joined = aggregation == "concat" or eng.cfg["verifiers"][verifier]["kind"] == "llm"
    def one(c):
        sents = [doc_text(p, eng.texts[(p, s)]) for p, s in evid[c["id"]] if (p, s) in eng.texts]
        if not sents:
            return
        prem = [" ".join(sents)] if joined else sents
        scorer.logits(prem, [clean_text(c["claim"])] * len(prem))
    one(sample[0])  # warm-up
    t0 = time.perf_counter()
    for c in sample:
        one(c)
    return 1000 * (time.perf_counter() - t0) / len(sample)


def seed_runs(eng: Engine, cfg: dict, log) -> list[str]:
    """Build hybrid (+ rerank) runs for each fine-tuning seed on the val and test claims; returns the run names."""
    A = cfg["ablation"]
    rerank = resolve_run(cfg, "auto") == "rerank"
    score_fn = None
    names = []
    for seed, dense_name in A["seed_runs"].items():
        if find_output(cfg, dense_name, "run_test.jsonl") is None:
            log.warning(f"Seed {seed}: {dense_name}/run_test.jsonl not found; this seed is skipped.")
            continue
        runs = {}
        for sp in ("val", "test"):
            claims = eng.claims[sp]
            ids = {c["id"] for c in claims}
            b = {cid: h for cid, h in eng.run("bm25", sp).items() if cid in ids}
            d = {cid: h for cid, h in eng.run(dense_name, sp).items() if cid in ids}
            fused = fuse_runs(b, d, "rrf", 100, 60)
            if rerank:
                if score_fn is None:
                    score_fn, _ = cross_encoder_scorer({"rerank": cfg["rerank"]})
                fused = rerank_run(fused, claims, eng.texts, score_fn, cfg["rerank"]["top_n"])
            runs[sp] = fused
        name = f"seed{seed}"
        eng.add_run(name, runs)
        names.append(name)
        log.info(f"Seed {seed}: rebuilt {'reranked ' if rerank else ''}hybrid runs from {dense_name}")
    return names


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/ablations.yaml")
    parser.add_argument("--skip-llm", action="store_true")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    run_dir, log = start_run(cfg)
    A = cfg["ablation"]
    eng = Engine(cfg, log)
    base_source = resolve_run(cfg, "auto")
    results: dict = {}

    def ev(key, setting, **kw):
        if key not in results:
            results[key] = eng.evaluate(setting, **kw)
        return results[key]

    # ---- 1. best configuration on validation
    log.info("=" * 80 + "\nChoosing the best configuration on validation")
    sel = []
    for verifier in A["select_verifiers"]:
        for aggregation in ("rule", "concat"):
            s = {"source": base_source, "k": 5, "verifier": verifier, "aggregation": aggregation, "calibration": True}
            sel.append((ev(f"sel|{verifier}|{aggregation}", s)["val_macro_f1"], verifier, aggregation))
    _, best_verifier, best_agg = max(sel)
    base = {"source": base_source, "k": 5, "verifier": best_verifier, "aggregation": best_agg, "calibration": True}
    one_hop = ev(f"sel|{best_verifier}|{best_agg}", base)
    two_hop = ev("hops|2", {**base, "source": "chain"})
    best = base if one_hop["val_fever_score"] >= two_hop["val_fever_score"] else {**base, "source": "chain"}
    log.info(f"BEST (validation): {describe(best)}")
    save_json(best, run_dir / "best_config.json")
    best_res = eng.evaluate(best, keep=True)
    write_jsonl(best_res["_preds"], run_dir / "predictions_best_test.jsonl")
    one_hop_base = {**best, "source": base_source}  # factors that change the retriever start from 1 hop

    rows: list[dict] = []
    groups: dict = {}

    def add(factor, name, res, **kw):
        r = row_from(factor, name, res, **kw)
        r["_res"] = res  # per-claim arrays for the bootstrap; not written out
        rows.append(r)
        groups.setdefault(factor, []).append(r)

    # ---- 2. one factor at a time
    for src, label in A["retrievers"].items():
        add("Retrieval method", label, ev(f"ret|{src}", {**one_hop_base, "source": src}))

    sub_test = stratified_subset(eng.claims["test"], A["topk_subset"], cfg["seed"])
    sub_val = stratified_subset(eng.claims["val"], A["topk_subset"], cfg["seed"])
    for k in A["top_k"]:
        res = ev(f"topk|{k}", {**one_hop_base, "k": k}, val=sub_val, test=sub_test)
        full = eng.run(base_source, "test")
        rk = evaluate_run({c["id"]: full.get(c["id"], []) for c in eng.claims["test"]}, eng.claims["test"], ks=(k,))
        res = {**res, "retrieval": rk}
        ms = measure_verifier_ms(eng, best["verifier"], best["aggregation"], sub_test, k, A["latency_claims"])
        add("Top-K", f"K = {k}", res, recall_k=k, extra_ms=ms)
        groups["Top-K"][-1]["verifier_ms"] = round(ms, 2)

    add("Hops", "1 hop", ev("hops|1", one_hop_base))
    add("Hops", "2 hops", ev("hops|2", {**one_hop_base, "source": "chain"}))
    add("Reranking", "off (hybrid RRF)", ev("ret|hybrid", {**one_hop_base, "source": "hybrid"}))
    add("Reranking", "on (cross-encoder top 50)", ev("ret|rerank", {**one_hop_base, "source": "rerank"}))
    for v in A["select_verifiers"]:
        add("Verifier", cfg["verifiers"][v]["label"], ev(f"ver|{v}", {**best, "verifier": v}))
    if A.get("llm_verifier") and not args.skip_llm:
        lt, lv = stratified_subset(eng.claims["test"], A["llm_claims"], cfg["seed"]), stratified_subset(eng.claims["val"], A["llm_claims"], cfg["seed"])
        add("Verifier (300-claim subset)", cfg["verifiers"][best["verifier"]]["label"], ev("llm|nli", best, val=lv, test=lt))
        add("Verifier (300-claim subset)", cfg["verifiers"][A["llm_verifier"]]["label"],
            ev("llm|llm", {**best, "verifier": A["llm_verifier"], "aggregation": "concat"}, val=lv, test=lt))
    add("Aggregation", "rule (per sentence)", ev("agg|rule", {**best, "aggregation": "rule"}))
    add("Aggregation", "concatenated premise", ev("agg|concat", {**best, "aggregation": "concat"}))
    add("Calibration", "off", ev("cal|off", {**best, "calibration": False}))
    add("Calibration", "on (T + NEI when unsure)", ev("cal|on", best))

    # ---- 3. seeds
    seed_rows = []
    for name in seed_runs(eng, cfg, log):
        # Seeds vary the dense model, so they are compared on the 1-hop evidence of that seed's retriever.
        seed_rows.append(row_from("Seeds", name, eng.evaluate({**one_hop_base, "source": name})))
    noise = {}
    if len(seed_rows) >= 2:
        for m in ("recall@10", "mrr", "label_accuracy", "macro_f1", "fever_score"):
            vals = np.array([r[m] for r in seed_rows], float)
            noise[m] = float(vals.std(ddof=1))
        mean_row = {"factor": "Seeds", "setting": f"best config, {len(seed_rows)} seeds: mean", "n_test": seed_rows[0]["n_test"],
                    **{m: float(np.mean([r[m] for r in seed_rows])) for m in noise}}
        std_row = {"factor": "Seeds", "setting": f"best config, {len(seed_rows)} seeds: std", "n_test": seed_rows[0]["n_test"], **noise}
        rows += seed_rows + [mean_row, std_row]
        log.info("Seed std: " + ", ".join(f"{m} {v:.4f}" for m, v in noise.items()))
    else:
        log.warning("Fewer than 2 seeds available: no mean +/- std, takeaways cannot judge which gaps are real.")
        rows += seed_rows

    # ---- takeaways
    primary = {"Retrieval method": "fever_score", "Top-K": "fever_score", "Hops": "fever_score", "Reranking": "fever_score",
               "Verifier": "macro_f1", "Verifier (300-claim subset)": "macro_f1", "Aggregation": "macro_f1", "Calibration": "ece"}
    takeaways = {}
    for factor, grp in groups.items():
        metric = primary[factor]
        takeaways[factor] = takeaway(grp, metric, noise, higher_is_better=(metric != "ece"))
        if factor == "Top-K":
            ms = ", ".join(f"K={r['setting'].split()[-1]}: {r['verifier_ms']} ms" for r in grp)
            takeaways[factor] += f" Verifier time per claim grows with K ({ms})."
        if factor == "Calibration":
            on, off = grp[1], grp[0]
            takeaways[factor] += f" Macro-F1 {off['macro_f1']:.4f} -> {on['macro_f1']:.4f}, FEVER {off['fever_score']:.4f} -> {on['fever_score']:.4f}."
        log.info(f"TAKEAWAY {factor}: {takeaways[factor]}")
    for r in rows:
        r["takeaway"] = ""
    seen = set()
    for r in rows:
        if r["factor"] in takeaways and r["factor"] not in seen:
            r["takeaway"] = takeaways[r["factor"]]
            seen.add(r["factor"])

    # ---- write
    out_dir = resolve(cfg["paths"]["outputs_dir"]) / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "ablations.csv", index=False)

    def f(v):
        return "" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.4f}" if isinstance(v, float) else str(v))

    head = "| Factor | Setting | Claims | Recall@10 | MRR | SF recall | Label acc. | Macro-F1 | FEVER score | ECE | ms/query |"
    lines = [head, "|" + "---|" * 11]
    for r in rows:
        lines.append(f"| {r['factor']} | {r['setting']} | {r.get('n_test', '')} | {f(r.get('recall@10'))} | {f(r.get('mrr'))} | "
                     f"{f(r.get('sf_recall'))} | {f(r.get('label_accuracy'))} | {f(r.get('macro_f1'))} | {f(r.get('fever_score'))} | "
                     f"{f(r.get('ece'))} | {f(r.get('ms_per_query'))} |")
    notes = [f"Best configuration (chosen on validation): {describe(best)}.",
             f"Test claims: {eng.test_split} ({len(eng.claims['test']):,}); Top-K rows use a balanced {A['topk_subset']:,}-claim subset, "
             "and their Recall@10 column holds Recall@K on all test claims. SF recall = supporting-fact recall of the 5 predicted sentences.",
             "ms/query = retriever latency measured by its own script; Top-K rows add the verifier's measured time per claim.",
             "A gap is called real only if it is larger than twice the standard deviation over the fine-tuning seeds AND its "
             "95% paired-bootstrap interval over the test claims (1,000 resamples) excludes 0."]
    md = "# Ablations\n\n" + "\n".join(lines) + "\n\n## Takeaways\n\n" + "\n".join(f"- **{k}**: {v}" for k, v in takeaways.items()) + \
         "\n\n## Notes\n\n" + "\n".join(f"- {n}" for n in notes) + "\n"
    (out_dir / "ablations.md").write_text(md, encoding="utf-8")
    log.info("\n" + md)
    clean = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in results.items()}
    save_json({"best": best, "noise": noise, "takeaways": takeaways, "rows": rows, "results": clean,
               "best_test": {k: v for k, v in best_res.items() if not k.startswith("_")}}, run_dir / "metrics.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
