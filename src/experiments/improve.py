"""Before / after comparison for the fine-tuned verifier (M4; M1 integrates).

Run (after src.verify.finetune_nli; needs the outputs of notebooks 02, 04, 05, 07):
    python -m src.experiments.improve --config configs/improve.yaml

Only the verifier changes. Every row reads the same 5 evidence sentences per claim (the two-hop chain), so a
difference in the table comes from the verifier and not from retrieval.
- Before: the best configuration of Prompt 16 (RoBERTa-large-MNLI per sentence + threshold rule + calibration). It is
  recomputed here, and its labels on the 5k subset must equal the predictions saved by notebook 07.
- Step 1: RoBERTa fine-tuned on FEVER reads the 5 sentences together; the label is the most probable class. No
  thresholds are needed.
- Step 2: step 1 + temperature scaling. T is fitted on validation with the three classes weighted equally, as in the
  balanced FEVER dev set. T is fitted to the same distribution that gives the label, which fixes the mismatch of the
  earlier calibration. Labels do not change, only the confidence.
Decision rule, fixed before the run: adopt the new verifier only if it beats "before" on VALIDATION in both macro-F1
and FEVER score. Test results are reported either way.

Also reported
- paired bootstrap interval of each gap, and the spread over the fine-tuning seeds that are available;
- claims fixed and claims broken, per gold label;
- two checks that the new verifier reads the evidence and does not just guess from the claim's wording:
  (a) accuracy on the claims the claim-only model gets wrong; (b) each claim is shown another claim's evidence, where
  NOT ENOUGH INFO is the only justified answer.
Outputs: outputs/tables/improvements.{md,csv}, outputs/improve/{metrics.json, changed_claims.jsonl,
predictions_before.jsonl, predictions_after.jsonl}.
"""
from __future__ import annotations

import argparse
import json
import random
import sys

import numpy as np
import pandas as pd

from src.eval.metrics import fever_score, is_strictly_correct
from src.experiments.ablations import bootstrap_gap
from src.experiments.engine import Engine, describe
from src.pipeline import decide, end_to_end_metrics, predictions
from src.retrieval.common import find_model_dir, find_output, find_splits_dir, load_claims, require_output
from src.utils import LABELS, load_config, read_jsonl, resolve, save_json, set_seed, start_run, write_jsonl
from src.verify.calibrate import claim_logits, confidence
from src.verify.evidence import INDEX_OF, aggregate, classification_report, gold_indices, macro_f1_idx, softmax

METRICS = ("label_accuracy", "macro_f1", "fever_score", "ece")


def fit_temperature_balanced(z: np.ndarray, y: np.ndarray) -> float:
    """T minimising the validation NLL averaged per class, so each class counts equally."""
    from scipy.optimize import minimize_scalar

    def loss(lt: float) -> float:
        logp = np.log(np.clip(softmax(z / np.exp(lt))[np.arange(len(y)), y], 1e-12, None))
        return float(-np.mean([logp[y == k].mean() for k in np.unique(y)]))

    return float(np.exp(minimize_scalar(loss, bounds=(-3.0, 3.0), method="bounded").x))


def result(claims: list[dict], labels: np.ndarray, conf: np.ndarray, evid: dict, log) -> dict:
    """Metrics plus the per-claim arrays needed for the paired bootstrap."""
    preds = predictions(claims, labels, evid)
    gold = gold_indices(claims)
    correct = np.array([is_strictly_correct(p["predicted_label"], p["predicted_evidence"], c["label"], c["evidence"]) for p, c in zip(preds, claims)])
    return {**end_to_end_metrics(preds, labels, conf, claims, log), "per_class_f1": classification_report(gold, labels)["per_class_f1"],
            "n": len(claims), "n_wrong_label": int((labels != gold).sum()), "n_incomplete_evidence": int(((labels == gold) & ~correct).sum()),
            "_ids": np.array([c["id"] for c in claims]), "_gold": gold, "_labels": labels, "_correct": correct}


def public(r: dict) -> dict:
    return {k: v for k, v in r.items() if not k.startswith("_")}


def swapped_evidence(evid: dict, claims: list[dict], seed: int) -> dict:
    """Each claim gets the evidence of another random claim (a cyclic shift of a shuffled order, so never its own)."""
    ids = [c["id"] for c in claims]
    random.Random(seed).shuffle(ids)
    return {a: evid.get(b, []) for a, b in zip(ids, ids[1:] + ids[:1])}


def changes(before: dict, after: dict) -> dict:
    """Claims whose strict FEVER correctness changed, per gold label."""
    fixed, broken = after["_correct"] & ~before["_correct"], before["_correct"] & ~after["_correct"]
    return {"fixed": int(fixed.sum()), "broken": int(broken.sum()),
            **{f"{n}_{LABELS[k]}": int((m & (before["_gold"] == k)).sum()) for n, m in (("fixed", fixed), ("broken", broken)) for k in range(3)}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/improve.yaml")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    run_dir, log = start_run(cfg)
    ic, fc = cfg["improve"], cfg["finetune_nli"]
    models = {}
    for seed in ic["seeds"]:
        if find_output(cfg, f"finetune_nli/seed{seed}", "metrics.json") is None:  # written only when training has finished
            log.warning(f"No finished fine-tuned verifier for seed {seed}; skipped.")
            continue
        models[seed] = find_model_dir(cfg, fc["output_model"].format(seed=seed))
    assert cfg["seed"] in models, "run src.verify.finetune_nli first (main seed)"
    for seed, path in models.items():
        cfg["verifiers"][f"fever{seed}"] = {"kind": "nli", "model": path, "max_length": fc["max_length"], "batch_size": ic["batch_size"]}

    eng = Engine(cfg, log)
    val, test = eng.claims["val"], eng.claims["test"]
    best = json.loads(require_output(cfg, "ablations", "best_config.json").read_text(encoding="utf-8"))
    k = best.get("k", 5)
    ev = {"val": eng.evidence(best["source"], "val", val, k), "test": eng.evidence(best["source"], "test", test, k)}
    gold_val = gold_indices(val)
    sub_ids = {c["id"] for c in load_claims(find_splits_dir(cfg), "test_5k")}
    in_sub = np.array([c["id"] in sub_ids for c in test])
    groups = {"test_5k": in_sub, "test_full": np.ones(len(test), bool)}

    def on_groups(labels, conf):
        return {g: result([c for c, m in zip(test, mask) if m], labels[mask], conf[mask], ev["test"], log) for g, mask in groups.items()}

    def val_scores(labels):
        return {"macro_f1": macro_f1_idx(gold_val, labels), "fever_score": fever_score(predictions(val, labels, ev["val"]), val)["fever_score"]}

    # ---- before
    log.info(f"BEFORE: {describe(best)}")
    agg = {sp: aggregate(eng.table(ev[sp], cl, best["verifier"], best["aggregation"]), cl) for sp, cl in (("val", val), ("test", test))}
    lb, cb, params = decide(agg["val"], gold_val, agg["test"], best["calibration"], eng.grid, eng.taus)
    lv, _, _ = decide(agg["val"], gold_val, agg["val"], best["calibration"], eng.grid, eng.taus)
    rows = {"Before": on_groups(lb, cb)}
    vals = {"Before": val_scores(lv)}
    saved = {p["id"]: INDEX_OF[p["predicted_label"]] for p in read_jsonl(require_output(cfg, "ablations", "predictions_best_test.jsonl"))}
    differ = sum(int(saved[c["id"]] != l) for c, l in zip(test, lb) if c["id"] in saved)
    log.info(f"Check: {len(saved) - differ:,} of {len(saved):,} recomputed labels equal the predictions saved by notebook 07")
    assert differ <= ic["max_label_differences"] * len(saved), f"the 'before' system does not reproduce notebook 07 ({differ} labels differ)"

    # ---- after, one model per seed
    def fine_tuned(seed):
        P = {sp: aggregate(eng.table(ev[sp], cl, f"fever{seed}", "concat"), cl)["P"] for sp, cl in (("val", val), ("test", test))}
        T = fit_temperature_balanced(claim_logits(P["val"]), gold_val)
        labels = P["test"].argmax(1)
        return labels, P, T, confidence(softmax(claim_logits(P["test"]) / T), labels)

    s1, s2 = "Step 1: verifier fine-tuned on FEVER", "Step 2: + temperature scaling"
    la, P, T, conf_T = fine_tuned(cfg["seed"])
    rows[s1], rows[s2] = on_groups(la, confidence(P["test"], la)), on_groups(la, conf_T)
    vals[s1] = vals[s2] = val_scores(P["val"].argmax(1))
    seeds = {cfg["seed"]: {g: public(r) for g, r in rows[s2].items()}}
    for seed in models:
        if seed != cfg["seed"]:
            l2, _, _, c2 = fine_tuned(seed)
            seeds[seed] = {g: public(r) for g, r in on_groups(l2, c2).items()}
    spread = {g: {m: float(np.std([seeds[s][g][m] for s in seeds], ddof=1)) for m in METRICS} for g in groups} if len(seeds) > 1 else None

    adopt = all(vals[s2][m] > vals["Before"][m] for m in ("macro_f1", "fever_score"))
    decision = (f"Validation macro-F1 {vals['Before']['macro_f1']:.4f} -> {vals[s2]['macro_f1']:.4f}, FEVER score "
                f"{vals['Before']['fever_score']:.4f} -> {vals[s2]['fever_score']:.4f}: the new verifier is "
                + ("ADOPTED." if adopt else "NOT adopted (it must win on both)."))
    log.info("DECISION (validation): " + decision)

    # ---- does it read the evidence?
    sub = [c for c, m in zip(test, in_sub) if m]
    gold_sub = gold_indices(sub)
    swap = swapped_evidence(ev["test"], sub, cfg["seed"])
    agg_s = aggregate(eng.table(swap, sub, best["verifier"], best["aggregation"]), sub)
    swap_labels = {"Before": decide(agg["val"], gold_val, agg_s, best["calibration"], eng.grid, eng.taus)[0],
                   s2: aggregate(eng.table(swap, sub, f"fever{cfg['seed']}", "concat"), sub)["P"].argmax(1)}
    checks = {n: {"nei_share_with_swapped_evidence": float((l == 2).mean())} for n, l in swap_labels.items()}
    co_path = find_output(cfg, "claim_only", "predictions_test.jsonl")
    co_f1 = None
    if co_path is not None:
        by_id = {p["id"]: INDEX_OF[p["predicted_label"]] for p in read_jsonl(co_path)}
        co = np.array([by_id[c["id"]] for c in sub])
        hard = co != gold_sub
        co_f1 = macro_f1_idx(gold_sub, co)
        for n, l in (("Before", lb[in_sub]), (s2, la[in_sub])):
            checks[n]["accuracy_where_claim_only_wrong"] = float((l[hard] == gold_sub[hard]).mean())
            checks[n]["macro_f1_gap_to_claim_only"] = macro_f1_idx(gold_sub, l) - co_f1

    # ---- tables
    title = {"test_5k": "class-balanced subset", "test_full": "all dev claims"}
    md = ["# Before and after: verifier fine-tuned on FEVER", "", decision, "", f"Every row reads the same evidence: {best['source']}, top {k} sentences. Before = {describe(best)}.", ""]
    csv_rows, gaps = [], {}
    for g in groups:
        md += [f"## {g} ({rows['Before'][g]['n']:,} claims, {title[g]})", "",
               "| System | Label accuracy | Macro-F1 | FEVER score | ECE | F1 S / R / NEI | Wrong label | Right label, evidence incomplete |", "|---|---|---|---|---|---|---|---|"]
        for n, r in rows.items():
            f = r[g]["per_class_f1"]
            md.append(f"| {n} | " + " | ".join(f"{r[g][m]:.4f}" for m in METRICS) + " | " + " / ".join(f"{f[l]:.3f}" for l in LABELS)
                      + f" | {r[g]['n_wrong_label']:,} | {r[g]['n_incomplete_evidence']:,} |")
            csv_rows.append({"claims": g, "system": n, **{m: r[g][m] for m in METRICS}, "n_wrong_label": r[g]["n_wrong_label"],
                             "n_incomplete_evidence": r[g]["n_incomplete_evidence"]})
        b, a = rows["Before"][g], rows[s2][g]
        md.append("| **Change** | " + " | ".join(f"{a[m] - b[m]:+.4f}" for m in METRICS) + f" | | {a['n_wrong_label'] - b['n_wrong_label']:+,} | "
                  f"{a['n_incomplete_evidence'] - b['n_incomplete_evidence']:+,} |")
        gaps[g] = {}
        md.append("")
        for m in ("label_accuracy", "macro_f1", "fever_score"):
            lo, hi = bootstrap_gap(m, a, b)
            std = spread[g][m] if spread else None
            real = (lo > 0 or hi < 0) and (std is None or abs(a[m] - b[m]) > 2 * std)
            gaps[g][m] = {"gap": a[m] - b[m], "ci95": [lo, hi], "seed_std": std, "real": bool(real)}
            md.append(f"- {m}: change {a[m] - b[m]:+.4f}, 95% bootstrap interval [{lo:+.4f}, {hi:+.4f}]"
                      + (f", seed std {std:.4f}" if std is not None else "") + f". Real difference: {'yes' if real else 'no'}.")
        ch = changes(b, a)
        gaps[g]["changes"] = ch
        md += [f"- Claims fixed {ch['fixed']:,}, claims broken {ch['broken']:,} (FEVER-correct before vs after). By gold label, fixed / broken: "
               + ", ".join(f"{l} {ch['fixed_' + l]} / {ch['broken_' + l]}" for l in LABELS) + ".", ""]
    if len(seeds) > 1:
        md += ["## Fine-tuning seeds", "", "| Seed | Claims | Label accuracy | Macro-F1 | FEVER score | ECE |", "|---|---|---|---|---|---|"]
        md += [f"| {s} | {g} | " + " | ".join(f"{seeds[s][g][m]:.4f}" for m in METRICS) + " |" for g in groups for s in seeds]
        md += ["", f"The tables above always use seed {cfg['seed']}, not the best seed.", ""]
    md += ["## Does the verifier read the evidence? (5k subset)", "", "| Check | Before | After |", "|---|---|---|",
           "| NOT ENOUGH INFO answers when shown another claim's evidence (higher is better) | "
           + " | ".join(f"{checks[n]['nei_share_with_swapped_evidence']:.1%}" for n in ("Before", s2)) + " |"]
    if co_path is not None:
        md += ["| Accuracy on claims the claim-only model gets wrong | " + " | ".join(f"{checks[n]['accuracy_where_claim_only_wrong']:.1%}" for n in ("Before", s2)) + " |",
               f"| Macro-F1 above the claim-only model ({co_f1:.4f}) | " + " | ".join(f"{checks[n]['macro_f1_gap_to_claim_only']:+.4f}" for n in ("Before", s2)) + " |"]
    text = "\n".join(md) + "\n"
    tables = resolve(cfg["paths"]["outputs_dir"]) / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    (tables / "improvements.md").write_text(text, encoding="utf-8")
    pd.DataFrame(csv_rows).to_csv(tables / "improvements.csv", index=False)
    log.info("\n" + text)

    b, a = rows["Before"]["test_full"], rows[s2]["test_full"]
    write_jsonl([{"id": c["id"], "claim": c["claim"], "gold": c["label"], "before": LABELS[int(x)], "after": LABELS[int(y)],
                  "change": "fixed" if ok2 else "broken", "confidence_after": round(float(cf), 4)}
                 for c, x, y, ok1, ok2, cf in zip(test, lb, la, b["_correct"], a["_correct"], conf_T) if ok1 != ok2], run_dir / "changed_claims.jsonl")
    write_jsonl(predictions(test, lb, ev["test"]), run_dir / "predictions_before.jsonl")
    write_jsonl(predictions(test, la, ev["test"]), run_dir / "predictions_after.jsonl")
    save_json({"adopt": adopt, "decision": decision, "before_config": best, "before_params": params, "temperature_after": T, "validation": vals,
               "results": {n: {g: public(r) for g, r in x.items()} for n, x in rows.items()}, "gaps": gaps, "seeds": seeds, "seed_std": spread,
               "checks": checks, "claim_only_macro_f1": co_f1, "labels_differing_from_notebook_07": differ}, run_dir / "metrics.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
