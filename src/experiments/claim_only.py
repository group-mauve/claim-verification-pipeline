"""Prompt 15 (M2): claim-only baseline, a bias check.

Run (GPU session):
    python -m src.experiments.claim_only --config configs/claim_only.yaml

A classifier that sees ONLY the claim text, never any evidence, is trained on our 30k train split and
tested on shared-task dev. If it scores well, the labels can be guessed from wording alone (FEVER's known
"claim-only bias": REFUTES claims were written by mutating true claims, often with negations). Comparing it
with the full system shows how much of the system's accuracy really comes from reading evidence.

Models
- majority class (the most frequent training label),
- TF-IDF word 1-2 grams + logistic regression,
- a transformer (microsoft/deberta-v3-base) fine-tuned 1 epoch on the claims (batch 32, lr 2e-5, 10% warmup).
Words most associated with REFUTES: smoothed log-odds ratio of each word in REFUTES vs other train claims
(words in at least 20 claims), with the share of claims containing the word that are REFUTES.
Comparison: each full system in cfg["claim_only"]["systems"] (the Prompt 16 best configuration on the 5k subset,
the Phase 3 pipeline on all dev claims) is compared with the claim-only models ON THE SAME CLAIMS: accuracy,
macro-F1, how often it gives the claim-only label, and how accurate it is where the claim-only model is wrong
(claims the wording alone cannot settle). Run it after Prompt 16 so the best configuration is included.
Outputs in outputs/claim_only/: metrics.json, table.md, refutes_words.csv, predictions_test.jsonl.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd

from src.retrieval.common import find_output, find_splits_dir, load_claims, test_split_name
from src.utils import LABELS, load_config, read_jsonl, save_json, set_seed, start_run, write_jsonl
from src.verify.evidence import INDEX_OF, classification_report, gold_indices

_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")


def words(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def refutes_words(train: list[dict], min_count: int, n: int) -> pd.DataFrame:
    """Words whose presence most raises the odds of REFUTES (log-odds ratio with add-0.5 smoothing)."""
    in_ref, in_other = Counter(), Counter()
    n_ref = sum(c["label"] == "REFUTES" for c in train)
    n_other = len(train) - n_ref
    for c in train:
        (in_ref if c["label"] == "REFUTES" else in_other).update(words(c["claim"]))
    rows = []
    for w in set(in_ref) | set(in_other):
        a, b = in_ref[w], in_other[w]
        if a + b < min_count:
            continue
        lo = math.log((a + 0.5) / (n_ref - a + 0.5)) - math.log((b + 0.5) / (n_other - b + 0.5))
        rows.append({"word": w, "log_odds": lo, "claims_with_word": a + b, "share_refutes": a / (a + b)})
    return pd.DataFrame(rows).sort_values("log_odds", ascending=False).head(n).reset_index(drop=True)


def tfidf_baseline(train: list[dict], tests: dict, seed: int, min_df: int = 2) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, sublinear_tf=True)
    X = vec.fit_transform([c["claim"] for c in train])
    clf = LogisticRegression(max_iter=2000, C=4.0, random_state=seed).fit(X, gold_indices(train))
    return {name: clf.predict(vec.transform([c["claim"] for c in cl])) for name, cl in tests.items()}


def train_transformer(train: list[dict], tests: dict, cc: dict, seed: int, run_dir, log) -> dict:
    """Fine-tune a sequence classifier on claim text only; returns predicted label indices per test set."""
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    tok = AutoTokenizer.from_pretrained(cc["model"])
    model = AutoModelForSequenceClassification.from_pretrained(
        cc["model"], num_labels=3, id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)})
    # Recent transformers versions may load the checkpoint in fp16; mixed-precision training needs fp32 weights
    # (fp16 is used only for the computation), otherwise the gradient scaler fails with "unscale FP16 gradients".
    model = model.float()
    # The Trainer splits each batch over all visible GPUs (2 on a Kaggle T4 x2 session) with batch_size PER GPU,
    # so the per-GPU size is divided to keep the total batch at batch_size.
    n_gpu = max(1, torch.cuda.device_count())
    per_device = max(1, cc["batch_size"] // n_gpu)

    def ds(claims, with_labels=True):
        d = {"text": [c["claim"] for c in claims]}
        if with_labels:
            d["labels"] = [INDEX_OF[c["label"]] for c in claims]
        return Dataset.from_dict(d).map(lambda b: tok(b["text"], truncation=True, max_length=cc["max_length"]), batched=True,
                                        remove_columns=["text"])

    steps = math.ceil(len(train) / cc["batch_size"]) * cc["epochs"]
    args = TrainingArguments(
        output_dir=str(run_dir / "checkpoints"), num_train_epochs=cc["epochs"], per_device_train_batch_size=per_device,
        per_device_eval_batch_size=128, learning_rate=cc["learning_rate"], warmup_steps=int(cc["warmup_ratio"] * steps),
        lr_scheduler_type="linear", weight_decay=0.01, fp16=cc["fp16"] and torch.cuda.is_available(), seed=seed, data_seed=seed,
        save_strategy="no", logging_steps=100, report_to="none")
    trainer = Trainer(model=model, args=args, train_dataset=ds(train), data_collator=DataCollatorWithPadding(tok))
    log.info(f"Fine-tuning {cc['model']} on {len(train):,} claims (claim text only), {steps} steps, "
             f"batch {per_device * n_gpu} ({per_device} per GPU x {n_gpu} GPU), weights {next(model.parameters()).dtype}")
    trainer.train()
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    if losses:
        log.info(f"Training loss: first logged {losses[0]:.4f}, last logged {losses[-1]:.4f}")
    return {name: trainer.predict(ds(cl, False)).predictions.argmax(1) for name, cl in tests.items()}


def system_predictions(cfg: dict, ids: list) -> list[tuple[str, list, np.ndarray]]:
    """Every full system whose predictions are found: (name, claim ids it covers in test order, labels).

    cfg["claim_only"]["systems"] = [{name, run, file}]; e.g. the Prompt 16 best configuration covers only the
    5k test subset, the Phase 3 pipeline rows cover all dev claims."""
    out = []
    for s in cfg["claim_only"]["systems"]:
        path = find_output(cfg, s["run"], s.get("file", "predictions_test.jsonl"))
        if path is None:
            continue
        by_id = {p["id"]: INDEX_OF[p["predicted_label"]] for p in read_jsonl(path)}
        covered = [i for i in ids if i in by_id]
        if covered:
            out.append((s["name"], covered, np.array([by_id[i] for i in covered])))
    return out


def compare(co: np.ndarray, sys_pred: np.ndarray, gold: np.ndarray) -> dict:
    """How the full system relates to the claim-only model on the same claims."""
    wrong_co = co != gold
    return {"agreement": float((co == sys_pred).mean()),
            "system_accuracy_where_claim_only_wrong": float((sys_pred[wrong_co] == gold[wrong_co]).mean()) if wrong_co.any() else float("nan"),
            "system_accuracy_where_claim_only_right": float((sys_pred[~wrong_co] == gold[~wrong_co]).mean()) if (~wrong_co).any() else float("nan")}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/claim_only.yaml")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    run_dir, log = start_run(cfg)
    cc = cfg["claim_only"]
    splits_dir = find_splits_dir(cfg)
    split = test_split_name(cfg)
    train = load_claims(splits_dir, "train")
    tests = {"val": load_claims(splits_dir, "val"), "test": load_claims(splits_dir, split)}
    gold = {k: gold_indices(v) for k, v in tests.items()}
    log.info(f"Train {len(train):,} claims; test {split} ({len(tests['test']):,})")

    preds = {"Majority class": {k: np.full(len(v), Counter(gold_indices(train).tolist()).most_common(1)[0][0]) for k, v in tests.items()},
             "TF-IDF + logistic regression": tfidf_baseline(train, tests, cfg["seed"], cc.get("tfidf_min_df", 2))}
    preds[f"{cc['model'].split('/')[-1]} fine-tuned (claim only)"] = train_transformer(train, tests, cc, cfg["seed"], run_dir, log)
    results = {name: {k: classification_report(gold[k], p[k]) for k in tests} for name, p in preds.items()}

    tw = refutes_words(train, cc["min_word_count"], cc["n_words"])
    tw.to_csv(run_dir / "refutes_words.csv", index=False)
    log.info("Words most associated with REFUTES (train claims):\n" + tw.round(3).to_string(index=False))

    # ---- compare with the full systems, each on the claims its predictions cover
    main_name = list(preds)[-1]
    ids = [c["id"] for c in tests["test"]]
    pos = {i: n for n, i in enumerate(ids)}
    gold_t = gold["test"]
    sets = [("all test claims", ids, [])]  # (title, claim ids, [(system name, labels)])
    for name, covered, labels in system_predictions(cfg, ids):
        for title, s_ids, systems in sets:
            if s_ids == covered:
                systems.append((name, labels))
                break
        else:
            sets.append((f"the {len(covered):,} claims covered by {name}", covered, [(name, labels)]))
    if not any(systems for _, _, systems in sets):
        log.warning("No full-system predictions found (attach the outputs of notebooks 06 / 07); comparison skipped.")

    def line(name, sees, r):
        f = r["per_class_f1"]
        return f"| {name} | {sees} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | {f[LABELS[0]]:.3f} / {f[LABELS[1]]:.3f} / {f[LABELS[2]]:.3f} |"

    md = f"# Claim-only baseline (test: {split}, {len(ids):,} claims)\n"
    comparison = []
    for title, s_ids, systems in sets:
        if title != "all test claims" and not systems:
            continue
        idx = np.array([pos[i] for i in s_ids])
        g = gold_t[idx]
        lines = ["| Model | Sees | Accuracy | Macro-F1 | F1 S / R / NEI |", "|---|---|---|---|---|"]
        lines += [line(name, "claim only", classification_report(g, p["test"][idx])) for name, p in preds.items()]
        notes = []
        for name, labels in systems:
            rep = classification_report(g, labels)
            lines.append(line(f"Full system: {name}", "claim + evidence", rep))
            c = {"system": name, "claims": title, "n": len(s_ids), **compare(preds[main_name]["test"][idx], labels, g),
                 "system_macro_f1": rep["macro_f1"], "claim_only_macro_f1": classification_report(g, preds[main_name]["test"][idx])["macro_f1"]}
            c["macro_f1_gap"] = c["system_macro_f1"] - c["claim_only_macro_f1"]
            comparison.append(c)
            notes.append(f"{name}: same label as the claim-only model on {c['agreement']:.1%} of these claims; right on "
                         f"{c['system_accuracy_where_claim_only_wrong']:.1%} of the claims the claim-only model gets wrong and on "
                         f"{c['system_accuracy_where_claim_only_right']:.1%} of those it gets right; macro-F1 gap {c['macro_f1_gap']:+.4f}.")
            log.info(f"[{title}] {notes[-1]}")
        md += f"\n## On {title} ({len(s_ids):,})\n\n" + "\n".join(lines) + "\n" + "".join(f"\n- {n}" for n in notes) + ("\n" if notes else "")
    words_md = ", ".join(f"{w} ({s:.0%} REFUTES)" for w, s in zip(tw["word"], tw["share_refutes"]))
    md += f"\nWords most associated with REFUTES in the train claims: {words_md}.\n"
    (run_dir / "table.md").write_text(md, encoding="utf-8")
    log.info("\n" + md)
    write_jsonl([{"id": i, "predicted_label": LABELS[int(p)]} for i, p in zip(ids, preds[main_name]["test"])], run_dir / "predictions_test.jsonl")
    save_json({"test_split": split, "results": results, "refutes_words": tw.to_dict("records"), "comparison": comparison},
              run_dir / "metrics.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
