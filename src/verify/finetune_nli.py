"""Improvement step (M4): fine-tune the NLI verifier on FEVER.

Run (GPU session, after Phase 3):
    python -m src.verify.finetune_nli --config configs/improve.yaml              # seed 42
    python -m src.verify.finetune_nli --config configs/improve.yaml --seed 43    # second seed, for the noise

Why: in the error analysis the verifier is the largest source of errors, and it was never trained on FEVER.

Steps
1. Evidence for the 30k train claims, found the same way as at test time: BM25 + fine-tuned dense, RRF, cross-encoder
   rerank, top 5. If a SUPPORTS / REFUTES claim's top 5 holds no complete annotated evidence set, the smallest set
   is put in (at random positions), because otherwise the text would not justify the label.
2. One training example per claim: premise = the 5 sentences joined, hypothesis = the claim. The target uses the
   model's own NLI output: SUPPORTS = entailment, REFUTES = contradiction, NOT ENOUGH INFO = neutral.
3. Loss: cross-entropy with class weights N / (3 * N_class), because train has 2.7 times more SUPPORTS than REFUTES
   claims while the FEVER dev and test sets are balanced.
4. After each epoch the model is scored on validation claims (retrieved evidence); the epoch with the best
   macro-F1 is saved. Test claims are never read here, except to drop train claims with the same text.
Outputs: models/roberta_fever_seed<seed>/, outputs/finetune_nli/seed<seed>/{metrics.json, run.log},
outputs/finetune_nli/run_train.jsonl (the retrieved evidence, reused by the next seed).
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time

import numpy as np

from src.retrieval.common import (
    find_corpus_dir,
    find_output,
    find_splits_dir,
    load_claims,
    load_corpus,
    read_run,
    require_output,
    sentence_lookup,
    write_run,
)
from src.utils import clean_text, evidence_sets, load_config, read_jsonl, resolve, save_json, set_seed, start_run
from src.verify.evidence import chain_evidence, classification_report, gold_indices, joined_premise, label_columns, slug


def training_evidence(claim: dict, hits: list, texts: dict, k: int, rng: random.Random) -> tuple[list, bool]:
    """(the k evidence sentences shown for this train claim, True if annotated sentences had to be put in)."""
    keys = [(p, int(s)) for p, s, *_ in hits if (p, int(s)) in texts][:k]
    sets = [[x for x in dict.fromkeys(g)] for g in evidence_sets(claim)]
    sets = [g for g in sets if len(g) <= k and all(x in texts for x in g)]
    if not sets or any(set(g) <= set(keys) for g in sets):
        return keys, False
    gold = min(sets, key=len)
    out = [x for x in keys if x not in gold][: k - len(gold)]
    for x in gold:
        out.insert(rng.randint(0, len(out)), x)
    return out, True


def without_overlap(train: list[dict], others: list[list[dict]]) -> list[dict]:
    """Train claims whose text does not also appear in validation or test."""
    seen = {clean_text(c["claim"]).lower() for claims in others for c in claims}
    return [c for c in train if clean_text(c["claim"]).lower() not in seen]


def class_weights(labels: np.ndarray) -> np.ndarray:
    counts = np.bincount(labels, minlength=3)
    return np.where(counts > 0, len(labels) / (3 * np.maximum(counts, 1)), 0.0)


def batches_by_length(lengths: list[int], batch_size: int, rng: random.Random, chunk: int = 50) -> list[list[int]]:
    """Random batches of similar length (less padding): shuffle, sort inside chunks of `chunk` batches, shuffle batches."""
    order = list(range(len(lengths)))
    rng.shuffle(order)
    out = []
    for i in range(0, len(order), batch_size * chunk):
        part = sorted(order[i : i + batch_size * chunk], key=lambda j: lengths[j])
        out += [part[j : j + batch_size] for j in range(0, len(part), batch_size)]
    rng.shuffle(out)
    return out


def retrieve_train(cfg: dict, train: list[dict], corpus, texts: dict, out_path, log) -> dict:
    """Hybrid + rerank top sentences for the train claims (the same steps as Prompts 6, 9 and 10)."""
    from src.chain.two_hop import load_dense
    from src.retrieval.dense import dense_retrieve
    from src.retrieval.hybrid import fuse_runs
    from src.retrieval.rerank import cross_encoder_scorer, rerank_run

    found = out_path if out_path.exists() else find_output(cfg, cfg["run_name"], out_path.name)
    if found is not None:
        log.info(f"Train evidence read from {found}")
        return read_run(found)
    t0 = time.time()
    rc = cfg["rerank"]
    encode, index, device = load_dense(cfg, corpus)
    dense = dense_retrieve(index, encode, corpus, train, cfg["finetune_nli"]["dense_top_k"])
    bm25 = read_run(require_output(cfg, "bm25", "run_train.jsonl"))
    ids = {c["id"] for c in train}
    fused = fuse_runs({i: h for i, h in bm25.items() if i in ids}, dense, "rrf", rc["top_n"])
    score_fn, _ = cross_encoder_scorer(cfg)
    run = {cid: hits[:10] for cid, hits in rerank_run(fused, train, texts, score_fn, rc["top_n"]).items()}
    write_run(run, out_path)
    log.info(f"Evidence for {len(train):,} train claims retrieved on {device} in {time.time() - t0:.0f}s")
    return run


def train_model(examples: list[tuple], val: list[tuple], fc: dict, seed: int, out_dir, log) -> dict:
    """examples / val: [(premise, claim, label index)], labels 0 = S, 1 = R, 2 = NEI. Saves the best epoch to out_dir."""
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = fc["fp16"] and device == "cuda"
    tok = AutoTokenizer.from_pretrained(fc["base_model"])
    # fp32 weights: with fp16 weights the gradient scaler fails ("unscale FP16 gradients")
    model = AutoModelForSequenceClassification.from_pretrained(fc["base_model"]).float().to(device)
    cols = torch.tensor(label_columns({int(k): v for k, v in model.config.id2label.items()}))  # model columns of E, C, N = S, R, NEI

    enc = tok([e[0] for e in examples], [e[1] for e in examples], truncation=True, max_length=fc["max_length"])
    features = [{k: enc[k][i] for k in enc.keys()} for i in range(len(examples))]
    lengths = [len(f["input_ids"]) for f in features]
    y = np.array([e[2] for e in examples])
    weights = torch.tensor(class_weights(y), dtype=torch.float32, device=device)
    log.info(f"{fc['base_model']} on {device}: {len(examples):,} examples, median {int(np.median(lengths))} tokens, "
             f"{np.mean(np.array(lengths) >= fc['max_length']):.1%} cut at {fc['max_length']}; class weights S/R/NEI "
             + " / ".join(f"{w:.2f}" for w in weights.tolist()))

    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    plain = [p for n, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": plain, "weight_decay": 0.0}], lr=fc["learning_rate"])
    accum, micro = fc["accumulation"], fc["batch_size"] // fc["accumulation"]
    steps_per_epoch = math.ceil(math.ceil(len(examples) / micro) / accum)
    total = steps_per_epoch * fc["epochs"]
    warm = max(1, int(fc["warmup_ratio"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    rng = random.Random(seed)

    @torch.no_grad()
    def val_labels() -> np.ndarray:
        model.eval()
        out = []
        for i in range(0, len(val), 32):
            b = val[i : i + 32]
            x = tok([v[0] for v in b], [v[1] for v in b], truncation=True, max_length=fc["max_length"], padding=True, return_tensors="pt").to(device)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                logits = model(**x).logits
            out.append(logits.float().cpu()[:, cols].argmax(1).numpy())
        return np.concatenate(out)

    gold = np.array([v[2] for v in val])
    best, history = -1.0, []
    for epoch in range(1, fc["epochs"] + 1):
        model.train()
        t0, losses = time.time(), []
        batches = batches_by_length(lengths, micro, rng)
        for i, b in enumerate(batches, start=1):
            x = tok.pad([features[j] for j in b], padding=True, return_tensors="pt").to(device)
            target = torch.tensor(y[b], device=device)
            group = min(accum, len(batches) - (i - 1) // accum * accum)  # the last group may be smaller
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                logits = model(**x).logits[:, cols.to(device)]
            loss = (F.cross_entropy(logits.float(), target, reduction="none") * weights[target]).mean()
            scaler.scale(loss / group).backward()
            losses.append(loss.item())
            if i % accum == 0 or i == len(batches):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            if i % (200 * accum) == 0:
                log.info(f"epoch {epoch}: batch {i:,}/{len(batches):,}, loss {np.mean(losses[-200 * accum:]):.4f}, {time.time() - t0:.0f}s")
        rep = classification_report(gold, val_labels())
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "seconds": round(time.time() - t0), "val_macro_f1": rep["macro_f1"],
                        "val_accuracy": rep["accuracy"], "val_per_class_f1": rep["per_class_f1"]})
        log.info(f"epoch {epoch} done: train loss {history[-1]['train_loss']:.4f}, validation macro-F1 {rep['macro_f1']:.4f}, "
                 f"accuracy {rep['accuracy']:.4f}, {history[-1]['seconds']}s")
        assert np.isfinite(history[-1]["train_loss"]), "the training loss is not a number: training diverged"
        if rep["macro_f1"] > best:
            best = rep["macro_f1"]
            model.save_pretrained(out_dir)
            tok.save_pretrained(out_dir)
    return {"history": history, "best_epoch": max(history, key=lambda h: h["val_macro_f1"])["epoch"], "best_val_macro_f1": best}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/improve.yaml")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else cfg["seed"]
    cfg["run_name"] = "finetune_nli"
    set_seed(seed)
    run_dir, log = start_run(cfg, f"seed{seed}")
    fc = cfg["finetune_nli"]

    corpus = load_corpus(find_corpus_dir(cfg))
    texts = sentence_lookup(corpus)
    splits = find_splits_dir(cfg)
    val = load_claims(splits, "val")
    everything = load_claims(splits, "train")
    train = without_overlap(everything, [val, load_claims(splits, "test_full")])
    log.info(f"Train claims {len(train):,} ({len(everything) - len(train)} dropped: same text as a validation or test claim)")
    run = retrieve_train(cfg, train, corpus, texts, run_dir.parent / "run_train.jsonl", log)

    rng = random.Random(seed)
    examples, n_put_in = [], 0
    for c, y in zip(train, gold_indices(train)):
        keys, put_in = training_evidence(c, run.get(c["id"], []), texts, fc["k"], rng)
        n_put_in += put_in
        examples.append((joined_premise(keys, texts), clean_text(c["claim"]), int(y)))
    log.info(f"Annotated evidence put into the top {fc['k']} for {n_put_in:,} claims ({n_put_in / len(train):.1%}), where retrieval had missed it")

    evid, _ = chain_evidence(read_jsonl(require_output(cfg, "chain", "chains_val.jsonl")))  # what the verifier reads at test time
    val_ex = [(joined_premise(evid.get(c["id"], [])[: fc["k"]], texts), clean_text(c["claim"]), int(y)) for c, y in zip(val, gold_indices(val))]

    out_dir = resolve(fc["output_model"].format(seed=seed))
    out_dir.mkdir(parents=True, exist_ok=True)
    res = train_model(examples, val_ex, fc, seed, out_dir, log)
    # scores cached from an earlier version of this model are no longer valid
    (resolve(cfg["paths"]["outputs_dir"]) / "nli_cache" / f"{slug(out_dir.name)}.parquet").unlink(missing_ok=True)
    save_json({"seed": seed, "n_train": len(train), "n_dropped_same_text": len(everything) - len(train), "n_evidence_put_in": n_put_in, **res},
              run_dir / "metrics.json")
    log.info(f"Best epoch {res['best_epoch']} (validation macro-F1 {res['best_val_macro_f1']:.4f}) saved to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
