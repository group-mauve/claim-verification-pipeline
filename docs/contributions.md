# Individual contributions (Prompt 18)

Each summary is under 120 words. Numbers come from `outputs/tables/*` (Kaggle notebooks 02–07) and are also
listed in the README. "5k" = the class-balanced 5,000-claim test subset of FEVER shared-task dev; "all dev" = all
19,998 dev claims.

## M1 · Data, evaluation harness, BM25, pipeline integration

**Scripts:** `src/data/*.py`, `src/eval/metrics.py`, `src/retrieval/bm25.py`, `src/pipeline.py`, `src/experiments/ablations.py`.
**Tables:** `outputs/tables/verification.md`, `outputs/tables/ablations.md`.
**Baseline:** BM25, the first-stage baseline for all other retrievers.
**Result:** 50,000-page corpus with 100% evidence coverage. The metric code matches the official FEVER scorer.
BM25 (k1 0.6, b 0.4, tuned on validation) reaches sentence Recall@10 0.8267 and MRR 0.7220 at 3.85 ms per query.
**Delta:** the integrated best pipeline scores FEVER 0.6576 on 5k, against 0.6004 with BM25 evidence (+0.0572).
**Example:** "Mason Evans, Jr. grows up in Idaho": BM25 ranks the annotated Boyhood sentence first, because it matches the exact name.
**Failure:** "Psych takes place in Massachusetts": BM25 returns other Massachusetts sentences and misses the Psych page.

## M2 · Dense retrieval, fine-tuning, hybrid fusion, reranking

**Scripts:** `src/retrieval/dense.py`, `finetune.py`, `hybrid.py`, `rerank.py`.
**Tables:** `outputs/tables/ablations.md` (Retrieval method, Reranking), README Phase 3 table.
**Baseline:** BM25, sentence Recall@10 0.8267, MRR 0.7220 (all dev).
**Result:** hybrid RRF + cross-encoder rerank: Recall@10 0.9228 (+0.0961), MRR 0.8810 (+0.1590). End to end on 5k,
FEVER rises from 0.6004 (BM25) to 0.6592. The rerank gain over hybrid (+0.0108) is real: its 95% bootstrap interval is +0.0024 to +0.0192.
**Example:** "Psych takes place in Massachusetts": dense retrieval ranks the annotated sentence (Psych, 2) first, where BM25 fails.
**Failure:** "Mason Evans, Jr. grows up": dense returns Marcus C. Evans Jr. Rare exact names need BM25, so the hybrid keeps both retrievers.

## M3 · Two-hop evidence chain

**Script:** `src/chain/two_hop.py`.
**Tables:** `outputs/tables/ablations.md` (Hops), `outputs/chain/metrics.json`.
**Baseline:** one hop (top 5 retrieved sentences).
**Metric:** supporting-fact recall and F1.
**Result:** HotpotQA supporting-fact F1 rises from 0.4218 to 0.4543 (+0.0325). On FEVER claims needing two pages,
recall goes from 0.5084 to 0.5069 (−0.0015). End-to-end FEVER on 5k: 0.6576 with two hops, 0.6592 with one, not a real difference.
**Example:** "Telemundo is a English-language television network": the bridge "Spanish language" adds the annotated sentences (Telemundo, 1) and (Telemundo, 4).
**Failure:** "Nicholas Brody is a character on Homeland": the bridges are the show's creators, not Carrie Mathison. At the tuned threshold (0.8), 89.7% of test claims get no hop-2 sentence.

## M4 · NLI verifier, calibration, claim-only baseline

**Scripts:** `src/verify/nli.py`, `evidence.py`, `calibrate.py`, `llm.py`, `src/experiments/claim_only.py`.
**Tables:** `outputs/tables/verification.md`, `outputs/claim_only/table.md`, `outputs/tables/ablations.md` (Verifier, Aggregation, Calibration).
**Baseline:** claim-only DeBERTa (claim text, no evidence): macro-F1 0.6274 on 5k.
**Result:** RoBERTa-large-MNLI per sentence: macro-F1 0.6919 (+0.0645). It beats DeBERTa NLI by 0.1213 (real).
Calibration lowers ECE from 0.2516 to 0.1868. The system is right on 52.3% of claims the claim-only model gets wrong.
**Example:** "Exercise raises resting heart rate in the long term": (Heart, 19) says exercise lowers it; p(contradiction) 0.994, so REFUTES.
**Failure:** "Dan Brown died June 22, 1964": p(contradiction) is 0.982, but the tuned threshold is 0.99, so the answer is NOT ENOUGH INFO.
