# Individual contributions (Prompt 18)

Each summary is under 120 words. Numbers come from `outputs/tables/*` (Kaggle notebooks 02–10) and are also
listed in the README. "5k" = the class-balanced 5,000-claim test subset of FEVER shared-task dev; "all dev" = all
19,998 dev claims.

## M1 · Data, evaluation harness, BM25, pipeline integration

**Scripts:** `src/data/*.py`, `src/eval/metrics.py`, `src/retrieval/bm25.py`, `src/pipeline.py`, `src/experiments/ablations.py`.
**Tables:** `outputs/tables/verification.md`, `outputs/tables/ablations.md`.
**Baseline:** BM25, the first-stage baseline for all other retrievers.
**Result:** 50,000-page corpus with 100% evidence coverage. The metric code matches the official FEVER scorer.
BM25 (k1 0.6, b 0.4, tuned on validation) reaches sentence Recall@10 0.8267 and MRR 0.7220 at 3.85 ms per query.
**Delta:** the final system scores FEVER 0.7474 on 5k, against 0.6918 with BM25 evidence (+0.0556, 95% interval +0.0462 to +0.0646).
**Example:** "Mason Evans, Jr. grows up in Idaho": BM25 ranks the annotated Boyhood sentence first, because it matches the exact name.
**Failure:** "Psych takes place in Massachusetts": BM25 returns other Massachusetts sentences and misses the Psych page.

## M2 · Dense retrieval, fine-tuning, hybrid fusion, reranking

**Scripts:** `src/retrieval/dense.py`, `finetune.py`, `hybrid.py`, `rerank.py`.
**Tables:** `outputs/tables/retrieval_final.md`, `ablations.md` (Retrieval method, Reranking), README Phase 3 table.
**Baseline:** BM25, sentence Recall@10 0.8267, MRR 0.7220 (all dev).
**Result:** hybrid RRF + cross-encoder rerank: Recall@10 0.9228 (+0.0961), MRR 0.8810 (+0.1590). With the final
verifier on 5k, FEVER rises from 0.6918 (BM25) to 0.7338 (hybrid) and 0.7480 (reranked). In the earlier system the rerank gain was +0.0108 (real).
**Example:** "Psych takes place in Massachusetts": dense retrieval ranks the annotated sentence (Psych, 2) first, where BM25 fails.
**Failure:** "Mason Evans, Jr. grows up": dense returns Marcus C. Evans Jr. Rare exact names need BM25, so the hybrid keeps both retrievers.

## M3 · Two-hop evidence chain

**Script:** `src/chain/two_hop.py`.
**Tables:** `outputs/tables/retrieval_final.md`, `ablations.md` (Hops), `outputs/chain/metrics.json`.
**Baseline:** one hop (top 5 retrieved sentences).
**Metric:** supporting-fact recall and F1.
**Result:** HotpotQA supporting-fact F1 rises from 0.4218 to 0.4543 (+0.0325). On FEVER claims needing two pages,
recall goes from 0.5084 to 0.5069 (−0.0015). End-to-end FEVER on 5k with the final verifier: 0.7474 with two hops, 0.7480 with one, not a real difference.
**Example:** "Telemundo is a English-language television network": the bridge "Spanish language" adds the annotated sentences (Telemundo, 1) and (Telemundo, 4).
**Failure:** "Nicholas Brody is a character on Homeland": the bridges are the show's creators, not Carrie Mathison. At the tuned threshold (0.8), 89.7% of test claims get no hop-2 sentence.

## M4 · NLI verifier, calibration, claim-only baseline

**Scripts:** `src/verify/nli.py`, `evidence.py`, `calibrate.py`, `finetune_nli.py`, `llm.py`, `src/experiments/claim_only.py`, `improve.py`.
**Tables:** `outputs/tables/improvements.md`, `errors_before_after.md`, `ablations.md`, `outputs/claim_only/table.md`.
**Baselines (5k):** claim-only DeBERTa, macro-F1 0.6274; RoBERTa-MNLI without FEVER training, 0.6919.
**Result:** RoBERTa fine-tuned on FEVER: macro-F1 0.7872 (+0.0953, real). FEVER rises from 0.6576 to 0.7474, and ECE falls from 0.1868 to 0.0437.
**Weakness:** shown another claim's evidence, it answers NEI on 91.2% of claims, against 97.9% before.
**Example:** "Exercise raises resting heart rate in the long term": (Heart, 19) says exercise lowers it; p(contradiction) 0.980, so REFUTES.
**Failure:** "In The 100, adults are the first to return to Earth…": right with the annotated sentence alone, but four weaker sentences tip the answer to NEI.
