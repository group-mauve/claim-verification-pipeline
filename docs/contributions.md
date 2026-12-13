# Individual contributions (Prompt 18)

Three members since December 2026: Nikhil Japtiwale left for personal reasons, and his component (verifier,
calibration, bias check) was shared as below. Atul coordinated the project, ran every Kaggle notebook and
worked on each component with the member who led it. Numbers come from `outputs/tables/*` (Kaggle notebooks 02–10) and are also
listed in the README. "5k" = the class-balanced 5,000-claim test subset of FEVER shared-task dev; "all dev" = all
19,998 dev claims.

## Atul · Data, evaluation harness, BM25, pipeline integration, verifier fine-tuning

**Scripts:** `src/data/*.py`, `src/eval/metrics.py`, `src/retrieval/bm25.py`, `src/pipeline.py`, `src/verify/finetune_nli.py`, `src/experiments/improve.py`.
**Tables:** `outputs/tables/verification.md`, `outputs/tables/ablations.md`.
**Baseline:** BM25, the first-stage baseline for all other retrievers.
**Result:** 50,000-page corpus with 100% evidence coverage. The metric code matches the official FEVER scorer.
BM25 (k1 0.6, b 0.4, tuned on validation) reaches sentence Recall@10 0.8267 and MRR 0.7220 at 3.85 ms per query.
**Delta:** the final system scores FEVER 0.7474 on 5k, against 0.6918 with BM25 evidence (+0.0556, 95% interval +0.0462 to +0.0646).
**Fine-tuned verifier:** macro-F1 on 5k rises from 0.6919 to 0.7872 (+0.0953, real), FEVER from 0.6576 to 0.7474. Weakness: shown
another claim's evidence, it answers NEI on 91.2% of claims, against 97.9% before.
**Example:** "Mason Evans, Jr. grows up in Idaho": BM25 ranks the annotated Boyhood sentence first, because it matches the exact name.
**Failure:** "Psych takes place in Massachusetts": BM25 returns other Massachusetts sentences and misses the Psych page.

## Samir (with Atul) · Dense retrieval, fine-tuning, hybrid fusion, reranking, claim-only check, ablations

**Scripts:** `src/retrieval/dense.py`, `finetune.py`, `hybrid.py`, `rerank.py`, `src/experiments/claim_only.py`, `src/experiments/ablations.py`.
**Tables:** `outputs/tables/retrieval_final.md`, `ablations.md` (Retrieval method, Reranking), README Phase 3 table.
**Baseline:** BM25, sentence Recall@10 0.8267, MRR 0.7220 (all dev).
**Result:** hybrid RRF + cross-encoder rerank: Recall@10 0.9228 (+0.0961), MRR 0.8810 (+0.1590). With the final
verifier on 5k, FEVER rises from 0.6918 (BM25) to 0.7338 (hybrid) and 0.7480 (reranked). In the earlier system the rerank gain was +0.0108 (real).
**Example:** "Psych takes place in Massachusetts": dense retrieval ranks the annotated sentence (Psych, 2) first, where BM25 fails.
**Bias check:** a claim-only DeBERTa (no evidence) reaches macro-F1 0.6274 on 5k; "only", "incapable" and "refused" signal REFUTES.
**Failure:** "Mason Evans, Jr. grows up": dense returns Marcus C. Evans Jr. Rare exact names need BM25, so the hybrid keeps both retrievers.

## Mangesh (with Atul) · Two-hop evidence chain, NLI verifier, calibration, error analysis, demo

**Scripts:** `src/chain/two_hop.py`, `src/verify/nli.py`, `evidence.py`, `calibrate.py`, `src/analysis/errors.py`, `src/demo.py`.
**Tables:** `outputs/tables/retrieval_final.md`, `ablations.md` (Hops), `outputs/chain/metrics.json`.
**Baseline:** one hop (top 5 retrieved sentences).
**Metric:** supporting-fact recall and F1.
**Result:** HotpotQA supporting-fact F1 rises from 0.4218 to 0.4543 (+0.0325). On FEVER claims needing two pages,
recall goes from 0.5084 to 0.5069 (−0.0015). End-to-end FEVER on 5k with the final verifier: 0.7474 with two hops, 0.7480 with one, not a real difference.
**Verifier and calibration:** RoBERTa-MNLI beats DeBERTa NLI by 0.1213 macro-F1 (real). Temperature scaling lowers the final
system's ECE from 0.1205 to 0.0428.
**Example:** "Exercise raises resting heart rate in the long term": (Heart, 19) says exercise lowers it; p(contradiction) 0.980, so REFUTES.
**Example:** "Telemundo is a English-language television network": the bridge "Spanish language" adds the annotated sentences (Telemundo, 1) and (Telemundo, 4).
**Failure:** "Nicholas Brody is a character on Homeland": the bridges are the show's creators, not Carrie Mathison. At the tuned threshold (0.8), 89.7% of test claims get no hop-2 sentence.
**Verifier failure:** "In The 100, adults are the first to return to Earth…": right with the annotated sentence alone, but four weaker sentences tip the answer to NEI.
