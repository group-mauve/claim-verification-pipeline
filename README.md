# Dense Retrieval, Chain-of-Evidence & Entailment Verification

Given a claim, the system retrieves evidence sentences from Wikipedia, chains evidence over at most
two hops, and labels the claim SUPPORTS / REFUTES / NOT ENOUGH INFO with the (page, sentence id) of
each evidence sentence it used. Data: FEVER 1.0 and HotpotQA (distractor dev). Runs on Kaggle.

## Status

| Phase | Prompts | Status |
|---|---|---|
| 1 · Data and evaluation harness (M1) | 1–4 | done on Kaggle: all counts verified, corpus 50,000 pages / 308,328 sentences, 100% S/R evidence coverage |
| 2 · Baselines (M1, M2) | 5–7 | done on Kaggle (results below) |
| 3 · Pipeline v1 (M2, M3, M4; M1 integrates) | 8–14 | done on Kaggle (results below) |
| 4 · Improvements, ablations, errors | 15–18 | done: 15–17 on Kaggle (results below), 18 drafted in `docs/contributions.md` |
| Improvement round | after 18 | done on Kaggle (notebook 09): FEVER score 0.6576 → 0.7474 on the 5k subset, 0.6604 → 0.7508 on all dev claims |
| 5 · Demo, report, viva | 19–21 | 19: demo cache of the final system built and checked on Kaggle (notebook 10; notebook 08 built the earlier one); 20: report drafted in `docs/report.md` and `docs/report.docx`, members to fill the marked fields; 21: to do |

## Repository layout

```
configs/data.yaml          paths, URLs, expected counts, split sizes, corpus settings (seed 42)
src/utils.py               config loading, seeds, run logging, JSONL I/O, FEVER evidence helpers
src/data/download.py       Prompt 1: download + parse wiki dump to Parquet + verify counts
src/data/splits.py         Prompt 2: train 30k / val 2k / test_full / test_5k
src/data/page_bm25.py      sparse-matrix BM25 used to find decoy pages
src/data/build_corpus.py   Prompt 3: restricted ~50k-page corpus
src/retrieval/common.py    shared run-file format, evaluation, latency, exact vector search
src/retrieval/bm25.py      Prompt 5: Pyserini BM25 (+ rank_bm25 quick test), k1/b tuning
src/retrieval/dense.py     Prompt 6: MiniLM bi-encoder, sharded encoding, FAISS IndexFlatIP
src/retrieval/dpr_compare.py Prompt 7: DPR checkpoint vs MiniLM on test_5k
src/retrieval/finetune.py  Prompt 8: MiniLM fine-tuned with in-batch + BM25 hard negatives
src/retrieval/hybrid.py    Prompt 9: Reciprocal Rank Fusion and weighted score fusion
src/retrieval/rerank.py    Prompt 10: optional cross-encoder rerank, kept only if it beats seed noise
src/chain/two_hop.py       Prompt 11: two-hop evidence chain (FEVER multi-page claims + HotpotQA)
src/cross_encoder.py       scores (text, text) pairs with a Hugging Face classifier (rerank, NLI)
src/verify/evidence.py     evidence sources, NLI logit cache, aggregation rule, threshold tuning
src/verify/nli.py          Prompt 12: NLI verifier, model comparison, concatenated premise, oracle
src/verify/calibrate.py    Prompt 13: temperature scaling, ECE, reliability diagram, NEI when unsure
src/pipeline.py            Prompt 14: end-to-end pipelines, official FEVER scorer, results table
src/verify/llm.py          optional zero-shot LLM verifier (letter scores A/B/C), same interface as the NLI scorer
src/experiments/claim_only.py Prompt 15: claim-only baseline (bias check), REFUTES words, agreement with the system
src/experiments/engine.py  evaluates one pipeline setting from cached outputs (used by Prompts 16 and 17)
src/experiments/ablations.py Prompt 16: best config on validation, one factor at a time, 3-seed noise
src/analysis/errors.py     Prompt 17: error analysis by oracle substitution, annotation-gap flags
src/demo.py                Prompt 19: demo cache, live pipeline for a new claim, step-by-step views
src/verify/finetune_nli.py improvement: RoBERTa verifier fine-tuned on FEVER with retrieved evidence
src/experiments/improve.py improvement: before / after table on the same claims and evidence
src/eval/metrics.py        Prompt 4: Recall@K, MRR, nDCG@K, supporting-fact P/R/F1,
                           accuracy, macro-F1, ECE, FEVER score
tests/                     pytest unit tests (slide examples, official-scorer comparison, data helpers)
notebooks/01_data.ipynb    runs Phase 1 on Kaggle and packages the outputs as a Dataset
notebooks/02_bm25.ipynb    Prompt 5 on a CPU session
notebooks/03_dense.ipynb   Prompts 6-7 on a GPU session
notebooks/04_finetune_hybrid.ipynb  Prompts 8-10 (GPU)
notebooks/05_chain.ipynb   Prompt 11 (GPU)
notebooks/06_verify_pipeline.ipynb  Prompts 12-14 (GPU)
notebooks/07_ablations_errors.ipynb Prompts 15-17 (GPU)
notebooks/08_demo_cache.ipynb  Prompt 19: builds the demo cache, live check, try your own claim (GPU)
notebooks/09_improve_verifier.ipynb  improvement: trains the verifier, before / after (GPU)
notebooks/10_final_system.ipynb  error analysis and demo with the fine-tuned verifier (GPU)
notebooks/demo.ipynb       Prompt 19: the demo, offline from the cache (no GPU, no Internet)
configs/pipeline_*.yaml    one file per pipeline row; pipeline_base.yaml lists the table rows
data/README.md             data sources, file layout, Kaggle Dataset upload steps
docs/contributions.md      Prompt 18: individual contribution summaries (M1-M4)
docs/improvement_log.md    every change after the first complete version, with results before and after
docs/report.md, report.docx  Prompt 20: project report (figures in docs/figures/)
outputs/<run_name>/<step>/ run.log, config_used.yaml, metrics.json for every script run
```

## Running Phase 1

On Kaggle, follow `notebooks/01_data.ipynb`. Locally or in any shell, from the repository root:

```
pip install -r requirements.txt
git clone https://github.com/sheffieldnlp/fever-scorer   # then add its src/ folder to PYTHONPATH (pip install fails)
python -m pytest -q                                   # metric tests
python -m src.data.download     --config configs/data.yaml
python -m src.data.splits       --config configs/data.yaml
python -m src.data.build_corpus --config configs/data.yaml
```

Every script reads the YAML config, fixes seed 42, logs to `outputs/data_v1/<step>/run.log` and
writes `metrics.json` there. Each one stops with an error if a sanity check fails.

## Running Phase 2

| Notebook | Session | Inputs | Produces |
|---|---|---|---|
| `02_bm25.ipynb` | CPU, Internet on | `fever-corpus-v1` | `outputs/bm25/`: run_test / run_val / run_train.jsonl, metrics.json, lucene_index/ |
| `03_dense.ipynb` | GPU T4, Internet on | `fever-corpus-v1` + output of 02 | `outputs/dense_offshelf/` (embeddings, index.faiss, runs, examples.json), `outputs/dpr_compare/` (comparison.md) |

Run file format (all retrievers): one line per claim, `{"id": ..., "hits": [[page_id, sent_id, score], ...]}`,
best first. Retrieval metrics count only SUPPORTS/REFUTES claims (NEI claims have no evidence).
The BM25 val and train runs are saved now because Prompt 9 (fusion tuning) and Prompt 8 (hard negatives) need them.

### Phase 2 results (Kaggle)

Test = all 19,998 shared-task dev claims; retrieval metrics over the 13,332 SUPPORTS/REFUTES claims.

| Retriever | Sentence R@10 | Sentence MRR | Page R@10 | Page MRR | ms/query | Index |
|---|---|---|---|---|---|---|
| BM25 (Pyserini, k1 = 0.6, b = 0.4 tuned on val) | 0.8267 | 0.7220 | 0.9292 | 0.7973 | 3.85 (CPU) | 24 MB Lucene |
| MiniLM off the shelf (FAISS Flat) | 0.8608 | 0.7166 | 0.9475 | 0.8619 | 54.3 (T4 encode + CPU search) | 0.441 GB |

DPR vs MiniLM on the 5k subset (pool of 296,051 sentences: evidence pages + BM25 top-100 pages): MiniLM sentence
R@10 0.855 / MRR 0.720 against DPR 0.800 / 0.625, at half the index size (384 vs 768 dimensions) and about half
the query time. DPR has a slightly higher page MRR (0.871 vs 0.858): it finds the right page but ranks the right
sentence lower. We keep MiniLM. The BM25 grid favoured the smallest b (0.4): sentences are short and similar in
length, so length normalisation matters little.

## Running Phase 3

Each notebook clones this repository, runs the unit tests, then the scripts. Attach the inputs listed in its first
cell, run it, then **Save Version → Save & Run All (Commit)** so the next notebook can attach its output.

| Notebook | Session | Inputs | Produces |
|---|---|---|---|
| `04_finetune_hybrid.ipynb` | GPU T4 | `fever-corpus-v1`, output of 02 (optional: output of 03) | `models/minilm_ft/`, `outputs/dense_ft/`, `outputs/finetune/`, `outputs/hybrid/`, `outputs/rerank/` |
| `05_chain.ipynb` | GPU T4 | `fever-corpus-v1`, outputs of 02 and 04 | `outputs/chain/` (chains_val/test.jsonl, metrics.json, examples.json) |
| `06_verify_pipeline.ipynb` | GPU T4 | `fever-corpus-v1`, outputs of 02, 04 and 05 | `outputs/verify/`, `outputs/calibration/`, `outputs/nli_cache/`, `outputs/pipeline/`, `outputs/tables/verification.{csv,md}` |

The same steps from a shell, in order:
```
python -m src.retrieval.finetune --config configs/finetune.yaml            # Prompt 8 (seed 42)
python -m src.retrieval.finetune --config configs/finetune.yaml --seed 43  # second seed: noise estimate
python -m src.retrieval.hybrid   --config configs/hybrid.yaml              # Prompt 9
python -m src.retrieval.rerank   --config configs/rerank.yaml              # Prompt 10
python -m src.chain.two_hop      --config configs/chain.yaml               # Prompt 11
python -m src.verify.nli         --config configs/nli.yaml                 # Prompt 12
python -m src.verify.calibrate   --config configs/calibrate.yaml           # Prompt 13
python -m src.pipeline --table verification                                # Prompt 14: outputs/tables/verification.md
```

Design points to explain in the viva:
- **Every tuned number comes from validation.** BM25 k1/b, the fusion alpha, the rerank decision, the hop-2
  threshold, theta_e/theta_c, T and tau are all fitted on the 2,000 validation claims and applied once to test.
- **Rerank decision rule.** "Noise between two seeds" = the MRR difference between two hybrid runs whose dense
  models were fine-tuned with seeds 42 and 43. The reranker is kept only if its validation MRR gain is larger.
  Later configs say `run: auto`, which means "reranked hybrid if kept, else hybrid"; an extra table row uses the
  other choice, so the decision's effect on FEVER score is visible too.
- **Chain budget.** A chain has 5 sentences like a plain top 5: up to 2 hop-2 sentences replace the last hop-1
  sentences. The FEVER scorer reads only the first 5 predicted sentences, and the equal budget makes
  "1 hop vs 2 hops" a fair comparison. Hop 2 uses the dense retriever because its cosine score has a fixed
  scale, so one threshold means the same for every claim (RRF scores only encode ranks).
- **Claim-level probabilities.** The verifier scores each evidence sentence separately. A claim's distribution
  is normalise(max p(E), max p(C), min p(N)): the most entailing, the most contradicting and the least neutral
  sentence. The aggregation rule decides the label; temperature scaling only changes the confidence.
- **NLI cache.** Logits are stored per (claim, sentence) in `outputs/nli_cache/<model>.parquet`; every pipeline
  that shows the same sentence to the same claim reuses them.

### Phase 3 results (Kaggle)

Retrieval, test = all 19,998 shared-task dev claims (metrics over the 13,332 SUPPORTS/REFUTES claims):

| Retriever | Sentence R@10 | Sentence MRR |
|---|---|---|
| MiniLM fine-tuned (val R@10 0.8351 → 0.8700) | 0.8835 | 0.7421 |
| Hybrid RRF (BM25 + fine-tuned MiniLM) | 0.9080 | 0.8392 |
| Weighted fusion (alpha 0.6, tuned on val) | 0.9190 | 0.8545 |
| Hybrid RRF + cross-encoder rerank (kept: val MRR gain 0.0252 vs seed noise 0.0003) | 0.9228 | 0.8810 |

Two-hop chain: on the 1,741 test claims whose evidence needs two pages, supporting-fact recall 0.5084 (1 hop) vs
0.5069 (2 hops); on HotpotQA (6,905 questions) supporting-fact F1 0.4218 → 0.4543.

Verifier and end-to-end pipelines:

| Setting | Label accuracy | Macro-F1 | FEVER score |
|---|---|---|---|
| DeBERTa-v3 NLI, gold evidence | 0.7529 | 0.7423 | 0.7520 |
| DeBERTa-v3 NLI, retrieved evidence, per sentence | 0.5615 | 0.5250 | |
| DeBERTa-v3 NLI, retrieved evidence, concatenated premise | 0.6521 | 0.6354 | |
| RoBERTa-large-MNLI, retrieved evidence (5k subset) | 0.6482 | 0.6398 | |
| BM25 + NLI | | | 0.4398 |
| Hybrid (rerank) + NLI | | | 0.5186 |
| + 2-hop chain | | | 0.5171 |
| + calibration / NEI when unsure (T = 5.45; test ECE 0.3247 → 0.0669) | | | 0.5137 |

The weakest stage is the per-sentence verifier (it over-predicts REFUTES); the concatenated premise and RoBERTa do
better, which is why Phase 4 chooses the verifier and aggregation on validation.

## Running Phase 4

| Notebook | Session | Inputs | Produces |
|---|---|---|---|
| `07_ablations_errors.ipynb` | GPU T4 | `fever-corpus-v1`, outputs of 02, 03, 04, 05 and 06 | `outputs/claim_only/`, `outputs/ablations/`, `outputs/analysis/`, `outputs/tables/ablations.{csv,md}`, `outputs/tables/errors.md` |

The same steps from a shell, in order (after Phase 3):
```
python -m src.retrieval.finetune     --config configs/finetune.yaml --seed 44  # third seed for the noise rows
python -m src.experiments.ablations  --config configs/ablations.yaml        # Prompt 16 (--skip-llm to drop the LLM rows)
python -m src.analysis.errors        --config configs/errors.yaml           # Prompt 17 (needs Prompt 16's best_config.json)
python -m src.experiments.claim_only --config configs/claim_only.yaml       # Prompt 15 (after 16: compares with the best config)
```

Design points to explain in the viva:
- **Best configuration on validation.** Verifier x aggregation = the pair with the best validation macro-F1 among
  {DeBERTa, RoBERTa-MNLI} x {per sentence, concatenated}; 1 or 2 hops by validation FEVER score; calibration on.
  Every ablation row then changes one factor from that configuration.
- **Ablation test set.** The class-balanced 5k subset; the Top-K rows use a balanced 1,000-claim subset because
  K = 50 means 50 verifier calls per claim, and the LLM rows use 300 claims.
- **Real differences.** The best configuration is rebuilt from dense models fine-tuned with seeds 42, 43, 44 (fusion
  and rerank recomputed). A gap counts as real only if it is larger than twice the standard deviation over seeds
  AND its 95% paired-bootstrap interval over the test claims excludes 0. The seeds change only the dense retriever,
  and after fusion and reranking the top 5 barely moves (seed std about 0.0001), so the seed test alone would call
  a gap of a few claims real; the bootstrap adds the sampling noise of the test set.
- **Claim-only comparison.** Each full system is compared with the claim-only model on the same claims: the best
  configuration on the 5k subset, the Phase 3 pipeline on all dev claims.
- **Oracle substitution.** Each wrong prediction is blamed on the first stage whose correct input fixes it. The
  verifier is re-run on the annotated evidence with the same fitted thresholds, T and tau: if it is then right, the
  error is on the retrieval side (retriever, fusion / rerank, or the hop-2 link of the chain); if not, the verifier.

### Phase 4 results (Kaggle, notebook 07)

Best configuration, chosen on validation: two-hop chain (top 5) + RoBERTa-large-MNLI per sentence + calibration.
Test = the class-balanced 5k subset (5,000 claims). "Real" = larger than twice the seed std AND the 95% paired
bootstrap interval of the gap excludes 0.

| Factor | Settings compared (FEVER score unless noted) | Real difference? |
|---|---|---|
| Retrieval method | BM25 0.6004, dense off the shelf 0.6288, dense fine-tuned 0.6200, hybrid RRF 0.6484, hybrid + rerank 0.6592 | rerank vs hybrid: yes (gap 0.0108, interval +0.0024 to +0.0192) |
| Top-K (1,000-claim subset) | K = 5: 0.6570, 10: 0.6340, 20: 0.5850, 50: 0.5330; verifier 29 → 188 ms per claim | K = 5 vs 10: yes |
| Hops | 1 hop 0.6592, 2 hops 0.6576 | no (interval −0.0006 to +0.0040) |
| Verifier (macro-F1) | RoBERTa-large-MNLI 0.6919, DeBERTa-v3-base 0.5706 | yes (gap 0.1213) |
| Verifier, 300 claims (macro-F1) | RoBERTa-large-MNLI 0.6516, Qwen2.5-1.5B zero-shot 0.6379 (ECE 0.0380 vs 0.1839) | no (interval −0.0430 to +0.0768) |
| Aggregation (macro-F1) | per sentence 0.6919, concatenated premise 0.6466 | yes (gap 0.0453) |
| Calibration (ECE) | off 0.2516, on 0.1868; macro-F1 and FEVER unchanged | — |
| Seeds 42 / 43 / 44 | FEVER 0.6592 / 0.6594 / 0.6592, std 0.0001 | — |

Error analysis (best configuration, 1,712 wrong predictions of 5,000, i.e. not FEVER-correct; 50-claim sample
stratified by gold label): verifier 45.5% of all wrong predictions (30 of 50 in the sample), calibration (a
SUPPORTS/REFUTES answer on a NOT ENOUGH INFO claim) 42.1% (17 of 50), evidence chain 7.8% (2), fusion / rerank
4.5% (1), retriever 0.1% (0). 96 wrong predictions are flagged as possible annotation gaps.

Claim-only baseline (deberta-v3-base on claim text only): accuracy 0.6276 / macro-F1 0.6158 on all 19,998 dev
claims (TF-IDF 0.5077 / 0.4931, majority 0.3333 / 0.1667). On the 5k subset: claim-only macro-F1 0.6274 vs the
best configuration 0.6919 (+0.0645). The system gives the claim-only label on 60.9% of claims and is right on
52.3% of the claims the claim-only model gets wrong. Words most associated with REFUTES: exclusively, incapable,
avoided, refuses, anyone, refused, only.

## Running Phase 5 (demo)

| Notebook | Session | Inputs | Produces |
|---|---|---|---|
| `08_demo_cache.ipynb` | GPU T4, Internet on | `fever-corpus-v1`, outputs of 02, 04, 05 and 07 | `outputs/demo/cache.json` (5 claims, every step), live check |
| `demo.ipynb` | CPU, Internet off | output of 08 | the demo: 4 steps per claim, each under 5 seconds |

```
python -m src.demo --config configs/demo.yaml --live-check   # cache + live pipeline on the same claims
```
The cache is built from the saved outputs of the best configuration (runs, chains, NLI cache, fitted thresholds,
T and tau); every recomputed verdict is checked against the saved prediction. The five claims are picked
automatically (seed 42): a SUPPORTS, a REFUTES and a NOT ENOUGH INFO claim the system gets right (S/R only if an annotated
sentence decides the label), a claim where hop 2 completes the evidence (or the closest available), and a verifier
failure from the error-analysis sample with its diagnosis.
To choose claims by hand, set their ids in `configs/demo.yaml` (`demo.claim_ids`). To demo locally without
Kaggle, copy the cache to `docs/demo_cache.json`.

### Phase 5 results (Kaggle, notebook 08)

- **Live check:** the live pipeline gives the cached label on 5 of 5 demo claims; hop-1 sentences agree on 4 or 5 of 5.
- **Threshold effect (5k subset):** 414 SUPPORTS/REFUTES claims are wrongly answered NEI although the gold label has
  the highest probability; 753 NEI claims are right only because of the thresholds.
- **Second hop:** in the 5k subset, no two-page claim has its annotated evidence completed by a hop-2 page that hop 1 missed. The two-hop demo
  claim is therefore one where hop 2 adds an annotated sentence without completing the evidence.

## Improvement: verifier fine-tuned on FEVER

`09_improve_verifier.ipynb` (GPU T4, Internet on; inputs: `fever-corpus-v1`, outputs of 02, 04, 05 and 07) writes
`outputs/tables/improvements.md`. The rules and results are tracked in `docs/improvement_log.md`.
```
python -m src.verify.finetune_nli   --config configs/improve.yaml             # seed 42
python -m src.verify.finetune_nli   --config configs/improve.yaml --seed 43   # second seed: noise estimate
python -m src.experiments.improve   --config configs/improve.yaml             # before / after table
```

### Improvement results (Kaggle, notebook 09)

Same corpus, retrieval and 5 evidence sentences per claim; only the verifier changes. Adopted on validation
(macro-F1 0.6814 → 0.8153, FEVER score 0.6750 → 0.7845).

| Test claims | System | Label accuracy | Macro-F1 | FEVER score | ECE |
|---|---|---|---|---|---|
| 5k subset | before | 0.6944 | 0.6919 | 0.6576 | 0.1868 |
| 5k subset | after | 0.7898 | 0.7872 | 0.7474 | 0.0437 |
| all 19,998 | before | 0.6961 | 0.6936 | 0.6604 | 0.1805 |
| all 19,998 | after | 0.7906 | 0.7880 | 0.7508 | 0.0428 |

The accuracy, macro-F1 and FEVER score gains are real differences (bootstrap and two seeds). One check got worse: shown another claim's evidence, the new
verifier answers NOT ENOUGH INFO on 91.2% of claims, against 97.9% before. The Phase 4 ablations and error analysis
describe the system **before** this change.

### Final system: error analysis and demo

`10_final_system.ipynb` (GPU T4, Internet on; inputs: `fever-corpus-v1`, outputs of 02, 04, 05, 07 and 09) repeats the
error analysis and rebuilds the demo with the fine-tuned verifier. It uses the scripts of notebooks 07 and 08 with another
config. It is a separate notebook because 09 reads the output of 07, so 07 cannot read the model trained in 09.
```
python -m src.analysis.errors --config configs/errors_final.yaml             # also: failures before / after, retrieval methods
python -m src.demo            --config configs/demo_final.yaml --live-check  # outputs/demo/cache.json
```
Results on the 5k subset: failures fall from 1,712 to 1,263 (verifier 779 → 439, NEI claims answered SUPPORTS or REFUTES
721 → 544, evidence chain 134 → 181, fusion / rerank 77 → 98, retriever 1 → 1). FEVER score of the final verifier by
evidence: BM25 0.6918, fine-tuned dense 0.7074, hybrid 0.7338, reranked 0.7480, two-hop chain 0.7474 (chain vs reranked: not a
real difference). The live pipeline gives the cached label on 6 of 6 demo claims. `docs/demo_cache.json` holds this demo.

## NLI checkpoints and FEVER leakage (Prompt 12)

| Checkpoint | Fine-tuned on (model card) | Trained on FEVER? |
|---|---|---|
| `cross-encoder/nli-deberta-v3-base` (main) | SNLI + MultiNLI | No |
| `roberta-large-mnli` (comparison) | MultiNLI | No |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` (reranker) | MS MARCO passage ranking | No |

As downloaded, neither NLI model saw FEVER claims or labels, so there is no label leakage. The improvement round then
fine-tunes `roberta-large-mnli` on our own train split only, without the 111 claims whose text also appears in validation or test. Their pre-training text includes
English Wikipedia, so the models may have seen the evidence sentences themselves (not the claims). Checkpoints
such as `ynie/roberta-large-snli_mnli_fever_anli` were trained on FEVER-NLI and are avoided for that reason.

## Reproducibility facts

- Seed: 42 everywhere.
- Splits: train 30,000 (16,508 S / 6,141 R / 7,351 NEI), val 2,000 (1,101 / 409 / 490),
  test = FEVER shared-task dev 19,998 (6,666 each) or the balanced 5k subset (1,667 / 1,667 / 1,666).
- Corpus: 50,000 pages (9,197 evidence + 40,803 BM25 decoy + 0 random), 308,328 sentences; `corpus/corpus_stats.json`.
- Model checkpoints: `sentence-transformers/all-MiniLM-L6-v2`, `facebook/dpr-ctx_encoder-single-nq-base`,
  `facebook/dpr-question_encoder-single-nq-base` (Phase 2); `cross-encoder/ms-marco-MiniLM-L-6-v2`,
  `cross-encoder/nli-deberta-v3-base`, `roberta-large-mnli`, spaCy `en_core_web_sm` (Phase 3);
  `microsoft/deberta-v3-base` (claim-only baseline), `Qwen/Qwen2.5-1.5B-Instruct` (optional LLM verifier) (Phase 4).
- Fine-tuning: 1 epoch, batch 128, learning rate 2e-5, 10% warmup, fp16, max 128 tokens, seed 42 (43 and 44 for noise).
- Fine-tuned verifier (improvement): `roberta-large-mnli`, 29,889 train claims, 2 epochs, batch 16, learning rate 1e-5,
  max 384 tokens, class-weighted loss, seed 42 (43 for noise). About 45 minutes per seed on a T4.
- Claim-only transformer: 1 epoch, batch 32, learning rate 2e-5, 10% warmup, max 64 tokens, seed 42.

## Design choice to explain in the viva

The decoy search in Prompt 3 uses `src/data/page_bm25.py`, a short BM25 written with scipy sparse
matrices, instead of Pyserini. Every page becomes a row of BM25 term weights, a claim becomes a 0/1
term vector, and one sparse matrix product scores all 5.4M pages at once. This avoids installing
Java just to build a temporary index. Pyserini remains the main sparse retriever in Prompt 5.

## Unicode page titles (important for everyone)

FEVER stores accented page titles in two Unicode forms (e.g. `García` as one character or as
`i` + combining accent), even within the claim files. All code converts titles with
`src.utils.canonical_page` (NFC). Always build page ids through `evidence_sets` / `evidence_pages`
or `canonical_page`, never from raw `e[2]`. When calling the official FEVER scorer (Prompt 14),
pass gold evidence with titles converted by `canonical_page`, because the scorer compares strings exactly.

## References

- Thorne et al., 2018. FEVER: a Large-scale Dataset for Fact Extraction and VERification. NAACL.
- Yang et al., 2018. HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering. EMNLP.
- Robertson & Zaragoza, 2009. The Probabilistic Relevance Framework: BM25 and Beyond.
- Official FEVER scorer: https://github.com/sheffieldnlp/fever-scorer
- Karpukhin et al., 2020. Dense Passage Retrieval for Open-Domain Question Answering. EMNLP.
- Reimers & Gurevych, 2019. Sentence-BERT. EMNLP. (sentence-transformers, MultipleNegativesRankingLoss)
- Cormack, Clarke & Buettcher, 2009. Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. SIGIR.
- Nogueira & Cho, 2019. Passage Re-ranking with BERT. arXiv. (cross-encoder reranking)
- He, Gao & Chen, 2021. DeBERTaV3. arXiv. Liu et al., 2019. RoBERTa. arXiv. Williams et al., 2018. MultiNLI. NAACL.
- Guo et al., 2017. On Calibration of Modern Neural Networks. ICML. (temperature scaling, ECE)
- Libraries: NumPy, pandas, PyArrow, SciPy, scikit-learn, PyYAML, pytest, Pyserini, FAISS, PyTorch,
  Hugging Face Transformers and Datasets, sentence-transformers, spaCy, matplotlib.
