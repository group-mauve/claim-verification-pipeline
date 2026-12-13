# AI prompt log

The code for this project was written with Claude Code (Anthropic), an AI coding assistant. The team first wrote a plan of numbered implementation prompts (Prompts 0 to 21). The assistant implemented them phase by phase; the team ran the resulting notebooks on Kaggle, pasted back errors and printed checks, and moved to the next prompt once the checks passed. Prompts 22 and 23 were added after the plan for the accuracy improvement; their text is the task as described at the top of notebooks 09 and 10.

Claude Code runs locally, so its conversations have no shareable links. This log lists the prompts instead, grouped by the member responsible for each component (report section 12), with the notebook that runs each one. Prompt 21 (viva preparation) is not included because the viva was cancelled. Prompts are shown as written, without the original member labels.

## Shared by the whole team

Project context pasted at the start of every session, each member's contribution summary, and the report draft.

### Prompt 0 · Project context

```text
You are helping a student team build a course project on Kaggle notebooks
(GPU: T4 or P100 with 16 GB VRAM, about 30 GB RAM, 12-hour sessions, a weekly GPU quota,
/kaggle/working output persists only if saved as a Kaggle Dataset or notebook output).

Project: "Dense Retrieval, Chain-of-Evidence & Entailment Verification".
Given a claim, the system must (1) retrieve evidence sentences from Wikipedia,
(2) chain evidence across two hops when one fact is not enough, and
(3) verify the claim as SUPPORTS, REFUTES or NOT ENOUGH INFO (NEI), returning the
(page, sentence id) of every evidence sentence it used.

Data:
- FEVER (Thorne et al., 2018): train 145,449 claims (80,035 S / 29,775 R / 35,639 NEI),
  shared-task dev 19,998 claims (6,666 per class), June 2017 Wikipedia dump (5,416,537 pages,
  pre-split into numbered sentences). Official test labels are hidden, so the labelled dev set is our test set.
- HotpotQA (Yang et al., 2018), distractor dev set: used only to evaluate the 2-hop chain
  (supporting-fact precision/recall/F1).

Design decisions (do not change without asking):
- Restricted corpus: about 50k Wikipedia pages, up to 1M sentences: every page holding annotated
  evidence for our claims, plus BM25 look-alike decoy pages, plus random pages.
- Splits: train = 30k claims sampled from FEVER train, keeping the label mix; validation = 2k other
  train claims (used only for tuning); test = FEVER shared-task dev (all of it, or a fixed balanced
  subset if run time requires it).
- Sparse retrieval: BM25 (Pyserini; rank_bm25 only for quick tests).
- Dense retrieval: MiniLM bi-encoder (sentence-transformers/all-MiniLM-L6-v2, 384-d), fine-tuned
  the DPR way (in-batch negatives + one BM25 hard negative per claim). DPR's own checkpoint is only
  a comparison on a subset. Index: FAISS exact inner product (Flat) on normalised float32 vectors.
- Hybrid: Reciprocal Rank Fusion, RRF(d) = sum over lists of 1/(60 + rank). Optional cross-encoder
  rerank of the top 50, kept only if it measurably helps.
- Evidence chain: at most 2 hops; hop-2 query = claim text + bridge entity from hop-1 evidence;
  stop and answer NEI if no bridge entity or hop 2 is not confident.
- Verifier: an NLI model per evidence sentence (premise = evidence, hypothesis = claim);
  aggregation rule: contradiction first, then entailment, otherwise NEI; temperature scaling for
  calibration; NEI when the top probability is below a threshold tau tuned on validation.
- Metrics: Recall@K, MRR, nDCG@K (retrieval); supporting-fact P/R/F1 (evidence); accuracy and
  macro-F1 (verification); ECE (calibration); FEVER score and label accuracy (end to end).

Engineering rules:
- One repository with folders: data/, src/, configs/, notebooks/, outputs/, tests/.
- Every script reads a YAML config, sets fixed seeds, logs to outputs/<run_name>/, and writes
  metrics as JSON. One script per results table.
- Cache anything expensive (corpus, indexes, embeddings, model outputs) as files that can be
  uploaded as Kaggle Datasets.
- Print sanity checks (counts, shapes, example rows) after every step.
- Explain the code in plain language after writing it, because each team member must be able to
  explain their part in a viva.

Wait for my next message, which will contain the specific task.
```

### Prompt 18 · Individual contribution summaries

```text
Task (each member separately): Using outputs/tables/*, write my individual contribution summary:
component owned, baseline, metric, my result, delta vs baseline, one example that shows why it helps,
and one known failure. Keep it to 120 words and point to the exact script and table.
I am <member name>, owner of: <component>.
```

### Prompt 20 · Report draft

```text
Task: Using outputs/tables/*, the README and our slide content, draft the final report with
these sections: motivation and gap; related work (DPR, HotpotQA, FEVER); data and corpus; method
(retrieval, chain, verifier, calibration); what we reused vs built; results vs published FEVER and
HotpotQA numbers (same metrics, with caveats about our corpus and split); ablations; error analysis;
strengths, limitations and future work; individual contributions (one section per member, from
Prompt 18); references (papers, datasets, model checkpoints, libraries); AI conversation links
(placeholder list for each member to fill). Quote every number from the tables; do not invent any.
```

## Atul Chandrakant Kulkarni: data, evaluation, BM25, integration and the fine-tuned verifier

### Prompt 1 · Download and verify the data (notebook 01)

```text
Task: Write a Kaggle notebook + src/data/download.py that downloads and verifies the data.

1. Download FEVER train.jsonl, shared_task_dev.jsonl and the wiki-pages dump from the official
   FEVER release (fever.ai). If internet download fails on Kaggle, tell me which Kaggle Dataset
   mirrors to add instead. Also download the HotpotQA dev distractor JSON.
2. Parse wiki-pages into a table: page_id, sent_id, sentence_text, and (if present in the 'lines'
   field) the hyperlinked entity titles listed after each sentence. Save as Parquet, sharded.
3. Verify and print: train = 145,449 claims with 80,035 / 29,775 / 35,639 per label;
   shared-task dev = 19,998 with 6,666 per label; number of wiki pages (expect 5,416,537);
   HotpotQA dev distractor question count. Stop with a clear error if any count differs.
4. Show 3 example claims with their evidence resolved to sentence text.
Outputs: data/raw/*, data/wiki_sentences/*.parquet, a short data README.
```

### Prompt 2 · Train / validation / test splits (notebook 01)

```text
Task: Write src/data/splits.py.
- Sample 30,000 claims from FEVER train, stratified by label (keep the 55.0 / 20.5 / 24.5 % mix), seed 42.
- Sample 2,000 *different* train claims for validation, stratified the same way.
- Test = FEVER shared-task dev. Also create a fixed, class-balanced 5,000-claim subset of dev
  (seed 42) so we can switch if full-dev runs are too slow; config flag test_subset: full | 5k.
- Assert no claim id appears in two splits. Print label counts per split.
Outputs: data/splits/train.jsonl, val.jsonl, test_full.jsonl, test_5k.jsonl.
```

### Prompt 3 · Build the restricted Wikipedia corpus (notebook 01)

```text
Task: Write src/data/build_corpus.py that builds the restricted corpus.
1. Collect every page referenced by annotated evidence of claims in train, val and test_full.
2. Build a temporary BM25 index over page titles + first sentences of all pages, and for each claim
   add the top 3 pages that are NOT evidence pages (look-alike decoy pages).
3. Add random pages until the total reaches about 50,000 pages (config: target_pages).
4. Keep all numbered sentences of the selected pages, with (page_id, sent_id) ids. Cap at 1M sentences.
5. Print: number of pages from each source, total sentences, share of test claims whose evidence
   pages are all inside the corpus (must be 100% for S/R claims).
6. Estimate index memory: N x 384 x 4 bytes, and print it.
Outputs: data/corpus/sentences.parquet, data/corpus/pages.parquet, corpus_stats.json.
Then give me the exact steps to upload data/corpus as a Kaggle Dataset.
```

### Prompt 4 · Evaluation harness with unit tests (notebook 01)

```text
Task: Write src/eval/metrics.py and tests/test_metrics.py.
Implement, at both page level and sentence level:
- Recall@K, MRR, nDCG@K (binary relevance, log2 discount, normalised by the ideal DCG).
- Supporting-fact precision / recall / F1 over (page, sent_id) sets.
- Accuracy and macro-F1 over {SUPPORTS, REFUTES, NOT ENOUGH INFO}.
- ECE with M = 10 equal-width confidence bins.
- FEVER score: a claim counts only if the label is right AND (label is NEI OR the predicted
  evidence contains at least one complete annotated evidence set); also report label accuracy.
Unit tests must reproduce these hand-worked examples from our slides:
- Top-5 results with relevant items at ranks 2 and 4, 3 relevant in total:
  Recall@5 = 0.67, reciprocal rank = 0.5, nDCG@5 = 0.50.
- True supporting facts {1,2,4,6,7}, predicted {1,2,4,5}: P = 0.75, R = 0.60, F1 = 0.67.
Also install the official FEVER scorer (sheffieldnlp fever-scorer) and add a test that our
FEVER score matches it on 200 random dev predictions.
Explain each metric in two plain sentences in the docstrings.
```

### Prompt 5 · BM25 baseline (notebook 02)

```text
Task: Write src/retrieval/bm25.py and notebooks/02_bm25.ipynb.
- Build a Pyserini (Lucene) index over the corpus sentences, storing "page_id:sent_id" as the doc id
  and "page title + sentence" as the text. Install the Java version Pyserini needs on Kaggle and
  show the install cell. Also implement a rank_bm25 fallback for a 50k-sentence quick test.
- Retrieve the top 100 sentences per claim. Also derive a page ranking (best sentence score per page).
- Tune k1 in {0.6, 0.9, 1.2, 1.5} and b in {0.4, 0.75, 0.9} on the validation split by Recall@10.
- Report on test: Recall@5/10/20, MRR, nDCG@10, ms per query, at page and sentence level.
Outputs: outputs/bm25/run_test.jsonl (top-100 per claim), metrics.json, the best k1 and b.
```

### Prompt 14 · End-to-end pipeline and FEVER score (notebook 06)

```text
Task: Write src/pipeline.py and configs/pipeline_*.yaml.
- Pipeline: retriever (bm25 | dense | hybrid, optional rerank) -> top-5 evidence sentences
  -> optional 2-hop chain -> NLI verifier -> aggregation -> calibration/abstention.
- Write predictions in the official FEVER format (predicted_label, predicted_evidence as
  [page, sent_id] pairs) and score them with the official scorer.
- Produce one row per pipeline for the results table: label accuracy, macro-F1, FEVER score,
  supporting-fact F1, ECE: "NLI on gold evidence", "BM25 + NLI", "Hybrid + NLI",
  "Hybrid + 2-hop + NLI", "+ calibration / NEI when unsure".
- One command reproduces the table: python -m src.pipeline --table verification
Outputs: outputs/tables/verification.csv and .md.
```

### Prompt 22 · Improvement: fine-tune the verifier on FEVER, before and after (notebook 09)

```text
Task: The error analysis (notebook 07) shows that the verifier stage causes the largest share of
failures, and the verifier was never trained on FEVER. Write the code and notebook 09 to fine-tune the
verifier (roberta-large-mnli) on FEVER, then compare the system before and after on the same claims
and the same evidence: accuracy, macro-F1, FEVER score and ECE, with paired bootstrap intervals and a
second seed. Track every change in a before/after log. Do not change anything from the earlier
notebooks.
```

## Samir Subhash Inamdar: dense retrieval, fusion, reranking, bias check and ablations

### Prompt 6 · Off-the-shelf dense baseline (notebook 03)

```text
Task: Write src/retrieval/dense.py and notebooks/03_dense.ipynb.
- Encode all corpus sentences with sentence-transformers/all-MiniLM-L6-v2 (input "title: sentence"),
  L2-normalise, store float32, build a FAISS IndexFlatIP. Batch the encoding and save the embeddings
  as .npy shards so a session timeout does not lose work.
- Encode claims the same way and retrieve the top 100.
- Report the same metrics as the BM25 baseline, plus index size in GB and ms per query.
- Print 3 claims where dense beats BM25 and 3 where BM25 beats dense, with the retrieved sentences.
Outputs: outputs/dense_offshelf/run_test.jsonl, metrics.json, index files for a Kaggle Dataset.
```

### Prompt 7 · DPR checkpoint comparison (notebook 03)

```text
Task: On the 5k test subset only, encode the corpus pages' sentences needed for those claims
with facebook/dpr-ctx_encoder-single-nq-base and the claims with
facebook/dpr-question_encoder-single-nq-base (768-d, dot product, no normalisation).
Compare Recall@10, MRR, ms per query and index memory against MiniLM on the same subset.
Write 3 sentences on which encoder we keep and why.
```

### Prompt 8 · Fine-tune MiniLM with hard negatives (notebook 04)

```text
Task: Write src/retrieval/finetune.py.
- Training pairs: (claim, one annotated evidence sentence) for S and R claims in our 30k train split.
- Hard negatives: for each claim, the highest-ranked BM25 sentence that is NOT annotated evidence
  and is not from an evidence page.
- Loss: MultipleNegativesRankingLoss (in-batch negatives) with the hard negative as an extra column.
  Batch size as large as fits (aim 64-128), learning rate 2e-5, 1 epoch, warmup 10%, fp16, seed 42.
- Evaluate Recall@10 on validation before and after; re-encode the corpus and rebuild the FAISS index.
- Report test metrics in the same format as Prompt 6.
- Add a check for false negatives: show 10 hard negatives and flag any that look like valid evidence.
Outputs: models/minilm_ft/, outputs/dense_ft/run_test.jsonl, metrics.json.
```

### Prompt 9 · Hybrid retrieval with RRF (notebook 04)

```text
Task: Write src/retrieval/hybrid.py.
- Reciprocal Rank Fusion of the BM25 and fine-tuned dense top-100 lists: RRF(d) = sum 1/(60 + rank).
- Alternative: weighted score fusion alpha * minmax(dense) + (1 - alpha) * minmax(bm25), alpha tuned
  on validation over {0.2, ..., 0.8}.
- Report both on test, and Recall@K for K in {5, 10, 20, 50}.
- Unit test: BM25 list [A, B, C, D] and dense list [C, A, E, F] must give A = 0.0325, C = 0.0323 first.
Outputs: outputs/hybrid/run_test.jsonl, metrics.json.
```

### Prompt 10 · Optional cross-encoder rerank (notebook 04)

```text
Task: Write src/retrieval/rerank.py using cross-encoder/ms-marco-MiniLM-L-6-v2.
Rerank the hybrid top 50 per claim. Report MRR, nDCG@10 and ms per query with and without reranking.
Decision rule: keep the reranker only if MRR or downstream FEVER score improves by more than the
noise between two seeds; print the decision.
```

### Prompt 15 · Claim-only baseline (bias check) (notebook 07)

```text
Task: Train or prompt a classifier that sees ONLY the claim text (no evidence), e.g. fine-tune
MiniLM or DeBERTa for 1 epoch on the train split. Report its test accuracy and macro-F1 next to the
full system, and list the 10 words most associated with REFUTES (e.g. negations). Explain what the
gap means for how much our system really uses evidence.
```

### Prompt 16 · Ablation tables (notebook 07)

```text
Task: Write src/experiments/ablations.py that changes ONE factor at a time
from the best configuration and records the metric for each:
- Retrieval method: BM25 / dense off-the-shelf / dense fine-tuned / hybrid (Recall@10, FEVER score)
- Top-K: 5 / 10 / 20 / 50 (Recall@K and latency)
- Hops: 1 / 2 (supporting-fact recall, FEVER score)
- Reranking: off / on (MRR, FEVER score, ms per query)
- Verifier: RoBERTa-MNLI / DeBERTa / optional LLM on a 300-claim subset (macro-F1, ECE)
- Aggregation: rule vs concatenated premise
Run the best configuration with 3 seeds and report mean +/- std so we know which differences are real.
Outputs: outputs/tables/ablations.csv and .md (one row per factor setting, with a one-line takeaway).
```

## Mangesh Subhash Dixit: evidence chain, verifier, calibration, error analysis and demonstration

### Prompt 11 · Two-hop evidence chain (notebook 05)

```text
Task: Write src/chain/two_hop.py.
- Hop 1: query = claim; take the top-k sentences from the chosen retriever.
- Bridge entity: from the hop-1 sentences, take hyperlinked entity titles (from the wiki 'lines'
  field) or, if none, named entities via spaCy en_core_web_sm; drop entities already in the claim.
- Hop 2: query = claim text + bridge entity; retrieve again; keep hop-2 sentences only if their score
  is above a threshold tuned on validation; otherwise stop.
- Output per claim: an ordered chain of (hop, page_id, sent_id, text, score, bridge entity) and a
  flag missing_link = True when no confident hop 2 was found.
- Evaluate: (a) on FEVER claims whose annotated evidence spans 2+ pages, supporting-fact recall with
  1 hop vs 2 hops; (b) on HotpotQA dev distractor (2 correct + 8 decoy paragraphs given), supporting-
  fact P/R/F1 for 1 hop vs 2 hops.
- Print 3 example chains, one where the bridge worked and one where it failed.
Outputs: outputs/chain/chains_test.jsonl, metrics.json.
```

### Prompt 12 · NLI verifier and aggregation (notebook 06)

```text
Task: Write src/verify/nli.py.
- Model: start with cross-encoder/nli-deberta-v3-base; compare with roberta-large-mnli.
  Read the label order from model.config.id2label and assert the mapping to E / C / N is correct.
  Note in the README whether a checkpoint was trained on FEVER data (risk of leakage).
- For each claim and each evidence sentence: premise = "page title: sentence", hypothesis = claim;
  keep the three probabilities.
- Aggregation rule: if max p(contradiction) > theta_c -> REFUTES; elif max p(entailment) > theta_e
  -> SUPPORTS; else NOT ENOUGH INFO. Tune theta_c, theta_e on validation for macro-F1.
- Alternative: one concatenated premise of all evidence sentences; compare.
- Oracle test: run the verifier with annotated evidence instead of retrieved evidence (NEI claims get
  sentences sampled from the closest-matching page), report accuracy and macro-F1.
Outputs: outputs/verify/probs_*.parquet, metrics.json.
```

### Prompt 13 · Calibration and "not enough info when unsure" (notebook 06)

```text
Task: Write src/verify/calibrate.py.
- Fit a single temperature T on validation logits by minimising negative log-likelihood.
- Report ECE (10 bins) before and after, and draw a reliability diagram (confidence vs accuracy per bin).
- Add the abstention rule: if the top calibrated probability < tau, answer NOT ENOUGH INFO. Tune tau on
  validation; plot accuracy vs coverage (share of claims answered) for tau in [0.3, 0.9].
Outputs: T, tau, plots in outputs/calibration/, metrics.json.
```

### Prompt 17 · Error analysis by oracle substitution (notebook 07)

```text
Task: Write src/analysis/errors.py.
- Sample 50 wrong end-to-end predictions (stratified by gold label), seed 42.
- For each, attribute the error to one stage by giving stages their correct input in order:
  retriever (annotated page not in top-K) -> fusion/rerank (found but ranked too low) -> evidence chain
  (hop 1 right, hop 2 missing) -> verifier (evidence right, label wrong) -> calibration (confident
  S/R on an NEI claim).
- Output a table: stage, count, share, one example each. Also flag annotation problems (our evidence
  looks valid but is not in the annotated set).
Outputs: outputs/tables/errors.md and an examples file for the report.
```

### Prompt 19 · Demo notebook (notebook 08)

```text
Task: Write notebooks/demo.ipynb that runs fully offline from the saved Kaggle Datasets.
Input a claim -> show BM25 and dense top-5 side by side -> show the 2-hop chain with the bridge entity
-> show NLI probabilities per sentence -> final verdict with (page, sent_id) evidence and confidence.
Pre-run and cache outputs for 5 claims: one SUPPORTS, one REFUTES, one NEI, one 2-hop, one known failure
with its diagnosis. Each demo step must finish in under 5 seconds from cache.
```

### Prompt 23 · Final system: error analysis and demo with the fine-tuned verifier (notebook 10)

```text
Task: Notebooks 07 and 08 describe the system before the verifier was fine-tuned. Write notebook 10
to repeat the error analysis and rebuild the demo cache for the final system. Reuse the saved outputs
of notebooks 02 to 05 (retrieval and the evidence chain did not change) and the scripts from 07 and 08
with a new config file. Train nothing, and leave the outputs of 07 and 08 unchanged.
```

