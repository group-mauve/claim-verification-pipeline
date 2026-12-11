# Improvement log

Tracks every change made after the first complete version of the project, with results before and after.

**Baseline (frozen):** commit `e3b6d44`, best configuration chosen in notebook 07: two-hop chain (top 5), RoBERTa-large-MNLI
on each sentence, threshold rule, calibration. Its outputs stay in notebook 07 and are not overwritten.

## Rules, fixed before the first run

1. One change at a time. All other stages stay the same.
2. A change is adopted only if it wins on **validation** claims, in both macro-F1 and FEVER score.
3. Test results are reported whether or not the change is adopted.
4. A difference is called real only if its 95% paired bootstrap interval excludes zero and, when a second seed is
   available, it is larger than twice the standard deviation over the seeds.

The idea for change 1 came from an error analysis on test claims, so the choice of *what* to improve was informed by them.
The training, the choice of epoch, the temperature and the decision to adopt use only train and validation claims.

## Changes

| # | Change | Claims | Label accuracy | Macro-F1 | FEVER score | ECE | Adopted? |
|---|---|---|---|---|---|---|---|
| 0 | Baseline (notebook 07) | 5,000 | 0.6944 | 0.6919 | 0.6576 | 0.1868 | – |
| 0 | Baseline, same settings | all 19,998 | 0.6961 | 0.6936 | 0.6604 | 0.1805 | – |
| 1 | Verifier fine-tuned on FEVER + temperature scaling (notebook 09) | 5,000 | 0.7898 | 0.7872 | 0.7474 | 0.0437 | yes |
| 1 | Same | all 19,998 | 0.7906 | 0.7880 | 0.7508 | 0.0428 | yes |

### Change 1: verifier fine-tuned on FEVER

- **Why:** the verifier stage causes 45.5% of failures, and the verifier had never seen FEVER. A further 42.1% are NOT ENOUGH INFO
  claims answered SUPPORTS or REFUTES, which a trained verifier may also reduce.
- **What changes:** RoBERTa-large-MNLI is trained on our 30,000 train claims with retrieved evidence. It reads the 5 sentences
  together, and the label is its most probable class, so the thresholds θe, θc and τ are no longer needed.
- **What stays the same:** corpus, retrieval, reranking, evidence chain, and the 5 sentences each claim receives.
- **Also addresses:** the calibration limitation in the report. The temperature is fitted to the same distribution that gives the label.
- **Risk we check for:** a trained model may guess from the claim's wording. Notebook 09 tests this with another claim's
  evidence, and on claims the claim-only model gets wrong.
- **Code:** `src/verify/finetune_nli.py`, `src/experiments/improve.py`, `configs/improve.yaml`, `notebooks/09_improve_verifier.ipynb`.

#### Results (Kaggle, notebook 09, commit `ce709cb`)

**Decision on validation:** macro-F1 0.6814 → 0.8153 and FEVER score 0.6750 → 0.7845, so the change is adopted.
The recomputed baseline gives the same label as notebook 07 on 5,000 of 5,000 claims.

Step by step. Every row reads the same 5 sentences per claim:

| Claims | System | Label accuracy | Macro-F1 | FEVER score | ECE | F1 S / R / NEI | Wrong label | Right label, evidence incomplete |
|---|---|---|---|---|---|---|---|---|
| 5,000 | Before | 0.6944 | 0.6919 | 0.6576 | 0.1868 | 0.808 / 0.673 / 0.595 | 1,528 | 184 |
| 5,000 | Step 1: verifier fine-tuned | 0.7898 | 0.7872 | 0.7474 | 0.1212 | 0.860 / 0.796 / 0.705 | 1,051 | 212 |
| 5,000 | Step 2: + temperature scaling | 0.7898 | 0.7872 | 0.7474 | 0.0437 | 0.860 / 0.796 / 0.705 | 1,051 | 212 |
| all 19,998 | Before | 0.6961 | 0.6936 | 0.6604 | 0.1805 | 0.803 / 0.683 / 0.595 | 6,077 | 714 |
| all 19,998 | Step 1: verifier fine-tuned | 0.7906 | 0.7880 | 0.7508 | 0.1205 | 0.856 / 0.801 / 0.707 | 4,187 | 796 |
| all 19,998 | Step 2: + temperature scaling | 0.7906 | 0.7880 | 0.7508 | 0.0428 | 0.856 / 0.801 / 0.707 | 4,187 | 796 |

Change, 95% paired bootstrap interval, and standard deviation over two fine-tuning seeds (42 and 43). All are real by rule 4:

| Claims | Metric | Change | 95% interval | Seed std |
|---|---|---|---|---|
| 5,000 | Label accuracy | +0.0954 | +0.0830 to +0.1078 | 0.0004 |
| 5,000 | Macro-F1 | +0.0953 | +0.0828 to +0.1078 | 0.0008 |
| 5,000 | FEVER score | +0.0898 | +0.0782 to +0.1018 | 0.0024 |
| all 19,998 | Label accuracy | +0.0945 | +0.0882 to +0.1012 | 0.0021 |
| all 19,998 | Macro-F1 | +0.0944 | +0.0880 to +0.1009 | 0.0026 |
| all 19,998 | FEVER score | +0.0904 | +0.0843 to +0.0966 | 0.0034 |

We report seed 42 everywhere. Seed 43 gives FEVER score 0.7440 on the 5,000 claims and 0.7461 on all claims.

**Claims fixed and broken** (FEVER-correct before against after):

| Claims | Fixed | Broken | SUPPORTS | REFUTES | NOT ENOUGH INFO |
|---|---|---|---|---|---|
| 5,000 | 730 | 281 | 160 / 29 | 241 / 100 | 329 / 152 |
| all 19,998 | 2,842 | 1,034 | 670 / 113 | 895 / 356 | 1,277 / 565 |

**Does the new verifier read the evidence?** (5,000 claims)

| Check | Before | After |
|---|---|---|
| NOT ENOUGH INFO answers when shown another claim's evidence (higher is better) | 97.9% | 91.2% |
| Accuracy on claims the claim-only model gets wrong | 52.3% | 57.5% |
| Macro-F1 above the claim-only model (0.6274) | +0.0645 | +0.1598 |

#### What we conclude

- The gain is large and holds on both claim sets, for all three labels and for both seeds.
- **One check got worse.** With another claim's evidence, the new verifier still answers SUPPORTS or REFUTES on 8.8% of claims
  (before: 2.1%). So it sometimes answers from the claim's wording or from what it learned in training.
- Retrieval did not change. More claims now have the right label but incomplete evidence (184 → 212 on the 5,000 claims),
  because the new verifier gets more labels right.
- Notebooks 07 and 08 describe the **baseline**. Notebook 10 repeats the error analysis and the demo for the final system.

#### Failures per stage (notebook 10, commit `70584cc`, 5,000 claims)

Notebook 10 gives the same labels as notebook 09 on 5,000 of 5,000 claims.

| Stage | Before | After | Change |
|---|---|---|---|
| Retriever | 1 (0.1%) | 1 (0.1%) | 0 |
| Fusion / rerank | 77 (4.5%) | 98 (7.8%) | +21 |
| Evidence chain | 134 (7.8%) | 181 (14.3%) | +47 |
| Verifier | 779 (45.5%) | 439 (34.8%) | −340 |
| Calibration (NEI claim answered SUPPORTS or REFUTES) | 721 (42.1%) | 544 (43.1%) | −177 |
| **All failures** | **1,712** | **1,263** | **−449** |

#### Final verifier with each retrieval method (5,000 claims)

| Evidence (top 5) | Label accuracy | Macro-F1 | FEVER score | Final system minus this row, FEVER (95% interval) |
|---|---|---|---|---|
| BM25 | 0.7710 | 0.7706 | 0.6918 | +0.0556 (+0.0462 to +0.0646) |
| Dense, fine-tuned | 0.7784 | 0.7779 | 0.7074 | +0.0400 (+0.0302 to +0.0498) |
| Hybrid (RRF) | 0.7876 | 0.7860 | 0.7338 | +0.0136 (+0.0062 to +0.0210) |
| Hybrid + rerank (one hop) | 0.7902 | 0.7877 | 0.7480 | −0.0006 (−0.0030 to +0.0020) |
| Two-hop chain (final system) | 0.7898 | 0.7872 | 0.7474 | |

With the annotated evidence, the final verifier's label accuracy is 0.8668.
