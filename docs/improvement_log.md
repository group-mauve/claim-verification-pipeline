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
| 1 | Verifier fine-tuned on FEVER + temperature scaling (notebook 09) | 5,000 | not run yet | not run yet | not run yet | not run yet | not run yet |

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
- **Results:** to be copied from `outputs/tables/improvements.md`.
