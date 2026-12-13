# Dense Retrieval, Chain-of-Evidence and Entailment Verification

**Project report · Group Mauve**

Atul Chandrakant Kulkarni · Samir Subhash Inamdar · Mangesh Subhash Dixit

Executive Post-Graduate Diploma in AI & Data Science, C-MInDS, IIT Bombay

Code: https://github.com/group-mauve/claim-verification-pipeline

## Summary

We built a system that checks a factual claim against Wikipedia. It retrieves evidence sentences, optionally follows a link to a second page, and labels the claim SUPPORTS, REFUTES or NOT ENOUGH INFO (NEI). Every answer lists the page and sentence number of its evidence.

Our final system reaches a FEVER score of 0.7508 and a label accuracy of 0.7906 on all 19,998 test claims. The FEVER score counts an answer only if the label is right and, for SUPPORTS and REFUTES, a complete set of annotated evidence was also found. The main findings are:

- **Fine-tuning the verifier on FEVER gave a large gain.** With the same retrieved evidence, the FEVER score rises from 0.6604 to 0.7508, and the calibration error falls from 0.1805 to 0.0428.
- **Combining retrievers helps.** Fusing BM25 with a fine-tuned dense retriever and then reranking raises sentence Recall@10 from 0.8267 (BM25) to 0.9228.
- **The second hop does not help on FEVER.** It improves supporting-fact F1 on HotpotQA from 0.4218 to 0.4543, but leaves the FEVER score unchanged within noise.
- **Claim wording alone is a strong cue.** A model that never sees evidence reaches macro-F1 0.6274, against 0.7872 for our final system on the same 5,000 claims.
- **We come close to the state of the art.** Our FEVER score of 75.08% is 2.62 points below the best published system we compare with (77.70%). Ours is measured on development claims with a smaller, easier corpus, so the two are not directly comparable.

We report two versions. The **earlier system** uses a verifier that was not trained on FEVER. Its error analysis led to the **final system**, which changes only the verifier and the way its output becomes a label.

## 1. Problem and motivation

There are far more factual claims online than people can check by hand. An automatic checker is useful only if a reader can see why it gave its answer, so it must return its evidence as well as a label.

Three gaps in simpler approaches motivated this project:

1. **Relevant is not the same as sufficient.** A retriever ranks sentences by similarity to the claim. A sentence can share every keyword with the claim and still prove nothing.
2. **Keyword retrieval misses paraphrases.** The original FEVER baseline finds pages with TF-IDF, which matches words. If the right page is missed at this step, no later step can recover it.
3. **Some claims need two facts.** For "The director of Inception was born in London", one page names the director and another gives the birthplace. The second page is hard to find from the claim alone.

A fourth concern is confidence. A checker should answer NOT ENOUGH INFO when its evidence is weak, and its stated confidence should match how often it is right.

## 2. Related work

**FEVER** (Thorne et al., 2018) provides 185,445 claims labelled against Wikipedia, with annotated evidence sentences. Its baseline retrieves 5 pages and 5 sentences with TF-IDF, then classifies the claim with a decomposable attention model. In the paper, 16.82% of claims need more than one evidence sentence and 12.15% need sentences from more than one page.

**Dense Passage Retrieval** (Karpukhin et al., 2020) encodes questions and passages as vectors and is trained so that each question is closest to its own passage. The other passages in the batch, plus one difficult BM25 result, serve as negatives. On Natural Questions, top-20 accuracy rises from 59.1% (BM25) to 78.4%. On SQuAD, BM25 remains better (68.8% against 63.2%), which is one reason to combine the two methods.

**HotpotQA** (Yang et al., 2018) contains questions that need facts from two paragraphs, with the supporting sentences annotated. We use it to test our second hop on data designed for multi-hop reasoning.

**Later FEVER systems** keep the same three stages but fine-tune each one on FEVER. KGAT (Liu et al., 2020) reasons over a graph of evidence sentences. ProoFVer (Krishna et al., 2022) generates natural-logic proofs. BEVERS (DeHaven and Scott, 2023) shows that careful tuning of a standard pipeline is enough to exceed both.

## 3. Data and corpus

| Item | Size | Use |
|---|---|---|
| Training claims | 30,000 (16,508 S / 6,141 R / 7,351 NEI) | Fine-tuning the dense retriever and the final verifier; training the claim-only baselines |
| Validation claims | 2,000 (1,101 S / 409 R / 490 NEI) | Tuning all settings; choosing the best configuration |
| Test claims, full | 19,998 (6,666 per class) | Retrieval, first pipelines, earlier and final system |
| Test claims, 5k subset | 5,000 (1,667 S / 1,667 R / 1,666 NEI) | Ablations, error analysis, earlier and final system |
| HotpotQA, distractor dev | 7,405 questions (500 for tuning, 6,905 for results) | Second-hop evaluation |

S = SUPPORTS, R = REFUTES. Our test claims are the labelled FEVER shared-task development set, because the labels of the official test set are not public. Retrieval metrics use the 13,332 SUPPORTS and REFUTES claims, since NEI claims have no annotated evidence.

**Corpus.** The full FEVER dump has 5.4 million pages, too many to encode within our Kaggle limits. We built a corpus of 50,000 pages (308,328 sentences):

- 9,197 pages that contain annotated evidence, so every SUPPORTS and REFUTES claim can be answered.
- 40,803 decoy pages, chosen because BM25 ranks them highly for some claim although they are not its evidence. They make the search harder than random pages would.

This design makes our task easier than the official one, because the evidence is guaranteed to be present and there are about 100 times fewer pages to search. Section 7 takes this into account.

## 4. Method

![Figure 1. The pipeline. Each claim passes through five stages.](figures/pipeline.png)

### 4.1 Retrieval

- **BM25** scores sentences by word overlap. We tuned its two parameters on validation (k1 = 0.6, b = 0.4).
- **Dense retrieval** uses the MiniLM sentence encoder (384 dimensions) with exact FAISS search. We fine-tuned it on 22,649 claim and evidence pairs for one epoch (batch 128, learning rate 2e-5). Each claim's negatives are the other sentences in the batch, including one hard negative per claim: the highest-ranked BM25 sentence that is not from an evidence page.
- **Hybrid fusion** merges the two rankings with Reciprocal Rank Fusion (RRF). Each sentence scores the sum of 1 / (60 + rank) over the two lists. RRF uses ranks because BM25 and cosine scores are on different scales.
- **Reranking** scores the top 50 fused sentences with a cross-encoder, which reads the claim and the sentence together. We decided in advance to keep it only if its validation gain exceeded the difference between two training seeds. It did: the MRR gain was 0.0252 against a seed difference of 0.0003.

### 4.2 Two-hop evidence chain

1. Hop 1 takes the top 5 retrieved sentences.
2. From the top 3 of these, we collect up to 2 bridge entities: linked Wikipedia pages, or named entities if a sentence has no links. Entities already in the claim are skipped.
3. Hop 2 searches again with the claim plus the bridge entity.
4. Up to 2 hop-2 sentences replace the lowest-ranked hop-1 sentences if their similarity passes a threshold tuned on validation (0.8 on FEVER).

The chain always has 5 sentences, because the FEVER score reads only the first 5. This also makes one hop and two hops directly comparable. The system records which entity led to each hop-2 sentence.

### 4.3 Verifier

**Earlier system.** A natural language inference (NLI) model reads each evidence sentence with the claim and gives probabilities for entailment, contradiction and neutral. A rule then combines the sentences:

1. If the highest contradiction probability exceeds θc, answer REFUTES.
2. Otherwise, if the highest entailment probability exceeds θe, answer SUPPORTS.
3. Otherwise, answer NOT ENOUGH INFO.

In the chosen configuration, θc = 0.99 and θe = 0.85. Neither NLI checkpoint was trained on FEVER claims or labels, so there is no label leakage.

**Final system.** We fine-tuned RoBERTa-large-MNLI on our own training claims:

- **Input:** the claim and its 5 evidence sentences, joined into one text. The model can therefore combine facts from several sentences.
- **Output:** the most probable of the three classes is the label, so the thresholds θc and θe are no longer needed.
- **Training data:** 29,889 claims with the evidence our own hybrid retriever and reranker found. We removed 111 claims whose text also appears in validation or test. Where retrieval had missed the annotated evidence (2,646 claims, 8.9%), we put it into the 5 sentences.
- **Settings:** 2 epochs, batch 16, learning rate 1e-5, and a loss weighted by class because the training claims are not balanced. We kept the epoch with the better validation macro-F1.

### 4.4 Calibration

Temperature scaling divides the claim-level log-probabilities by one number T, fitted on validation, to correct over-confidence. In the earlier system, if the confidence in the chosen label is then below a threshold τ, the system answers NOT ENOUGH INFO. The final system needs no such threshold, because NOT ENOUGH INFO is one of the classes the verifier was trained on. Its temperature is 1.62. We measure calibration by expected calibration error (ECE): the average gap between stated confidence and actual accuracy. Lower is better.

## 5. Novelty and contributions

We do not propose a new model. Our contribution is a complete, traceable pipeline built from existing parts, with controlled experiments that show which parts help.

| Component | Reused (cited in the references) | What we added |
|---|---|---|
| Corpus | FEVER Wikipedia dump | 50,000-page corpus with BM25 decoys and full evidence coverage |
| BM25 | Pyserini | Sentence-level index with evidence ids; tuning |
| Dense retriever | MiniLM, sentence-transformers, FAISS | Fine-tuning on FEVER with BM25 hard negatives |
| Fusion and reranking | RRF formula, MS MARCO cross-encoder | Own fusion code; a rule for keeping the reranker, fixed in advance |
| Evidence chain | spaCy entity recogniser | Own two-hop search that records the source of each sentence |
| Verifier | DeBERTa and RoBERTa NLI checkpoints | Fine-tuning on FEVER with our own retrieved evidence; temperature scaling. Earlier system: aggregation rule, tuned thresholds, NEI when unsure |
| Evaluation | Official FEVER scorer | Own metric code, checked against the official scorer; seed and bootstrap tests; error attribution by stage; claim-only bias check |

## 6. Results

### 6.1 Retrieval

Sentence-level results on all SUPPORTS and REFUTES test claims:

| System | Recall@5 | Recall@10 | Recall@20 | MRR | nDCG@10 |
|---|---|---|---|---|---|
| BM25 | 0.7573 | 0.8267 | 0.8808 | 0.7220 | 0.7152 |
| Dense, off the shelf | 0.7866 | 0.8608 | 0.9079 | 0.7166 | 0.7189 |
| Dense, fine-tuned | 0.8051 | 0.8835 | 0.9273 | 0.7421 | 0.7448 |
| Hybrid (RRF) | 0.8585 | 0.9080 | 0.9421 | 0.8392 | 0.8237 |
| **Hybrid + rerank** | **0.8846** | **0.9228** | **0.9481** | **0.8810** | **0.8578** |

- **Every step improves every column except one.** The off-the-shelf dense model has slightly lower MRR than BM25.
- **The two retrievers fail on different claims.** BM25 finds "Mason Evans, Jr. grows up in Idaho" by its rare name, while the dense model returns Marcus C. Evans Jr. For "Psych takes place in Massachusetts", the dense model ranks the right sentence first and BM25 misses the page.
- **Weighted score fusion beat RRF.** With a weight tuned on validation, it reached Recall@10 0.9190 and MRR 0.8545. We kept RRF, our planned design, which needs no tuned weight. Reranking the weighted version is untested.
- **MiniLM beat the original DPR checkpoint** on the 5k subset: Recall@10 0.855 against 0.800, with an index half the size. This is the one model choice we made on test claims, not validation claims.

### 6.2 Two-hop chain

| Data | Metric | One hop | Two hops |
|---|---|---|---|
| HotpotQA (6,905 questions) | Supporting-fact F1 | 0.4218 | **0.4543** |
| HotpotQA (6,905 questions) | Supporting-fact recall | 0.5768 | **0.6223** |
| FEVER claims that need two pages (1,741) | Supporting-fact recall | 0.5084 | 0.5069 |
| FEVER claims that need two pages (1,741) | Complete evidence found | 0.4882 | 0.4865 |

The second hop helps on HotpotQA, which was built to need it, but not on FEVER. On FEVER, the tuned threshold is so strict that 89.7% of test claims receive no hop-2 sentence. When we searched the 5k subset for a demonstration, we found no two-page claim where hop 2 completed the annotated evidence with a page that hop 1 had missed.

### 6.3 First full pipeline

These first results use DeBERTa-v3-base on all 19,998 test claims:

| Pipeline | Label accuracy | Macro-F1 | FEVER score | ECE |
|---|---|---|---|---|
| BM25 + verifier | 0.5435 | 0.5090 | 0.4398 | 0.3353 |
| Hybrid + rerank + verifier | 0.5615 | 0.5250 | 0.5186 | 0.3247 |
| + second hop | 0.5610 | 0.5245 | 0.5171 | 0.3247 |
| + calibration | 0.5509 | 0.5431 | 0.5137 | 0.0512 |
| Annotated evidence + verifier | 0.7529 | 0.7423 | 0.7520 | 0.2256 |

Better retrieval raised the FEVER score by 0.0788. The last row gives the verifier the annotated evidence, so it shows what perfect retrieval would achieve. NEI claims have no annotated evidence and receive sentences from the closest-matching page instead. Even then, about a quarter of the labels are wrong, which pointed to the verifier as the next thing to improve.

### 6.4 Earlier system: best configuration without training the verifier

We chose the verifier, the way of combining sentences and the number of hops on validation claims. The choice was two hops, RoBERTa-large-MNLI applied to each sentence, and calibration. On the 5k subset:

| Label accuracy | Macro-F1 | FEVER score | ECE |
|---|---|---|---|
| 0.6944 | 0.6919 | **0.6576** | 0.1868 |

On the same 5k claims, the configuration with DeBERTa instead of RoBERTa has a FEVER score of 0.5454.

### 6.5 Final system: before and after fine-tuning the verifier

The error analysis of the earlier system (Section 9) showed that most failures come from judging the evidence. We therefore fine-tuned the verifier and kept everything else the same: each claim receives the same 5 sentences before and after. We decided in advance to adopt the new verifier only if it won on validation claims in both macro-F1 and FEVER score. It did: macro-F1 rose from 0.6814 to 0.8153 and the FEVER score from 0.6750 to 0.7845.

| Test claims | System | Label accuracy | Macro-F1 | FEVER score | ECE |
|---|---|---|---|---|---|
| 5k subset | Earlier | 0.6944 | 0.6919 | 0.6576 | 0.1868 |
| 5k subset | **Final** | **0.7898** | **0.7872** | **0.7474** | **0.0437** |
| All 19,998 | Earlier | 0.6961 | 0.6936 | 0.6604 | 0.1805 |
| All 19,998 | **Final** | **0.7906** | **0.7880** | **0.7508** | **0.0428** |

- **The gain is real.** On all claims, the FEVER score rises by 0.0904 (95% bootstrap interval +0.0843 to +0.0966). A second training seed gives 0.7461, so the training noise is far smaller than the gain. We report seed 42 throughout.
- **More claims were fixed than broken.** Judged by the FEVER score, 2,842 of the 19,998 claims became right and 1,034 became wrong. Each of the three labels gained.
- **Both steps improve calibration.** The ECE falls from 0.1805 to 0.1205 with fine-tuning and then to 0.0428 with temperature scaling, which does not change any label.
- **We changed two things together:** the training, and reading the sentences jointly with the most probable class as the label. The gain belongs to the combination. Joining the sentences without training made RoBERTa worse (Section 8).

The final verifier still depends on good retrieval. On the 5k subset:

| Evidence given to the final verifier | Label accuracy | FEVER score | Gain of the final system in FEVER score (95% interval) |
|---|---|---|---|
| BM25 | 0.7710 | 0.6918 | +0.0462 to +0.0646 |
| Dense, fine-tuned | 0.7784 | 0.7074 | +0.0302 to +0.0498 |
| Hybrid (RRF) | 0.7876 | 0.7338 | +0.0062 to +0.0210 |
| Hybrid + rerank, one hop | 0.7902 | 0.7480 | −0.0030 to +0.0020 |
| Two hops (final system) | 0.7898 | 0.7474 | |

Better retrieval and reranking raise the FEVER score as before, and the second hop again makes no real difference. The verifier was trained once, on reranked one-hop evidence, and was not retrained for each row. Given the annotated evidence, its label accuracy is 0.8668, so about 13% of labels would be wrong even then.

## 7. Comparison with published results

### 7.1 FEVER

| System | Label accuracy (%) | FEVER score (%) | Evaluated on |
|---|---|---|---|
| FEVER baseline (Thorne et al., 2018) | 50.91 | 31.87 | Official test, 5.4M pages |
| UNC-NLP, 2018 shared-task winner | 68.21 | 64.21 | Official test, 5.4M pages |
| KGAT (Liu et al., 2020) | 74.07 | 70.38 | Official test, 5.4M pages |
| ProoFVer (Krishna et al., 2022) | 79.47 | 76.82 | Official test, 5.4M pages |
| BEVERS (DeHaven and Scott, 2023) | 80.24 | 77.70 | Official test, 5.4M pages |
| Ours, earlier system | 69.61 | 66.04 | 19,998 dev claims, 50,000 pages |
| **Ours, final system** | **79.06** | **75.08** | 19,998 dev claims, 50,000 pages |

The UNC-NLP figures come from the shared-task paper, and the KGAT, ProoFVer and BEVERS figures from the BEVERS paper.

**Verdict: close to, but below, the state of the art.** The final system is 2.62 points below BEVERS on FEVER score and 1.18 points below on label accuracy, even though our setting is easier. Its score is higher than those of KGAT and the 2018 systems, but this is not a like-for-like comparison: our corpus is about 100 times smaller and always contains the evidence, and we use development claims, not the official test claims. We therefore do not claim to improve on any of them.

Fine-tuning the verifier on FEVER, which BEVERS also does, closed most of the gap: the earlier system was 11.66 points below BEVERS.

For retrieval, the FEVER baseline finds complete evidence in its 5 selected sentences for 44.22% of development claims. Our reranked hybrid does so for 90.56%, and BEVERS reports 94.41% recall at 5 sentences. Ours is 3.85 points below BEVERS, which searches all of Wikipedia, and about twice the FEVER baseline.

### 7.2 HotpotQA

| System | Supporting-fact F1 (%) |
|---|---|
| HotpotQA baseline (Yang et al., 2018), distractor dev | 66.66 |
| Ours, two hops, distractor dev | 45.43 |

**Verdict: below the trained baseline.** The baseline is trained on HotpotQA to select supporting facts. Ours is not trained on it and always returns 4 sentences, which limits precision. We use HotpotQA to compare one hop with two, not to compete on the benchmark.

## 8. Ablations

These ablations were run on the **earlier system**. Each row changes one factor of it. Section 6.5 repeats the retriever and hop comparisons with the final verifier. We call a difference real only if it passes two tests: it is larger than twice the standard deviation over training seeds, and its 95% bootstrap interval over the test claims excludes zero.

| Factor | Result on the 5k subset | Real difference? |
|---|---|---|
| Retriever (FEVER score) | BM25 0.6004; dense off the shelf 0.6288; dense fine-tuned 0.6200; hybrid 0.6484; hybrid + rerank 0.6592 | Yes, rerank over hybrid (+0.0024 to +0.0192) |
| Evidence sentences K (FEVER score, 1,000 claims) | K = 5: 0.6570; 10: 0.6340; 20: 0.5850; 50: 0.5330 | Yes, 5 over 10 (+0.0100 to +0.0360) |
| Hops (FEVER score) | One 0.6592; two 0.6576 | No (−0.0006 to +0.0040) |
| Verifier (macro-F1) | RoBERTa-large 0.6919; DeBERTa-base 0.5706 | Yes (+0.1069 to +0.1359) |
| Verifier (macro-F1, 300 claims) | RoBERTa-large 0.6516; Qwen2.5-1.5B without training 0.6379 | No (−0.0430 to +0.0768) |
| Combining evidence (macro-F1) | Each sentence separately 0.6919; all sentences joined 0.6466 | Yes (+0.0327 to +0.0584) |
| Calibration (ECE) | Off 0.2516; on 0.1868 | Not tested; labels unchanged |
| Fine-tuning the verifier (macro-F1) | Earlier system 0.6919; final system 0.7872 | Yes (+0.0828 to +0.1078) |

The retriever rows use one hop. The last row uses two verifier training seeds. Over the three retriever seeds, the one-hop FEVER score was 0.6592, 0.6594 and 0.6592.

![Figure 2. Earlier system: reading more sentences finds more evidence but gives worse answers. Recall@K covers the 5k subset; the FEVER score covers 1,000 claims.](figures/topk.png)

- **More evidence made answers worse.** From K = 5 to K = 50, recall rises from 0.8808 to 0.9653 while the FEVER score falls from 0.6570 to 0.5330. A likely reason is that the rule acts on the single most extreme sentence, so each extra sentence is another chance of a false alarm. Verifier time also grows, from 29 to 188 ms per claim.
- **Better recall did not always give better answers.** The fine-tuned dense model has higher recall than the off-the-shelf one, but a lower FEVER score when used alone (0.6200 against 0.6288). We did not test whether this gap is real.
- **The best way to combine evidence depends on the model.** With DeBERTa, joining the sentences worked better (macro-F1 0.6354 against 0.5250 on the full test set). With RoBERTa, scoring them separately did, until we trained it on joined sentences (Section 6.5).

## 9. Error analysis

We analysed both systems on the same 5,000 claims. The earlier system fails on 1,712 of them and the final system on 1,263. In 1,051 of the final failures the label is wrong, and in 212 the label is right but the evidence is incomplete. We attributed each failure to a stage by replacing that stage's input with the correct one and checking whether the answer became right.

| Stage | Earlier system | Final system | Typical failure |
|---|---|---|---|
| Verifier | 779 (45.5%) | 439 (34.8%) | Wrong label although the evidence was found, or even with the annotated evidence |
| Calibration | 721 (42.1%) | 544 (43.1%) | SUPPORTS or REFUTES given for an NEI claim |
| Evidence chain | 134 (7.8%) | 181 (14.3%) | One of two required pages is missing |
| Fusion and reranking | 77 (4.5%) | 98 (7.8%) | Evidence retrieved but ranked below the top 5 |
| Retriever | 1 (0.1%) | 1 (0.1%) | No evidence page among the candidates |
| **All failures** | **1,712** | **1,263** | |

- **Fine-tuning removed 340 verifier failures and 177 wrong answers on NEI claims.** These were the two stages it was meant to improve.
- **Judging evidence is still the main difficulty.** The first two rows make up 77.8% of the final failures. The largest group is now NEI claims that receive a SUPPORTS or REFUTES answer.
- **Incomplete evidence matters more than before.** The chain and reranking rows grew, although retrieval did not change. Claims that failed at the verifier can now fail only because their evidence is incomplete. The small retriever share partly reflects our restricted corpus.
- **Extra sentences can distract the verifier.** For "In The 100, adults are the first to return to Earth after a devastating nuclear apocalypse", the deciding sentence is ranked first. Given that sentence alone, the final verifier answers REFUTES. With four weaker sentences added, NEI wins narrowly (0.438 against 0.411).
- **Some failures may be gaps in the annotation.** In 74 final failures the label is right and the verifier found a convincing sentence that the annotators did not list.

**The thresholds of the earlier system.** They turned 414 SUPPORTS or REFUTES claims into wrong NEI answers although the right label had the highest probability. They also made 753 NEI claims right that would otherwise have been wrong. For example, "Dan Brown died June 22, 1964" had a contradiction probability of 0.982, just below θc = 0.99, so that system wrongly answered NEI. The final system has no thresholds.

### Does the system use the evidence?

FEVER claims were written by people, and their wording can reveal the label. We trained models on the claim text alone to measure this:

| Model (5k subset) | Accuracy | Macro-F1 |
|---|---|---|
| Claim-only DeBERTa, no evidence | 0.6378 | 0.6274 |
| Earlier system | 0.6944 | 0.6919 |
| Final system | 0.7898 | 0.7872 |

The claim-only model is far above chance (accuracy 0.3333). Words such as "only", "incapable" and "refused" are strongly associated with REFUTES. The earlier system beat it by only 0.0645 macro-F1, and our first full pipeline scored below it on the full test set (0.5431 against 0.6158). The final system beats it by 0.1598. This comparison is also fairer, because both models were trained on FEVER labels.

A trained verifier might guess from the claim's wording instead of reading the evidence, so we ran two checks:

| Check (5k subset) | Earlier system | Final system |
|---|---|---|
| Accuracy on the claims that the claim-only model gets wrong | 52.3% | 57.5% |
| NEI answers when each claim is shown another claim's evidence | 97.9% | 91.2% |

The first check improved: the final system does better where wording misleads. **The second got worse.** With unrelated evidence, NEI is the only justified answer, yet the final system still answers SUPPORTS or REFUTES for 8.8% of claims, against 2.1% before. This suggests that it mostly relies on the evidence, but that fine-tuning also taught it some shortcuts.

## 10. Strengths, limitations and future work

### Strengths

- Every answer can be traced to page and sentence numbers.
- All settings, and the best configuration, were chosen on validation claims. The one exception is the choice of MiniLM over DPR (Section 6.1).
- Differences are tested against both seed noise and sampling noise, and negative results are reported.
- The code has unit tests, and each experiment runs from a configuration file.

### Limitations

- **Restricted corpus.** The evidence is always among our 50,000 pages. Scores on full Wikipedia would probably be lower.
- **The verifier sometimes answers without support.** It gives SUPPORTS or REFUTES for 8.8% of claims shown unrelated evidence, and wrong answers on NEI claims are now the largest group of failures.
- **Test claims guided what we improved.** We chose to fine-tune the verifier after an error analysis on test claims. Training, the choice of epoch, the temperature and the decision to adopt it used only training and validation claims.
- **The second hop gives no measurable gain on FEVER**, with either verifier.
- **Some ablations cover only the earlier system.** We did not repeat the tests of the number of sentences, the verifier model and the LLM for the final system.

### Future work

1. Train the verifier to answer NEI when the evidence is unrelated, by adding training claims paired with another claim's evidence.
2. Fine-tune the reranker on FEVER, since incomplete evidence now causes a larger share of failures. Reranking the weighted fusion, which beat RRF before reranking, is a smaller step in the same direction.
3. Trigger the second hop only when the first-hop evidence looks incomplete.
4. Scale to all 5.4 million pages with a compressed index, which would allow a direct comparison with published systems.

## 11. Conclusion

Combining keyword and dense retrieval, then reranking, finds complete evidence for about 9 in 10 claims in our corpus. The remaining difficulty is deciding what the evidence proves. The error analysis of our earlier system pointed to the verifier, and fine-tuning it on FEVER raised the FEVER score from 0.6604 to 0.7508 on all test claims, with confidence values that match accuracy much better. The second hop, which we expected to help, made no measurable difference on FEVER. The final system comes within 2.62 FEVER points of the best published system we compare with. Its main remaining weakness is answering SUPPORTS or REFUTES on NEI claims, and reducing these answers is the most promising next step.

## 12. Individual contributions

The team began with four members. Nikhil Japtiwale left the project in December 2026 for personal reasons, and the remaining three members shared his component: the verifier, calibration and the bias check.

The work is divided into three equal shares, each covering one part of the pipeline with its experiments.

### Atul Chandrakant Kulkarni: data, evaluation, BM25, integration and the fine-tuned verifier

- **Component:** data splits, the 50,000-page corpus, metric code, BM25, the end-to-end pipeline, and fine-tuning the verifier on FEVER.
- **Result:** the corpus covers all annotated evidence, and the metric code matches the official FEVER scorer. BM25 reaches Recall@10 0.8267 at 3.85 ms per query. Fine-tuning the verifier raises the FEVER score on all test claims from 0.6604 to 0.7508.
- **Work done personally:** led the corpus and the evaluation code, the tuning of BM25, the integration of each component into the pipeline, and the fine-tuning of the verifier with its before-and-after comparison.

### Samir Subhash Inamdar: dense retrieval, fusion, reranking, bias check and ablations

- **Component:** MiniLM encoding and fine-tuning, the DPR comparison, hybrid fusion, the cross-encoder reranker, the claim-only baselines and the ablation study.
- **Result:** Recall@10 rises from 0.8267 (BM25) to 0.9228, and MRR from 0.7220 to 0.8810. The claim-only model reaches macro-F1 0.6274 on the 5k subset, which measures how much the wording alone reveals.
- **Work done personally:** led the dense retriever and its fine-tuning with BM25 hard negatives, the comparison with DPR, the fusion and reranking with the rule for keeping the reranker, the claim-only baselines, and the one-factor-at-a-time ablations with the seed and bootstrap tests.

### Mangesh Subhash Dixit: evidence chain, verifier, calibration, error analysis and demonstration

- **Component:** bridge entities, the second search, source tracking, the HotpotQA evaluation, NLI scoring with the aggregation rule, temperature scaling, the error analysis and the demonstration.
- **Result:** HotpotQA supporting-fact F1 rises from 0.4218 to 0.4543, with no measurable gain on FEVER. RoBERTa beats DeBERTa by 0.1213 macro-F1 in the earlier system. Temperature scaling lowers the final system's ECE from 0.1205 to 0.0428. The error analysis attributes each failure to a stage.
- **Work done personally:** led the two-hop evidence chain and its evaluation on HotpotQA, the verifier's decision rule and thresholds, temperature scaling, the error analysis by oracle substitution, and the demonstration notebook.

## 13. Use of AI tools

We used Claude Code, an AI coding assistant, to implement the project from a written plan of implementation prompts, one phase at a time. It generated code, notebooks and tests from these prompts, helped trace the causes of errors, and helped draft this report. The team ran every notebook on Kaggle, checked each step's sanity checks and outputs, reviewed the results, and decided at each step whether to proceed or change course. All results in this report come from those runs.

Claude Code runs locally, so its conversations have no shareable links. Appendix A lists the prompts instead, with the notebook that runs each one, grouped by the member responsible.

| Member | Prompts in the log |
|---|---|
| Atul Chandrakant Kulkarni | 1-5, 14 and 21: data, splits, corpus, metrics, BM25, end-to-end pipeline, verifier fine-tuning |
| Samir Subhash Inamdar | 6-10, 15 and 16: dense retrieval, DPR comparison, fine-tuning, fusion, reranking, claim-only check, ablations |
| Mangesh Subhash Dixit | 11-13, 17, 19 and 22: evidence chain, verifier, calibration, error analysis, demo, final-system evaluation |
| Whole team | 0, 18 and 20: project context, contribution summaries, report draft |

## References and acknowledgements

### Papers

1. Thorne, J., Vlachos, A., Christodoulopoulos, C., Mittal, A. (2018). FEVER: a Large-scale Dataset for Fact Extraction and VERification. NAACL.
2. Thorne, J., Vlachos, A., Cocarascu, O., Christodoulopoulos, C., Mittal, A. (2018). The Fact Extraction and VERification (FEVER) Shared Task. FEVER Workshop. https://aclanthology.org/W18-5501/
3. Karpukhin, V., et al. (2020). Dense Passage Retrieval for Open-Domain Question Answering. EMNLP.
4. Yang, Z., et al. (2018). HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering. EMNLP.
5. Liu, Z., Xiong, C., Sun, M., Liu, Z. (2020). Fine-grained Fact Verification with Kernel Graph Attention Network. ACL.
6. Krishna, A., Riedel, S., Vlachos, A. (2022). ProoFVer: Natural Logic Theorem Proving for Fact Verification. TACL.
7. DeHaven, M., Scott, S. (2023). BEVERS: A General, Simple, and Performant Framework for Automatic Fact Verification. FEVER Workshop. https://aclanthology.org/2023.fever-1.6/
8. Robertson, S., Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond.
9. Reimers, N., Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP.
10. Cormack, G., Clarke, C., Buettcher, S. (2009). Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. SIGIR.
11. Nogueira, R., Cho, K. (2019). Passage Re-ranking with BERT. arXiv.
12. Liu, Y., et al. (2019). RoBERTa: A Robustly Optimized BERT Pretraining Approach. arXiv.
13. He, P., Gao, J., Chen, W. (2021). DeBERTaV3. arXiv.
14. Williams, A., Nangia, N., Bowman, S. (2018). A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference. NAACL.
15. Guo, C., Pleiss, G., Sun, Y., Weinberger, K. (2017). On Calibration of Modern Neural Networks. ICML.

### Datasets and code

- FEVER 1.0 claims and Wikipedia dump; HotpotQA distractor development set.
- Official FEVER scorer: https://github.com/sheffieldnlp/fever-scorer
- Libraries: Pyserini, FAISS, PyTorch, Hugging Face Transformers and Datasets, sentence-transformers, spaCy, scikit-learn, SciPy, NumPy, pandas, PyArrow, PyYAML, matplotlib, pytest.

### Model checkpoints (Hugging Face)

- Retrieval: sentence-transformers/all-MiniLM-L6-v2; facebook/dpr-ctx_encoder-single-nq-base; facebook/dpr-question_encoder-single-nq-base
- Reranking: cross-encoder/ms-marco-MiniLM-L-6-v2
- Verification: cross-encoder/nli-deberta-v3-base; roberta-large-mnli; Qwen/Qwen2.5-1.5B-Instruct
- Claim-only baseline: microsoft/deberta-v3-base

## Appendix A. AI prompt log

The project was implemented with Claude Code from the written plan of numbered prompts below, given phase by phase. After each prompt, the team ran the resulting notebook on Kaggle, checked its sanity checks and outputs, and moved on once they passed. Prompts 21 and 22 cover the accuracy improvement (notebooks 09 and 10). The prompts are grouped by the member responsible for each component (Section 12), with the notebook that runs each one.

### Shared by the whole team

Project context pasted at the start of every session, each member's contribution summary, and the report draft.

**Prompt 0 · Project context**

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
- Explain the code in plain language after writing it.

Wait for my next message, which will contain the specific task.
```

**Prompt 18 · Individual contribution summaries**

```text
Task (each member separately): Using outputs/tables/*, write my individual contribution summary:
component owned, baseline, metric, my result, delta vs baseline, one example that shows why it helps,
and one known failure. Keep it to 120 words and point to the exact script and table.
I am <member name>, owner of: <component>.
```

**Prompt 20 · Report draft**

```text
Task: Using outputs/tables/*, the README and our slide content, draft the final report with
these sections: motivation and gap; related work (DPR, HotpotQA, FEVER); data and corpus; method
(retrieval, chain, verifier, calibration); what we reused vs built; results vs published FEVER and
HotpotQA numbers (same metrics, with caveats about our corpus and split); ablations; error analysis;
strengths, limitations and future work; individual contributions (one section per member, from
Prompt 18); references (papers, datasets, model checkpoints, libraries); AI conversation links
(placeholder list for each member to fill). Quote every number from the tables; do not invent any.
```

### Atul Chandrakant Kulkarni: data, evaluation, BM25, integration and the fine-tuned verifier

**Prompt 1 · Download and verify the data (notebook 01)**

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

**Prompt 2 · Train / validation / test splits (notebook 01)**

```text
Task: Write src/data/splits.py.
- Sample 30,000 claims from FEVER train, stratified by label (keep the 55.0 / 20.5 / 24.5 % mix), seed 42.
- Sample 2,000 *different* train claims for validation, stratified the same way.
- Test = FEVER shared-task dev. Also create a fixed, class-balanced 5,000-claim subset of dev
  (seed 42) so we can switch if full-dev runs are too slow; config flag test_subset: full | 5k.
- Assert no claim id appears in two splits. Print label counts per split.
Outputs: data/splits/train.jsonl, val.jsonl, test_full.jsonl, test_5k.jsonl.
```

**Prompt 3 · Build the restricted Wikipedia corpus (notebook 01)**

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

**Prompt 4 · Evaluation harness with unit tests (notebook 01)**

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

**Prompt 5 · BM25 baseline (notebook 02)**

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

**Prompt 14 · End-to-end pipeline and FEVER score (notebook 06)**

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

**Prompt 21 · Improvement: fine-tune the verifier on FEVER, before and after (notebook 09)**

```text
Task: The error analysis (notebook 07) shows that the verifier stage causes the largest share of
failures, and the verifier was never trained on FEVER. Write the code and notebook 09 to fine-tune the
verifier (roberta-large-mnli) on FEVER, then compare the system before and after on the same claims
and the same evidence: accuracy, macro-F1, FEVER score and ECE, with paired bootstrap intervals and a
second seed. Track every change in a before/after log. Do not change anything from the earlier
notebooks.
```

### Samir Subhash Inamdar: dense retrieval, fusion, reranking, bias check and ablations

**Prompt 6 · Off-the-shelf dense baseline (notebook 03)**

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

**Prompt 7 · DPR checkpoint comparison (notebook 03)**

```text
Task: On the 5k test subset only, encode the corpus pages' sentences needed for those claims
with facebook/dpr-ctx_encoder-single-nq-base and the claims with
facebook/dpr-question_encoder-single-nq-base (768-d, dot product, no normalisation).
Compare Recall@10, MRR, ms per query and index memory against MiniLM on the same subset.
Write 3 sentences on which encoder we keep and why.
```

**Prompt 8 · Fine-tune MiniLM with hard negatives (notebook 04)**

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

**Prompt 9 · Hybrid retrieval with RRF (notebook 04)**

```text
Task: Write src/retrieval/hybrid.py.
- Reciprocal Rank Fusion of the BM25 and fine-tuned dense top-100 lists: RRF(d) = sum 1/(60 + rank).
- Alternative: weighted score fusion alpha * minmax(dense) + (1 - alpha) * minmax(bm25), alpha tuned
  on validation over {0.2, ..., 0.8}.
- Report both on test, and Recall@K for K in {5, 10, 20, 50}.
- Unit test: BM25 list [A, B, C, D] and dense list [C, A, E, F] must give A = 0.0325, C = 0.0323 first.
Outputs: outputs/hybrid/run_test.jsonl, metrics.json.
```

**Prompt 10 · Optional cross-encoder rerank (notebook 04)**

```text
Task: Write src/retrieval/rerank.py using cross-encoder/ms-marco-MiniLM-L-6-v2.
Rerank the hybrid top 50 per claim. Report MRR, nDCG@10 and ms per query with and without reranking.
Decision rule: keep the reranker only if MRR or downstream FEVER score improves by more than the
noise between two seeds; print the decision.
```

**Prompt 15 · Claim-only baseline (bias check) (notebook 07)**

```text
Task: Train or prompt a classifier that sees ONLY the claim text (no evidence), e.g. fine-tune
MiniLM or DeBERTa for 1 epoch on the train split. Report its test accuracy and macro-F1 next to the
full system, and list the 10 words most associated with REFUTES (e.g. negations). Explain what the
gap means for how much our system really uses evidence.
```

**Prompt 16 · Ablation tables (notebook 07)**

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

### Mangesh Subhash Dixit: evidence chain, verifier, calibration, error analysis and demonstration

**Prompt 11 · Two-hop evidence chain (notebook 05)**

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

**Prompt 12 · NLI verifier and aggregation (notebook 06)**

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

**Prompt 13 · Calibration and "not enough info when unsure" (notebook 06)**

```text
Task: Write src/verify/calibrate.py.
- Fit a single temperature T on validation logits by minimising negative log-likelihood.
- Report ECE (10 bins) before and after, and draw a reliability diagram (confidence vs accuracy per bin).
- Add the abstention rule: if the top calibrated probability < tau, answer NOT ENOUGH INFO. Tune tau on
  validation; plot accuracy vs coverage (share of claims answered) for tau in [0.3, 0.9].
Outputs: T, tau, plots in outputs/calibration/, metrics.json.
```

**Prompt 17 · Error analysis by oracle substitution (notebook 07)**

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

**Prompt 19 · Demo notebook (notebook 08)**

```text
Task: Write notebooks/demo.ipynb that runs fully offline from the saved Kaggle Datasets.
Input a claim -> show BM25 and dense top-5 side by side -> show the 2-hop chain with the bridge entity
-> show NLI probabilities per sentence -> final verdict with (page, sent_id) evidence and confidence.
Pre-run and cache outputs for 5 claims: one SUPPORTS, one REFUTES, one NEI, one 2-hop, one known failure
with its diagnosis. Each demo step must finish in under 5 seconds from cache.
```

**Prompt 22 · Final system: error analysis and demo with the fine-tuned verifier (notebook 10)**

```text
Task: Notebooks 07 and 08 describe the system before the verifier was fine-tuned. Write notebook 10
to repeat the error analysis and rebuild the demo cache for the final system. Reuse the saved outputs
of notebooks 02 to 05 (retrieval and the evidence chain did not change) and the scripts from 07 and 08
with a new config file. Train nothing, and leave the outputs of 07 and 08 unchanged.
```
