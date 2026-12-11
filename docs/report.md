# Dense Retrieval, Chain-of-Evidence and Entailment Verification

**Project report · Group Mauve**

Atul Chandrakant Kulkarni · Samir Subhash Inamdar · Mangesh Subhash Dixit

Executive Post-Graduate Diploma in AI & Data Science, C-MInDS, IIT Bombay

Code: https://github.com/group-mauve/claim-verification-pipeline/tree/version-1

## Summary

We built a system that checks a factual claim against Wikipedia. It retrieves evidence sentences, optionally follows a link to a second page, and labels the claim SUPPORTS, REFUTES or NOT ENOUGH INFO (NEI). Every answer lists the page and sentence number of its evidence.

Our best configuration reaches a FEVER score of 0.6576 and a label accuracy of 0.6944 on 5,000 class-balanced claims. The FEVER score counts an answer only if the label is right and, for SUPPORTS and REFUTES, a complete set of annotated evidence was also found. The main findings are:

- **Combining retrievers helps.** Fusing BM25 with a fine-tuned dense retriever and then reranking raises sentence Recall@10 from 0.8267 (BM25) to 0.9228.
- **The verifier matters most.** Replacing DeBERTa-v3-base with RoBERTa-large-MNLI raises macro-F1 by 0.1213, the largest gain of any component we changed.
- **The second hop does not help on FEVER.** It improves supporting-fact F1 on HotpotQA from 0.4218 to 0.4543, but leaves the FEVER score unchanged within noise.
- **Claim wording alone is a strong cue.** A model that never sees evidence reaches macro-F1 0.6274, against 0.6919 for our system.
- **We fall short of the state of the art.** The best published system we compare with scores 77.70% on the official test set. Our score is also measured on a smaller, easier corpus.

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
| Training claims | 30,000 (16,508 S / 6,141 R / 7,351 NEI) | Fine-tuning the dense retriever; training the claim-only baselines |
| Validation claims | 2,000 (1,101 S / 409 R / 490 NEI) | Tuning all settings; choosing the best configuration |
| Test claims, full | 19,998 (6,666 per class) | Retrieval and Phase 3 pipeline results |
| Test claims, 5k subset | 5,000 (1,667 S / 1,667 R / 1,666 NEI) | Ablations, best configuration, error analysis |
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

A natural language inference (NLI) model reads each evidence sentence with the claim and gives probabilities for entailment, contradiction and neutral. A rule then combines the sentences:

1. If the highest contradiction probability exceeds θc, answer REFUTES.
2. Otherwise, if the highest entailment probability exceeds θe, answer SUPPORTS.
3. Otherwise, answer NOT ENOUGH INFO.

In the best configuration, θc = 0.99 and θe = 0.85. Neither NLI checkpoint was trained on FEVER claims or labels, so there is no label leakage.

### 4.4 Calibration

Temperature scaling divides the claim-level log-probabilities by one number T, fitted on validation, to correct over-confidence. If the confidence in the chosen label is then below a threshold τ, the system answers NOT ENOUGH INFO. We measure calibration by expected calibration error (ECE): the average gap between stated confidence and actual accuracy. Lower is better.

## 5. Novelty and contributions

We do not propose a new model. Our contribution is a complete, traceable pipeline built from existing parts, with controlled experiments that show which parts help.

| Component | Reused (cited in the references) | What we added |
|---|---|---|
| Corpus | FEVER Wikipedia dump | 50,000-page corpus with BM25 decoys and full evidence coverage |
| BM25 | Pyserini | Sentence-level index with evidence ids; tuning |
| Dense retriever | MiniLM, sentence-transformers, FAISS | Fine-tuning on FEVER with BM25 hard negatives |
| Fusion and reranking | RRF formula, MS MARCO cross-encoder | Own fusion code; a rule for keeping the reranker, fixed in advance |
| Evidence chain | spaCy entity recogniser | Own two-hop search that records the source of each sentence |
| Verifier | DeBERTa and RoBERTa NLI checkpoints | Aggregation rule, tuned thresholds, temperature scaling, NEI when unsure |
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

These Phase 3 results use DeBERTa-v3-base on all 19,998 test claims:

| Pipeline | Label accuracy | Macro-F1 | FEVER score | ECE |
|---|---|---|---|---|
| BM25 + verifier | 0.5435 | 0.5090 | 0.4398 | 0.3353 |
| Hybrid + rerank + verifier | 0.5615 | 0.5250 | 0.5186 | 0.3247 |
| + second hop | 0.5610 | 0.5245 | 0.5171 | 0.3247 |
| + calibration | 0.5509 | 0.5431 | 0.5137 | 0.0512 |
| Annotated evidence + verifier | 0.7529 | 0.7423 | 0.7520 | 0.2256 |

Better retrieval raised the FEVER score by 0.0788. The last row gives the verifier the annotated evidence, so it shows what perfect retrieval would achieve. NEI claims have no annotated evidence and receive sentences from the closest-matching page instead. Even then, about a quarter of the labels are wrong, which pointed to the verifier as the next thing to improve.

### 6.4 Best configuration

We chose the verifier, the way of combining sentences and the number of hops on validation claims. The choice was two hops, RoBERTa-large-MNLI applied to each sentence, and calibration. On the 5k subset:

| Label accuracy | Macro-F1 | FEVER score | ECE |
|---|---|---|---|
| 0.6944 | 0.6919 | **0.6576** | 0.1868 |

We ran this configuration on the 5k subset only, so it should not be compared directly with the table in Section 6.3. On the same 5k claims, the configuration with DeBERTa instead of RoBERTa has a FEVER score of 0.5454.

## 7. Comparison with published results

### 7.1 FEVER

| System | Label accuracy (%) | FEVER score (%) | Evaluated on |
|---|---|---|---|
| FEVER baseline (Thorne et al., 2018) | 50.91 | 31.87 | Official test, 5.4M pages |
| UNC-NLP, 2018 shared-task winner | 68.21 | 64.21 | Official test, 5.4M pages |
| KGAT (Liu et al., 2020) | 74.07 | 70.38 | Official test, 5.4M pages |
| ProoFVer (Krishna et al., 2022) | 79.47 | 76.82 | Official test, 5.4M pages |
| BEVERS (DeHaven and Scott, 2023) | 80.24 | 77.70 | Official test, 5.4M pages |
| **Ours, best configuration** | **69.44** | **65.76** | 5,000 dev claims, 50,000 pages |

The UNC-NLP figures come from the shared-task paper, and the KGAT, ProoFVer and BEVERS figures from the BEVERS paper.

**Verdict: our system falls short of the state of the art.** It is 11.94 points below BEVERS on FEVER score, even though our setting is easier. It scores well above the 2018 baseline and close to the 2018 winner, but these are not like-for-like comparisons: our corpus is about 100 times smaller and always contains the evidence. We therefore do not claim to improve on either.

One difference works against us. Our verifiers were never trained on FEVER and only their thresholds were tuned, whereas BEVERS fine-tunes its verifier on FEVER.

For retrieval, the FEVER baseline finds complete evidence in its 5 selected sentences for 44.22% of development claims. Our reranked hybrid does so for 90.56%, and BEVERS reports 94.41% recall at 5 sentences. We therefore fall short of BEVERS here too, although it searches all of Wikipedia.

### 7.2 HotpotQA

| System | Supporting-fact F1 (%) |
|---|---|
| HotpotQA baseline (Yang et al., 2018), distractor dev | 66.66 |
| Ours, two hops, distractor dev | 45.43 |

**Verdict: we fall short.** The baseline is trained on HotpotQA to select supporting facts. Ours is not trained on it and always returns 4 sentences, which limits precision. We use HotpotQA to compare one hop with two, not to compete on the benchmark.

## 8. Ablations

Each row changes one factor of the best configuration. We call a difference real only if it passes two tests: it is larger than twice the standard deviation over three training seeds, and its 95% bootstrap interval over the test claims excludes zero.

| Factor | Result on the 5k subset | Real difference? |
|---|---|---|
| Retriever (FEVER score) | BM25 0.6004; dense off the shelf 0.6288; dense fine-tuned 0.6200; hybrid 0.6484; hybrid + rerank 0.6592 | Yes, rerank over hybrid (+0.0024 to +0.0192) |
| Evidence sentences K (FEVER score, 1,000 claims) | K = 5: 0.6570; 10: 0.6340; 20: 0.5850; 50: 0.5330 | Yes, 5 over 10 (+0.0100 to +0.0360) |
| Hops (FEVER score) | One 0.6592; two 0.6576 | No (−0.0006 to +0.0040) |
| Verifier (macro-F1) | RoBERTa-large 0.6919; DeBERTa-base 0.5706 | Yes (+0.1069 to +0.1359) |
| Verifier (macro-F1, 300 claims) | RoBERTa-large 0.6516; Qwen2.5-1.5B without training 0.6379 | No (−0.0430 to +0.0768) |
| Combining evidence (macro-F1) | Each sentence separately 0.6919; all sentences joined 0.6466 | Yes (+0.0327 to +0.0584) |
| Calibration (ECE) | Off 0.2516; on 0.1868 | Not tested; labels unchanged |

The retriever rows use one hop. Over the three seeds, the one-hop FEVER score was 0.6592, 0.6594 and 0.6592.

![Figure 2. Reading more sentences finds more evidence but gives worse answers. Recall@K covers the 5k subset; the FEVER score covers 1,000 claims.](figures/topk.png)

- **More evidence made answers worse.** From K = 5 to K = 50, recall rises from 0.8808 to 0.9653 while the FEVER score falls from 0.6570 to 0.5330. A likely reason is that the rule acts on the single most extreme sentence, so each extra sentence is another chance of a false alarm. Verifier time also grows, from 29 to 188 ms per claim.
- **Better recall did not always give better answers.** The fine-tuned dense model has higher recall than the off-the-shelf one, but a lower FEVER score when used alone (0.6200 against 0.6288). We did not test whether this gap is real.
- **The best way to combine evidence depends on the model.** With DeBERTa, joining the sentences worked better (macro-F1 0.6354 against 0.5250 on the full test set). With RoBERTa, scoring them separately did.

## 9. Error analysis

The best configuration fails on 1,712 of 5,000 claims. In 1,528 the label is wrong, and in 184 the label is right but the evidence is incomplete. We attributed each failure to a stage by replacing that stage's input with the correct one and checking whether the answer became right.

| Stage | Share of all failures | Typical failure |
|---|---|---|
| Verifier | 45.5% | Wrong label even with the annotated evidence |
| Calibration | 42.1% | SUPPORTS or REFUTES given for an NEI claim |
| Evidence chain | 7.8% | One of two required pages is missing |
| Fusion and reranking | 4.5% | Evidence retrieved but ranked below the top 5 |
| Retriever | 0.1% | No evidence page among the candidates |

**Most failures come from judging evidence, not from finding it.** The two largest rows make up 87.6% of failures. The small retriever share partly reflects our restricted corpus.

**The strict thresholds help more often than they hurt.** They turn 414 SUPPORTS or REFUTES claims into wrong NEI answers although the right label had the highest probability. They also make 753 NEI claims right that would otherwise be wrong. For example, "Dan Brown died June 22, 1964" has a contradiction probability of 0.982, just below θc = 0.99, so the system wrongly answers NEI.

**Some failures may be gaps in the annotation.** In 96 cases the label is right and the verifier found a convincing sentence that the annotators did not list.

### Does the system use the evidence?

FEVER claims were written by people, and their wording can reveal the label. We trained models on the claim text alone to measure this:

| Model (5k subset) | Accuracy | Macro-F1 |
|---|---|---|
| Claim-only DeBERTa, no evidence | 0.6378 | 0.6274 |
| Our best configuration | 0.6944 | 0.6919 |

The claim-only model is far above chance (accuracy 0.3333). Words such as "only", "incapable" and "refused" are strongly associated with REFUTES. Our system beats it by only 0.0645 macro-F1, and our Phase 3 pipeline scored below it on the full test set (0.5431 against 0.6158).

The comparison is not entirely even, because the claim-only model was trained on FEVER labels and our verifier was not. Our system is also right on 52.3% of the claims that the claim-only model gets wrong, so the evidence does add information that the wording does not carry.

## 10. Strengths, limitations and future work

### Strengths

- Every answer can be traced to page and sentence numbers.
- All settings, and the best configuration, were chosen on validation claims. The one exception is the choice of MiniLM over DPR (Section 6.1).
- Differences are tested against both seed noise and sampling noise, and negative results are reported.
- The code has unit tests, and each experiment runs from a configuration file.

### Limitations

- **Restricted corpus.** The evidence is always among our 50,000 pages. Scores on full Wikipedia would probably be lower.
- **Best configuration tested on 5,000 claims**, not on all 19,998.
- **Thresholds at the edge of the search range.** The chosen θc of 0.99 was the highest value we tried, so a better value may lie above it.
- **Calibration is incomplete.** ECE remains 0.1868. We fit T to the claim-level probabilities, but the label comes from the threshold rule. When the rule overrides the most probable label, the reported confidence is too low.
- **The verifier was not trained on FEVER**, and its rule cannot combine two sentences that prove a claim only together.

### Future work

1. Fine-tune the verifier on FEVER. Verifier errors are the largest group, and the strongest published systems do this.
2. Replace the threshold rule with a small trained classifier over the sentence scores, and calibrate its output directly.
3. Rerank the weighted fusion, which beat RRF before reranking.
4. Trigger the second hop only when the first-hop evidence looks incomplete.
5. Scale to all 5.4 million pages with a compressed index.

## 11. Conclusion

Combining keyword and dense retrieval, then reranking, finds complete evidence for about 9 in 10 claims in our corpus. The remaining difficulty is deciding what the evidence proves: the verifier and the decision to answer NEI account for most failures. The second hop, which we expected to help, made no measurable difference on FEVER. Our system falls short of the state of the art, and the error analysis points to fine-tuning the verifier as the most promising next step.

## 12. Individual contributions

The team began with four members. Nikhil Japtiwale left the project in December 2026 for personal reasons, and the remaining three members shared his component: the verifier, calibration and the bias check.

[TEAM TO CONFIRM: edit each entry so that it describes only the work that member did.]

### Member 1: data, evaluation, BM25 and integration

**Name:** Atul Chandrakant Kulkarni

- **Component:** data splits, the 50,000-page corpus, metric code, BM25, the end-to-end pipeline, the ablations and the error analysis.
- **Result:** the corpus covers all annotated evidence, and the metric code matches the official FEVER scorer. BM25 reaches Recall@10 0.8267 at 3.85 ms per query.
- **Work done personally:** [MEMBER TO FILL]

### Member 2: dense retrieval, fusion, reranking and the bias check

**Name:** Samir Subhash Inamdar

- **Component:** MiniLM encoding and fine-tuning, the DPR comparison, hybrid fusion, the cross-encoder reranker and the claim-only baselines.
- **Result:** Recall@10 rises from 0.8267 (BM25) to 0.9228, and MRR from 0.7220 to 0.8810. The claim-only model reaches macro-F1 0.6274 on the 5k subset, which measures how much the wording alone reveals.
- **Work done personally:** [MEMBER TO FILL]

### Member 3: two-hop evidence chain, verifier and calibration

**Name:** Mangesh Subhash Dixit

- **Component:** bridge entities, the second search, source tracking, the HotpotQA evaluation, NLI scoring with the aggregation rule, temperature scaling, NEI when unsure and the demonstration.
- **Result:** HotpotQA supporting-fact F1 rises from 0.4218 to 0.4543, with no measurable gain on FEVER. Macro-F1 is 0.6919 with RoBERTa, against 0.5706 with DeBERTa. Calibration lowers ECE from 0.2516 to 0.1868.
- **Work done personally:** [MEMBER TO FILL]

## 13. Use of AI tools

We used Claude Code, an AI coding assistant, during this project. Working one phase at a time from a written plan of 21 steps, it wrote most of the code, notebooks and tests, helped find the causes of errors, and drafted this report. The team ran the notebooks on Kaggle, returned the outputs and errors, and decided when to move to the next step. All results in this report come from those runs.

[TEAM TO CONFIRM: correct this statement if needed, and add any other AI tools used.]

| Member | Shareable conversation links |
|---|---|
| Atul Chandrakant Kulkarni | [LINKS] |
| Samir Subhash Inamdar | [LINKS] |
| Mangesh Subhash Dixit | [LINKS] |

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
