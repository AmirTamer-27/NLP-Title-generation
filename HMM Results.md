# HMM Results — Title Generation

This is a classical, non-neural baseline: an extractive HMM headline generator in the style of HMM Hedge (Zajic, Dorr & Schwartz 2002). It uses the same data and the same train/val/test split as the LSTM/GRU/RNN + attention models. Raw numbers are in `results/hmm/metrics.json` (test), `results/hmm/tuning.json` (validation grid) and `results/hmm/train_summary.json` (alignment and learned probabilities). The figures are `results/hmm/confusion_matrix.png` and `results/hmm/hmm_decisions.png`. Outputs are in `results/hmm/predictions.tsv` and `results/hmm/examples.md`.

**Settings:** the team's preprocessing with the default `PreprocessConfig` (seed 42, split 80/10/10 → 78,675 / 9,834 / 9,834), untruncated token lists, no ids, padding or GloVe. Pure Python + numpy, CPU only, count-based training (one pass over train). Output cap of 14 tokens (`max_title_len`). Chosen hyperparameters: λ = 0.1, K = 200 GEN words, LM smoothing β = 100, word bonus ω = 3.5, structural add-k = 1. For the no-LM ablation: λ = 0, ω = 2.0.

## Method

A headline h_1..h_m is written while walking through the story s_1..s_n.

**Hidden states** (one per headline position j):
- `COPY_i`: copy story token s_i. It emits exactly s_i.
- `GEN_w`: write w, one of the K headline words most often *absent* from their story. The most frequent are `:` `'` `'s` `on` `for` `govt` `to` `over` `in` `1st` `n't` `as` `?` `report` `with` … It emits exactly w.
- `START` and `END`.

Each state determines its own word, so the model is first-order in the states. So that a jump after a GEN word can still be measured, a GEN state also remembers the last copied position p: it is (p, w), with p = 0 meaning nothing has been copied yet.

**Score of a headline** (log space; z_j is the state that writes h_j):

```
score(h, z) = Σ_j [ log P_struct(z_j | z_{j-1}) + λ · log P_LM(h_j | h_{j-1}) ]
            + log P_type(END | z_m) + λ · log P_LM(</s> | h_m) + log P_len(m) + ω · m

P_struct(COPY_i | prev) = P_type(COPY | type(prev)) · P_pos(i | p)
P_struct(GEN_w  | prev) = P_type(GEN  | type(prev)) · P_gen(w)
P_pos(i | nothing copied) = P_first(bucket(i))   / #positions of that bucket in the story
P_pos(i | last copy p)    = P_jump(bucket(i − p)) / #positions of that bucket   (i = p forbidden)
P_LM(w | v) = (c(v,w) + β · P_uni(w)) / (c(v) + β),   P_uni(w) = (c(w) + 1) / (N + |V|)
```

- First-position buckets: 1, 2, 3, 4–5, 6–10, 11–20, 21–40, >40. Jump buckets: backward, 1, 2, 3–5, 6–10, 11–20, >20. Within a bucket the mass is spread evenly over the positions the story actually has. Each distribution is renormalised over the positions available, so it sums to 1 for every story length.
- The bigram LM is trained on the train titles (vocabulary of 23,033: words seen ≥ 2 times, plus `<unk>`/`</s>`). Its smoothing is add-k with the pseudo-counts spread in proportion to the unigram, a Dirichlet prior. Story words outside its vocabulary are scored as `<unk>`.
- **Training** is supervised MLE from counts. Each train headline token is aligned deterministically: to the nearest occurrence after the previously copied position, else to its first occurrence (COPY); else to GEN_w if w is a GEN word; else it is skipped for the structural counts (OOS). All counts get add-1 smoothing, and START → END is not allowed. Fitting takes 4.2 s.
- **Decoding** is exact, vectorised log-space Viterbi over n COPY states plus (n+1)·K GEN states. One forward pass up to length 14 gives the best path of *every* length m. The decoder adds log P_len(m) + ω·m and keeps the best m within the allowed range (7–14: the 2.5–97.5 % length quantiles of the train titles, capped at 14). Unseen bigrams are separable under the smoothed LM, so the max-plus products only need explicit work for seen bigram pairs. This makes the decoder much faster and keeps it exact; a test checks it against brute force.

### Departures from the original plan (and why)

1. **Word bonus ω.** Every extra word costs log-probability, so without ω the decoder always chose the shortest allowed length (7 tokens). ω is the usual word-insertion penalty of log-linear decoders. It only decides which length wins, so it is tuned for free from the all-lengths output.
2. **λ for the main model is tuned over λ > 0.** λ = 0 is the "HMM without LM" ablation. It scored higher on validation (table below), but choosing it would make the main model and the ablation the same row.
3. **Lead-14 baseline added.** The HMM writes 14 tokens, so Lead-10 is not length-matched.
4. **No repeated positions** is enforced between consecutive copies (jump 0 is forbidden). A backward jump can still revisit an earlier position; this happens in 4.67 % of HMM test outputs and 0 % of no-LM outputs.

## Alignment: how much of a headline can an extractive model write?

| | Train (78,675 headlines) | Test (9,834 headlines) |
|---|---|---|
| Headline tokens | 822,934 | 102,836 |
| **Copyable** (word occurs in the story) | **71.85 %** | **71.86 %** |
| Not in story but a GEN word (K = 200) | 13.91 % | 13.86 % |
| Unreachable (OOS) | 14.24 % | 14.28 % |
| Headlines whose every token is copyable | 4.04 % | 4.30 % |
| Headlines whose every token is reachable (COPY or GEN) | 23.08 % | 23.38 % |

The 200 GEN words cover 49.4 % of the non-copyable train tokens. About 28 % of headline tokens are not in the story (`govt`, `sc`, `pak`, `cr`, `prez`, `:`, `'s`, changed verb forms such as *fails* for *failed*). Inshorts headlines are therefore partly abstractive, and fewer than 1 in 4 headlines can be written exactly even in principle. This is the HMM's ceiling.

### Learned structure (train)

| P(next type \| previous) | COPY | GEN | END |
|---|---|---|---|
| START | 0.8667 | 0.1333 | — |
| COPY | 0.7441 | 0.1422 | 0.1138 |
| GEN | 0.7263 | 0.1741 | 0.0996 |

| Jump bucket | back | 1 | 2 | 3–5 | 6–10 | 11–20 | >20 |
|---|---|---|---|---|---|---|---|
| P | 0.1487 | 0.4239 | 0.0883 | 0.1133 | 0.0778 | 0.0693 | 0.0787 |

| First-copy bucket | 1 | 2 | 3 | 4–5 | 6–10 | 11–20 | 21–40 | >40 |
|---|---|---|---|---|---|---|---|---|
| P | 0.1470 | 0.1320 | 0.0812 | 0.1143 | 0.1788 | 0.1784 | 0.1290 | 0.0394 |

The length prior peaks at 10 tokens (P = 0.2248).

## Tuning (validation, first 2,000 examples, ROUGE-L F1)

The search is coordinate-wise: λ, then K, then β. ω (grid 0.0–6.0, step 0.5) is re-tuned at every point from the same decode. Tuning took 383 s.

| Stage | λ | K | β | best ω | ROUGE-L F1 | ROUGE-1 F1 | ROUGE-2 F1 | Avg length | s / 1,000 decodes |
|---|---|---|---|---|---|---|---|---|---|
| λ | 0.0 | 200 | 10.0 | 2.0 | 31.56 | 35.98 | 14.59 | 14.0 | 8.3 |
| λ | 0.1 | 200 | 10.0 | 2.5 | 29.47 | 33.49 | 13.93 | 13.2 | 13.6 |
| λ | 0.25 | 200 | 10.0 | 3.0 | 24.51 | 27.10 | 11.15 | 11.5 | 13.5 |
| λ | 0.5 | 200 | 10.0 | 3.5 | 21.82 | 23.42 | 9.67 | 9.5 | 13.7 |
| λ | 1.0 | 200 | 10.0 | 5.0 | 18.23 | 19.24 | 7.45 | 8.5 | 13.4 |
| K | 0.1 | 50 | 10.0 | 2.5 | 29.39 | 33.42 | 13.92 | 13.3 | 7.9 |
| K | 0.1 | 100 | 10.0 | 2.5 | 29.44 | 33.45 | 13.93 | 13.3 | 8.5 |
| K | 0.1 | 400 | 10.0 | 2.5 | 29.43 | 33.43 | 13.88 | 13.1 | 32.5 |
| β | 0.1 | 200 | 1.0 | 2.5 | 28.02 | 31.65 | 13.12 | 12.9 | 13.8 |
| β | **0.1** | **200** | **100.0** | **3.5** | **30.45** | 34.80 | 14.51 | 14.0 | 13.3 |

The first row (λ = 0) is the no-LM ablation; the bold row is the chosen model.

- ROUGE-L falls steadily as the LM weight grows (31.56 → 18.23 from λ = 0 to 1).
- K barely matters (29.39–29.44), because the decoder does not use GEN states (see below).
- Stronger LM smoothing (β = 100) helps, because it makes the LM flatter.

## Test results (9,834 examples, used once)

| System | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | BLEU-4 | BoW P | BoW R | BoW F1 | Exact match | Avg length (ref 10.46) |
|---|---|---|---|---|---|---|---|---|---|
| **HMM** (λ=0.1) | 34.76 | 14.23 | 30.46 | 7.24 | 27.18 | 37.12 | 31.15 | 0.00% | 14.00 |
| HMM without LM (λ=0) | 35.91 | 14.29 | 31.37 | 7.02 | 27.65 | 38.08 | 31.80 | 0.00% | 14.00 |
| Lead-10 | 30.35 | 11.28 | 27.15 | 5.88 | 27.07 | 26.74 | 26.70 | 0.00% | 10.00 |
| Lead-14 | 35.91 | 14.29 | 31.37 | 7.02 | 27.65 | 38.08 | 31.80 | 0.00% | 14.00 |
| LSTM + attention | | | | | | | | | |
| GRU + attention | | | | | | | | | |
| RNN + attention | | | | | | | | | |

How the metrics are computed:
- ROUGE uses `rouge-score` with stemming, averaged over examples. It re-tokenises the joined string to letters and digits only, so punctuation tokens don't count.
- BLEU-4 is corpus-level NLTK BLEU with smoothing method 1.
- BoW ("word accuracy") is the clipped token overlap; precision, recall and F1 are computed per example and then averaged.
- Exact match means the whole token list is identical.

Decoding the test set took 79 s for the HMM (8.1 s per 1,000 stories, multiprocessing) and 19 s for the no-LM ablation.

**Fill in the neural rows** with the same module on your generated titles (token lists):
```python
from evaluation.metrics import evaluate
scores = evaluate(pred_tokens, ref_tokens, src_tokens)   # src_tokens optional (confusion matrix)
```

## Confusion matrix (HMM, test)

Each reference headline token has a gold class: **COPY** if it occurs in the story, otherwise **NOT-COPY**. The column says what the output did with it:
- **copied**: it appears in the output, written by a COPY state;
- **generated**: it appears in the output, written by a GEN state;
- **missed**: it does not appear in the output.

Tokens are matched one-to-one by word. The heatmap is `results/hmm/confusion_matrix.png`; the counts are also in `confusion_matrix.json`.

| Reference token (gold) | copied | generated | missed | total |
|---|---|---|---|---|
| COPY (in source) | 37,416 (50.6%) | 0 (0.0%) | 36,481 (49.4%) | 73,897 |
| NOT-COPY (not in source) | 0 (0.0%) | 0 (0.0%) | 28,939 (100.0%) | 28,939 |

The output also contains 100,260 copied tokens and 0 generated tokens that match no reference token.

**COPY/GEN decision against the gold alignment** (`results/hmm/hmm_decisions.png`). Here the NOT-COPY row is split into GEN-reachable and unreachable tokens.

| Gold alignment label | HMM COPY state | HMM GEN state | missed | total |
|---|---|---|---|---|
| gold COPY | 37,416 (50.6%) | 0 (0.0%) | 36,481 (49.4%) | 73,897 |
| gold GEN | 0 (0.0%) | 0 (0.0%) | 14,258 (100.0%) | 14,258 |
| gold OOS (unreachable) | 0 (0.0%) | 0 (0.0%) | 14,681 (100.0%) | 14,681 |

Decision accuracy on the reference tokens the HMM produced is 100 %, but this is trivial: every produced token was gold COPY and was written by a COPY state. The informative cells are the misses.
- The HMM recovers half of the copyable words.
- It recovers none of the 14,258 tokens it *could* have written with a GEN state.
- It cannot write the 14,681 unreachable tokens at all.

## Error analysis

1. **The HMM never generates.** The tuned model writes 0 GEN tokens on all 9,834 test stories, and the no-LM ablation also writes 0. Structurally, a GEN step costs P(GEN | COPY) · P_gen(w) = 0.1422 · P_gen(w), while continuing the copy costs P(COPY | COPY) · P_jump(1) = 0.7441 · 0.4239. Nothing in the model ties a GEN word to the story: "govt" is equally likely for every story. Only the LM could make GEN pay off, and the λ values large enough to do that lower ROUGE on validation (tuning table). As a result all 28,939 NOT-COPY reference tokens (28.1 %) are missed: abbreviations (`govt`, `sc`, `pak`), attribution colons (`: trump`, `: report`), and changed verb forms. This is the abstractive part of Inshorts headlines, which only a model that writes from a vocabulary (the seq2seq decoders) can produce.
2. **Without the LM, the HMM is the lead.** The λ = 0 output is identical to Lead-14 on all 9,834 test stories. The most likely first position is the start of the story, the most likely jump is +1, and ω pushes the length to the 14-token cap. With λ = 0.1, the HMM still equals Lead-14 on 5,022 of the 9,834 test stories.
3. **The headline LM moves the output away from the lead, and ROUGE drops.** The bigram LM rewards locally fluent headline word pairs but has no notion of which story words matter. It therefore swaps parts of the opening span for other fragments, and its backward jumps make 4.67 % of the outputs repeat a source position (0 % without the LM). On test, the LM costs 0.91 ROUGE-L, 31.37 → 30.46. It gains 0.22 BLEU-4 (7.02 → 7.24), which is too small to change the picture.
4. **The output is too long for its precision.** All systems except Lead-10 write 14 tokens against a reference mean of 10.46, so BoW precision (27–28 %) is well below recall (37–38 %). ROUGE F1 still prefers the longer output: Lead-14 beats Lead-10 by 4.22 ROUGE-L.
5. **No exact matches.** Exact match is 0 % for every system. Only 4.3 % of test headlines are fully copyable, and the decoder always picks 14 tokens while reference headlines are shorter. The best HMM outputs (ROUGE-L 0.96 in `examples.md`) are the reference plus a few trailing story words, for example *usain bolt failed to finish the last ever race of his career , getting*. The worst are abstractive rewrites, for example reference *eu nationals to require passport to enter uk : leaked docs* against HMM output *will end the free movement of labour immediately after brexit and will make it*.

**Conclusion.** As a classical, purely count-based model, the HMM reaches ROUGE-L 30.46 on test, well above Lead-10 (27.15). That gain comes from writing longer output, and the HMM does not beat the length-matched lead (Lead-14, 31.37). On this dataset an extractive HMM's effective ceiling is "copy the right span of the story". The 28 % of headline words that are not in the story are exactly where the neural encoder–decoders should show their advantage. Lead-14 is the bar they need to clear.

## How to run

```bash
pip install -r requirements.txt                   # numpy, nltk, matplotlib, rouge-score, ...
# data/raw/news_summary_more.csv must exist (see data/README.md)

python train_hmm.py --limit 2000                  # quick dev run (add --no-tune to skip tuning)
python train_hmm.py                               # full: token cache, tuning (383 s here), fit, checkpoints/hmm.pkl
python evaluate_hmm.py                            # test set -> results/hmm/
pytest tests/test_hmm.py                          # toy-data tests (Viterbi = brute force, normalisation, metrics)
```

The first run builds `data/hmm/tokens.pkl` by running the team's cleaning, split and tokenization; later runs just load it. `--workers N` sets the number of decoding processes (default: CPU count − 1).
