# Neural Model Results

## LSTM + attention, weight decay 0.05

**MLflow run:** `e2a27b6cb2de41eb83cc82494fca49a6` (`lstm_attention_weightDecay`)

**Settings:** hidden size 256, dropout 0.3, trainable GloVe embeddings, AdamW with learning rate 0.001 and weight decay 0.05, batch size 64, seed 42.

### Training

| Metric | Value |
|---|---|
| Best epoch / epochs run | 6 / 11 |
| Best validation loss | 3.295 |
| Best validation perplexity | 27.0 |
| Best validation token accuracy | 49.95% |

### Title quality (validation set)

9,834 titles, greedy decoding, `<unk>` replaced with the most-attended article word.

| Metric | Precision | Recall | F1 |
|---|---|---|---|
| ROUGE-1 | 0.4603 | 0.4495 | **0.4513** |
| ROUGE-2 | 0.2236 | 0.2181 | **0.2188** |
| ROUGE-L | 0.4227 | 0.4127 | **0.4144** |

| Metric | Value |
|---|---|
| BLEU-4 | 0.1584 |
| Exact match | 0.0037 |
| Word overlap F1 (bag of words, clipped counts) | 0.4309 |
| Title length, generated vs gold (words) | 10.4 vs 10.5 (ratio 0.99) |

### Effect of the `<unk>` replacement

| ROUGE F1 | Without | With |
|---|---|---|
| ROUGE-1 | 0.4386 | 0.4513 |
| ROUGE-2 | 0.2100 | 0.2188 |
| ROUGE-L | 0.4036 | 0.4144 |

### Greedy vs beam search

Same run and validation set; beam size 4, length penalty 0.7, `<unk>` replaced.

| Metric | Greedy | Beam (k = 4) | Change |
|---|---|---|---|
| ROUGE-1 F1 (P / R) | 0.4513 (0.4603 / 0.4495) | **0.4755** (0.4875 / 0.4711) | +0.0242 |
| ROUGE-2 F1 (P / R) | 0.2188 (0.2236 / 0.2181) | **0.2424** (0.2492 / 0.2400) | +0.0236 |
| ROUGE-L F1 (P / R) | 0.4144 (0.4227 / 0.4127) | **0.4382** (0.4494 / 0.4341) | +0.0238 |
| BLEU-4 | 0.1584 | **0.1762** | +0.0178 |
| Exact match | 0.0037 | **0.0050** | +0.0013 |
| Word overlap F1 | 0.4309 | **0.4548** | +0.0239 |
| Generated title length (gold 10.5) | 10.4 | 10.2 | -0.2 |

ROUGE F1 with beam search but without the `<unk>` fix: R1 0.4652, R2 0.2336, RL 0.4291.

### BERTScore (meaning-based)

Same run and validation set; beam size 4, length penalty 0.7, `<unk>` replaced. Model `roberta-large`, rescaled with the package's English baseline (about 0 = unrelated, 1 = identical), so it is not comparable with unrescaled scores.

| Metric | Precision | Recall | F1 |
|---|---|---|---|
| BERTScore | 0.4158 | 0.3784 | **0.3972** |

Greedy decoding and the baselines have not been scored with BERTScore.
