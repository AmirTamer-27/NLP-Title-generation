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
