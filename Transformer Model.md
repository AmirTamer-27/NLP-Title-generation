# Transformer Model — Title Generation

A Transformer encoder–decoder (Vaswani et al., 2017), written from its parts in `model/transformer.py`. It is trained from scratch on our data; no pretrained language model is used. It is the fourth value of `model.architecture`, next to `lstm`, `gru` and `rnn`, and uses the same preprocessing, split, vocabulary, GloVe vectors, training loop, beam search and metrics, so the test scores can be compared directly.

> **Result:** the best model of the project so far. ROUGE-L F1 is **47.84** on the test set, against 44.11 for the LSTM (+3.73).

## What changes compared with the LSTM

| | LSTM / GRU / RNN + attention | Transformer |
|---|---|---|
| Reading the article | one word after the other, through a hidden state | all words at once, each looks at every other word (self-attention) |
| Word order | comes from the recurrence | sine/cosine position signal added to the word vectors |
| Link to the article | one Luong attention per step | cross-attention in every decoder layer, 4 heads |
| Title so far | summarised in the hidden state | read again in full at each step (masked self-attention) |
| Training | title words one by one | all title positions in parallel; a mask hides the future words |

## Architecture

```
article IDs -> GloVe (300, shared) -> linear 300→256 -> LayerNorm -> + positions -> 3 encoder layers -> H
title IDs   -> GloVe (300, shared) -> linear 300→256 -> LayerNorm -> + positions -> 3 decoder layers -> linear -> 46,915 word scores
                                                                         ^ cross-attention reads H
```

- **Attention:** `softmax(Q Kᵀ / √d) V` with d = 256 / 4 = 64 per head. Scores of padding and of future title words are set to −∞ before the softmax.
- **Encoder layer:** self-attention, then feed-forward (256 → 1024 → 256, ReLU).
- **Decoder layer:** masked self-attention, cross-attention to H, then feed-forward.
- Every sub-layer is `x + dropout(sublayer(LayerNorm(x)))` ("pre-norm").
- **`<unk>` replacement:** same rule as in the other models, using the last decoder layer's cross-attention averaged over the heads. It picked the right word every time on made-up data (see Testing); on the real test set it adds 0.61 ROUGE-1 (51.25 → 51.86).
- **Size:** 31.8 M parameters (LSTM: 27.5 M). In both, about 26 M are the embedding table and the output layer.

## Settings

Shared with the other models (`train_config.yaml`): hidden size 256, dropout 0.3, AdamW with weight decay 0.05, batch size 64, gradient clipping 1.0, seed 42, early stopping, learning-rate reduction on a plateau, beam size 4 with length penalty 0.7.

Only for the Transformer (section `transformer`):

| Setting | Value | Why |
|---|---|---|
| Layers | 3 encoder + 3 decoder | small, because we have only ~79k training pairs |
| Heads | 4 | |
| Feed-forward width | 1024 | 4 × hidden size, the ratio in the paper |
| Learning rate | 0.0005 | chosen in advance; not tuned |
| Warm-up | 2,000 batches (~1.6 epochs) | the first updates of attention layers are unstable at the full rate |

These values were fixed before training and never changed, and the test set was run once. Any later tuning should use the **validation** set only.

## Testing

`tests/test_models.py` runs every shared test on the Transformer too (shapes, no attention on padding, padding does not change the output, every parameter gets a gradient, beam search with one beam equals greedy). Transformer-only tests check that:

- a title position cannot see later title words;
- changing the word order of the article changes the output;
- decoding step by step gives the same scores as teacher forcing;
- after beam search reorders the beams, the attention still belongs to the winning title;
- the word vectors are not drowned by the position signal, whatever their scale.

**Trial runs on made-up data.** These show that the code works; they say nothing about quality on real news.

| Trial | Result |
|---|---|
| Memorise 100 examples (`--overfit 100`, 100 epochs) | validation loss 0.002, token accuracy 100% |
| 4,800 articles, hidden size 64, 10 epochs | validation token accuracy 100% |
| Same, but 30% of the titles contain a name seen only once (`<unk>`) | ROUGE-1 0.949 without the `<unk>` replacement, 1.000 with it |

**A bug these runs found.** In the first version, validation accuracy stopped at 75%, which is what you get by missing the two names in every 8-token title. The random word vectors used in the trial (standard deviation 0.1) were about 7 times smaller than the position signal after the projection, so the names could not be told apart. Normalising the projected vectors first (the LayerNorm above) fixed it. The gap would be smaller with larger vectors (1.7 times at a standard deviation of 0.4, close to the 0.385 of our GloVe matrix), but with the LayerNorm it no longer depends on them.

## Training

One run, seed 42, Apple M5 Pro GPU, about 32 minutes. Early stopping ended it after 22 epochs; the weights of epoch 21 are used. The full log is `results/neural/transformer_final_beam4/training_log.json`.

| Epoch | Train loss | Validation loss | Validation token accuracy | Learning rate |
|---|---|---|---|---|
| 1 | 7.760 | 6.263 | 16.4% | 0.0005 |
| 5 | 3.810 | 3.619 | 42.7% | 0.0005 |
| 10 | 2.526 | 3.039 | 51.9% | 0.0005 |
| 13 | 2.201 | 2.981 | 53.0% | 0.0005 |
| 16 | 1.969 | 2.946 | 53.9% | 0.00025 |
| 19 | 1.816 | 2.942 | 54.0% | 0.000125 |
| 21 | 1.736 | 2.942 | 54.2% | 6.25e-05 |
| 22 | 1.709 | 2.944 | 54.2% | 6.25e-05 |

The learning rate is the target value: during the first 2,000 batches (epoch 1 and most of epoch 2) the warm-up is still climbing to it.

After epoch 13 the training loss keeps falling while the validation loss barely moves: the model starts to overfit. Lowering the learning rate on each plateau gave a small extra gain (2.981 → 2.942).

**The data is the team's data.** It was rebuilt from the Kaggle CSV and GloVe 2024 with `run_preprocessing.py`. The split sizes, the vocabulary (46,915) and the GloVe coverage equal those in `Preprocessing Results.md`, and all 9,834 test titles and articles are identical to the ones in `results/hmm/predictions.tsv`. This depends on the NLTK version. 3.8.1 to 3.10.0 reproduce the data exactly; 3.10.4 splits opening quotes differently (`'yellow` → `'` `yellow`), which changes 880 test titles and the vocabulary (3.10.1 to 3.10.3 were not tried). `requirements.txt` now allows 3.10.0 at most.

## Validation (9,834 articles)

| Metric (F1, %) | Greedy | Beam (k = 4) | LSTM, beam (k = 4)* |
|---|---|---|---|
| ROUGE-1 | 50.58 | **52.03** | 47.55 |
| ROUGE-2 | 26.49 | **28.10** | 24.24 |
| ROUGE-L | 46.42 | **47.93** | 43.82 |
| BLEU-4 | 19.97 | **21.35** | 17.62 |

\* From `Neural Model Results.md`, an earlier LSTM run than the one in the test table.

Outputs: `validation_beam4.txt` and `validation_greedy.txt` in the results folder. `analyze_validation.py` expects an MLflow run id; for a local model, copy it to `checkpoints/mlflow_runs/<any name>/best.pt` and pass that name.

## Results (test set, 9,834 articles)

Beam search (k = 4, length penalty 0.7), `<unk>` replaced; HMM as in `HMM Results.md`. All values in %.

| Model | ROUGE-1 F1 | ROUGE-2 F1 | ROUGE-L F1 | BLEU-4 | Word overlap F1 | Exact match |
|---|---|---|---|---|---|---|
| HMM | 34.76 | 14.23 | 30.46 | 7.24 | 31.15 | 0.00 |
| RNN + attention | 18.30 | 4.67 | 16.81 | 2.57 | 18.12 | 0.00 |
| GRU + attention | 45.97 | 22.55 | 42.33 | 16.53 | 44.18 | 0.35 |
| LSTM + attention | 47.84 | 24.29 | 44.11 | 18.04 | 45.81 | 0.53 |
| **Transformer** | **51.86** | **27.77** | **47.84** | **21.32** | **49.65** | **0.78** |

**Accuracy:** 54.32% token accuracy (the next title word is right, given the real title so far); test loss 2.937. This figure was not computed for the other models' test runs.

**Is the gain over the LSTM real?** Both models wrote titles for the same articles, so we resampled the articles 2,000 times (paired bootstrap):

| | Gain over the LSTM | 95% interval |
|---|---|---|
| ROUGE-1 F1 | +4.01 | 3.67 to 4.36 |
| ROUGE-2 F1 | +3.48 | 3.13 to 3.85 |
| ROUGE-L F1 | +3.73 | 3.39 to 4.06 |

Per article, the Transformer has the higher ROUGE-L on 52.2%, the LSTM on 36.0%, and they tie on 11.8%. The interval covers the choice of test articles, not the randomness of training: each model was trained once.

### Confusion matrix

Every word of the real titles, by whether it occurs in the article, and what the model did with it. Figure: `results/neural/transformer_final_beam4/confusion_matrix.png`.

| Reference word | copied | generated | missed | total |
|---|---|---|---|---|
| in the article | 43,865 (59.4%) | 0 | 30,027 (40.6%) | 73,892 |
| not in the article | 0 | 7,278 (25.1%) | 21,666 (74.9%) | 28,944 |

| Share of reference words found | RNN | GRU | LSTM | Transformer |
|---|---|---|---|---|
| in the article | 19.8% | 52.3% | 54.5% | **59.4%** |
| not in the article | 13.2% | 22.7% | 23.4% | **25.1%** |

The Transformer is better at both, and most of the gain is in picking the right words from the article.

### Error analysis

| Test # | Generated | Real title | Problem |
|---|---|---|---|
| 5031 | nestla, coca-cola to bid for gsk 's horlicks business: reports | nestla, coke bid for gsk 's india horlicks business: reports | none: nearly the same title |
| 1558 | when i am dancing, no professional dancer complains: parineeti | why this hue and cry about actors singing: parineeti chopra | good title, but another quote was chosen, so ROUGE-L is only 0.11 |
| 4650 | harry potter actor retires to girlfriend angela jones | 'neville longbottom ' actor from harry potter marries girlfriend | wrong fact: he married, he did not retire |
| 3886 | robotics completes its first ever ever ever ever drone | autonomous drone which can carry 2 casualties completes demo | repetition |

1. **Wrong facts.** Some titles are fluent but false, like #4650. ROUGE hardly punishes this, so the scores do not measure truthfulness.
2. **Repetition.** 14.1% of the titles repeat a word of four or more letters. That is better than the LSTM (21.6%) but far above the real titles (2.6%). Blocking repeated words in beam search would be a simple next step.
3. **Words that are not in the article** are still the hard part: three out of four are missed.
4. **ROUGE is strict.** One article has many good titles, but only one counts, like #1558.

**Limits of the comparison.** Data, vocabulary, hidden size, dropout, weight decay, batch size and decoding are the same as for the other models. The Transformer has more parameters (31.8 M against 27.5 M) and its own learning rate and warm-up. BERTScore was not computed.

## How to run

```bash
# 1. in train_config.yaml set   architecture: transformer
python train.py --overfit 100        # sanity check; set max_epochs to 100 to see the loss reach ~0
python train.py                      # full run -> checkpoints/best.pt, and MLflow if it is configured

# 2. validation report (this is the one to use for tuning)
python analyze_validation.py <mlflow_run_id>

# 3. test set, once -> results/neural/transformer_<run>_beam4/
python evaluate_test.py <mlflow_run_id>
python evaluate_test.py --checkpoint checkpoints/best.pt --name final     # without MLflow (used for the results above)
```

On Kaggle, use `notebooks/kaggle_train.ipynb`: set `ARCHITECTURE` and `BRANCH` in the first code cell (`BRANCH = "transformer"` until this branch is merged into `main`). The reported run took about 1.4 minutes per epoch on an Apple M5 Pro, validation included.

## Reference

Vaswani, A. et al. (2017). *Attention Is All You Need.* NeurIPS.
