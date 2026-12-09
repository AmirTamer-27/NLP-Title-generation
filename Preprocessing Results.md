# Preprocessing Results — Title Generation

Run of `run_preprocessing.py` on the real data (Inshorts `news_summary_more.csv`, GloVe 2024 Wikipedia + Gigaword 300d). Raw numbers: `data/processed/stats.json`; settings: `data/processed/config.json`; figure: `data/processed/length_histograms.png`.

**Settings:** seed 42 · split 80/10/10 · `min_freq` = 3 · length percentile 95 · embedding dim 300 · word-level tokens (NLTK Treebank-style) · shared text/title vocabulary built from train only.

## Cleaning and split

| Item | Value |
|---|---|
| Raw rows | 98,401 |
| Dropped empty | 0 |
| Dropped duplicate pairs | 27 |
| Dropped duplicate texts | 31 |
| **Rows after cleaning** | **98,343** |
| Train / val / test | 78,675 / 9,834 / 9,834 |

## Sequence lengths (train, in tokens)

| | Mean | Median | 95th pct | Max | Chosen max length | Truncated |
|---|---|---|---|---|---|---|
| Text | 66.8 | 67 | 75 | 98 | **75** | 3.8% |
| Title | 10.5 | 10 | 13.3 | 20 | **14** | 1.7% |

Decoder input/target are `max_title_len + 1` = 15 wide (room for `<start>` / `<end>`).

## Vocabulary and `min_freq`

Chosen: `min_freq` = 3 → **46,915 entries** (46,911 words + 4 special tokens).

| min_freq | Vocabulary size | `<unk>` rate in validation titles |
|---|---|---|
| 1 | 113,209 | 1.1% |
| 2 | 63,494 | 1.6% |
| **3** | **46,915** | **2.0%** |
| 5 | 33,622 | 2.7% |

Going from `min_freq` 1 to 3 cuts the vocabulary (and the decoder's output layer) by about 59% while raising the title `<unk>` rate by under one percentage point.

## `<unk>` rate (share of tokens not in the vocabulary)

| Split | Text | Title |
|---|---|---|
| Train | 1.4% | 1.2% |
| Val | 1.9% | 2.0% |
| Test | 1.9% | 2.0% |

## GloVe coverage (embedding matrix 46,915 × 300, float32)

| Metric | Value |
|---|---|
| Vocabulary words with a GloVe vector | 38,458 of 46,911 |
| **Vocab coverage** | **82.0%** |
| **Token coverage** | **98.5%** |

The ~18% of vocabulary words without a GloVe vector make up only ~1.5% of token occurrences, i.e. they are rare words and names. They start from random vectors (scaled to GloVe's std) and are learned during fine-tuning.

## Conclusion: word-level tokens with pretrained word vectors are justified

The measurements support continuing with word-level tokenization and GloVe-initialised embeddings, rather than switching to subword tokens:

1. **Low `<unk>` rate where it matters.** Only ~2.0% of validation/test title tokens become `<unk>`, which is below the "a few percent" threshold set beforehand for considering a switch to subwords. The decoder will rarely have to emit `<unk>`.
2. **GloVe fits the data.** 98.5% of token occurrences start with a pretrained vector, so almost all of the text benefits from GloVe's prior knowledge. This is valuable with a modest ~79k training pairs.
3. **The vocabulary is a manageable size.** 46.9k words keeps the output softmax and embedding table reasonable, and the threshold sweep shows that stricter pruning gains little for what it costs.
4. **Remaining `<unk>` can be mitigated cheaply.** Replace an output `<unk>` with the highest-attention source word at inference; no tokenizer change needed.
5. **Subwords would add cost without evident benefit here.** They would lengthen sequences (more LSTM steps and attention work), require training embeddings from scratch (no matching pretrained table), and would only fix a ≈2% problem.

Reconsider subwords only if error analysis later shows `<unk>` outputs concentrated on important entities and attention-based replacement does not fix them.
