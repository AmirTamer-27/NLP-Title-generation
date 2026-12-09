# Preprocessing Plan (Final) — Title Generation (LSTM Encoder–Decoder + Attention)

**Input:** `news_summary_more.csv` (`text`, `headlines`), Inshorts NEWS SUMMARY (Kaggle).
**Output:** padded integer tensors for train/val/test, masks, vocabulary, GloVe embedding matrix, config.

**Fixed decisions**
- Word-level tokens with NLTK `word_tokenize` (Penn Treebank style, close to GloVe's tokenization).
- One shared vocabulary for text and titles, built from the train split only.
- Embeddings: GloVe 2024 Wikipedia + Gigaword 5, 300d, uncased, fine-tuned during training.
- No stopword removal, no stemming/lemmatization (the decoder must write fluent headlines).
- Punctuation is kept as separate tokens, not deleted.

---

## 1. Load and clean
1. Load the CSV and rename columns to `text`, `title`.
2. Drop rows with a null/empty text or title.
3. Drop duplicate (text, title) pairs and duplicate texts (prevents the same example landing in both train and test).
4. Unicode normalization: `unicodedata.normalize("NFKC", s)`, then map curly quotes `‘ ’ “ ”` → `' "`, dashes `– —` → `-`, remove zero-width/control characters.
5. Whitespace normalization: replace tabs/newlines/`\xa0` with a space, collapse repeated spaces, strip ends.
6. Lowercase (matches uncased GloVe).
7. Keep numbers and meaningful symbols (`%`, `-`, `&`, `'`); remove only noise characters.

## 2. Split (before learning anything from the data)
- Shuffle with a fixed seed; split 80 / 10 / 10 into train / val / test.
- Vocabulary, frequency counts and length limits come from **train only** (no leakage).

## 3. Tokenize
- `nltk.word_tokenize` on text and title: splits punctuation off (`japan,` → `japan` `,`), `india's` → `india` `'s`, `90%` → `90` `%`; keeps hyphenated words whole.
- Keep the token lists of the source texts (unpadded, original tokens) for val/test — needed later for `<unk>` replacement via attention and for error analysis.

## 4. Length analysis (train)
- Histograms of token lengths for text and titles (also for the report).
- `MAX_TEXT_LEN`, `MAX_TITLE_LEN` = ~95th percentile (expected ≈ 60–70 and ≈ 15–20).
- Inspect outliers (empty, extremely long, title longer than text) and drop clearly broken rows.
- `MAX_TITLE_LEN` (+1) is also the generation cap at inference.

## 5. Build vocabulary (train text + train titles)
- Count token frequencies.
- Keep tokens with frequency ≥ `MIN_FREQ` (default 3). Tune by comparing `MIN_FREQ` ∈ {1, 2, 3, 5}: vocab size vs `<unk>` rate.
- Special tokens get the first IDs: `<pad>`=0, `<unk>`=1, `<start>`=2, `<end>`=3; then words by descending frequency.
- Create `word2id` and `id2word`. These define the ID ↔ embedding-row ↔ output-class mapping and must be saved and reused unchanged.

## 6. Build embedding matrix (vocab_size × 300)
- Read the GloVe file once; for each vocabulary ID in order, row `E[id]` = GloVe vector of that word if present.
- Not in GloVe (and `<unk>`, `<start>`, `<end>`): small random vector (normal, std ≈ GloVe's std or 0.1).
- `<pad>`: zeros.
- Report **vocab coverage** (% of vocab words in GloVe) and **token coverage** (% of train token occurrences covered).
- Whole matrix is trainable (fine-tuned).

## 7. Encode
- Tokens → IDs with `word2id.get(token, 1)` (unknown → `<unk>`).
- Text: truncate to `MAX_TEXT_LEN`.
- Title: truncate to `MAX_TITLE_LEN`, then
  - decoder input = `<start>` + title
  - decoder target = title + `<end>`

## 8. Pad and mask
- Pad all sequences with `<pad>` (0) to their max length; store true lengths.
- Source mask (text ≠ 0) → attention ignores padded positions.
- Target mask (target ≠ 0) → loss ignores padding (`CrossEntropyLoss(ignore_index=0)`).

## 9. Save artifacts
- `train/val/test` encoded arrays (+ lengths), raw source token lists for val/test.
- `vocab.json` (`word2id`), `embedding_matrix.npy`, `config.json` (seed, split ratios, `MIN_FREQ`, max lengths, GloVe file used).
- Preprocessing runs once; training and evaluation load these artifacts.

## 10. Statistics to report
- Rows before/after cleaning, nulls and duplicates removed, split sizes.
- Length histograms, chosen max lengths, % of texts/titles truncated.
- Vocabulary size for each `MIN_FREQ` tried, and the chosen one.
- GloVe vocab coverage and token coverage.
- `<unk>` rate in text and in titles on val/test. If the title `<unk>` rate is clearly above a few percent → consider BPE (only the tokenizer and embedding init change; the model stays the same).

---

## `<unk>` handling (reference)
- `<unk>` has its own trainable embedding row (ID 1) and is one of the decoder's output classes.
- Training: rare words in inputs and targets become `<unk>`; no special treatment.
- Inference: when the decoder outputs `<unk>`, replace it with the source token that has the highest attention weight at that step (uses the saved source token lists).
