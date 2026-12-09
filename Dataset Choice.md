# Dataset Choice — Title Generation (LSTM Encoder–Decoder + Attention)

> **Decision (confirmed 2026-12-08):** the project uses the Inshorts NEWS SUMMARY dataset (`news_summary_more.csv`) as its main dataset.

## Chosen: Inshorts "NEWS SUMMARY" (Kaggle)
- Link: https://www.kaggle.com/datasets/sunnysai12345/news-summary
- File to use: `news_summary_more.csv` (41.4 MB) — 2 columns: `text` (≈60-word news summary) → `headlines` (≈10 words). ~98k rows (98,360 unique texts, 98,280 unique headlines per Kaggle stats).
- Secondary file: `news_summary.csv` (11.9 MB, 4,514 rows) — also has `ctext` (full article), author, date, link. Optional; noisy full-article text.
- License: GPL 2. Indian English news, 2016–2017.
- Why: clean (text, headline) pairs, short sequences (fast LSTM training, small memory for BPTT), widely used in Keras/PyTorch seq2seq+attention tutorials (128 public Kaggle notebooks).

## Fallback / stretch: Gigaword (Rush et al., 2015)
- https://huggingface.co/datasets/Harvard/gigaword — first sentence → headline, ~3.8M train / 189k val / 1,951 test.
- The standard academic headline-generation benchmark, but large and preprocessed (lowercased, digits → `#`, `UNK` tokens). Use a subset if needed for comparison with published ROUGE scores.

## Defending the choice (if asked "why such an easy dataset?")
- The standard headline benchmark (Gigaword, Rush et al. 2015) uses only the first sentence (~30 tokens) as input; Inshorts inputs (~60 words) are longer.
- Difficulty is in abstraction (headline wording differs from the text), not input length.
- Matches the project brief ("a book's paragraph, newspaper contents").
- LSTM + attention degrades and gets expensive on long inputs; even See et al. 2017 truncated CNN/DM to 400 tokens.