# Data folder

- `raw/news_summary_more.csv` — download from Kaggle: https://www.kaggle.com/datasets/sunnysai12345/news-summary (columns `headlines`, `text`).
- `glove/glove.300d.txt` — GloVe 2024 Wikipedia + Gigaword 300d vectors (https://nlp.stanford.edu/projects/glove/), extracted and renamed to this file name (or pass `--glove <path>`).
- `processed/` — written by `run_preprocessing.py` (arrays, vocabulary, embedding matrix, stats). Safe to delete and regenerate.
