"""Same train/val/test split as the neural models, tokenized once and cached.

Reuses the team's preprocessing functions with the default PreprocessConfig
(seed 42, 80/10/10): read_pairs -> clean_pairs -> split_pairs -> tokenize_pairs.
The HMM works on the untruncated token lists (no ids, padding or GloVe).
"""
import pickle
from pathlib import Path

from config import PROJECT_DIR, PreprocessConfig
from preprocessing.cleaning import clean_pairs, read_pairs
from preprocessing.splitting import split_pairs
from preprocessing.tokenization import tokenize_pairs

CACHE_PATH = PROJECT_DIR / "data" / "hmm" / "tokens.pkl"
EXPECTED_SPLIT_SIZES = {"train": 78675, "val": 9834, "test": 9834}


def build_tokenized_splits(cfg: PreprocessConfig = None):
    """Run the team's pipeline and return {'train'|'val'|'test': [(src_tokens, title_tokens)]}."""
    cfg = cfg or PreprocessConfig()
    if not Path(cfg.csv_path).exists():
        raise SystemExit(
            f"Dataset not found: {cfg.csv_path}\n"
            "Download news_summary_more.csv from Kaggle (sunnysai12345/news-summary) "
            "and put it at that path."
        )
    pairs, _ = clean_pairs(read_pairs(cfg.csv_path, cfg.text_col, cfg.title_col))
    splits = split_pairs(pairs, cfg.split_ratios, cfg.seed)
    sizes = {k: len(v) for k, v in splits.items()}
    assert sizes == EXPECTED_SPLIT_SIZES, f"split sizes {sizes} != {EXPECTED_SPLIT_SIZES}"
    return {name: tokenize_pairs(p) for name, p in splits.items()}


def load_tokenized_splits(cache_path=CACHE_PATH, rebuild=False):
    """Load the cached tokenized splits, building the cache on first use."""
    cache_path = Path(cache_path)
    if cache_path.exists() and not rebuild:
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    tokens = build_tokenized_splits()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(tokens, f, protocol=pickle.HIGHEST_PROTOCOL)
    return tokens
