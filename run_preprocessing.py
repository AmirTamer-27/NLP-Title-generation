"""Entry point: runs the whole preprocessing pipeline and writes the artifacts.

    python run_preprocessing.py                      # uses the defaults in config.py
    python run_preprocessing.py --no-glove           # random embeddings (no GloVe file needed)
    python run_preprocessing.py --csv X.csv --glove Y.txt --min-freq 3
"""
import argparse
import json
from pathlib import Path

import numpy as np

from config import PreprocessConfig
from preprocessing.cleaning import clean_pairs, read_pairs
from preprocessing.embeddings import build_embedding_matrix, embedding_coverage
from preprocessing.encoding import encode_split
from preprocessing.splitting import split_pairs
from preprocessing.stats import (
    choose_max_len,
    length_summary,
    min_freq_sweep,
    plot_length_histograms,
    unk_rate,
)
from preprocessing.tokenization import tokenize_pairs
from preprocessing.vocabulary import Vocabulary, count_tokens


def run(cfg: PreprocessConfig) -> dict:
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats = {}

    # 1. load + clean
    raw_pairs = read_pairs(cfg.csv_path, cfg.text_col, cfg.title_col)
    pairs, stats["cleaning"] = clean_pairs(raw_pairs)

    # 2. split (before learning anything from the data)
    splits = split_pairs(pairs, cfg.split_ratios, cfg.seed)
    stats["split_sizes"] = {k: len(v) for k, v in splits.items()}

    # 3. tokenize every split
    tokens = {name: tokenize_pairs(p) for name, p in splits.items()}

    # 4. length analysis on TRAIN -> max lengths
    text_lengths = [len(t) for t, _ in tokens["train"]]
    title_lengths = [len(h) for _, h in tokens["train"]]
    max_text_len = choose_max_len(text_lengths, cfg.length_percentile)
    max_title_len = choose_max_len(title_lengths, cfg.length_percentile)
    stats["lengths"] = {
        "text": length_summary(text_lengths, max_text_len),
        "title": length_summary(title_lengths, max_title_len),
    }
    plot_length_histograms(text_lengths, title_lengths, max_text_len, max_title_len,
                           out / "length_histograms.png")

    # 5. vocabulary from TRAIN only
    counter = count_tokens(tokens["train"])
    vocab = Vocabulary.build(counter, cfg.min_freq)
    vocab.save(out / "vocab.json")
    stats["vocab_size"] = len(vocab)
    stats["min_freq_sweep"] = min_freq_sweep(
        counter, [h for _, h in tokens["val"]], cfg.min_freq_sweep
    )

    # 6. embedding matrix (GloVe-initialised, trainable later)
    matrix, found = build_embedding_matrix(
        vocab, cfg.glove_path, cfg.embed_dim, cfg.seed, cfg.use_glove
    )
    np.save(out / "embedding_matrix.npy", matrix)
    stats["glove"] = embedding_coverage(vocab, found, counter) if cfg.use_glove else "not used"

    # 7-8. encode + pad each split, save arrays
    stats["unk_rate"] = {}
    for name, pairs_tok in tokens.items():
        arrays, src_tokens = encode_split(pairs_tok, vocab, max_text_len, max_title_len)
        np.savez_compressed(out / f"{name}.npz", **arrays)
        if name != "train":  # needed later for <unk> replacement and ROUGE references
            with open(out / f"{name}_tokens.json", "w", encoding="utf-8") as f:
                json.dump({"src_tokens": src_tokens,
                           "title_tokens": [h for _, h in pairs_tok]}, f, ensure_ascii=False)
        stats["unk_rate"][name] = {
            "text": unk_rate(vocab, [t for t, _ in pairs_tok]),
            "title": unk_rate(vocab, [h for _, h in pairs_tok]),
        }

    # 9-10. config + stats
    config_out = cfg.to_jsonable()
    config_out.update(max_text_len=max_text_len, max_title_len=max_title_len,
                      vocab_size=len(vocab))
    with open(out / "config.json", "w") as f:
        json.dump(config_out, f, indent=2)
    with open(out / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    d = PreprocessConfig()
    p.add_argument("--csv", type=Path, default=d.csv_path)
    p.add_argument("--glove", type=Path, default=d.glove_path)
    p.add_argument("--out", type=Path, default=d.out_dir)
    p.add_argument("--min-freq", type=int, default=d.min_freq)
    p.add_argument("--embed-dim", type=int, default=d.embed_dim)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--no-glove", action="store_true", help="random embeddings, skip GloVe")
    a = p.parse_args()

    cfg = PreprocessConfig(csv_path=a.csv, glove_path=a.glove, out_dir=a.out,
                           min_freq=a.min_freq, embed_dim=a.embed_dim, seed=a.seed,
                           use_glove=not a.no_glove)
    if not cfg.csv_path.exists():
        raise SystemExit(f"Dataset not found: {cfg.csv_path}\n"
                         "Download news_summary_more.csv from Kaggle (sunnysai12345/news-summary).")
    if cfg.use_glove and not cfg.glove_path.exists():
        raise SystemExit(f"GloVe file not found: {cfg.glove_path}\n"
                         "Place the extracted 300d vectors there, or pass --glove / --no-glove.")
    print(json.dumps(run(cfg), indent=2))


if __name__ == "__main__":
    main()
