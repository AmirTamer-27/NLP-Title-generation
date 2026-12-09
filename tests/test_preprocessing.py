import csv
import json

import numpy as np
import pytest

from config import END_ID, PAD_ID, START_ID, UNK_ID, PreprocessConfig
from preprocessing.cleaning import clean_pairs, normalize_text, read_pairs
from preprocessing.embeddings import build_embedding_matrix, embedding_coverage
from preprocessing.encoding import encode_split, make_masks
from preprocessing.splitting import split_pairs
from preprocessing.stats import choose_max_len, min_freq_sweep, unk_rate
from preprocessing.tokenization import tokenize
from preprocessing.vocabulary import Vocabulary, count_tokens
from run_preprocessing import run


# ---------- cleaning ----------
def test_normalize_text():
    assert normalize_text("India’s “GDP” – up 90%!") == 'india\'s "gdp" - up 90%!'
    assert normalize_text("  Café\t\n  résumé  ") == "cafe resume"
    assert normalize_text("zero​width") == "zerowidth"
    assert normalize_text(None) == ""


def test_clean_pairs_drops_empty_and_duplicates():
    raw = [("Hello  World", "Hi"), ("hello world", "hi"), ("same text", "t1"),
           ("Same text", "t2"), (None, "x"), ("y", "  ")]
    pairs, rep = clean_pairs(raw)
    assert pairs == [("hello world", "hi"), ("same text", "t1")]
    assert rep["dropped_empty"] == 2
    assert rep["dropped_duplicate_pairs"] == 1
    assert rep["dropped_duplicate_texts"] == 1
    assert rep["rows_clean"] == 2


# ---------- splitting ----------
def test_split_is_disjoint_deterministic_and_sized():
    pairs = [(f"t{i}", f"h{i}") for i in range(100)]
    a = split_pairs(pairs, (0.8, 0.1, 0.1), seed=1)
    b = split_pairs(pairs, (0.8, 0.1, 0.1), seed=1)
    assert a == b
    assert (len(a["train"]), len(a["val"]), len(a["test"])) == (80, 10, 10)
    all_items = a["train"] + a["val"] + a["test"]
    assert len(set(all_items)) == 100


# ---------- tokenization ----------
def test_tokenize_splits_punctuation_but_keeps_it():
    assert tokenize("quake hits japan, kills 10.") == ["quake", "hits", "japan", ",", "kills", "10", "."]
    assert tokenize("india's gdp rose 90% today") == ["india", "'s", "gdp", "rose", "90", "%", "today"]
    assert tokenize("india-pak ties") == ["india-pak", "ties"]


def test_tokenize_sentence_final_periods_inside_text_and_abbreviations():
    toks = tokenize("it ended. then it began.")
    assert toks == ["it", "ended", ".", "then", "it", "began", "."]
    assert "u.s." in tokenize("the u.s. army")


# ---------- vocabulary ----------
def make_vocab():
    pairs = [(["a", "b", "b", "c"], ["b", "a"]), (["a", "d"], ["a"])]
    return Vocabulary.build(count_tokens(pairs), min_freq=2), pairs


def test_vocabulary_specials_order_and_min_freq():
    vocab, _ = make_vocab()
    # counts: a=4, b=3, c=1, d=1 -> keep a, b
    assert vocab.id2word == ["<pad>", "<unk>", "<start>", "<end>", "a", "b"]
    assert vocab.encode(["a", "b", "c", "zzz"]) == [4, 5, UNK_ID, UNK_ID]
    assert vocab.decode([4, 5, 0, 0]) == ["a", "b"]


def test_vocabulary_save_load_roundtrip(tmp_path):
    vocab, _ = make_vocab()
    vocab.save(tmp_path / "v.json")
    assert Vocabulary.load(tmp_path / "v.json").word2id == vocab.word2id


# ---------- encoding ----------
def test_encode_split_shift_truncation_padding_and_masks():
    vocab, _ = make_vocab()  # a=4, b=5
    pairs = [(["a", "b", "a", "b", "a"], ["a", "b", "a", "b"]), (["b"], ["a"])]
    arrays, src_tokens = encode_split(pairs, vocab, max_text_len=3, max_title_len=3)

    assert arrays["src"].shape == (2, 3) and arrays["dec_in"].shape == (2, 4)
    assert arrays["src"][0].tolist() == [4, 5, 4]          # truncated to 3
    assert arrays["src"][1].tolist() == [5, PAD_ID, PAD_ID]  # padded
    assert src_tokens[0] == ["a", "b", "a"]
    # title truncated to 3, <end> still present
    assert arrays["dec_in"][0].tolist() == [START_ID, 4, 5, 4]
    assert arrays["target"][0].tolist() == [4, 5, 4, END_ID]
    # short title: shifted pair + padding
    assert arrays["dec_in"][1].tolist() == [START_ID, 4, PAD_ID, PAD_ID]
    assert arrays["target"][1].tolist() == [4, END_ID, PAD_ID, PAD_ID]
    assert arrays["src_len"].tolist() == [3, 1] and arrays["tgt_len"].tolist() == [4, 2]

    src_mask, tgt_mask = make_masks(arrays["src"], arrays["target"])
    assert src_mask[1].tolist() == [True, False, False]
    assert tgt_mask[1].tolist() == [True, True, False, False]


def test_encode_unknown_words_become_unk():
    vocab, _ = make_vocab()
    arrays, _ = encode_split([(["zzz", "a"], ["qqq"])], vocab, 4, 2)
    assert arrays["src"][0][:2].tolist() == [UNK_ID, 4]
    assert arrays["target"][0][:2].tolist() == [UNK_ID, END_ID]


def test_choose_max_len_and_stats():
    assert choose_max_len(list(range(1, 101)), 95) == 96
    vocab, pairs = make_vocab()
    assert unk_rate(vocab, [["a", "c", "d", "b"]]) == 0.5
    rows = min_freq_sweep(count_tokens(pairs), [["a", "c"]], (1, 2))
    assert rows[0] == {"min_freq": 1, "vocab_size": 8, "val_title_unk_rate": 0.0}
    assert rows[1]["vocab_size"] == 6 and rows[1]["val_title_unk_rate"] == 0.5


# ---------- embeddings ----------
def write_glove(path, words, dim):
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{len(words)} {dim}\n")  # header line must be ignored
        for i, w in enumerate(words):
            f.write(w + " " + " ".join(str(float(i + 1)) for _ in range(dim)) + "\n")


def test_embedding_matrix_rows_follow_vocab_ids(tmp_path):
    vocab, pairs = make_vocab()  # a=4, b=5
    write_glove(tmp_path / "g.txt", ["b", "other"], dim=6)  # only "b" is in vocab
    matrix, found = build_embedding_matrix(vocab, tmp_path / "g.txt", dim=6, seed=0)

    assert matrix.shape == (len(vocab), 6) and matrix.dtype == np.float32
    assert found.tolist() == [False, False, False, False, False, True]
    assert np.allclose(matrix[5], 1.0)            # "b" got GloVe vector (first entry -> 1.0)
    assert np.all(matrix[PAD_ID] == 0)            # pad is zeros
    assert np.any(matrix[4] != 0)                 # "a" missing -> random, not zero
    assert np.any(matrix[UNK_ID] != 0)            # <unk> random

    cov = embedding_coverage(vocab, found, count_tokens(pairs))
    assert cov["vocab_coverage"] == 0.5           # 1 of 2 words
    assert cov["token_coverage"] == pytest.approx(3 / 7)  # b=3 of a(4)+b(3)


def test_embedding_matrix_without_glove_is_all_random_except_pad():
    vocab, _ = make_vocab()
    matrix, found = build_embedding_matrix(vocab, None, dim=4, seed=0, use_glove=False)
    assert not found.any() and np.all(matrix[PAD_ID] == 0) and np.any(matrix[4] != 0)


# ---------- full pipeline ----------
def test_end_to_end_pipeline(tmp_path):
    rows = []
    for i in range(60):
        rows.append((f"Minister {i % 6} visits city {i % 5}, talks about trade and growth. "
                     f"The deal rose 5% in 2017 – sources said.",
                     f"Minister {i % 6} visits city {i % 5}"))
    rows += [(rows[0][0], rows[0][1]), ("", "empty text")]  # duplicate + empty
    csv_path = tmp_path / "data.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["headlines", "text"])
        for text, title in rows:
            w.writerow([title, text])
    write_glove(tmp_path / "g.txt", ["minister", "visits", "city", "trade"], dim=8)

    cfg = PreprocessConfig(csv_path=csv_path, glove_path=tmp_path / "g.txt",
                           out_dir=tmp_path / "out", embed_dim=8, min_freq=2)
    stats = run(cfg)

    out = tmp_path / "out"
    for name in ("train.npz", "val.npz", "test.npz", "vocab.json", "embedding_matrix.npy",
                 "config.json", "stats.json", "val_tokens.json", "test_tokens.json"):
        assert (out / name).exists(), name

    assert stats["cleaning"]["dropped_empty"] == 1
    assert stats["cleaning"]["rows_clean"] == 30  # 60 rows -> only 6x5=30 unique (minister, city) texts
    assert sum(stats["split_sizes"].values()) == 30

    conf = json.loads((out / "config.json").read_text())
    vocab = Vocabulary.load(out / "vocab.json")
    matrix = np.load(out / "embedding_matrix.npy")
    assert matrix.shape == (len(vocab), 8) == (conf["vocab_size"], 8)

    # ids -> words must reproduce the saved source tokens (modulo <unk>)
    val = np.load(out / "val.npz")
    toks = json.loads((out / "val_tokens.json").read_text())
    assert val["src"].shape[1] == conf["max_text_len"]
    first = vocab.decode(val["src"][0].tolist())
    expected = [t if t in vocab.word2id else "<unk>" for t in toks["src_tokens"][0]]
    assert first == expected
    # the decoder input is the target shifted right by one
    n = int(val["tgt_len"][0])
    assert val["dec_in"][0][0] == START_ID
    assert val["dec_in"][0][1:n].tolist() == val["target"][0][: n - 1].tolist()
    assert val["target"][0][n - 1] == END_ID
