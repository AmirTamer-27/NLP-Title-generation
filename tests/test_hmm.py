import itertools
import math

import numpy as np
import pytest

from evaluation.metrics import (bleu4, bow_prf, copy_confusion, evaluate, exact_match,
                                length_stats, match_tokens, rouge)
from hmm.alignment import COPY, GEN, OOS, align, alignment_stats, choose_gen_words
from hmm.hmm_model import (FIRST_BUCKETS, JUMP_BUCKETS, HMMHeadline, bucket_log_matrix,
                           decode_many, first_bucket, jump_bucket)
from hmm.lm import BOS, EOS, BigramLM

TOY = [
    ("india beat pakistan by five wickets in the final on sunday .", "india beat pakistan in final"),
    ("the government said on monday that fuel prices will rise next week .", "govt says fuel prices to rise"),
    ("apple launched a new phone in california , the company said .", "apple launches new phone"),
    ("the supreme court on friday asked the centre to respond to the plea .", "sc asks centre to respond to plea"),
    ("pakistan lost to india in the final of the cup on sunday .", "pak lose to india in cup final"),
    ("a man was arrested in delhi for stealing a car on monday .", "man arrested for stealing car in delhi"),
    ("the prime minister met the us president in washington on friday .", "pm meets us president in washington"),
    ("fuel prices rose for the third week in a row , the government said .", "fuel prices rise for 3rd week"),
]
PAIRS = [(s.split(), t.split()) for s, t in TOY]


@pytest.fixture(scope="module")
def model():
    return HMMHeadline(n_gen=4, lam=0.7, add_k=1.0, lm_beta=2.0, lm_min_count=1).fit(PAIRS)


# ---------------------------------------------------------------------- alignment
def test_align_nearest_after_previous_else_first_and_gen_oos():
    src = "a b c a d".split()
    out = align(src, "a x c a y".split(), {"x"})
    assert out == [(COPY, 0), (GEN, "x"), (COPY, 2), (COPY, 3), (OOS, "y")]
    # no occurrence after the previous aligned position -> first occurrence
    assert align(src, "d a".split(), set()) == [(COPY, 4), (COPY, 0)]
    # GEN does not move the "previous position"
    assert align(src, "c x a".split(), {"x"}) == [(COPY, 2), (GEN, "x"), (COPY, 3)]


def test_choose_gen_words_and_stats():
    words, cov = choose_gen_words(PAIRS, 2)
    # every candidate is absent from its source once here, so ties are broken alphabetically
    assert words == ["3rd", "asks"]
    assert len(words) == 2 and 0 < cov <= 1
    st = alignment_stats(PAIRS, set(words))
    assert st["copy_tokens"] + st["gen_tokens"] + st["oos_tokens"] == st["headline_tokens"]
    assert math.isclose(st["pct_copyable"] + st["pct_gen"] + st["pct_oos"], 100.0)


# ---------------------------------------------------------------------- probabilities
def test_lm_normalises_and_blocks_agree():
    lm = BigramLM(min_count=1, beta=3.0).fit([t for _, t in PAIRS]).prepare()
    V = len(lm.word2id)
    ids = [lm.id(w) for w in (BOS, "india", "fuel", "zzz-unseen")]
    full = np.exp(lm.log_matrix_from(ids))
    full[:, lm.id(BOS)] = 0.0                          # <s> is never predicted
    assert np.allclose(full.sum(1), 1.0)
    blk = lm.log_matrix(ids, list(range(V)))
    into = lm.log_matrix_into(list(range(V)))[ids]
    assert np.allclose(blk[:, 3:], into[:, 3:]) and np.allclose(blk[:, 3:], np.log(full[:, 3:]))
    assert math.isclose(lm.logprob("india", "beat"), blk[1, lm.id("beat")])


def test_structural_probabilities_normalise(model):
    with np.errstate(divide="ignore"):
        assert np.allclose(np.exp(model.log_type).sum(1), 1.0)
    assert math.isclose(np.exp(model.log_type[0, 2]), 0.0)          # START -> END forbidden
    for arr in (model.log_first_b, model.log_jump_b, model.log_gen, model.log_len):
        assert math.isclose(np.exp(arr).sum(), 1.0)
    for n in (1, 2, 3, 7, 25, 60, 100):
        first, jump = model.position_logprobs(n)
        assert math.isclose(np.exp(first).sum(), 1.0)
        if n > 1:
            assert np.allclose(np.exp(jump).sum(1), 1.0)
        assert np.all(np.isneginf(np.diag(jump)))                    # jump 0 forbidden


def test_buckets():
    assert list(jump_bucket([-3, 0, 1, 2, 3, 5, 6, 10, 11, 20, 21])) == [0, -1, 1, 2, 3, 3, 4, 4, 5, 5, 6]
    assert list(first_bucket([1, 2, 3, 4, 5, 6, 41])) == [0, 1, 2, 3, 3, 4, 7]
    from hmm.hmm_model import _first_bucket1, _jump_bucket1
    for d in range(-30, 60):
        if d != 0:
            assert _jump_bucket1(d) == jump_bucket(d)
        if d >= 1:
            assert _first_bucket1(d) == first_bucket(d)
    assert len(JUMP_BUCKETS) == 7 and len(FIRST_BUCKETS) == 8
    m = bucket_log_matrix(np.array([[0, 0, 1, -1]]), np.log([0.5, 0.5]))
    assert np.allclose(np.exp(m[0, :3]), [0.25, 0.25, 0.5]) and np.isneginf(m[0, 3])


# ---------------------------------------------------------------------- Viterbi
def brute_force(model, src, lo, hi):
    n, K = len(src), model.K
    states = [(COPY, i) for i in range(n)] + [(GEN, k) for k in range(K)]
    best = (-np.inf, None)
    for m in range(lo, hi + 1):
        for path in itertools.product(states, repeat=m):
            s = model.path_score(src, list(path))
            if s > best[0]:
                best = (s, list(path))
    return best


@pytest.mark.parametrize("lam,omega", [(0.0, 0.0), (0.7, 0.0), (2.0, 0.0), (0.7, 3.0)])
@pytest.mark.parametrize("src", ["india beat pakistan", "fuel prices rise", "the court the"])
def test_viterbi_equals_brute_force(model, lam, omega, src):
    model.set_params(lam=lam, omega=omega)
    src = src.split()
    lo, hi = 1, 3
    words, path, score = model.viterbi(src, len_range=(lo, hi))
    bf_score, bf_path = brute_force(model, src, lo, hi)
    assert score == pytest.approx(bf_score, abs=1e-3)
    assert model.path_score(src, path) == pytest.approx(bf_score, abs=1e-3)
    model.set_params(lam=0.7, omega=0.0)


def test_no_repeated_consecutive_positions_and_length_cap(model):
    for src, _ in PAIRS:
        for rng in [(1, 3), (1, 50), (10, 50)]:
            words, path, score = model.viterbi(src, len_range=rng)
            assert 1 <= len(words) <= model.max_len and len(words) <= rng[1]
            assert len(words) >= min(rng[0], model.max_len)
            copies = [v for lab, v in path if lab == COPY]
            assert all(a != b for (la, a), (lb, b) in zip(path, path[1:])
                       if la == lb == COPY)
            assert all(0 <= v < len(src) for v in copies)
            assert np.isfinite(score)


def test_all_lengths_matches_viterbi_for_any_omega(model):
    from hmm.hmm_model import pick_length
    for src, _ in PAIRS[:4]:
        cands = model.viterbi(src, len_range=(1, 14), all_lengths=True)
        assert [c[0] for c in cands] == list(range(1, 15))
        for omega in (0.0, 1.0, 2.5, 10.0):
            model.set_params(omega=omega)
            assert pick_length(cands, omega)[0] == model.viterbi(src, len_range=(1, 14))[0]
    model.set_params(omega=0.0)


def test_word_bonus_lengthens_output(model):
    src = PAIRS[1][0]
    short = model.viterbi(src, len_range=(1, 14))[0]
    model.set_params(omega=10.0)
    long = model.viterbi(src, len_range=(1, 14))[0]
    model.set_params(omega=0.0)
    assert len(long) == 14 > len(short)


def test_save_load_roundtrip_and_parallel(model, tmp_path):
    model.save(tmp_path / "m.pkl")
    m2 = HMMHeadline.load(tmp_path / "m.pkl")
    srcs = [s for s, _ in PAIRS]
    serial = [model.decode(s) for s in srcs]
    assert [m2.decode(s) for s in srcs] == serial
    par = decode_many(m2, srcs * 2, workers=2, chunksize=2)
    assert [w for w, _ in par] == serial * 2


# ---------------------------------------------------------------------- metrics
def test_metrics_known_cases():
    a, b = "india beat pakistan".split(), "fuel prices rise".split()
    assert exact_match([a, b], [a, a]) == 0.5
    assert length_stats([a, b + ["x"]], [a, b]) == {"pred_mean": 3.5, "ref_mean": 3.0,
                                                    "ratio": 3.5 / 3.0}
    r = rouge([a], [a])
    assert all(math.isclose(r[k]["f1"], 1.0) for k in r)
    assert rouge([a], [b])["rougeL"]["f1"] == 0.0
    assert math.isclose(bleu4([a + ["now"]], [a + ["now"]]), 1.0)
    assert bleu4([b], [a]) < 0.01
    bow = bow_prf(["a a b".split()], ["a b c d".split()])   # overlap 2 -> P 2/3, R 1/2
    assert math.isclose(bow["precision"], 2 / 3) and math.isclose(bow["recall"], 0.5)
    assert math.isclose(bow["f1"], 2 * (2 / 3) * 0.5 / (2 / 3 + 0.5))


def test_copy_confusion_matrix():
    src = "the govt said prices will rise".split()
    ref = "govt says prices to rise".split()        # gold: COPY, NOT, COPY, NOT, COPY
    pred = "govt to rise prices x".split()
    assert match_tokens(pred, ref) == [0, None, 3, 1, 2]
    cm = copy_confusion([pred], [ref], [src])
    # COPY row: govt, prices, rise all copied; NOT-COPY row: 'to' generated, 'says' missed
    assert cm["counts"] == [[3, 0, 0], [0, 1, 1]]
    assert cm["extra_output_tokens"] == {"copied": 0, "generated": 1}
    # with explicit origins (e.g. HMM wrote 'prices' with a GEN state)
    cm2 = copy_confusion([pred], [ref], [src], origins=[["COPY", "GEN", "COPY", "GEN", "GEN"]])
    assert cm2["counts"] == [[2, 1, 0], [0, 1, 1]]
    full = evaluate([pred], [ref], [src])
    assert full["n"] == 1 and "copy_confusion" in full and 0 <= full["bleu4"] <= 1


@pytest.mark.parametrize("lam", [0.0, 0.7, 2.0])
def test_sparse_maxplus_equals_dense(model, lam):
    from hmm.hmm_model import _maxplus, _segments
    model.set_params(lam=lam)
    rng = np.random.default_rng(0)
    G = rng.normal(size=(5, model.K)).astype(np.float32)
    G[0, 1] = -np.inf
    dense = (G[:, :, None] + lam * model._Lgg[None]).max(1)
    sparse = _maxplus(G, model._gen_row, model._col_term[model._g_ids], model._gg_sparse)
    assert np.allclose(sparse, dense, atol=1e-4)
    # GEN -> source words of a story
    u = np.array([model.lm.id(w) for w in "fuel prices rise to india 3rd".split()])
    Lgs = (lam * model._from_gen[:, u]).astype(np.float32)
    ii, kk = np.nonzero(model._seen_from_gen[:, u].T)
    got = _maxplus(G, model._gen_row, model._col_term[u], _segments(kk, ii, Lgs[kk, ii]))
    assert np.allclose(got, (G[:, :, None] + Lgs[None]).max(1), atol=1e-4)
    model.set_params(lam=0.7)
