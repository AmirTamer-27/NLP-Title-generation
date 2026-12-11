"""Extractive HMM headline generator (HMM Hedge style; Zajic, Dorr & Schwartz 2002).

Hidden states for headline position j:
  COPY_i  - copy story token s_i (emits exactly s_i)
  GEN_w   - write GEN word w (one of K frequent headline words often absent from the story)
plus START and END. Emissions are deterministic, so the model is first-order in the states.
To score jumps after a GEN state, the decoder keeps the last copied position p in the
state: GEN states are (p, w), p = 0 meaning "nothing copied yet".

Score of a headline h_1..h_m with states z_1..z_m:
  sum_j [ log P_struct(z_j | z_{j-1}) + lam * log P_LM(h_j | h_{j-1}) ]
  + log P_type(END | z_m) + lam * log P_LM(</s> | h_m) + log P_len(m)
with
  P_struct(COPY_i | prev) = P_type(COPY | type(prev)) * P_pos(i | last copied position)
  P_struct(GEN_w  | prev) = P_type(GEN  | type(prev)) * P_gen(w)
  P_pos(i | none) = first-position distribution (bucketed), P_pos(i | p) = jump distribution
  over d = i - p (bucketed, d = 0 forbidden); inside a bucket the mass is spread evenly over
  the positions the story actually has, and each row is renormalised.
"""
import pickle
import warnings

import numpy as np

from .alignment import COPY, GEN, OOS, align, choose_gen_words
from .lm import BOS, EOS, BigramLM

TYPE_FROM = ("START", "COPY", "GEN")
TYPE_TO = ("COPY", "GEN", "END")
JUMP_BUCKETS = ("back", "1", "2", "3-5", "6-10", "11-20", ">20")
FIRST_BUCKETS = ("1", "2", "3", "4-5", "6-10", "11-20", "21-40", ">40")


def jump_bucket(d):
    """Bucket id of a jump d = i_new - i_prev (array or int); d = 0 -> -1 (forbidden)."""
    d = np.asarray(d)
    return np.select(
        [d < 0, d == 0, d == 1, d == 2, d <= 5, d <= 10, d <= 20],
        [0, -1, 1, 2, 3, 4, 5], default=6)


def first_bucket(pos1):
    """Bucket id of the first copied position (1-based)."""
    p = np.asarray(pos1)
    return np.select([p <= 1, p == 2, p == 3, p <= 5, p <= 10, p <= 20, p <= 40],
                     [0, 1, 2, 3, 4, 5, 6], default=7)


def bucket_log_matrix(bucket_ids, log_pb):
    """Row-normalised log probabilities from per-bucket probabilities.

    bucket_ids: (rows, n) bucket of every target, -1 = forbidden. Within a row, each target
    gets P(bucket) / #targets-in-that-bucket, renormalised over the buckets present.
    """
    bucket_ids = np.atleast_2d(bucket_ids)
    pb = np.exp(log_pb)
    B = len(log_pb)
    cnt = np.stack([(bucket_ids == b).sum(1) for b in range(B)], axis=1)   # (rows, B)
    z = (pb[None, :] * (cnt > 0)).sum(1)                                     # (rows,)
    out = np.full(bucket_ids.shape, -np.inf)
    r, c = np.nonzero(bucket_ids >= 0)
    b = bucket_ids[r, c]
    out[r, c] = log_pb[b] - np.log(cnt[r, b]) - np.log(z[r])
    return out


def _log_normalise(counts, k, axis=-1):
    c = np.asarray(counts, dtype=np.float64) + k
    with np.errstate(divide="ignore"):
        return np.log(c / c.sum(axis=axis, keepdims=True))


class HMMHeadline:
    def __init__(self, n_gen=200, lam=0.5, add_k=1.0, lm_beta=10.0, lm_min_count=2,
                 max_len=14, len_quantiles=(0.025, 0.975)):
        self.n_gen, self.lam, self.add_k = n_gen, lam, add_k
        self.lm_beta, self.lm_min_count = lm_beta, lm_min_count
        self.max_len, self.len_quantiles = max_len, len_quantiles
        self.lm = None
        self._prepared = False

    # ------------------------------------------------------------------ training
    def fit(self, pairs, lm=None):
        """Supervised MLE from deterministic alignments: one counting pass over `pairs`.

        `lm` lets callers reuse an already fitted BigramLM (it does not depend on K).
        """
        titles = [t for _, t in pairs]
        self.lm = lm if lm is not None else BigramLM(self.lm_min_count, self.lm_beta).fit(titles)
        self.gen_words, self.gen_coverage = choose_gen_words(pairs, self.n_gen)
        gen_index = {w: i for i, w in enumerate(self.gen_words)}
        self.K = len(self.gen_words)

        type_c = np.zeros((3, 3))
        first_c = np.zeros(len(FIRST_BUCKETS))
        jump_c = np.zeros(len(JUMP_BUCKETS))
        gen_c = np.zeros(self.K)
        len_c = np.zeros(self.max_len + 1)
        for src, title in pairs:
            len_c[min(len(title), self.max_len)] += 1
            prev_type, last = 0, None
            for lab, v in align(src, title, gen_index):
                if lab == OOS:
                    continue  # unreachable for the HMM: skipped for the structural counts
                if lab == COPY:
                    type_c[prev_type, 0] += 1
                    if last is None:
                        first_c[first_bucket(v + 1)] += 1
                    elif v != last:
                        jump_c[jump_bucket(v - last)] += 1
                    last, prev_type = v, 1
                else:
                    type_c[prev_type, 1] += 1
                    gen_c[gen_index[v]] += 1
                    prev_type = 2
            if prev_type != 0:
                type_c[prev_type, 2] += 1
        self.counts = {"type": type_c, "first": first_c, "jump": jump_c,
                       "gen": gen_c, "length": len_c}

        cdf = np.cumsum(len_c) / len_c.sum()
        lo = int(np.searchsorted(cdf, self.len_quantiles[0]))
        hi = int(np.searchsorted(cdf, self.len_quantiles[1]))
        self.len_range = (max(1, lo), min(self.max_len, max(hi, lo, 1)))
        self._prepared = False
        return self.prepare()

    # ------------------------------------------------------------------ parameters
    def set_params(self, lam=None, lm_beta=None, add_k=None):
        if lam is not None:
            self.lam = lam
        if lm_beta is not None:
            self.lm_beta = lm_beta
        if add_k is not None:
            self.add_k = add_k
        self._prepared = False
        return self.prepare()

    def prepare(self):
        """Turn counts into (smoothed) log-probability tables used by decoding."""
        k, c = self.add_k, self.counts
        type_p = c["type"] + k
        type_p[0, 2] = 0.0                                   # START -> END is not allowed
        with np.errstate(divide="ignore"):
            self.log_type = np.log(type_p / type_p.sum(1, keepdims=True))
        self.log_first_b = _log_normalise(c["first"], k)
        self.log_jump_b = _log_normalise(c["jump"], k)
        self.log_gen = _log_normalise(c["gen"], k)
        ln = c["length"].copy()
        ln[1:] += k
        with np.errstate(divide="ignore"):
            self.log_len = np.log(ln / ln.sum())             # index m = length; log_len[0] = -inf
        self.log_len[0] = -np.inf

        lm = self.lm
        lm.beta = self.lm_beta
        lm.prepare()
        g = np.array([lm.id(w) for w in self.gen_words])
        bos, eos = lm.id(BOS), lm.id(EOS)
        f32 = np.float32
        self._g_ids = g
        self._Lgg = lm.log_matrix(g, g).astype(f32)                   # GEN -> GEN
        self._Lbg = lm.log_matrix([bos], g)[0].astype(f32)            # <s> -> GEN
        self._Leg = lm.log_matrix(g, [eos])[:, 0].astype(f32)         # GEN -> </s>
        self._into_gen = lm.log_matrix_into(g).astype(f32)            # any word -> GEN  (V, K)
        self._from_gen = lm.log_matrix_from(g).astype(f32)            # GEN -> any word  (K, V)
        self._from_bos = lm.log_matrix_from([bos])[0].astype(f32)     # <s> -> any word  (V,)
        self._into_eos = lm.log_matrix_into([eos])[:, 0].astype(f32)  # any word -> </s>  (V,)
        self._pos_cache = {}
        self._prepared = True
        return self

    def position_logprobs(self, n):
        """(first (n,), jump (n, n)) log P over copy positions for a story of n tokens."""
        if n not in self._pos_cache:
            first = bucket_log_matrix(first_bucket(np.arange(1, n + 1))[None, :],
                                      self.log_first_b)[0]
            d = np.arange(n)[None, :] - np.arange(n)[:, None]       # d[i, i'] = i' - i
            jump = bucket_log_matrix(jump_bucket(d), self.log_jump_b)
            self._pos_cache[n] = (first, jump)
        return self._pos_cache[n]

    # ------------------------------------------------------------------ decoding
    def viterbi(self, src, len_range=None):
        """Best headline for `src`. Returns (words, path, score); path items are
        (COPY, source position) or (GEN, index into gen_words)."""
        n, K, lam = len(src), self.K, np.float32(self.lam)
        lo, hi = len_range or self.len_range
        hi = min(hi, self.max_len)
        u = np.array([self.lm.id(w) for w in src])
        f32 = np.float32
        first, jump = self.position_logprobs(n)
        lt = self.log_type.astype(f32)
        tSC, tSG = lt[0, 0], lt[0, 1]
        tCC, tCG, tCE = lt[1]
        tGC, tGG, tGE = lt[2]
        gen = self.log_gen.astype(f32)

        # transition blocks (structure + lam * LM), all float32
        CC = (tCC + jump + lam * self.lm.log_matrix(u, u)).astype(f32)              # (n, n)
        GCjump = (tGC + np.vstack([first[None, :], jump])).astype(f32)              # (n+1, n)
        Lgs = (lam * self._from_gen[:, u]).astype(f32)                              # (K, n)
        CG = (tCG + lam * self._into_gen[u] + gen[None, :]).astype(f32)             # (n, K)
        GG = (tGG + lam * self._Lgg + gen[None, :]).astype(f32)                     # (K, K)
        endC = (tCE + lam * self._into_eos[u]).astype(f32)                          # (n,)
        endG = (tGE + lam * self._Leg).astype(f32)                                  # (K,)

        C = (tSC + first + lam * self._from_bos[u]).astype(f32)                     # step 1
        G = np.full((n + 1, K), -np.inf, dtype=f32)
        G[0] = tSG + gen + lam * self._Lbg
        ar_n, rows = np.arange(n), np.arange(n + 1)[:, None]
        bpC, bpG = [], []
        best = (-np.inf, None, None)                                    # score, length, state
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)             # -inf arithmetic
            for m in range(1, hi + 1):
                if m >= lo:
                    eC, eG = C + endC, G + endG[None, :]
                    iC, iG = int(eC.argmax()), int(eG.argmax())
                    s, state = (eC[iC], iC) if eC[iC] >= eG.flat[iG] else (eG.flat[iG], n + iG)
                    s = float(s) + self.log_len[m]
                    if s > best[0]:
                        best = (s, m, state)
                if m == hi:
                    break
                # into COPY_i': from COPY_i ...
                a = C[:, None] + CC
                ia = a.argmax(0)
                va = a[ia, ar_n]
                # ... or from GEN (p, k)
                A = G[:, :, None] + Lgs[None, :, :]                     # (n+1, K, n)
                ik = A.argmax(1)                                        # (n+1, n)
                b = np.take_along_axis(A, ik[:, None, :], 1)[:, 0, :] + GCjump
                ip = b.argmax(0)
                vb = b[ip, ar_n]
                newC = np.maximum(va, vb)
                pC = np.where(va >= vb, ia, n + ip * K + ik[ip, ar_n])
                # into GEN (p, k'): from GEN (p, k) ...
                D = G[:, :, None] + GG[None, :, :]                      # (n+1, K, K)
                idd = D.argmax(1)
                newG = np.take_along_axis(D, idd[:, None, :], 1)[:, 0, :]
                pG = n + rows * K + idd
                # ... or from COPY_{p-1}
                c = C[:, None] + CG                                     # (n, K)
                better = c > newG[1:]
                newG[1:] = np.where(better, c, newG[1:])
                pG[1:] = np.where(better, ar_n[:, None], pG[1:])
                bpC.append(pC)
                bpG.append(pG.ravel())
                C, G = newC, newG

        score, m, state = best
        if m is None:
            return [], [], -np.inf
        path = []
        for step in range(m, 0, -1):
            if state < n:
                path.append((COPY, state))
            else:
                path.append((GEN, (state - n) % K))
            if step > 1:
                state = int(bpC[step - 2][state] if state < n else bpG[step - 2][state - n])
        path.reverse()
        return self.path_words(src, path), path, score

    def decode(self, src):
        return self.viterbi(src)[0]

    def path_words(self, src, path):
        return [src[v] if lab == COPY else self.gen_words[v] for lab, v in path]

    def path_score(self, src, path):
        """Score of one explicit state path, computed step by step (reference for tests)."""
        n = len(src)
        first, jump = self.position_logprobs(n)
        score, prev_type, prev_word, last = 0.0, 0, BOS, None
        for lab, v in path:
            if lab == COPY:
                w = src[v]
                score += self.log_type[prev_type, 0]
                score += first[v] if last is None else jump[last, v]
                last, prev_type = v, 1
            else:
                w = self.gen_words[v]
                score += self.log_type[prev_type, 1] + self.log_gen[v]
                prev_type = 2
            score += self.lam * self.lm.logprob(prev_word, w)
            prev_word = w
        score += self.log_type[prev_type, 2] + self.lam * self.lm.logprob(prev_word, EOS)
        return score + self.log_len[len(path)]

    # ------------------------------------------------------------------ persistence
    def state(self):
        keys = ("n_gen", "lam", "add_k", "lm_beta", "lm_min_count", "max_len", "len_quantiles",
                "gen_words", "gen_coverage", "K", "counts", "len_range")
        st = {k: getattr(self, k) for k in keys}
        st["lm"] = self.lm.state()
        return st

    @classmethod
    def from_state(cls, st):
        m = cls(st["n_gen"], st["lam"], st["add_k"], st["lm_beta"], st["lm_min_count"],
                st["max_len"], st["len_quantiles"])
        for k in ("gen_words", "gen_coverage", "K", "counts", "len_range"):
            setattr(m, k, st[k])
        m.lm = BigramLM.from_state(st["lm"])
        return m.prepare()

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.state(), f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            return cls.from_state(pickle.load(f))


# ---------------------------------------------------------------------- parallel decoding
_WORKER_MODEL = None


def _init_worker(state):
    global _WORKER_MODEL
    _WORKER_MODEL = HMMHeadline.from_state(state)


def _decode_one(src):
    words, path, _ = _WORKER_MODEL.viterbi(src)
    return words, path


def decode_many(model, sources, workers=1, chunksize=32):
    """Decode many stories; returns [(words, path)]. workers > 1 uses multiprocessing."""
    if workers <= 1 or len(sources) < 2 * chunksize:
        return [model.viterbi(s)[:2] for s in sources]
    from multiprocessing import Pool
    with Pool(workers, initializer=_init_worker, initargs=(model.state(),)) as pool:
        return pool.map(_decode_one, sources, chunksize=chunksize)
