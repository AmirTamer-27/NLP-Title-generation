"""Extractive HMM headline generator (HMM Hedge style; Zajic, Dorr & Schwartz 2002).

Hidden states for headline position j:
  COPY_i  - copy story token s_i (emits exactly s_i)
  GEN_w   - write GEN word w (one of K frequent headline words often absent from the story)
plus START and END. Emissions are deterministic, so the model is first-order in the states.
To score jumps after a GEN state, the decoder keeps the last copied position p in the
state: GEN states are (p, w), p = 0 meaning "nothing copied yet".

Score of a headline h_1..h_m with states z_1..z_m:
  sum_j [ log P_struct(z_j | z_{j-1}) + lam * log P_LM(h_j | h_{j-1}) ]
  + log P_type(END | z_m) + lam * log P_LM(</s> | h_m) + log P_len(m) + omega * m
with
  P_struct(COPY_i | prev) = P_type(COPY | type(prev)) * P_pos(i | last copied position)
  P_struct(GEN_w  | prev) = P_type(GEN  | type(prev)) * P_gen(w)
  P_pos(i | none) = first-position distribution (bucketed), P_pos(i | p) = jump distribution
  over d = i - p (bucketed, d = 0 forbidden); inside a bucket the mass is spread evenly over
  the positions the story actually has, and each row is renormalised.
omega is a per-word bonus (the usual word-insertion penalty of log-linear decoders): every
extra word costs log-probability, so without it the decoder always picks the shortest length.
It is constant within a length, so it only affects which length wins.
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


def _jump_bucket1(d):
    """Scalar version of jump_bucket (used in the counting loop)."""
    if d < 0:
        return 0
    if d <= 2:
        return d
    return 3 if d <= 5 else 4 if d <= 10 else 5 if d <= 20 else 6


def _first_bucket1(p):
    """Scalar version of first_bucket."""
    if p <= 3:
        return p - 1
    return 3 if p <= 5 else 4 if p <= 10 else 5 if p <= 20 else 6 if p <= 40 else 7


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


def _segments(rows, cols, vals):
    """Seen (row, col, value) pairs sorted by col, as segments for np.maximum.reduceat."""
    order = np.argsort(cols, kind="stable")
    rows, cols, vals = rows[order], cols[order], vals[order]
    if len(cols) == 0:
        return rows, vals, cols, cols
    starts = np.flatnonzero(np.r_[True, cols[1:] != cols[:-1]])
    return rows, vals, cols[starts], starts


def _maxplus(G, row_term, col_term, sparse, GT=None):
    """Exact out[p, c] = max_k G[p, k] + T[k, c] where T = row_term[k] + col_term[c] for
    unseen pairs and T = vals for the seen pairs in `sparse` (always >= the unseen value).
    `sparse` = None means there are no seen pairs to add (e.g. lam = 0: T is separable)."""
    out = (G + row_term[None, :]).max(1)[:, None] + col_term[None, :]
    if sparse is not None and len(sparse[0]):
        rows, vals, seg_cols, starts = sparse
        GT = np.ascontiguousarray(G.T) if GT is None else GT
        X = np.take(GT, rows, axis=0)                     # row gather: cache-friendly
        X += vals[:, None]
        seen = np.maximum.reduceat(X, starts, axis=0)     # (n_seen_cols, rows of G)
        out[:, seg_cols] = np.maximum(out[:, seg_cols], seen.T)
    return out


class HMMHeadline:
    def __init__(self, n_gen=200, lam=0.5, add_k=1.0, lm_beta=10.0, lm_min_count=2,
                 max_len=14, len_quantiles=(0.025, 0.975), omega=0.0):
        self.n_gen, self.lam, self.add_k, self.omega = n_gen, lam, add_k, omega
        self.omega_no_lm = None        # word bonus tuned for the lam = 0 ablation (set by train_hmm)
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
                        first_c[_first_bucket1(v + 1)] += 1
                    elif v != last:
                        jump_c[_jump_bucket1(v - last)] += 1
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
    def set_params(self, lam=None, lm_beta=None, add_k=None, omega=None):
        if omega is not None:
            self.omega = omega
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
        # Sparse helpers for exact max-plus products (see _maxplus). For a bigram never seen
        # in training, log P(w | v) = log(beta * P_uni(w)) - log(c(v) + beta): a row term plus a
        # column term. Seen bigrams always score higher, so only they need explicit treatment.
        lam = self.lam
        self._gen_row = (-lam * lm._log_denom[g]).astype(f32)                   # (K,)
        with np.errstate(divide="ignore", invalid="ignore"):
            col = lam * np.log(self.lm_beta * lm._puni)
        col[lm._puni == 0] = -np.inf                                            # <s> is never predicted
        self._col_term = col.astype(f32)                                        # (V,) by word id
        gpos = {int(w): j for j, w in enumerate(g)}
        seen_gg = []                                                            # (k', k) pairs
        self._seen_from_gen = np.zeros((self.K, len(lm.word2id)), dtype=bool)
        for k, v in enumerate(g):
            for w in lm.big.get(int(v), {}):
                self._seen_from_gen[k, w] = True
                if w in gpos:
                    seen_gg.append((gpos[w], k))
        seen_gg.sort()
        cols = np.array([c for c, _ in seen_gg], dtype=np.int64)
        rows = np.array([r for _, r in seen_gg], dtype=np.int64)
        self._gg_sparse = _segments(rows, cols, (lam * self._Lgg[rows, cols]).astype(f32))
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
    def viterbi(self, src, len_range=None, all_lengths=False):
        """Best headline for `src` (exact Viterbi). Returns (words, path, score); path items
        are (COPY, source position) or (GEN, index into gen_words).

        One forward pass up to the longest allowed length scores every length m at once:
        best(m) = max over states at step m of [score + log P(END) + lam log P_LM(</s>)] + log P_len(m).
        Only the score tables are stored; backpointers are recomputed along the best path.
        all_lengths=True returns [(m, score without the omega term, words, path)] for every
        allowed length instead, so omega can be tuned without decoding again.
        """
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
        GGadd = (tGG + gen).astype(f32)                                             # (K,)
        endC = (tCE + lam * self._into_eos[u]).astype(f32)                          # (n,)
        endG = (tGE + lam * self._Leg).astype(f32)                                  # (K,)
        # seen (GEN k -> source i') bigram pairs of this story, grouped by i'
        if self.lam != 0:
            ii, kk = np.nonzero(self._seen_from_gen[:, u].T)
            gs_sparse = _segments(kk, ii, Lgs[kk, ii])
        else:
            gs_sparse = None                                  # LM off: nothing to add
        gg_sparse = self._gg_sparse if self.lam != 0 else None
        gs_col = self._col_term[u]

        C = (tSC + first + lam * self._from_bos[u]).astype(f32)                     # step 1
        G = np.full((n + 1, K), -np.inf, dtype=f32)
        G[0] = tSG + gen + lam * self._Lbg
        Cs, Gs = [C], [G]
        ends = {}                                                       # m -> (score, state)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)             # -inf arithmetic
            for m in range(1, hi + 1):
                if m >= lo:
                    eC, eG = C + endC, G + endG[None, :]
                    iC, iG = int(eC.argmax()), int(eG.argmax())
                    s, state = (eC[iC], iC) if eC[iC] >= eG.flat[iG] else (eG.flat[iG], n + iG)
                    s = float(s) + self.log_len[m]
                    if np.isfinite(s):
                        ends[m] = (s, state)
                if m == hi:
                    break
                # into COPY_i': from COPY_i, or from GEN (p, k) with the jump measured from p
                va = (C[:, None] + CC).max(0)
                GT = np.ascontiguousarray(G.T)
                A = _maxplus(G, self._gen_row, gs_col, gs_sparse, GT)              # (n+1, n)
                vb = (A + GCjump).max(0)
                newC = np.maximum(va, vb)
                # into GEN (p, k'): from GEN (p, k), or from COPY_{p-1}
                newG = _maxplus(G, self._gen_row, self._col_term[self._g_ids], gg_sparse, GT)
                newG += GGadd[None, :]
                newG[1:] = np.maximum(newG[1:], C[:, None] + CG)
                C, G = newC, newG
                Cs.append(C)
                Gs.append(G)

        def backtrack(m, state):
            path = []
            for step in range(m, 0, -1):
                if state < n:
                    path.append((COPY, state))
                else:
                    path.append((GEN, (state - n) % K))
                if step == 1:
                    break
                Cp, Gp = Cs[step - 2], Gs[step - 2]
                if state < n:                                         # predecessor of COPY_i'
                    i = state
                    fc = Cp + CC[:, i]
                    fg = Gp + Lgs[:, i][None, :] + GCjump[:, i][:, None]
                    jc, jg = int(fc.argmax()), int(fg.argmax())
                    state = jc if fc[jc] >= fg.flat[jg] else n + jg
                else:                                                 # predecessor of GEN (p, k')
                    p, k = divmod(state - n, K)
                    fg = Gp[p] + lam * self._Lgg[:, k] + GGadd[k]
                    jg = int(fg.argmax())
                    state = n + p * K + jg
                    if p >= 1 and Cp[p - 1] + CG[p - 1, k] > fg[jg]:
                        state = p - 1
            path.reverse()
            return path

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            if all_lengths:
                out = []
                for m, (s, state) in sorted(ends.items()):
                    path = backtrack(m, state)
                    out.append((m, s, self.path_words(src, path), path))
                return out
            if not ends:
                return [], [], -np.inf
            m = max(ends, key=lambda mm: (ends[mm][0] + self.omega * mm, -mm))
            path = backtrack(m, ends[m][1])
        return self.path_words(src, path), path, ends[m][0] + self.omega * m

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
        return score + self.log_len[len(path)] + self.omega * len(path)

    # ------------------------------------------------------------------ persistence
    def state(self):
        keys = ("n_gen", "lam", "add_k", "lm_beta", "lm_min_count", "max_len", "len_quantiles",
                "omega", "omega_no_lm", "gen_words", "gen_coverage", "K", "counts", "len_range")
        st = {k: getattr(self, k) for k in keys}
        st["lm"] = self.lm.state()
        return st

    @classmethod
    def from_state(cls, st):
        m = cls(st["n_gen"], st["lam"], st["add_k"], st["lm_beta"], st["lm_min_count"],
                st["max_len"], st["len_quantiles"], st.get("omega", 0.0))
        for k in ("gen_words", "gen_coverage", "K", "counts", "len_range"):
            setattr(m, k, st[k])
        m.omega_no_lm = st.get("omega_no_lm")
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


def _decode_all_lengths(src):
    return _WORKER_MODEL.viterbi(src, all_lengths=True)


def decode_many(model, sources, workers=1, chunksize=32, all_lengths=False):
    """Decode many stories; returns [(words, path)], or with all_lengths=True one
    [(m, score without omega, words, path)] list per story. workers > 1 uses multiprocessing."""
    if workers <= 1 or len(sources) < 2 * chunksize:
        if all_lengths:
            return [model.viterbi(s, all_lengths=True) for s in sources]
        return [model.viterbi(s)[:2] for s in sources]
    from multiprocessing import Pool
    fn = _decode_all_lengths if all_lengths else _decode_one
    with Pool(workers, initializer=_init_worker, initargs=(model.state(),)) as pool:
        return pool.map(fn, sources, chunksize=chunksize)


def pick_length(candidates, omega):
    """From one story's all-lengths output, the (words, path) that viterbi() would return."""
    m, s, words, path = max(candidates, key=lambda c: (c[1] + omega * c[0], -c[0]))
    return words, path
