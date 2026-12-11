"""Smoothed headline bigram language model, trained on the train titles (counts only).

    P_uni(w)   = (c(w) + k) / (N + k |V|)                         add-k unigram
    P(w | v)   = (c(v, w) + beta * P_uni(w)) / (c(v) + beta)     bigram, add-beta*P_uni smoothing

The bigram is add-k smoothing with the pseudo-counts spread in proportion to the unigram
(a Dirichlet prior), which avoids flattening the distribution over a ~20k-word vocabulary.
Words seen fewer than `min_count` times in the train titles map to <unk>; source words that
are not in the vocabulary are scored as <unk> when copied.
"""
from collections import Counter, defaultdict

import numpy as np

BOS, EOS, UNK = "<s>", "</s>", "<unk>"


class BigramLM:
    def __init__(self, min_count=2, beta=10.0, k=1.0):
        self.min_count, self.beta, self.k = min_count, beta, k
        self.word2id = {}
        self.uni = None          # unigram counts per id (array)
        self.ctx = None          # context counts c(v) per id, incl. BOS (array)
        self.big = {}            # v_id -> {w_id: count}

    # ---------- training ----------
    def fit(self, titles):
        wc = Counter(w for t in titles for w in t)
        vocab = sorted(w for w, c in wc.items() if c >= self.min_count)
        # ids: 0=<unk>, 1=</s>, 2=<s> (context only), then words
        self.word2id = {UNK: 0, EOS: 1, BOS: 2}
        for w in vocab:
            self.word2id[w] = len(self.word2id)
        V = len(self.word2id)
        uni = np.zeros(V)
        ctx = np.zeros(V)
        big = defaultdict(Counter)
        for t in titles:
            ids = [2] + [self.id(w) for w in t] + [1]
            for v, w in zip(ids, ids[1:]):
                big[v][w] += 1
                ctx[v] += 1
                uni[w] += 1
        self.uni, self.ctx = uni, ctx
        self.big = {v: dict(c) for v, c in big.items()}
        return self

    def id(self, word):
        return self.word2id.get(word, 0)

    # ---------- probabilities ----------
    def unigram_probs(self):
        """add-k unigram over all ids except <s> (which is never predicted)."""
        p = self.uni + self.k
        p[2] = 0.0
        return p / p.sum()

    def prepare(self):
        """Cache the smoothed unigram; call after fit/load or after changing beta / k."""
        self._puni = self.unigram_probs()
        self._log_denom = np.log(self.ctx + self.beta)
        return self

    def logprob(self, prev, word):
        """log P(word | prev) for two words (strings; BOS / EOS allowed)."""
        v, w = self.id(prev), self.id(word)
        c = self.big.get(v, {}).get(w, 0)
        return float(np.log(c + self.beta * self._puni[w]) - self._log_denom[v])

    def log_matrix(self, prev_ids, next_ids):
        """Dense block of log P(next | prev) for id arrays (rows = prev, cols = next)."""
        prev_ids = np.asarray(prev_ids, dtype=np.int64)
        next_ids = np.asarray(next_ids, dtype=np.int64)
        counts = np.zeros((len(prev_ids), len(next_ids)))
        for r, v in enumerate(prev_ids):
            succ = self.big.get(int(v))
            if succ:
                counts[r] = [succ.get(int(w), 0) for w in next_ids]
        num = counts + self.beta * self._puni[next_ids][None, :]
        with np.errstate(divide="ignore"):                 # <s> column: P = 0
            return np.log(num) - self._log_denom[prev_ids][:, None]

    def log_matrix_into(self, next_ids):
        """log P(next | v) for EVERY vocabulary id v (rows) and the given next ids (cols)."""
        next_ids = np.asarray(next_ids, dtype=np.int64)
        col = {int(w): j for j, w in enumerate(next_ids)}
        counts = np.zeros((len(self.word2id), len(next_ids)))
        for v, succ in self.big.items():
            for w, c in succ.items():
                j = col.get(w)
                if j is not None:
                    counts[v, j] = c
        num = counts + self.beta * self._puni[next_ids][None, :]
        with np.errstate(divide="ignore"):                 # <s> column: P = 0
            return np.log(num) - self._log_denom[:, None]

    def log_matrix_from(self, prev_ids):
        """log P(w | prev) for the given prev ids (rows) and EVERY vocabulary id w (cols)."""
        prev_ids = np.asarray(prev_ids, dtype=np.int64)
        counts = np.zeros((len(prev_ids), len(self.word2id)))
        for r, v in enumerate(prev_ids):
            succ = self.big.get(int(v))
            if succ:
                ws = np.fromiter(succ.keys(), dtype=np.int64)
                counts[r, ws] = np.fromiter(succ.values(), dtype=np.float64)
        num = counts + self.beta * self._puni[None, :]
        with np.errstate(divide="ignore"):                 # <s> column: P = 0
            return np.log(num) - self._log_denom[prev_ids][:, None]

    # ---------- persistence ----------
    def state(self):
        return {"min_count": self.min_count, "beta": self.beta, "k": self.k,
                "word2id": self.word2id, "uni": self.uni, "ctx": self.ctx, "big": self.big}

    @classmethod
    def from_state(cls, st):
        lm = cls(st["min_count"], st["beta"], st["k"])
        lm.word2id, lm.uni, lm.ctx, lm.big = st["word2id"], st["uni"], st["ctx"], st["big"]
        return lm
