"""Deterministic alignment of headline tokens to the source story (supervision for the HMM).

Each headline token gets one label:
  COPY  - the word occurs in the source; aligned to the nearest occurrence after the
          previously aligned COPY position, else to its first occurrence.
  GEN   - the word is not in the source but is one of the K GEN words.
  OOS   - neither (out of the HMM's reach); skipped for the structural counts.
"""
from bisect import bisect_right
from collections import Counter, defaultdict

COPY, GEN, OOS = "COPY", "GEN", "OOS"


def source_index(src):
    """word -> sorted list of 0-based positions in the source."""
    index = defaultdict(list)
    for i, w in enumerate(src):
        index[w].append(i)
    return index


def align(src, title, gen_set, index=None):
    """Return [(label, value)] per title token: (COPY, position) | (GEN, word) | (OOS, word)."""
    index = index if index is not None else source_index(src)
    out, prev = [], -1
    for w in title:
        occ = index.get(w)
        if occ:
            k = bisect_right(occ, prev)
            pos = occ[k] if k < len(occ) else occ[0]
            out.append((COPY, pos))
            prev = pos
        elif w in gen_set:
            out.append((GEN, w))
        else:
            out.append((OOS, w))
    return out


def not_in_source_counts(pairs):
    """Counter of headline tokens that do not occur in their own source."""
    counts = Counter()
    for src, title in pairs:
        s = set(src)
        counts.update(w for w in title if w not in s)
    return counts


def choose_gen_words(pairs, k):
    """The k most frequent headline words that are not in the source (ties broken alphabetically)."""
    counts = not_in_source_counts(pairs)
    ranked = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
    words = [w for w, _ in ranked[:k]]
    total = sum(counts.values())
    coverage = sum(c for _, c in ranked[:k]) / total if total else 0.0
    return words, coverage


def alignment_stats(pairs, gen_set):
    """Token- and headline-level shares of COPY / GEN / OOS."""
    tok = Counter()
    full_copy = reachable = 0
    for src, title in pairs:
        labels = [lab for lab, _ in align(src, title, gen_set)]
        tok.update(labels)
        full_copy += all(lab == COPY for lab in labels)
        reachable += all(lab != OOS for lab in labels)
    n_tok, n = sum(tok.values()), len(pairs)
    return {
        "headlines": n,
        "headline_tokens": n_tok,
        "copy_tokens": tok[COPY],
        "gen_tokens": tok[GEN],
        "oos_tokens": tok[OOS],
        "pct_copyable": 100 * tok[COPY] / n_tok,
        "pct_gen": 100 * tok[GEN] / n_tok,
        "pct_oos": 100 * tok[OOS] / n_tok,
        "pct_reachable_tokens": 100 * (tok[COPY] + tok[GEN]) / n_tok,
        "pct_headlines_fully_copyable": 100 * full_copy / n,
        "pct_headlines_fully_reachable": 100 * reachable / n,
    }
