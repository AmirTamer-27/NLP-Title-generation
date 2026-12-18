"""Model-independent metrics for generated titles.

Every function takes token lists (list of predicted token lists, list of reference token
lists), so any model (HMM, LSTM, GRU, RNN, ...) can be scored the same way:

    from evaluation.metrics import evaluate
    scores = evaluate(preds, refs, sources)          # sources optional (copy confusion matrix)

Metrics
  rouge1/2/L      F1 (and P/R) from `rouge-score`, stemming on, averaged over examples.
                  rouge-score re-tokenises the joined string: lowercase, letters/digits only,
                  so punctuation tokens do not count.
  bleu4           corpus BLEU-4 (NLTK), smoothing method1, on the given tokens.
  exact_match     share of predictions identical to the reference (token lists).
  length          mean predicted / reference length and their ratio.
  bow             bag-of-words ("word accuracy"): clipped token overlap, P/R/F1 per example,
                  averaged over examples (macro).
  copy confusion  each reference token is gold COPY (it occurs in the source) or NOT-COPY;
                  in the output it was copied, generated or missed (see copy_confusion).
"""
import json
from collections import Counter

import numpy as np

COPY_ROWS = ("COPY (in source)", "NOT-COPY (not in source)")
COPY_COLS = ("copied", "generated", "missed")


# ---------------------------------------------------------------------- ROUGE / BLEU
def rouge(preds, refs):
    from rouge_score import rouge_scorer
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    tot = {k: np.zeros(3) for k in ("rouge1", "rouge2", "rougeL")}
    for p, r in zip(preds, refs):
        s = scorer.score(" ".join(r), " ".join(p))       # score(target, prediction)
        for k in tot:
            tot[k] += (s[k].precision, s[k].recall, s[k].fmeasure)
    n = max(len(preds), 1)
    out = {}
    for k, v in tot.items():
        p, r, f = v / n
        out[k] = {"precision": p, "recall": r, "f1": f}
    return out


def bleu4(preds, refs):
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
    return corpus_bleu([[r] for r in refs], preds,
                       smoothing_function=SmoothingFunction().method1)


# ---------------------------------------------------------------------- meaning-based
def bertscore(preds, refs, device=None, batch_size=64):
    """BERTScore P / R / F1: matches words by contextual (RoBERTa) vectors instead of exact spelling.
    Rescaled with the package's English baseline, so about 0 = no better than unrelated sentences.
    Downloads the model on first use. Not part of evaluate(), so call it separately."""
    from bert_score import BERTScorer
    scorer = BERTScorer(lang="en", rescale_with_baseline=True, device=device)    # roberta-large
    P, R, F = scorer.score([" ".join(p) for p in preds], [" ".join(r) for r in refs],
                           batch_size=batch_size)
    return {"precision": P.mean().item(), "recall": R.mean().item(), "f1": F.mean().item()}


# ---------------------------------------------------------------------- simple metrics
def exact_match(preds, refs):
    return sum(list(p) == list(r) for p, r in zip(preds, refs)) / max(len(preds), 1)


def length_stats(preds, refs):
    lp = float(np.mean([len(p) for p in preds])) if preds else 0.0
    lr = float(np.mean([len(r) for r in refs])) if refs else 0.0
    return {"pred_mean": lp, "ref_mean": lr, "ratio": lp / lr if lr else 0.0}


def bow_prf(preds, refs):
    """Bag-of-words precision / recall / F1 with clipped counts, macro-averaged."""
    P = R = F = 0.0
    for p, r in zip(preds, refs):
        overlap = sum((Counter(p) & Counter(r)).values())
        prec = overlap / len(p) if p else 0.0
        rec = overlap / len(r) if r else 0.0
        P, R = P + prec, R + rec
        F += 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    n = max(len(preds), 1)
    return {"precision": P / n, "recall": R / n, "f1": F / n}


# ---------------------------------------------------------------------- confusion matrix
def match_tokens(pred, ref):
    """Greedy one-to-one matching of reference tokens to output tokens with the same word.
    Returns, per reference token, the index of its matched output token or None."""
    free = {}
    for j, w in enumerate(pred):
        free.setdefault(w, []).append(j)
    out = []
    for w in ref:
        slots = free.get(w)
        out.append(slots.pop(0) if slots else None)
    return out


def copy_confusion(preds, refs, sources, origins=None):
    """2 x 3 count matrix: rows = gold class of each reference token (COPY_ROWS),
    cols = what the output did with it (COPY_COLS).

    A reference token that appears in the output is "copied" or "generated" according to
    `origins` (per-output-token labels "COPY"/"GEN", e.g. the HMM's state types) when given;
    otherwise by whether the output word occurs in the source (works for any model).
    Also returns the counts of extra output tokens that match no reference token.
    """
    M = np.zeros((2, 3), dtype=np.int64)
    extra = Counter()
    for i, (p, r, s) in enumerate(zip(preds, refs, sources)):
        src = set(s)
        org = origins[i] if origins is not None else ["COPY" if w in src else "GEN" for w in p]
        matched = match_tokens(p, r)
        for w, j in zip(r, matched):
            row = 0 if w in src else 1
            col = 2 if j is None else (0 if org[j] == "COPY" else 1)
            M[row, col] += 1
        used = {j for j in matched if j is not None}
        for j in range(len(p)):
            if j not in used:
                extra["copied" if org[j] == "COPY" else "generated"] += 1
    return {"rows": list(COPY_ROWS), "cols": list(COPY_COLS), "counts": M.tolist(),
            "row_normalised": _row_norm(M).tolist(),
            "extra_output_tokens": {"copied": extra["copied"], "generated": extra["generated"]}}


def _row_norm(M):
    M = np.asarray(M, dtype=np.float64)
    s = M.sum(1, keepdims=True)
    return np.divide(M, s, out=np.zeros_like(M), where=s > 0)


def plot_confusion(counts, rows, cols, path, title=""):
    """Heatmap of a count matrix (colour = row share, text = count and row %)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    counts = np.asarray(counts)
    share = _row_norm(counts)
    fig, ax = plt.subplots(figsize=(1.9 * len(cols) + 2.2, 1.0 * len(rows) + 1.6))
    im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    ax.set_xlabel("output")
    ax.set_ylabel("reference (gold)")
    for i in range(len(rows)):
        for j in range(len(cols)):
            ax.text(j, i, f"{counts[i, j]:,}\n{100 * share[i, j]:.1f}%", ha="center",
                    va="center", color="white" if share[i, j] > 0.55 else "#1b1b1b", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="share of row")
    if title:
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------- all at once
def evaluate(preds, refs, sources=None, origins=None):
    """All metrics in one JSON-serialisable dict."""
    assert len(preds) == len(refs), "preds and refs must have the same length"
    out = {
        "n": len(preds),
        "rouge": rouge(preds, refs),
        "bleu4": bleu4(preds, refs),
        "exact_match": exact_match(preds, refs),
        "length": length_stats(preds, refs),
        "bow": bow_prf(preds, refs),
    }
    if sources is not None:
        out["copy_confusion"] = copy_confusion(preds, refs, sources, origins)
    return out


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=float)
