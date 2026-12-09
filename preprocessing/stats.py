"""Steps 4 and 10: length analysis, <unk> rates, min-frequency sweep, histograms."""
import numpy as np

from config import SPECIAL_TOKENS


def choose_max_len(lengths, percentile: float) -> int:
    """Max length = the given percentile (rounded up) of the observed lengths."""
    return int(np.ceil(np.percentile(lengths, percentile)))


def length_summary(lengths, max_len: int) -> dict:
    arr = np.asarray(lengths)
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": int(arr.max()),
        "chosen_max_len": int(max_len),
        "pct_truncated": float((arr > max_len).mean() * 100),
    }


def unk_rate(vocab, token_lists) -> float:
    """Fraction of tokens that are not in the vocabulary (i.e. would become <unk>)."""
    total = unk = 0
    for tokens in token_lists:
        total += len(tokens)
        unk += sum(1 for t in tokens if t not in vocab.word2id)
    return unk / total if total else 0.0


def min_freq_sweep(counter, val_title_tokens, min_freqs) -> list:
    """For each candidate MIN_FREQ: vocabulary size and <unk> rate in validation titles."""
    rows = []
    title_tokens = [t for tokens in val_title_tokens for t in tokens]
    for mf in min_freqs:
        size = len(SPECIAL_TOKENS) + sum(
            1 for w, c in counter.items() if c >= mf and w not in SPECIAL_TOKENS
        )
        unk = sum(1 for t in title_tokens if counter.get(t, 0) < mf)
        rows.append(
            {
                "min_freq": mf,
                "vocab_size": size,
                "val_title_unk_rate": unk / len(title_tokens) if title_tokens else 0.0,
            }
        )
    return rows


def plot_length_histograms(text_lengths, title_lengths, max_text_len, max_title_len, path) -> bool:
    """Save text/title length histograms; returns False if matplotlib is unavailable."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, lengths, max_len, name in (
        (axes[0], text_lengths, max_text_len, "Text"),
        (axes[1], title_lengths, max_title_len, "Title"),
    ):
        ax.hist(lengths, bins=40, color="#4C72B0")
        ax.axvline(max_len, color="#C44E52", linestyle="--", label=f"max_len = {max_len}")
        ax.set_title(f"{name} length (tokens, train)")
        ax.set_xlabel("tokens")
        ax.set_ylabel("examples")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True
