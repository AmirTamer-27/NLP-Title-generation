"""Step 1: load the CSV and clean (text, title) pairs."""
import csv
import re
import unicodedata

_QUOTES = {
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"',
}
_DASHES = {c: "-" for c in "‐‑‒–—―−"}
_TRANSLATE = str.maketrans({**_QUOTES, **_DASHES})

# Everything outside this set is "noise" and becomes a space. Meaningful symbols
# (% - & ' $ etc.) are kept; they are split into their own tokens later.
_NOISE = re.compile(r"[^a-z0-9\s.,!?:;'\"%&()\-/$+@#]")
_WHITESPACE = re.compile(r"\s+")


def normalize_text(s) -> str:
    """Unicode + whitespace normalization, lowercasing, noise removal."""
    if s is None:
        return ""
    s = unicodedata.normalize("NFKC", str(s))  # nbsp -> space, full-width -> ascii, ...
    s = s.translate(_TRANSLATE)  # curly quotes / fancy dashes -> plain
    s = s.lower()
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")  # strip accents
    # drop control / zero-width characters (but keep real whitespace)
    s = "".join(ch for ch in s if ch.isspace() or unicodedata.category(ch)[0] != "C")
    s = _NOISE.sub(" ", s)
    return _WHITESPACE.sub(" ", s).strip()


def read_pairs(path, text_col: str, title_col: str):
    """Read raw (text, title) pairs from the CSV, trying common encodings."""
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            with open(path, newline="", encoding=encoding) as f:
                reader = csv.DictReader(f)
                fields = reader.fieldnames or []
                missing = [c for c in (text_col, title_col) if c not in fields]
                if missing:
                    raise ValueError(f"Columns {missing} not in CSV header {fields}")
                return [(row[text_col], row[title_col]) for row in reader]
        except UnicodeDecodeError:
            continue
    raise RuntimeError(f"Could not decode {path}")


def clean_pairs(raw_pairs):
    """Normalize, drop empty rows, drop duplicate pairs and duplicate texts.

    Returns (pairs, report). Order of first occurrences is preserved.
    """
    report = {"rows_raw": len(raw_pairs)}

    normalized = []
    for text, title in raw_pairs:
        t, h = normalize_text(text), normalize_text(title)
        if t and h:
            normalized.append((t, h))
    report["dropped_empty"] = len(raw_pairs) - len(normalized)

    seen_pairs, unique_pairs = set(), []
    for pair in normalized:
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            unique_pairs.append(pair)
    report["dropped_duplicate_pairs"] = len(normalized) - len(unique_pairs)

    seen_texts, pairs = set(), []
    for text, title in unique_pairs:
        if text not in seen_texts:  # same text, different title -> keep first
            seen_texts.add(text)
            pairs.append((text, title))
    report["dropped_duplicate_texts"] = len(unique_pairs) - len(pairs)
    report["rows_clean"] = len(pairs)
    return pairs, report
