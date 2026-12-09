"""Step 3: word-level tokenization (Penn Treebank style, close to GloVe's tokenization).

Uses NLTK's NLTKWordTokenizer (the rule-based engine behind word_tokenize) directly so
no punkt download is needed. Because that tokenizer only splits a period at the very end
of the string, sentence-final periods inside the text are split by `_split_period` first.
"""
import re

from nltk.tokenize import NLTKWordTokenizer

_tokenizer = NLTKWordTokenizer()
_PERIOD = re.compile(r"(\S+?)\.(?=\s|$)")


def _split_period(m: re.Match) -> str:
    word = m.group(1)
    # keep abbreviations like "u.s." and single initials like "a." untouched
    if "." in word or (len(word) == 1 and word.isalpha()):
        return m.group(0)
    return word + " ."


def tokenize(text: str):
    """'quake hits japan, kills 10.' -> ['quake','hits','japan',',','kills','10','.']"""
    text = _PERIOD.sub(_split_period, text)
    tokens = _tokenizer.tokenize(text)
    # Treebank turns " into `` and ''; map back to a plain double quote
    return ['"' if t in ("``", "''") else t for t in tokens]


def tokenize_pairs(pairs):
    """[(text, title)] -> [(text_tokens, title_tokens)], dropping pairs that tokenize to nothing."""
    out = []
    for text, title in pairs:
        text_tokens, title_tokens = tokenize(text), tokenize(title)
        if text_tokens and title_tokens:
            out.append((text_tokens, title_tokens))
    return out
