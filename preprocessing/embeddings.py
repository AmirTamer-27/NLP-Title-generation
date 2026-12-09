"""Step 6: build the (vocab_size x dim) embedding matrix, initialised from GloVe."""
import numpy as np

from config import PAD_ID, SPECIAL_TOKENS

N_SPECIAL = len(SPECIAL_TOKENS)


def build_embedding_matrix(vocab, glove_path, dim: int, seed: int = 42, use_glove: bool = True):
    """Row `i` of the matrix is the starting vector of the word with id `i`.

    - words found in GloVe -> their GloVe vector
    - words missing from GloVe, and <unk>/<start>/<end> -> small random vectors
      (std matched to the GloVe vectors that were found, or 0.1 if none)
    - <pad> -> zeros

    Returns (matrix float32, found bool array aligned with vocab ids).
    """
    matrix = np.zeros((len(vocab), dim), dtype=np.float32)
    found = np.zeros(len(vocab), dtype=bool)

    if use_glove:
        with open(glove_path, encoding="utf-8", errors="ignore") as f:
            for line in f:
                word, _, rest = line.partition(" ")
                idx = vocab.word2id.get(word)
                if idx is None or idx < N_SPECIAL or found[idx]:
                    continue
                values = rest.split()
                if len(values) != dim:  # header line or malformed row
                    continue
                try:
                    matrix[idx] = np.asarray(values, dtype=np.float32)
                except ValueError:
                    continue
                found[idx] = True

    std = float(matrix[found].std()) if found.any() else 0.1
    if std < 1e-6:  # degenerate (e.g. constant) vectors -> fall back to a sane scale
        std = 0.1
    missing = ~found
    missing[PAD_ID] = False
    rng = np.random.default_rng(seed)
    matrix[missing] = rng.normal(0.0, std, size=(int(missing.sum()), dim)).astype(np.float32)
    matrix[PAD_ID] = 0.0
    return matrix, found


def embedding_coverage(vocab, found, counter) -> dict:
    """Vocab coverage: % of vocabulary words that have a GloVe vector.
    Token coverage: % of in-vocabulary token occurrences (train) that have one.
    Special tokens are excluded from both."""
    words = vocab.id2word[N_SPECIAL:]
    found_words = found[N_SPECIAL:]
    total_tokens = sum(counter[w] for w in words)
    covered_tokens = sum(counter[w] for w, f in zip(words, found_words) if f)
    return {
        "vocab_words": len(words),
        "vocab_words_in_glove": int(found_words.sum()),
        "vocab_coverage": float(found_words.mean()) if len(words) else 0.0,
        "token_coverage": covered_tokens / total_tokens if total_tokens else 0.0,
    }
