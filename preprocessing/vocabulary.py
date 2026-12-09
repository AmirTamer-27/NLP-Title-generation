"""Step 5: shared word <-> id vocabulary, built from the training split only.

The id of a word is (a) its row in the embedding matrix and (b) its class index in the
decoder's output softmax. The saved vocabulary must therefore never be rebuilt/reordered
after the model is trained.
"""
import json
from collections import Counter

from config import PAD_ID, SPECIAL_TOKENS, UNK_ID


def count_tokens(token_pairs) -> Counter:
    """Frequency of every token over text AND titles of the given pairs."""
    counter = Counter()
    for text_tokens, title_tokens in token_pairs:
        counter.update(text_tokens)
        counter.update(title_tokens)
    return counter


class Vocabulary:
    def __init__(self, id2word):
        self.id2word = list(id2word)
        self.word2id = {w: i for i, w in enumerate(self.id2word)}
        assert self.id2word[: len(SPECIAL_TOKENS)] == SPECIAL_TOKENS, "special tokens must come first"

    @classmethod
    def build(cls, counter: Counter, min_freq: int) -> "Vocabulary":
        """Special tokens first, then words with freq >= min_freq, most frequent first."""
        words = sorted(
            (w for w, c in counter.items() if c >= min_freq and w not in SPECIAL_TOKENS),
            key=lambda w: (-counter[w], w),  # ties broken alphabetically -> deterministic
        )
        return cls(SPECIAL_TOKENS + words)

    def __len__(self):
        return len(self.id2word)

    def encode(self, tokens):
        """tokens -> ids; any token not in the vocabulary becomes <unk>."""
        return [self.word2id.get(t, UNK_ID) for t in tokens]

    def decode(self, ids, skip_pad=True):
        return [self.id2word[i] for i in ids if not (skip_pad and i == PAD_ID)]

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"id2word": self.id2word}, f, ensure_ascii=False)

    @classmethod
    def load(cls, path) -> "Vocabulary":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f)["id2word"])
