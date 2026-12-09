"""Steps 7-8: tokens -> ids, truncate, shift titles for teacher forcing, pad, masks."""
import numpy as np

from config import END_ID, PAD_ID, START_ID


def encode_split(token_pairs, vocab, max_text_len: int, max_title_len: int):
    """Encode one split into fixed-size int32 arrays.

    Per example, with title ids T (truncated to max_title_len):
      src      = text ids, truncated to max_text_len, padded with <pad>
      dec_in   = [<start>] + T       (decoder input,  teacher forcing)
      target   = T + [<end>]         (what the decoder must predict)
    dec_in / target have length max_title_len + 1, so <end> is never truncated away.

    Returns (arrays dict, src_tokens) where src_tokens are the (truncated) source tokens,
    kept for <unk> replacement via attention and for error analysis.
    """
    n = len(token_pairs)
    tgt_width = max_title_len + 1
    src = np.full((n, max_text_len), PAD_ID, dtype=np.int32)
    dec_in = np.full((n, tgt_width), PAD_ID, dtype=np.int32)
    target = np.full((n, tgt_width), PAD_ID, dtype=np.int32)
    src_len = np.zeros(n, dtype=np.int32)
    tgt_len = np.zeros(n, dtype=np.int32)
    src_tokens = []

    for i, (text_tokens, title_tokens) in enumerate(token_pairs):
        text_tokens = text_tokens[:max_text_len]
        title_ids = vocab.encode(title_tokens[:max_title_len])

        text_ids = vocab.encode(text_tokens)
        src[i, : len(text_ids)] = text_ids
        src_len[i] = len(text_ids)

        dec_in[i, 0] = START_ID
        dec_in[i, 1 : 1 + len(title_ids)] = title_ids
        target[i, : len(title_ids)] = title_ids
        target[i, len(title_ids)] = END_ID
        tgt_len[i] = len(title_ids) + 1

        src_tokens.append(text_tokens)

    arrays = {"src": src, "src_len": src_len, "dec_in": dec_in, "target": target, "tgt_len": tgt_len}
    return arrays, src_tokens


def make_masks(src, target):
    """True where there is a real token.
    src_mask  -> attention must ignore padded encoder positions.
    tgt_mask  -> the loss must ignore padded decoder positions."""
    return src != PAD_ID, target != PAD_ID
