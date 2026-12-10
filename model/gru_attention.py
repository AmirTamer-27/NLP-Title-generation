"""GRU encoder-decoder with Luong (general) attention.

Same structure as lstm_attention.py. The one difference: a GRU carries a single
state h (no cell state c).

Shapes: B = batch, n = source length, T = title length, H = hidden_dim, V = vocab size.
"""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from config import START_ID
from model.attention import LuongAttention


class Encoder(nn.Module):
    """Reads the article; returns every word's state (for attention) and the final h."""

    def __init__(self, embedding, hidden_dim):
        super().__init__()
        self.embedding = embedding
        self.gru = nn.GRU(embedding.embedding_dim, hidden_dim, batch_first=True)

    def forward(self, src, src_len):
        x = self.embedding(src)                                              # (B, n, 300)
        packed = pack_padded_sequence(x, src_len.cpu(), batch_first=True, enforce_sorted=False)
        out, h_n = self.gru(packed)                 # h_n is taken at each article's last REAL word
        H, _ = pad_packed_sequence(out, batch_first=True, total_length=src.size(1))  # (B, n, H)
        return H, h_n.squeeze(0)                                             # h_n: (B, H)


class Decoder(nn.Module):
    """One step: embed word -> GRU step -> attention -> W_c -> scores over the vocabulary."""

    def __init__(self, embedding, hidden_dim, vocab_size, dropout):
        super().__init__()
        self.embedding = embedding
        self.cell = nn.GRUCell(embedding.embedding_dim, hidden_dim)
        self.attention = LuongAttention(hidden_dim)
        self.W_c = nn.Linear(2 * hidden_dim, hidden_dim)                     # merges [context ; s_t]
        self.dropout = nn.Dropout(dropout)
        self.W_o = nn.Linear(hidden_dim, vocab_size)

    def step(self, word, h, H, src_mask):
        h = self.cell(self.embedding(word), h)                               # (B, H)
        context, alpha = self.attention(h, H, src_mask)
        s_tilde = torch.tanh(self.W_c(torch.cat([context, h], dim=1)))       # (B, H)
        logits = self.W_o(self.dropout(s_tilde))                             # (B, V)
        return logits, h, alpha


class Seq2Seq(nn.Module):
    def __init__(self, embedding_matrix, hidden_dim=256, dropout=0.3, freeze_embeddings=False):
        super().__init__()
        vocab_size = embedding_matrix.size(0)
        # One shared table: encoder and decoder use the same vocabulary.
        embedding = nn.Embedding.from_pretrained(
            embedding_matrix, freeze=freeze_embeddings, padding_idx=0)
        self.encoder = Encoder(embedding, hidden_dim)
        self.decoder = Decoder(embedding, hidden_dim, vocab_size, dropout)

    def forward(self, src, src_len, dec_in):
        """Teacher forcing: feed the real title words. Returns logits (B, T, V)."""
        src_mask = src != 0
        H, h = self.encoder(src, src_len)
        logits = []
        for t in range(dec_in.size(1)):
            step_logits, h, _ = self.decoder.step(dec_in[:, t], h, H, src_mask)
            logits.append(step_logits)
        return torch.stack(logits, dim=1)

    @torch.no_grad()
    def generate(self, src, src_len, max_len):
        """Greedy decoding: feed back the model's own prediction.
        Returns word IDs (B, max_len) and attention weights (B, max_len, n)."""
        src_mask = src != 0
        H, h = self.encoder(src, src_len)
        word = torch.full((src.size(0),), START_ID, dtype=torch.long, device=src.device)
        ids, alphas = [], []
        for _ in range(max_len):
            logits, h, alpha = self.decoder.step(word, h, H, src_mask)
            word = logits.argmax(dim=1)
            ids.append(word)
            alphas.append(alpha)
        return torch.stack(ids, dim=1), torch.stack(alphas, dim=1)
