"""LSTM encoder-decoder with Luong (general) attention.

Shapes: B = batch, n = source length, T = title length, H = hidden_dim, V = vocab size.
"""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from config import START_ID


class Encoder(nn.Module):
    """Reads the article; returns every word's state (for attention) and the final (h, c)."""

    def __init__(self, embedding, hidden_dim):
        super().__init__()
        self.embedding = embedding
        self.lstm = nn.LSTM(embedding.embedding_dim, hidden_dim, batch_first=True)

    def forward(self, src, src_len):
        x = self.embedding(src)                                              # (B, n, 300)
        packed = pack_padded_sequence(x, src_len.cpu(), batch_first=True, enforce_sorted=False)
        out, (h_n, c_n) = self.lstm(packed)       # h_n, c_n are taken at each article's last REAL word
        H, _ = pad_packed_sequence(out, batch_first=True, total_length=src.size(1))  # (B, n, H)
        return H, h_n.squeeze(0), c_n.squeeze(0)                             # h_n, c_n: (B, H)


class LuongAttention(nn.Module):
    """score(s_t, h_i) = s_t^T W_a h_i  ->  masked softmax  ->  context = sum_i alpha_i h_i."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.W_a = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, s_t, H, src_mask):
        scores = torch.bmm(self.W_a(H), s_t.unsqueeze(2)).squeeze(2)         # (B, n)
        scores = scores.masked_fill(~src_mask, float("-inf"))                # ignore padding
        alpha = torch.softmax(scores, dim=1)                                 # (B, n)
        context = torch.bmm(alpha.unsqueeze(1), H).squeeze(1)                # (B, H)
        return context, alpha


class Decoder(nn.Module):
    """One step: embed word -> LSTM step -> attention -> W_c -> scores over the vocabulary."""

    def __init__(self, embedding, hidden_dim, vocab_size, dropout):
        super().__init__()
        self.embedding = embedding
        self.cell = nn.LSTMCell(embedding.embedding_dim, hidden_dim)
        self.attention = LuongAttention(hidden_dim)
        self.W_c = nn.Linear(2 * hidden_dim, hidden_dim)                     # merges [context ; s_t]
        self.dropout = nn.Dropout(dropout)
        self.W_o = nn.Linear(hidden_dim, vocab_size)

    def step(self, word, h, c, H, src_mask):
        h, c = self.cell(self.embedding(word), (h, c))                       # (B, H) each
        context, alpha = self.attention(h, H, src_mask)
        s_tilde = torch.tanh(self.W_c(torch.cat([context, h], dim=1)))       # (B, H)
        logits = self.W_o(self.dropout(s_tilde))                             # (B, V)
        return logits, h, c, alpha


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
        H, h, c = self.encoder(src, src_len)
        logits = []
        for t in range(dec_in.size(1)):
            step_logits, h, c, _ = self.decoder.step(dec_in[:, t], h, c, H, src_mask)
            logits.append(step_logits)
        return torch.stack(logits, dim=1)

    @torch.no_grad()
    def generate(self, src, src_len, max_len):
        """Greedy decoding: feed back the model's own prediction.
        Returns word IDs (B, max_len) and attention weights (B, max_len, n)."""
        src_mask = src != 0
        H, h, c = self.encoder(src, src_len)
        word = torch.full((src.size(0),), START_ID, dtype=torch.long, device=src.device)
        ids, alphas = [], []
        for _ in range(max_len):
            logits, h, c, alpha = self.decoder.step(word, h, c, H, src_mask)
            word = logits.argmax(dim=1)
            ids.append(word)
            alphas.append(alpha)
        return torch.stack(ids, dim=1), torch.stack(alphas, dim=1)
