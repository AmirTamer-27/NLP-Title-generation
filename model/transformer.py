"""Transformer encoder-decoder (Vaswani et al., 2017), built from its parts.

Same inputs, outputs and shared GloVe table as the LSTM, GRU and RNN models. The difference: there is
no recurrent state. Every word looks at all the others directly through attention, and word order comes
from a position signal that is added to the word vectors.

Layers are "pre-norm" (LayerNorm before each sub-layer), which trains more stably from scratch.

Shapes: B = batch, n = source length, T = title length, H = hidden_dim, h = attention heads,
V = vocab size.
"""
import math

import torch
import torch.nn as nn

from config import START_ID

MAX_POSITIONS = 512                      # far above the 75 article words / 15 title words we use


def sinusoidal_positions(length, dim):
    """PE(pos, 2i) = sin(pos / 10000^(2i/dim)),  PE(pos, 2i+1) = cos(same angle)  ->  (length, dim)."""
    pos = torch.arange(length).unsqueeze(1).float()
    freq = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
    pe = torch.zeros(length, dim)
    pe[:, 0::2] = torch.sin(pos * freq)
    pe[:, 1::2] = torch.cos(pos * freq)
    return pe


class MultiHeadAttention(nn.Module):
    """softmax(Q K^T / sqrt(H/h)) V, computed by h heads in parallel on H/h dimensions each."""

    def __init__(self, hidden_dim, num_heads):
        super().__init__()
        if hidden_dim % num_heads or hidden_dim % 2:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be even and divisible by num_heads ({num_heads})")
        self.num_heads, self.head_dim = num_heads, hidden_dim // num_heads
        self.W_q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_out = nn.Linear(hidden_dim, hidden_dim)                       # mixes the heads

    def split(self, x):
        return x.view(x.size(0), x.size(1), self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, query, memory, mask):
        """query (B, T, H) reads memory (B, n, H). mask is True where reading is allowed and
        broadcasts to (B, h, T, n). Returns (B, T, H) and the head-averaged weights (B, T, n)."""
        q, k, v = self.split(self.W_q(query)), self.split(self.W_k(memory)), self.split(self.W_v(memory))
        scores = q @ k.transpose(2, 3) / math.sqrt(self.head_dim)            # (B, h, T, n)
        alpha = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1)
        out = (alpha @ v).transpose(1, 2).reshape(query.shape)               # join the heads
        return self.W_out(out), alpha.mean(dim=1)


def feed_forward(hidden_dim, ff_dim, dropout):
    """The same two-layer network, applied to every position separately."""
    return nn.Sequential(nn.Linear(hidden_dim, ff_dim), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(ff_dim, hidden_dim))


class EncoderLayer(nn.Module):
    """Self-attention over the article, then feed-forward; each is added to its input (residual)."""

    def __init__(self, hidden_dim, num_heads, ff_dim, dropout):
        super().__init__()
        self.self_attention = MultiHeadAttention(hidden_dim, num_heads)
        self.ff = feed_forward(hidden_dim, ff_dim, dropout)
        self.norm1, self.norm2 = nn.LayerNorm(hidden_dim), nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        q = self.norm1(x)
        x = x + self.dropout(self.self_attention(q, q, src_mask)[0])
        return x + self.dropout(self.ff(self.norm2(x)))


class DecoderLayer(nn.Module):
    """Masked self-attention over the title so far, cross-attention over the article, feed-forward."""

    def __init__(self, hidden_dim, num_heads, ff_dim, dropout):
        super().__init__()
        self.self_attention = MultiHeadAttention(hidden_dim, num_heads)
        self.cross_attention = MultiHeadAttention(hidden_dim, num_heads)
        self.ff = feed_forward(hidden_dim, ff_dim, dropout)
        self.norm1, self.norm2, self.norm3 = (nn.LayerNorm(hidden_dim) for _ in range(3))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, H, causal_mask, src_mask):
        q = self.norm1(x)
        x = x + self.dropout(self.self_attention(q, q, causal_mask)[0])
        read, alpha = self.cross_attention(self.norm2(x), H, src_mask)
        x = x + self.dropout(read)
        return x + self.dropout(self.ff(self.norm3(x))), alpha


class InputLayer(nn.Module):
    """Word vectors projected from 300 to H, plus the position signal.

    The projected vectors are normalised first. Otherwise their size depends on the embedding table, and
    with small vectors the position signal hides the words (see "Transformer Model.md")."""

    def __init__(self, embedding, hidden_dim, dropout):
        super().__init__()
        self.project = nn.Linear(embedding.embedding_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("positions", sinusoidal_positions(MAX_POSITIONS, hidden_dim), persistent=False)

    def forward(self, vectors):
        return self.dropout(self.norm(self.project(vectors)) + self.positions[:vectors.size(1)])


class Encoder(nn.Module):
    """Reads the article; returns every word's state H and an empty title prefix (see Decoder.step)."""

    def __init__(self, embedding, hidden_dim, num_layers, num_heads, ff_dim, dropout):
        super().__init__()
        self.embedding = embedding
        self.input = InputLayer(embedding, hidden_dim, dropout)
        self.layers = nn.ModuleList(EncoderLayer(hidden_dim, num_heads, ff_dim, dropout)
                                    for _ in range(num_layers))
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, src, src_len):
        mask = (src != 0)[:, None, None, :]                                  # (B, 1, 1, n)
        x = self.input(self.embedding(src))                                  # (B, n, H)
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x), src.new_empty(src.size(0), 0)                   # prefix: (B, 0)


class Decoder(nn.Module):
    """Predicts, at every title position, the next word from the title so far and the article."""

    def __init__(self, embedding, hidden_dim, num_layers, num_heads, ff_dim, vocab_size, dropout):
        super().__init__()
        self.embedding = embedding
        self.input = InputLayer(embedding, hidden_dim, dropout)
        self.layers = nn.ModuleList(DecoderLayer(hidden_dim, num_heads, ff_dim, dropout)
                                    for _ in range(num_layers))
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.W_o = nn.Linear(hidden_dim, vocab_size)

    def states(self, words, H, src_mask):
        """Title words (B, T) -> states (B, T, H) and the last layer's article attention (B, T, n)."""
        T = words.size(1)
        # position t may only read positions <= t. Padding comes after the title, so this hides it too.
        causal = torch.ones(T, T, dtype=torch.bool, device=words.device).tril()
        x = self.input(self.embedding(words))
        for layer in self.layers:
            x, alpha = layer(x, H, causal, src_mask[:, None, None, :])
        return self.norm(x), alpha

    def forward(self, dec_in, H, src_mask):
        return self.W_o(self.dropout(self.states(dec_in, H, src_mask)[0]))   # (B, T, V)

    def step(self, word, prefix, H, src_mask):
        """One decoding step, with the interface of the recurrent decoders so that greedy and beam
        search work unchanged. The "state" is the words written so far: prefix (B, t) -> (B, t+1)."""
        prefix = torch.cat([prefix, word.unsqueeze(1)], dim=1)
        x, alpha = self.states(prefix, H, src_mask)
        return self.W_o(self.dropout(x[:, -1])), prefix, alpha[:, -1]


class Seq2Seq(nn.Module):
    def __init__(self, embedding_matrix, hidden_dim=256, dropout=0.3, freeze_embeddings=False,
                 num_layers=3, num_heads=4, ff_dim=1024):
        super().__init__()
        vocab_size = embedding_matrix.size(0)
        # One shared table: encoder and decoder use the same vocabulary.
        embedding = nn.Embedding.from_pretrained(
            embedding_matrix, freeze=freeze_embeddings, padding_idx=0)
        self.encoder = Encoder(embedding, hidden_dim, num_layers, num_heads, ff_dim, dropout)
        self.decoder = Decoder(embedding, hidden_dim, num_layers, num_heads, ff_dim, vocab_size, dropout)
        for name, p in self.named_parameters():                  # Xavier, as in the paper (not GloVe)
            if p.dim() > 1 and "embedding" not in name:
                nn.init.xavier_uniform_(p)

    def forward(self, src, src_len, dec_in):
        """Teacher forcing: all title positions at once. Returns logits (B, T, V)."""
        H, _ = self.encoder(src, src_len)
        return self.decoder(dec_in, H, src != 0)

    @torch.no_grad()
    def generate(self, src, src_len, max_len):
        """Greedy decoding: feed back the model's own prediction.
        Returns word IDs (B, max_len) and attention weights (B, max_len, n)."""
        src_mask = src != 0
        H, prefix = self.encoder(src, src_len)
        word = torch.full((src.size(0),), START_ID, dtype=torch.long, device=src.device)
        ids, alphas = [], []
        for _ in range(max_len):
            logits, prefix, alpha = self.decoder.step(word, prefix, H, src_mask)
            word = logits.argmax(dim=1)
            ids.append(word)
            alphas.append(alpha)
        return torch.stack(ids, dim=1), torch.stack(alphas, dim=1)
