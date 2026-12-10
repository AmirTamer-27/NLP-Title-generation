"""Luong (general) attention, shared by the LSTM, GRU and RNN models.

Shapes: B = batch, n = source length, H = hidden_dim.
"""
import torch
import torch.nn as nn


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
