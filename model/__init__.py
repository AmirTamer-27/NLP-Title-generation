"""The three recurrent models. Each takes the same inputs and returns the same outputs."""
from model import gru_attention, lstm_attention, rnn_attention

MODELS = {"lstm": lstm_attention, "gru": gru_attention, "rnn": rnn_attention}


def build_model(architecture, embedding_matrix, hidden_dim, dropout, freeze_embeddings):
    if architecture not in MODELS:
        raise ValueError(f"unknown architecture '{architecture}': choose one of {sorted(MODELS)}")
    return MODELS[architecture].Seq2Seq(embedding_matrix, hidden_dim, dropout, freeze_embeddings)
