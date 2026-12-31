"""The title models. Each takes the same inputs and returns the same outputs."""
from model import gru_attention, lstm_attention, rnn_attention, transformer

MODELS = {"lstm": lstm_attention, "gru": gru_attention, "rnn": rnn_attention, "transformer": transformer}
TRANSFORMER_SETTINGS = ("num_layers", "num_heads", "ff_dim")     # the recurrent models have no use for these


def transformer_settings(settings):
    """The transformer-only model settings found in a dict (none for a recurrent model's run)."""
    return {k: int(settings[k]) for k in TRANSFORMER_SETTINGS if k in settings}


def build_model(architecture, embedding_matrix, hidden_dim, dropout, freeze_embeddings, **transformer_only):
    if architecture not in MODELS:
        raise ValueError(f"unknown architecture '{architecture}': choose one of {sorted(MODELS)}")
    extra = transformer_only if architecture == "transformer" else {}
    return MODELS[architecture].Seq2Seq(embedding_matrix, hidden_dim, dropout, freeze_embeddings, **extra)
