"""All architectures must accept the same inputs and return the same shapes."""
import pytest
import torch

from analyze_validation import beam_search, ids_to_tokens
from model import MODELS, build_model
from train import resolve_config

SRC = torch.tensor([[5, 6, 7, 8, 9], [10, 11, 12, 0, 0]])
SRC_LEN = torch.tensor([5, 3])
DEC_IN = torch.tensor([[2, 4, 5], [2, 6, 0]])


def make(arch):
    torch.manual_seed(0)
    emb = torch.randn(50, 300)
    emb[0] = 0
    return build_model(arch, emb, hidden_dim=16, dropout=0.3, freeze_embeddings=False).eval()


@pytest.mark.parametrize("arch", sorted(MODELS))
def test_shapes(arch):
    model = make(arch)
    assert model(SRC, SRC_LEN, DEC_IN).shape == (2, 3, 50)
    ids, alpha = model.generate(SRC, SRC_LEN, max_len=4)
    assert ids.shape == (2, 4) and alpha.shape == (2, 4, 5)
    assert torch.allclose(alpha.sum(-1), torch.ones(2, 4))
    assert alpha[1, :, 3:].sum() == 0                      # no attention on padding


@pytest.mark.parametrize("arch", sorted(MODELS))
def test_padding_does_not_change_output(arch):
    model = make(arch)
    alone = model(SRC[1:, :3], SRC_LEN[1:], DEC_IN[1:])
    padded = model(SRC, SRC_LEN, DEC_IN)[1:]
    assert torch.allclose(alone, padded, atol=1e-5)


@pytest.mark.parametrize("arch", sorted(MODELS))
def test_every_parameter_gets_a_gradient(arch):
    model = make(arch).train()
    model(SRC, SRC_LEN, DEC_IN).sum().backward()
    assert all(p.grad is not None for p in model.parameters())


def test_unknown_architecture_is_rejected():
    with pytest.raises(ValueError):
        make("cnn")


ID2WORD = [str(i) for i in range(50)]


@pytest.mark.parametrize("arch", sorted(MODELS))
def test_beam_search_with_one_beam_is_greedy(arch):
    model = make(arch)
    greedy, _ = model.generate(SRC, SRC_LEN, max_len=8)
    beam, _ = beam_search(model, SRC, SRC_LEN, max_len=8, beam_size=1)
    for g, b in zip(greedy.tolist(), beam.tolist()):
        assert ids_to_tokens(g, ID2WORD) == ids_to_tokens(b, ID2WORD)


# ---------------------------------------------------------------------- Transformer only
def test_transformer_cannot_see_future_title_words():
    model = make("transformer")
    changed = DEC_IN.clone()
    changed[:, 2] = 33                                     # only the last input word differs
    a, b = model(SRC, SRC_LEN, DEC_IN), model(SRC, SRC_LEN, changed)
    assert torch.allclose(a[:, :2], b[:, :2], atol=1e-6)
    assert not torch.allclose(a[:, 2], b[:, 2], atol=1e-3)


def test_transformer_knows_word_order():
    model = make("transformer")
    swapped = SRC[:1][:, [1, 0, 2, 3, 4]]
    assert not torch.allclose(model(SRC[:1], SRC_LEN[:1], DEC_IN[:1]),
                              model(swapped, SRC_LEN[:1], DEC_IN[:1]), atol=1e-3)


@pytest.mark.parametrize("scale", [0.01, 0.4, 10.0])
def test_transformer_words_are_not_drowned_by_the_position_signal(scale):
    layer = make("transformer").encoder.input
    words = layer(torch.randn(8, 5, 300) * scale) - layer.positions[:5]
    ratio = words.pow(2).mean().sqrt() / layer.positions[:5].pow(2).mean().sqrt()
    assert 1 < ratio < 2                                   # whatever the size of the word vectors


def test_transformer_step_by_step_equals_teacher_forcing():
    model = make("transformer")
    H, prefix = model.encoder(SRC, SRC_LEN)
    steps = []
    for t in range(DEC_IN.size(1)):
        logits, prefix, _ = model.decoder.step(DEC_IN[:, t], prefix, H, SRC != 0)
        steps.append(logits)
    assert torch.allclose(torch.stack(steps, dim=1), model(SRC, SRC_LEN, DEC_IN), atol=1e-5)


def test_transformer_beams_keep_their_own_prefix_and_attention():
    """After all the reordering inside beam search, the attention returned for the winning title must be
    the attention the model gives when it reads exactly that title."""
    model = make("transformer")
    ids, alphas = beam_search(model, SRC, SRC_LEN, max_len=8, beam_size=4)
    words = torch.cat([torch.full((2, 1), 2), ids[:, :-1]], dim=1)          # 2 = <start>
    H, _ = model.encoder(SRC, SRC_LEN)
    assert torch.allclose(model.decoder.states(words, H, SRC != 0)[1], alphas, atol=1e-5)


def test_transformer_keeps_the_width_when_every_article_is_padded():
    model = make("transformer")
    src = torch.tensor([[5, 6, 0, 0, 0], [7, 8, 9, 0, 0]])
    H, prefix = model.encoder(src, torch.tensor([2, 3]))
    assert H.shape == (2, 5, 16) and prefix.shape == (2, 0)


def test_transformer_rejects_a_head_count_that_does_not_divide_hidden_dim():
    with pytest.raises(ValueError):
        build_model("transformer", torch.randn(50, 300), 16, 0.3, False, num_heads=3)


def test_transformer_section_only_changes_the_transformer():
    cfg = {"model": {"architecture": "lstm"}, "training": {"learning_rate": 0.001},
           "transformer": {"model": {"num_layers": 2}, "training": {"learning_rate": 0.0005}}}
    assert resolve_config(cfg) == {"model": {"architecture": "lstm"}, "training": {"learning_rate": 0.001}}
    cfg["model"]["architecture"] = "transformer"
    assert resolve_config(cfg) == {"model": {"architecture": "transformer", "num_layers": 2},
                                   "training": {"learning_rate": 0.0005}}
