"""All three architectures must accept the same inputs and return the same shapes."""
import pytest
import torch

from model import MODELS, build_model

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
        make("transformer")
