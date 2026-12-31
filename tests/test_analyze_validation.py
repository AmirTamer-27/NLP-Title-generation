import pytest
import torch

from analyze_validation import detokenize, ids_to_tokens, load_model
from config import END_ID, UNK_ID
from model import build_model

ID2WORD = ["<pad>", "<unk>", "<start>", "<end>", "india", "wins", "."]


def test_ids_to_tokens_stops_at_end():
    assert ids_to_tokens([4, 5, END_ID, 6, 6], ID2WORD) == ["india", "wins"]


def test_ids_to_tokens_without_end_keeps_everything():
    assert ids_to_tokens([4, 5], ID2WORD) == ["india", "wins"]


ARTICLE = ["modi", "visits", "delhi", "today"]


def test_unk_is_replaced_by_the_most_attended_article_word():
    alpha = torch.tensor([[1.0, 0, 0, 0],      # step 0: attends "modi"
                          [0, 0, 0.9, 0.1],    # step 1: attends "delhi"  (the <unk> step)
                          [0, 1.0, 0, 0]])
    ids = [4, UNK_ID, END_ID]
    assert ids_to_tokens(ids, ID2WORD, alpha, ARTICLE) == ["india", "delhi"]


def test_unk_is_kept_when_no_attention_is_given():
    assert ids_to_tokens([4, UNK_ID, END_ID], ID2WORD) == ["india", "<unk>"]


def test_words_that_are_not_unk_are_never_replaced():
    alpha = torch.ones(2, 4)
    assert ids_to_tokens([4, 5], ID2WORD, alpha, ARTICLE) == ["india", "wins"]


def test_detokenize_fixes_punctuation_spacing():
    assert detokenize(["india", "wins", "$", "5", ",", "he", "said", "."]) == "india wins $5, he said."


def _checkpoint(tmp_path, arch, with_arch_key=True):
    torch.manual_seed(0)
    model = build_model(arch, torch.randn(20, 8), 4, 0.3, False)
    m = {"hidden_dim": 4, "dropout": 0.3, "freeze_embeddings": False}
    if with_arch_key:
        m["architecture"] = arch
    path = tmp_path / "best.pt"
    torch.save({"model": model.state_dict(), "config": {"model": m, "training": {}}, "epoch": 3}, path)
    return path


@pytest.mark.parametrize("arch", ["lstm", "gru", "rnn", "transformer"])
def test_load_model_picks_architecture_from_checkpoint(tmp_path, arch):
    _, _, found, epoch = load_model(_checkpoint(tmp_path, arch), "cpu")
    assert (found, epoch) == (arch, 3)


def test_load_model_uses_the_layer_settings_in_the_checkpoint(tmp_path):
    model = build_model("transformer", torch.randn(20, 8), 4, 0.3, False, num_layers=1, num_heads=2, ff_dim=6)
    m = {"architecture": "transformer", "hidden_dim": 4, "dropout": 0.3, "freeze_embeddings": False,
         "num_layers": 1, "num_heads": 2, "ff_dim": 6}
    torch.save({"model": model.state_dict(), "config": {"model": m, "training": {}}}, tmp_path / "best.pt")
    loaded = load_model(tmp_path / "best.pt", "cpu")[0]
    src, src_len, dec_in = torch.tensor([[5, 6, 7]]), torch.tensor([3]), torch.tensor([[2, 4]])
    assert torch.equal(loaded(src, src_len, dec_in), model.eval()(src, src_len, dec_in))


def test_old_checkpoint_without_architecture_is_an_lstm(tmp_path):
    _, _, found, _ = load_model(_checkpoint(tmp_path, "lstm", with_arch_key=False), "cpu")
    assert found == "lstm"
