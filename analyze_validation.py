"""Show random validation samples: the article, the generated title and the gold title.

    python analyze_validation.py <mlflow_run_id>
    python analyze_validation.py <mlflow_run_id> --n 30 --seed 42

The weights (best.pt) are downloaded from the MLflow run. Set these in your environment first:
    MLFLOW_TRACKING_URI        e.g. https://dagshub.com/<user>/<repo>.mlflow
    MLFLOW_TRACKING_USERNAME   your DagsHub username
    MLFLOW_TRACKING_PASSWORD   your DagsHub token
The same seed always gives the same samples, so you can compare LSTM / GRU / RNN on the same articles.

Inference rule: when the model generates <unk>, it is replaced by the article word that got the most
attention at that decoding step. If that changed a title, the original output is printed below it.
"""
import argparse
import json
import os
import random
import re
from pathlib import Path

import numpy as np
import torch

from config import END_ID, PROJECT_DIR, UNK_ID
from model import build_model

DEFAULT_DATA_DIR = PROJECT_DIR / "data" / "processed"


def download_checkpoint(run_id, artifact_name, tracking_uri=None):
    """Download the checkpoint artifact of an MLflow run (cached by run id, so it is fetched once)."""
    folder = PROJECT_DIR / "checkpoints" / "mlflow_runs" / run_id
    path = folder / artifact_name
    if path.exists():
        print(f"using cached weights: {path}")
        return path

    uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        raise SystemExit("No MLflow server: set MLFLOW_TRACKING_URI (and MLFLOW_TRACKING_USERNAME / "
                         "MLFLOW_TRACKING_PASSWORD for DagsHub) or pass --tracking-uri.")
    import mlflow
    mlflow.set_tracking_uri(uri)
    folder.mkdir(parents=True, exist_ok=True)
    try:
        mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=artifact_name, dst_path=str(folder))
    except Exception as e:
        raise SystemExit(f"Could not download '{artifact_name}' from run {run_id}: {type(e).__name__}: {e}\n"
                         "Check the run id, the tracking URI and your credentials.")
    return path


def load_model(checkpoint_path, device):
    """Rebuild the model from the config stored inside the checkpoint, then load its weights."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    cfg, state = ckpt["config"], ckpt["model"]
    m = cfg["model"]
    architecture = m.get("architecture", "lstm")           # runs trained before the GRU/RNN refactor were LSTMs
    vocab_size, embed_dim = state["encoder.embedding.weight"].shape
    model = build_model(architecture, torch.zeros(vocab_size, embed_dim), m["hidden_dim"],
                        m["dropout"], m["freeze_embeddings"])
    model.load_state_dict(state)
    return model.to(device).eval(), cfg, architecture, ckpt.get("epoch")


def ids_to_tokens(ids, id2word, alpha=None, article_tokens=None):
    """Word IDs -> tokens, cut at the first <end>.

    If the attention weights (alpha: one row per decoding step, one column per article position) and the
    original article tokens are given, every generated <unk> is replaced by the article word the decoder
    attended to most at that step."""
    tokens = []
    for step, i in enumerate(ids):
        if i == END_ID:
            break
        if i == UNK_ID and alpha is not None:
            position = int(alpha[step].argmax())
            if position < len(article_tokens):
                tokens.append(article_tokens[position])
                continue
        tokens.append(id2word[i])
    return tokens


def detokenize(tokens):
    """Join tokens into readable text (punctuation was split off during preprocessing)."""
    text = " ".join(tokens)
    text = re.sub(r"\s+([.,!?:;%)])", r"\1", text)
    return re.sub(r"([($])\s+", r"\1", text)


def analyze_validation(run_id, n=30, seed=42, data_dir=DEFAULT_DATA_DIR, tracking_uri=None,
                       artifact_name="best.pt", device="cpu"):
    checkpoint = download_checkpoint(run_id, artifact_name, tracking_uri)
    model, cfg, architecture, epoch = load_model(checkpoint, device)

    data_dir = Path(data_dir)
    arrays = np.load(data_dir / "val.npz")
    tokens = json.load(open(data_dir / "val_tokens.json"))        # original (untruncated) words
    id2word = json.load(open(data_dir / "vocab.json"))["id2word"]

    n = min(n, len(arrays["src"]))
    rows = random.Random(seed).sample(range(len(arrays["src"])), n)
    src = torch.from_numpy(arrays["src"][rows]).long().to(device)
    src_len = torch.from_numpy(arrays["src_len"][rows]).long().to(device)
    max_len = cfg["training"].get("max_title_len", 15)
    generated, alphas = model.generate(src, src_len, max_len)     # greedy decoding + attention weights

    print(f"\nrun {run_id} | architecture: {architecture} | best epoch: {epoch} | "
          f"{n} random validation samples (seed {seed})\n")
    for k, row in enumerate(rows):
        article = tokens["src_tokens"][row]
        cut = src.size(1)
        note = f"   [model saw the first {cut} of {len(article)} tokens]" if len(article) > cut else ""
        print("=" * 100)
        print(f"[{k + 1}/{n}] validation row {row}")
        ids = generated[k].tolist()
        raw = ids_to_tokens(ids, id2word)                                   # as the model wrote it
        fixed = ids_to_tokens(ids, id2word, alphas[k], article)             # <unk> -> most-attended article word
        print(f"ARTICLE:   {detokenize(article)}{note}")
        print(f"GENERATED: {detokenize(fixed)}")
        if fixed != raw:
            print(f"           (before the <unk> fix: {detokenize(raw)})")
        print(f"GOLD:      {detokenize(tokens['title_tokens'][row])}")
    print("=" * 100)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_id", help="MLflow run id that holds the trained weights")
    parser.add_argument("--n", type=int, default=30, help="number of samples (default 30)")
    parser.add_argument("--seed", type=int, default=42, help="sampling seed (default 42)")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="folder with val.npz, val_tokens.json, vocab.json")
    parser.add_argument("--tracking-uri", default=None, help="overrides MLFLOW_TRACKING_URI")
    parser.add_argument("--artifact", default="best.pt", help="checkpoint file name inside the run (default best.pt)")
    parser.add_argument("--device", default="cpu", help="cpu | mps | cuda (default cpu; 30 samples need no GPU)")
    a = parser.parse_args()
    analyze_validation(a.run_id, a.n, a.seed, a.data_dir, a.tracking_uri, a.artifact, a.device)


if __name__ == "__main__":
    main()
