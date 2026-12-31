"""Analyze a trained model on the validation set: random samples and overall metrics.

    python analyze_validation.py <mlflow_run_id>
    python analyze_validation.py <mlflow_run_id> --n 30 --seed 42
    python analyze_validation.py <mlflow_run_id> --no-metrics        # samples only (much faster)

1. Prints N random samples: the article, the generated title and the gold title.
2. Generates titles for the WHOLE validation set and prints ROUGE-1/2/L, BLEU-4, exact match, word
   overlap, length and BERTScore (the shared evaluation/metrics.py, the same code that scores the HMM).

The weights (best.pt) are downloaded from the MLflow run. Set these in your environment first:
    MLFLOW_TRACKING_URI        e.g. https://dagshub.com/<user>/<repo>.mlflow
    MLFLOW_TRACKING_USERNAME   your DagsHub username
    MLFLOW_TRACKING_PASSWORD   your DagsHub token
The same seed always gives the same samples, so you can compare the models on the same articles.

Decoding is greedy or beam search: set inference.beam_size in train_config.yaml (1 = greedy) or pass
--beam-size.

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
import yaml

from config import END_ID, PROJECT_DIR, START_ID, UNK_ID
from model import build_model, transformer_settings
from train import pick_device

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
                        m["dropout"], m["freeze_embeddings"], **transformer_settings(m))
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


@torch.no_grad()
def beam_search(model, src, src_len, max_len, beam_size, length_penalty=0.7):
    """Keep the beam_size most probable partial titles at every step instead of only the best word.

    Works for all four models. Returns the same shapes as model.generate(): word IDs
    (B, max_len) and attention weights (B, max_len, n) of the winning title of each article."""
    B, k, device = src.size(0), beam_size, src.device
    encoded = model.encoder(src, src_len)                      # (H, h), (H, h, c) or (H, prefix)
    # every article gets k rows in a row: rows b*k ... b*k+k-1 are the beams of article b
    H, *state = [t.repeat_interleave(k, dim=0) for t in encoded]
    src_mask = (src != 0).repeat_interleave(k, dim=0)

    word = torch.full((B * k,), START_ID, dtype=torch.long, device=device)
    scores = torch.full((B, k), float("-inf"), device=device)
    scores[:, 0] = 0.0                                         # all beams start equal, so use only one
    finished = torch.zeros(B, k, dtype=torch.bool, device=device)
    lengths = torch.zeros(B, k, device=device)
    ids = torch.empty(B * k, 0, dtype=torch.long, device=device)
    alphas = torch.empty(B * k, 0, src.size(1), device=device)
    first_row = torch.arange(B, device=device).unsqueeze(1) * k

    for _ in range(max_len):
        logits, *state, alpha = model.decoder.step(word, *state, H, src_mask)
        logp = torch.log_softmax(logits, dim=1).view(B, k, -1)
        V = logp.size(2)
        end_only = torch.full((V,), float("-inf"), device=device)
        end_only[END_ID] = 0.0                                 # a finished title stays as it is
        logp = torch.where(finished.unsqueeze(2), end_only, logp)

        scores, flat = (scores.unsqueeze(2) + logp).view(B, -1).topk(k, dim=1)
        parent, word = flat // V, flat % V                     # which beam was extended, with which word
        rows = (first_row + parent).view(-1)

        lengths = lengths.gather(1, parent) + (~finished.gather(1, parent)).float()
        finished = finished.gather(1, parent) | (word == END_ID)
        word = word.view(-1)
        state = [s[rows] for s in state]
        ids = torch.cat([ids[rows], word.unsqueeze(1)], dim=1)
        alphas = torch.cat([alphas[rows], alpha[rows].unsqueeze(1)], dim=1)
        if finished.all():
            break

    best = (scores / lengths.clamp(min=1) ** length_penalty).argmax(dim=1)
    rows = first_row.view(-1) + best
    return ids[rows], alphas[rows]


def generate_titles(model, src_all, src_len_all, tokens, id2word, rows, max_len, device, batch_size=128,
                    beam_size=1, length_penalty=0.7):
    """Decode the given validation rows (greedy if beam_size is 1, otherwise beam search). Returns two token lists per row: the title with every <unk>
    replaced by the most-attended article word, and the title exactly as the model wrote it."""
    fixed, raw = [], []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        src = torch.from_numpy(src_all[chunk]).long().to(device)
        src_len = torch.from_numpy(src_len_all[chunk]).long().to(device)
        if beam_size > 1:
            ids, alphas = beam_search(model, src, src_len, max_len, beam_size, length_penalty)
        else:
            ids, alphas = model.generate(src, src_len, max_len)     # greedy decoding + attention weights
        ids, alphas = ids.cpu(), alphas.cpu()
        for k, row in enumerate(chunk):
            row_ids = ids[k].tolist()
            raw.append(ids_to_tokens(row_ids, id2word))
            fixed.append(ids_to_tokens(row_ids, id2word, alphas[k], tokens["src_tokens"][row]))
    return fixed, raw


def print_metrics(scores, raw_rouge, decoding, split="validation"):
    r, length = scores["rouge"], scores["length"]
    print(f"\nMETRICS on the full {split} set ({scores['n']:,} titles, {decoding}, <unk> replaced)")
    for key, label in (("rouge1", "ROUGE-1"), ("rouge2", "ROUGE-2"), ("rougeL", "ROUGE-L")):
        print(f"  {label} F1        {r[key]['f1']:.4f}   "
              f"(precision {r[key]['precision']:.4f}, recall {r[key]['recall']:.4f})")
    print(f"  BLEU-4            {scores['bleu4']:.4f}")
    print(f"  exact match       {scores['exact_match']:.4f}")
    print(f"  word overlap F1   {scores['bow']['f1']:.4f}   (bag of words, clipped counts)")
    print(f"  title length      generated {length['pred_mean']:.1f} vs gold {length['ref_mean']:.1f} words "
          f"(ratio {length['ratio']:.2f})")
    without = "   ".join(f"{label} {raw_rouge[key]['f1']:.4f}"
                        for key, label in (("rouge1", "R1"), ("rouge2", "R2"), ("rougeL", "RL")))
    print(f"  ROUGE F1 without the <unk> fix:  {without}")


def analyze_validation(run_id, n=30, seed=42, data_dir=DEFAULT_DATA_DIR, tracking_uri=None,
                       artifact_name="best.pt", device="auto", metrics=True, beam_size=None,
                       length_penalty=None, config_path=PROJECT_DIR / "train_config.yaml", bertscore=None):
    # read from the YAML on disk, not from the checkpoint, so older runs can use beam search too
    inference = yaml.safe_load(open(config_path)).get("inference", {})
    beam_size = inference.get("beam_size", 1) if beam_size is None else beam_size
    length_penalty = inference.get("length_penalty", 0.7) if length_penalty is None else length_penalty
    bertscore = inference.get("bertscore", True) if bertscore is None else bertscore
    decoding = (f"beam search (k={beam_size}, length penalty {length_penalty})" if beam_size > 1
                else "greedy decoding")
    device = pick_device(device)
    checkpoint = download_checkpoint(run_id, artifact_name, tracking_uri)
    model, cfg, architecture, epoch = load_model(checkpoint, device)

    data_dir = Path(data_dir)
    arrays = np.load(data_dir / "val.npz")
    src_all, src_len_all = arrays["src"], arrays["src_len"]           # load once (npz reads on every access)
    tokens = json.load(open(data_dir / "val_tokens.json"))            # original (untruncated) words
    id2word = json.load(open(data_dir / "vocab.json"))["id2word"]

    total = len(src_all)
    n = min(n, total)
    sample = random.Random(seed).sample(range(total), n)
    rows = list(range(total)) if metrics else sample                  # metrics need every validation title
    max_len = cfg["training"].get("max_title_len", 15)
    print(f"device: {device} | {decoding} | generating {len(rows):,} titles ...")
    fixed, raw = generate_titles(model, src_all, src_len_all, tokens, id2word, rows, max_len, device,
                                 beam_size=beam_size, length_penalty=length_penalty)
    position = {row: i for i, row in enumerate(rows)}                 # validation row -> index in fixed / raw

    print(f"\nrun {run_id} | architecture: {architecture} | best epoch: {epoch} | "
          f"{n} random validation samples (seed {seed})\n")
    cut = src_all.shape[1]
    for k, row in enumerate(sample):
        article = tokens["src_tokens"][row]
        note = f"   [model saw the first {cut} of {len(article)} tokens]" if len(article) > cut else ""
        i = position[row]
        print("=" * 100)
        print(f"[{k + 1}/{n}] validation row {row}")
        print(f"ARTICLE:   {detokenize(article)}{note}")
        print(f"GENERATED: {detokenize(fixed[i])}")
        if fixed[i] != raw[i]:
            print(f"           (before the <unk> fix: {detokenize(raw[i])})")
        print(f"GOLD:      {detokenize(tokens['title_tokens'][row])}")
    print("=" * 100)

    if not metrics:
        return None
    from evaluation.metrics import evaluate, rouge                   # shared with the HMM evaluation
    refs, sources = tokens["title_tokens"], tokens["src_tokens"]
    scores = evaluate(fixed, refs, sources)
    print_metrics(scores, rouge(raw, refs), decoding)
    if bertscore:                                                    # last, so a failure keeps the rest
        try:
            from evaluation.metrics import bertscore as bert_score_metric
            del model                                                # free GPU memory for RoBERTa
            b = scores["bertscore"] = bert_score_metric(fixed, refs, device=device)
            print(f"  BERTScore F1      {b['f1']:.4f}   (precision {b['precision']:.4f}, "
                  f"recall {b['recall']:.4f}, roberta-large, baseline-rescaled)")
        except Exception as e:
            print(f"  BERTScore skipped: {type(e).__name__}: {e}")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_id", help="MLflow run id that holds the trained weights")
    parser.add_argument("--n", type=int, default=30, help="number of samples (default 30)")
    parser.add_argument("--seed", type=int, default=42, help="sampling seed (default 42)")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="folder with val.npz, val_tokens.json, vocab.json")
    parser.add_argument("--tracking-uri", default=None, help="overrides MLFLOW_TRACKING_URI")
    parser.add_argument("--artifact", default="best.pt", help="checkpoint file name inside the run (default best.pt)")
    parser.add_argument("--device", default="auto", help="auto | cpu | mps | cuda (default auto: GPU if there is one)")
    parser.add_argument("--no-metrics", action="store_true",
                        help="only print the samples; skip generating the whole validation set")
    parser.add_argument("--beam-size", type=int, default=None,
                        help="1 = greedy; overrides inference.beam_size in train_config.yaml")
    parser.add_argument("--length-penalty", type=float, default=None, help="overrides inference.length_penalty")
    parser.add_argument("--no-bertscore", action="store_true", help="skip BERTScore (needs a model download)")
    a = parser.parse_args()
    analyze_validation(a.run_id, a.n, a.seed, a.data_dir, a.tracking_uri, a.artifact, a.device,
                       metrics=not a.no_metrics,
                       beam_size=a.beam_size, length_penalty=a.length_penalty,
                       bertscore=False if a.no_bertscore else None)


if __name__ == "__main__":
    main()
