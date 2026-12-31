"""Run a trained LSTM / GRU / RNN / Transformer model on the TEST set and save its titles and metrics.

    python evaluate_test.py <mlflow_run_id>
    python evaluate_test.py <mlflow_run_id> --limit 200 --no-bertscore     # quick check
    python evaluate_test.py <mlflow_run_id> --beam-size 1                  # greedy
    python evaluate_test.py --checkpoint checkpoints/best.pt               # a local training run, no MLflow

The architecture and model settings are read from the MLflow run's parameters, and the weights
(best.pt) are downloaded from the same run (once, then cached in checkpoints/mlflow_runs/).

Decoding settings (beam size, length penalty, BERTScore) come from the `inference` section of
train_config.yaml, NOT from the run, so that every model is decoded the same way.

Writes results/neural/<architecture>_<run>_<decoding>/: metrics.json, predictions.tsv and
confusion_matrix.png. metrics.json also holds the teacher-forced loss and token accuracy on the test set.

The DagsHub repository of this project is the default tracking server; override it with
MLFLOW_TRACKING_URI or --tracking-uri.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from analyze_validation import (DEFAULT_DATA_DIR, detokenize, download_checkpoint, generate_titles,
                                load_model, print_metrics)
from config import PROJECT_DIR
from model import build_model, transformer_settings
from train import evaluate as teacher_forced_scores
from train import load_split, pick_device

DEFAULT_TRACKING_URI = "https://dagshub.com/AmirTamer-27/NLP_Title_Prediction.mlflow"


def read_run_params(run_id, tracking_uri):
    """Model settings of a training run, as logged by train.py."""
    import mlflow
    mlflow.set_tracking_uri(tracking_uri)
    try:
        params = mlflow.get_run(run_id).data.params
    except Exception as e:
        raise SystemExit(f"Could not read run {run_id} from {tracking_uri}: {type(e).__name__}: {e}")
    return {
        # runs from before the GRU/RNN refactor have no architecture parameter: they were LSTMs
        "architecture": params.get("model.architecture", "lstm"),
        "hidden_dim": int(params["model.hidden_dim"]),
        "dropout": float(params["model.dropout"]),
        "freeze_embeddings": params["model.freeze_embeddings"] == "True",
        "max_title_len": int(params.get("training.max_title_len", 15)),
        "vocab_size": int(params["vocab_size"]),
        **transformer_settings({k.removeprefix("model."): v for k, v in params.items()}),
    }


def read_checkpoint_params(cfg, architecture, vocab_size):
    """The same settings, from the config stored inside a local checkpoint."""
    m = cfg["model"]
    return {"architecture": architecture, "hidden_dim": m["hidden_dim"], "dropout": m["dropout"],
            "freeze_embeddings": m["freeze_embeddings"],
            "max_title_len": cfg["training"].get("max_title_len", 15), "vocab_size": vocab_size,
            **transformer_settings(m)}


def load_model_from_params(checkpoint_path, params, device):
    """Build the model described by the run's parameters and load the trained weights into it."""
    state = torch.load(checkpoint_path, map_location="cpu")["model"]
    vocab_size, embed_dim = state["encoder.embedding.weight"].shape
    model = build_model(params["architecture"], torch.zeros(vocab_size, embed_dim), params["hidden_dim"],
                        params["dropout"], params["freeze_embeddings"], **transformer_settings(params))
    model.load_state_dict(state)          # fails loudly if the parameters do not match the weights
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_id", nargs="?", help="MLflow run id of the model to evaluate")
    parser.add_argument("--checkpoint", help="evaluate this local best.pt instead of an MLflow run")
    parser.add_argument("--name", default="local", help="run name in the results folder, with --checkpoint")
    parser.add_argument("--beam-size", type=int, default=None, help="1 = greedy")
    parser.add_argument("--length-penalty", type=float, default=None)
    parser.add_argument("--no-bertscore", action="store_true", help="skip BERTScore")
    parser.add_argument("--limit", type=int, default=0, help="only the first N test articles (quick check)")
    parser.add_argument("--batch-size", type=int, default=128, help="lower it if you run out of memory")
    parser.add_argument("--device", default="auto", help="auto | cpu | mps | cuda")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI)
    a = parser.parse_args()
    if bool(a.run_id) == bool(a.checkpoint):
        parser.error("give either an MLflow run id or --checkpoint")

    inference = yaml.safe_load(open(PROJECT_DIR / "train_config.yaml")).get("inference", {})
    beam_size = inference.get("beam_size", 1) if a.beam_size is None else a.beam_size
    length_penalty = inference.get("length_penalty", 0.7) if a.length_penalty is None else a.length_penalty
    use_bertscore = inference.get("bertscore", True) and not a.no_bertscore
    decoding = (f"beam search (k={beam_size}, length penalty {length_penalty})" if beam_size > 1
                else "greedy decoding")

    # fail before the long part, not after it
    from evaluation.metrics import bertscore, evaluate, plot_confusion, rouge
    try:
        import nltk, rouge_score  # noqa: F401
        if use_bertscore:
            import bert_score  # noqa: F401
    except ImportError as e:
        raise SystemExit(f"Missing package '{e.name}'. Run: pip install rouge-score bert-score nltk")

    data_dir = Path(a.data_dir)
    arrays = np.load(data_dir / "test.npz")
    src_all, src_len_all = arrays["src"], arrays["src_len"]
    tokens = json.load(open(data_dir / "test_tokens.json"))
    id2word = json.load(open(data_dir / "vocab.json"))["id2word"]

    device = pick_device(a.device)
    if a.checkpoint:
        model, cfg, architecture, _ = load_model(a.checkpoint, device)
        params = read_checkpoint_params(cfg, architecture, model.encoder.embedding.num_embeddings)
    else:
        params = read_run_params(a.run_id, a.tracking_uri)
    if params["vocab_size"] != len(id2word):
        raise SystemExit(f"The run used a vocabulary of {params['vocab_size']:,} words but {data_dir} has "
                         f"{len(id2word):,}: this is not the data the model was trained on.")
    if not a.checkpoint:
        checkpoint = download_checkpoint(a.run_id, "best.pt", a.tracking_uri)
        model = load_model_from_params(checkpoint, params, device)

    rows = list(range(min(a.limit, len(src_all)) if a.limit else len(src_all)))
    print(f"run {a.run_id or a.checkpoint} | architecture: {params['architecture']} | device: {device} | {decoding}")
    print(f"generating {len(rows):,} test titles ...")
    start, fixed, raw = time.time(), [], []
    step = a.batch_size * 4                       # report progress every 4 batches
    for i in range(0, len(rows), step):
        f, r = generate_titles(model, src_all, src_len_all, tokens, id2word, rows[i:i + step],
                               params["max_title_len"], device, batch_size=a.batch_size,
                               beam_size=beam_size, length_penalty=length_penalty)
        fixed, raw = fixed + f, raw + r
        elapsed = time.time() - start
        left = elapsed / len(fixed) * (len(rows) - len(fixed))
        print(f"  {len(fixed):>6,} / {len(rows):,}   {elapsed:6.0f}s elapsed, about {left:.0f}s left")
    seconds = time.time() - start

    refs = [tokens["title_tokens"][i] for i in rows]
    sources = [tokens["src_tokens"][i] for i in rows]
    scores = evaluate(fixed, refs, sources)
    loader = DataLoader(load_split(data_dir, "test", a.limit or None), batch_size=a.batch_size)
    scores["test_loss"], scores["token_accuracy"] = teacher_forced_scores(model, loader, device)
    scores.update(run_id=a.run_id or a.name, split="test", model=params, beam_size=beam_size,
                  length_penalty=length_penalty, decode_seconds=seconds,
                  rouge_without_unk_fix=rouge(raw, refs))

    run_name = a.run_id[:8] if a.run_id else a.name
    name = f"{params['architecture']}_{run_name}_" + (f"beam{beam_size}" if beam_size > 1 else "greedy")
    out = PROJECT_DIR / "results" / "neural" / (name + (f"_first{len(rows)}" if a.limit else ""))
    out.mkdir(parents=True, exist_ok=True)

    def save():
        json.dump(scores, open(out / "metrics.json", "w"), indent=2, default=float)

    with open(out / "predictions.tsv", "w", encoding="utf-8") as f:
        f.write("row\tgenerated\tgold\n")
        for i, pred, ref in zip(rows, fixed, refs):
            f.write(f"{i}\t{detokenize(pred)}\t{detokenize(ref)}\n")
    save()                                        # saved before BERTScore, which may fail
    cm = scores["copy_confusion"]
    plot_confusion(cm["counts"], cm["rows"], cm["cols"], out / "confusion_matrix.png",
                   f"{params['architecture']}, test set: reference tokens vs output")

    print_metrics(scores, scores["rouge_without_unk_fix"], decoding, split="test")
    print(f"  token accuracy    {scores['token_accuracy']:.4f}   (next word given the real title so far; "
          f"loss {scores['test_loss']:.3f})")
    if use_bertscore:
        try:
            del model                             # free memory for RoBERTa
            if device.type == "mps":
                torch.mps.empty_cache()
            b = scores["bertscore"] = bertscore(fixed, refs, device=device, batch_size=32)
            print(f"  BERTScore F1      {b['f1']:.4f}   (precision {b['precision']:.4f}, "
                  f"recall {b['recall']:.4f}, roberta-large, baseline-rescaled)")
            save()
        except Exception as e:
            print(f"  BERTScore skipped: {type(e).__name__}: {e}")
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
