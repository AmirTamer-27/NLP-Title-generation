"""Train an LSTM / GRU / RNN + attention or a Transformer title generator.
All hyperparameters come from train_config.yaml.

    python train.py                       # full training run
    python train.py --overfit 100         # sanity check: must drive the loss near 0 on 100 examples
"""
import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, TensorDataset

from config import PAD_ID, PROJECT_DIR
from model import build_model, transformer_settings


def load_split(data_dir, name, limit=None):
    d = np.load(data_dir / f"{name}.npz")
    keys = ["src", "src_len", "dec_in", "target"]
    tensors = [torch.from_numpy(d[k]).long() for k in keys]
    if limit:
        tensors = [t[:limit] for t in tensors]
    return TensorDataset(*tensors)


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model, loader, device):
    """Average loss per real target token, plus teacher-forced token accuracy."""
    model.eval()
    loss_sum = nn.CrossEntropyLoss(ignore_index=PAD_ID, reduction="sum")
    total_loss, correct, count = 0.0, 0, 0
    for src, src_len, dec_in, target in loader:
        src, src_len, dec_in, target = (x.to(device) for x in (src, src_len, dec_in, target))
        logits = model(src, src_len, dec_in)                                  # (B, T, V)
        total_loss += loss_sum(logits.reshape(-1, logits.size(-1)), target.reshape(-1)).item()
        real = target != PAD_ID
        correct += ((logits.argmax(-1) == target) & real).sum().item()
        count += real.sum().item()
    return total_loss / count, correct / count


def resolve_config(cfg):
    """Apply the `transformer` section on top of the shared settings if that is the chosen architecture,
    and drop it otherwise. The result is what the checkpoint and MLflow record: the values really used."""
    cfg = copy.deepcopy(cfg)
    overrides = cfg.pop("transformer", None) or {}
    if cfg["model"]["architecture"] == "transformer":
        for section, values in overrides.items():
            cfg[section].update(values)
    return cfg


def flatten(d, prefix=""):
    """{'model': {'hidden_dim': 256}} -> {'model.hidden_dim': 256}"""
    out = {}
    for k, v in d.items():
        out.update(flatten(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v})
    return out


def upload_to_mlflow(cfg, params, log, best_epoch, ckpt_dir):
    """Log params, per-epoch metrics, final metrics and files to the remote MLflow server.
    Credentials are read from the environment (MLFLOW_TRACKING_USERNAME / _PASSWORD or _TOKEN)."""
    import mlflow
    ml = cfg["mlflow"]
    uri = ml["tracking_uri"] or os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        raise RuntimeError("no tracking URI: set mlflow.tracking_uri in the YAML or MLFLOW_TRACKING_URI")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(ml["experiment_name"])
    run_name = ml["run_name"].format(architecture=cfg["model"]["architecture"])
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({**flatten(cfg), **params})
        for row in log:                                   # one point per epoch -> learning curves
            step = row["epoch"]
            mlflow.log_metric("train_loss", row["train_loss"], step=step)
            mlflow.log_metric("train_ppl", math.exp(row["train_loss"]), step=step)
            mlflow.log_metric("val_loss", row["val_loss"], step=step)
            mlflow.log_metric("val_ppl", math.exp(row["val_loss"]), step=step)
            mlflow.log_metric("val_token_acc", row["val_acc"], step=step)
            mlflow.log_metric("learning_rate", row["lr"], step=step)
        best = log[best_epoch - 1]
        mlflow.log_metrics({"best_epoch": best_epoch, "best_val_loss": best["val_loss"],
                            "best_val_ppl": math.exp(best["val_loss"]),
                            "best_val_token_acc": best["val_acc"]})
        mlflow.log_artifact(str(ckpt_dir / cfg["output"]["log_name"]))
        if ml["log_checkpoint"]:
            mlflow.log_artifact(str(ckpt_dir / cfg["output"]["checkpoint_name"]))
    print(f"uploaded to MLflow: experiment '{ml['experiment_name']}', run '{run_name}'")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(PROJECT_DIR / "train_config.yaml"))
    parser.add_argument("--overfit", type=int, default=0,
                        help="train on only N examples (sanity check; nothing is saved)")
    args = parser.parse_args()

    cfg = resolve_config(yaml.safe_load(open(args.config)))
    m, t, o = cfg["model"], cfg["training"], cfg["output"]
    data_dir = PROJECT_DIR / cfg["data"]["dir"]

    random.seed(t["seed"]); np.random.seed(t["seed"]); torch.manual_seed(t["seed"])
    device = pick_device(t["device"])
    print(f"device: {device}")

    # ---- data ----
    limit = args.overfit or None
    train_ds = load_split(data_dir, "train", limit)
    val_ds = train_ds if args.overfit else load_split(data_dir, "val")
    train_loader = DataLoader(train_ds, batch_size=t["batch_size"], shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=t["batch_size"])
    print(f"train examples: {len(train_ds)}   val examples: {len(val_ds)}")

    # ---- model, loss, optimizer ----
    emb = torch.from_numpy(np.load(data_dir / "embedding_matrix.npy")).float()
    model = build_model(m["architecture"], emb, m["hidden_dim"], m["dropout"],
                        m["freeze_embeddings"], **transformer_settings(m)).to(device)
    print(f"architecture: {m['architecture']}")
    print(f"vocab size: {emb.size(0)}   parameters: {sum(p.numel() for p in model.parameters()):,}")
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)                      # skips <pad> targets
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"],
                                  weight_decay=t["weight_decay"])         # 0 = identical to plain Adam

    ckpt_dir = PROJECT_DIR / o["checkpoint_dir"]
    ckpt_dir.mkdir(exist_ok=True)
    best_val, best_epoch, log = float("inf"), 0, []
    stop_ref, bad_epochs = float("inf"), 0     # loss at the last improvement larger than min_delta
    # reduce on plateau: go back to the best epoch and continue with a smaller learning rate
    decay_factor = t.get("lr_decay_factor", 1.0)                 # 1.0 = off
    decay_patience = t.get("lr_decay_patience", 2)
    decay = decay_factor < 1.0 and not args.overfit
    plateau_epochs, best_state = 0, None       # best_state: weights + optimizer history of the best epoch
    lr = t["learning_rate"]
    # 0 = off; also off for --overfit, which has too few batches to ever reach the full rate
    warmup_steps, step = 0 if args.overfit else t.get("warmup_steps", 0), 0

    for epoch in range(1, t["max_epochs"] + 1):
        model.train()
        start, total, batches = time.time(), 0.0, 0
        for src, src_len, dec_in, target in train_loader:
            src, src_len, dec_in, target = (x.to(device) for x in (src, src_len, dec_in, target))
            optimizer.zero_grad()
            logits = model(src, src_len, dec_in)                              # (B, T, V)
            loss = criterion(logits.reshape(-1, logits.size(-1)), target.reshape(-1))
            if epoch == 1 and batches == 0:
                print(f"first-batch loss: {loss.item():.3f}  (random guessing ~ {math.log(emb.size(0)):.3f})")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            step += 1
            if step <= warmup_steps:                                 # climb linearly from 0 to the full rate
                for group in optimizer.param_groups:
                    group["lr"] = lr * step / warmup_steps
            optimizer.step()
            total += loss.item(); batches += 1

        train_loss = total / batches
        val_loss, val_acc = evaluate(model, val_loader, device)
        print(f"epoch {epoch:2d} | train loss {train_loss:.3f} ppl {math.exp(train_loss):8.1f} | "
              f"val loss {val_loss:.3f} ppl {math.exp(val_loss):8.1f} acc {val_acc:.3f} | "
              f"lr {lr:g} | {time.time() - start:.0f}s")
        log.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc, "lr": lr})

        # checkpoint: keep the best model, however small the improvement
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            if not args.overfit:
                torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch},
                           ckpt_dir / o["checkpoint_name"])
            if decay:
                best_state = (copy.deepcopy(model.state_dict()), copy.deepcopy(optimizer.state_dict()))

        # early stopping: only an improvement larger than min_delta resets the patience counter
        if val_loss < stop_ref - t["min_delta"]:
            stop_ref, bad_epochs, plateau_epochs = val_loss, 0, 0
        else:
            bad_epochs += 1
            plateau_epochs += 1
            if bad_epochs >= t["patience"] and not args.overfit:
                print(f"val loss improved by less than {t['min_delta']} for {t['patience']} epochs - stopping early")
                break
            if decay and plateau_epochs >= decay_patience and epoch < t["max_epochs"]:
                new_lr = lr * decay_factor                   # from the CURRENT rate, not the restored one
                weights, optimizer_state = best_state
                model.load_state_dict(weights)
                optimizer.load_state_dict(copy.deepcopy(optimizer_state))    # copy: step() edits it in place
                for group in optimizer.param_groups:                         # the restored state has the old rate
                    group["lr"] = new_lr
                plateau_epochs = 0
                print(f">>> LR REDUCED at epoch {epoch}: {lr:g} -> {new_lr:g} | weights and optimizer history "
                      f"restored from epoch {best_epoch} (val loss {best_val:.3f})")
                lr = new_lr

    if not args.overfit:
        json.dump(log, open(ckpt_dir / o["log_name"], "w"), indent=2)
        print(f"best val loss {best_val:.3f} (ppl {math.exp(best_val):.1f}) -> {ckpt_dir / o['checkpoint_name']}")
        # Everything is already saved locally; an upload failure must not lose the run.
        try:
            params = {"vocab_size": emb.size(0), "n_parameters": sum(p.numel() for p in model.parameters()),
                      "train_examples": len(train_ds), "val_examples": len(val_ds),
                      "epochs_run": len(log), "device": str(device)}
            upload_to_mlflow(cfg, params, log, best_epoch, ckpt_dir)
        except Exception as e:
            print(f"MLflow upload FAILED ({type(e).__name__}: {e}). Results are saved in {ckpt_dir}.")


if __name__ == "__main__":
    main()
