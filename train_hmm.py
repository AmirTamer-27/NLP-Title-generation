"""Fit the extractive HMM headline generator, tune it on a validation subset, save it.

    python train_hmm.py                  # full run: cache data, tune on 2,000 val examples, fit, save
    python train_hmm.py --limit 2000     # fast dev run (first N train examples, N val examples max)
    python train_hmm.py --no-tune        # skip tuning, use --lam / --n-gen / --lm-beta as given

Outputs: checkpoints/hmm.pkl, results/hmm/tuning.json, results/hmm/train_summary.json
Tuning is coordinate-wise (small grid): lambda (> 0), then K (number of GEN words), then the LM
smoothing beta, each time keeping the best ROUGE-L F1 on the validation subset. The per-word
bonus omega is re-tuned at every grid point for free: one Viterbi pass yields the best path
of every length, and omega only decides which length is chosen. lambda = 0 is the no-LM
ablation: it is scored in the first stage and keeps its own best omega.
"""
import argparse
import os
import time

import numpy as np

from config import PROJECT_DIR
from evaluation.metrics import save_json
from hmm.alignment import alignment_stats
from hmm.data import load_tokenized_splits
from hmm.hmm_model import FIRST_BUCKETS, JUMP_BUCKETS, TYPE_FROM, TYPE_TO, HMMHeadline, decode_many
from hmm.lm import BigramLM

GRID = {
    "lam": [0.0, 0.1, 0.25, 0.5, 1.0],
    "n_gen": [50, 100, 200, 400],
    "lm_beta": [1.0, 10.0, 100.0],
    "omega": [round(0.5 * i, 1) for i in range(13)],          # 0.0 .. 6.0, re-tuned for free
}
DEFAULTS = {"lam": 0.5, "n_gen": 200, "lm_beta": 10.0, "omega": 2.0}
RESULTS_DIR = PROJECT_DIR / "results" / "hmm"
CHECKPOINT = PROJECT_DIR / "checkpoints" / "hmm.pkl"


def candidate_scores(cands, refs):
    """ROUGE F1 of every candidate length of every story (computed once per decode)."""
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    out = []
    for story, ref in zip(cands, refs):
        r = " ".join(ref)
        rows = []
        for m, s, words, _ in story:
            x = sc.score(r, " ".join(words))
            rows.append((m, s, x["rouge1"].fmeasure, x["rouge2"].fmeasure, x["rougeL"].fmeasure))
        out.append(rows)
    return out


def best_omega(scored):
    """For each omega in the grid: pick each story's length as the decoder would, average ROUGE."""
    res = {}
    for omega in GRID["omega"]:
        picks = [max(rows, key=lambda c: (c[1] + omega * c[0], -c[0])) for rows in scored]
        n = len(picks)
        res[omega] = {"rougeL_f1": sum(p[4] for p in picks) / n,
                      "rouge1_f1": sum(p[2] for p in picks) / n,
                      "rouge2_f1": sum(p[3] for p in picks) / n,
                      "avg_len": sum(p[0] for p in picks) / n}
    omega = max(res, key=lambda o: res[o]["rougeL_f1"])
    return omega, res


def tune(train, val, lm, workers):
    """Coordinate search for the full model (structure + LM): lam (> 0), then n_gen, then
    lm_beta; omega is re-tuned at every point from one all-lengths decode. lam = 0 (the no-LM
    ablation) is scored in the same first stage, and its own best omega is kept for evaluation."""
    models, rows, done = {}, [], {}
    best = dict(DEFAULTS)
    refs = [t for _, t in val]

    def run(lam, n_gen, beta):
        key = (lam, n_gen, beta)
        if key in done:
            return done[key]
        if n_gen not in models:                              # structure depends on K only
            models[n_gen] = HMMHeadline(n_gen=n_gen).fit(train, lm=lm)
        m = models[n_gen].set_params(lam=lam, lm_beta=beta)
        start = time.time()
        cands = decode_many(m, [s for s, _ in val], workers=workers, all_lengths=True)
        secs = time.time() - start
        omega, by_omega = best_omega(candidate_scores(cands, refs))
        for o, r in by_omega.items():
            rows.append({"lam": lam, "n_gen": n_gen, "lm_beta": beta, "omega": o,
                         "decode_sec_per_1000": 1000 * secs / len(val), **r})
        r = by_omega[omega]
        print(f"  lam={lam:<5} K={n_gen:<4} beta={beta:<6} best omega={omega:<4} "
              f"ROUGE-L {r['rougeL_f1']:.4f}  R1 {r['rouge1_f1']:.4f}  R2 {r['rouge2_f1']:.4f}  "
              f"len {r['avg_len']:.1f}  ({1000 * secs / len(val):.1f}s / 1000 decodes)")
        done[key] = (r["rougeL_f1"], omega)
        return done[key]

    ablation = None
    for param in ("lam", "n_gen", "lm_beta"):
        print(f"tuning {param} (omega re-tuned at each point):")
        scores = {}
        for value in GRID[param]:
            cfg = {**best, param: value}
            res = run(cfg["lam"], cfg["n_gen"], cfg["lm_beta"])
            if param == "lam" and value == 0.0:
                ablation = {"lam": 0.0, "omega": res[1], "val_rougeL_f1": res[0]}
                continue                                   # lam = 0 is the ablation, not a candidate
            scores[value] = res
        best[param] = max(scores, key=lambda v: scores[v][0])
        best["omega"] = scores[best[param]][1]
        print(f"  -> {param} = {best[param]} (omega {best['omega']})")
    best["val_rougeL_f1"] = done[(best["lam"], best["n_gen"], best["lm_beta"])][0]
    return best, ablation, rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--limit", type=int, default=0, help="use only the first N train examples")
    p.add_argument("--val-size", type=int, default=2000, help="validation subset for tuning")
    p.add_argument("--no-tune", action="store_true")
    p.add_argument("--lam", type=float, default=DEFAULTS["lam"])
    p.add_argument("--n-gen", type=int, default=DEFAULTS["n_gen"])
    p.add_argument("--lm-beta", type=float, default=DEFAULTS["lm_beta"])
    p.add_argument("--omega", type=float, default=DEFAULTS["omega"], help="per-word bonus")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--out", default=str(CHECKPOINT))
    a = p.parse_args()

    t0 = time.time()
    splits = load_tokenized_splits()
    print(f"data loaded ({time.time() - t0:.1f}s): " +
          ", ".join(f"{k} {len(v):,}" for k, v in splits.items()))
    train = splits["train"][:a.limit] if a.limit else splits["train"]
    val_size = min(a.val_size, a.limit) if a.limit else a.val_size
    val = splits["val"][:val_size]

    t = time.time()
    lm = BigramLM(min_count=2, beta=a.lm_beta).fit([h for _, h in train])
    print(f"bigram LM: vocabulary {len(lm.word2id):,} ({time.time() - t:.1f}s)")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if a.no_tune:
        chosen = {"lam": a.lam, "n_gen": a.n_gen, "lm_beta": a.lm_beta, "omega": a.omega}
        ablation, rows = {"lam": 0.0, "omega": a.omega}, []
    else:
        print(f"tuning on {len(val):,} validation examples, {a.workers} worker(s)")
        t = time.time()
        chosen, ablation, rows = tune(train, val, lm, a.workers)
        print(f"tuning took {time.time() - t:.0f}s; chosen {chosen}; no-LM ablation {ablation}")
        save_json({"val_examples": len(val), "train_examples": len(train), "grid": GRID,
                   "search": "coordinate-wise: lam, then n_gen, then lm_beta; omega re-tuned "
                             "at every point from one all-lengths decode",
                   "chosen": chosen, "ablation_no_lm": ablation, "tuning_sec": time.time() - t,
                   "rows": rows}, RESULTS_DIR / "tuning.json")

    t = time.time()
    model = HMMHeadline(n_gen=chosen["n_gen"], lam=chosen["lam"], lm_beta=chosen["lm_beta"],
                        omega=chosen["omega"]).fit(train, lm=lm)
    model.omega_no_lm = ablation["omega"]
    fit_sec = time.time() - t
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    model.save(a.out)
    print(f"fitted in {fit_sec:.1f}s -> {a.out}")

    stats = alignment_stats(train, set(model.gen_words))
    summary = {
        "train_examples": len(train), "chosen": chosen, "ablation_no_lm": ablation,
        "fit_sec": fit_sec,
        "len_range": model.len_range, "gen_coverage_of_non_copy_tokens": model.gen_coverage,
        "alignment_train": stats,
        "gen_words_top30": model.gen_words[:30],
        "lm_vocab_size": len(lm.word2id),
        "probabilities": {
            "type": {f: dict(zip(TYPE_TO, np.exp(model.log_type[i]).round(4).tolist()))
                     for i, f in enumerate(TYPE_FROM)},
            "first_position_bucket": dict(zip(FIRST_BUCKETS, np.exp(model.log_first_b).round(4).tolist())),
            "jump_bucket": dict(zip(JUMP_BUCKETS, np.exp(model.log_jump_b).round(4).tolist())),
            "length": {m: round(float(np.exp(model.log_len[m])), 4) for m in range(1, model.max_len + 1)},
        },
        "total_sec": time.time() - t0,
    }
    save_json(summary, RESULTS_DIR / "train_summary.json")
    print(f"alignment (train): {stats['pct_copyable']:.1f}% copyable, {stats['pct_gen']:.1f}% GEN, "
          f"{stats['pct_oos']:.1f}% unreachable; total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
