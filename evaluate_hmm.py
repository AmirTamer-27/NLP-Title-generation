"""Evaluate the trained HMM on the test split, with the Lead-10 and HMM-without-LM baselines.

    python evaluate_hmm.py                # full test set (9,834 examples)
    python evaluate_hmm.py --limit 500    # quick check on the first 500 test examples

Writes to results/hmm/:
  predictions.tsv               source | reference | hmm | hmm_no_lm | lead10 | lead14
  metrics.json                  all metrics for the three systems + HMM decision analysis
  confusion_matrix.png / .json  COPY / NOT-COPY reference tokens vs copied / generated / missed (HMM)
  hmm_decisions.png             gold alignment label (COPY / GEN / OOS) vs the HMM's state type
  examples.md                   20 qualitative examples (best, worst, random by ROUGE-L F1)
"""
import argparse
import os
import random
import time

import numpy as np

from config import PROJECT_DIR
from evaluation.metrics import (COPY_COLS, COPY_ROWS, evaluate, match_tokens, plot_confusion,
                                save_json)
from hmm.alignment import COPY, GEN, OOS, align, alignment_stats
from hmm.data import load_tokenized_splits
from hmm.hmm_model import HMMHeadline, decode_many

RESULTS_DIR = PROJECT_DIR / "results" / "hmm"
DECISION_ROWS = ("gold COPY", "gold GEN", "gold OOS (unreachable)")
DECISION_COLS = ("HMM COPY state", "HMM GEN state", "missed")


def origins_of(path):
    return ["COPY" if lab == COPY else "GEN" for lab, _ in path]


def decision_analysis(model, test, paths):
    """Per reference token: gold alignment label vs the state type the HMM used to write it."""
    gen_set = set(model.gen_words)
    M = np.zeros((3, 3), dtype=np.int64)
    for (src, ref), path in zip(test, paths):
        gold = [lab for lab, _ in align(src, ref, gen_set)]
        pred = model.path_words(src, path)
        org = origins_of(path)
        for g, j in zip(gold, match_tokens(pred, ref)):
            row = {COPY: 0, GEN: 1, OOS: 2}[g]
            col = 2 if j is None else (0 if org[j] == "COPY" else 1)
            M[row, col] += 1
    produced = M[:, :2].sum()
    acc = (M[0, 0] + M[1, 1]) / produced if produced else 0.0
    return {"rows": list(DECISION_ROWS), "cols": list(DECISION_COLS), "counts": M.tolist(),
            "decision_accuracy_on_produced_tokens": float(acc),
            "note": "decision accuracy = share of reference tokens the HMM produced whose state "
                    "type (COPY/GEN) agrees with the gold alignment label"}


def repetition_stats(paths, preds):
    rep_pos = sum(len(c) != len(set(c)) for c in
                  ([v for lab, v in p if lab == COPY] for p in paths))
    rep_word = sum(len(p) != len(set(p)) for p in preds)
    n = max(len(paths), 1)
    return {"pct_outputs_repeating_a_copy_position": 100 * rep_pos / n,
            "pct_outputs_repeating_a_word": 100 * rep_word / n}


def rouge_l_per_example(preds, refs):
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return [sc.score(" ".join(r), " ".join(p))["rougeL"].fmeasure for p, r in zip(preds, refs)]


def write_examples(path, test, systems, scores, k_best=7, k_worst=7, k_rand=6, seed=0):
    order = sorted(range(len(test)), key=lambda i: (-scores[i], i))
    best, worst = order[:k_best], order[::-1][:k_worst]
    rest = sorted(set(range(len(test))) - set(best) - set(worst))
    rand = sorted(random.Random(seed).sample(rest, min(k_rand, len(rest))))
    lines = ["# HMM qualitative examples (test set)", "",
             "Selected by the HMM's ROUGE-L F1 against the reference: "
             f"{k_best} best, {k_worst} worst, {k_rand} random (seed {seed}). "
             "Tokens are shown as the models see them (lowercased, tokenized).", ""]
    for title, idx in (("Best", best), ("Worst", worst), ("Random", rand)):
        lines += [f"## {title}", ""]
        for i in idx:
            src, ref = test[i]
            lines += [f"**Test #{i}** (HMM ROUGE-L F1 = {scores[i]:.3f})", "",
                      f"- Source: {' '.join(src)}",
                      f"- Reference: **{' '.join(ref)}**"]
            for name, preds in systems.items():
                lines.append(f"- {name}: {' '.join(preds[i])}")
            lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model", default=str(PROJECT_DIR / "checkpoints" / "hmm.pkl"))
    p.add_argument("--limit", type=int, default=0, help="evaluate the first N test examples only")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = p.parse_args()

    t0 = time.time()
    test = load_tokenized_splits()["test"]
    test = test[:a.limit] if a.limit else test
    sources, refs = [s for s, _ in test], [t for _, t in test]
    model = HMMHeadline.load(a.model)
    lam = model.lam
    print(f"{len(test):,} test examples; model K={model.K} lam={lam} beta={model.lm_beta} "
          f"lengths {model.len_range}")

    t = time.time()
    out = decode_many(model, sources, workers=a.workers)
    hmm_sec = time.time() - t
    hmm_preds, hmm_paths = [w for w, _ in out], [pth for _, pth in out]
    print(f"HMM decoded in {hmm_sec:.0f}s ({1000 * hmm_sec / len(test):.1f}s per 1,000)")

    t = time.time()
    omega = model.omega
    omega0 = model.omega_no_lm if model.omega_no_lm is not None else omega
    model.set_params(lam=0.0, omega=omega0)                 # ablation with its own tuned omega
    out0 = decode_many(model, sources, workers=a.workers)
    nolm_sec = time.time() - t
    model.set_params(lam=lam, omega=omega)
    nolm_preds, nolm_paths = [w for w, _ in out0], [pth for _, pth in out0]
    print(f"HMM without LM decoded in {nolm_sec:.0f}s")

    lead_preds = [s[:10] for s in sources]
    lead14_preds = [s[:14] for s in sources]               # same length cap as the HMM

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    systems = {"HMM": hmm_preds, "HMM (no LM)": nolm_preds, "Lead-10": lead_preds,
               "Lead-14": lead14_preds}
    metrics = {
        "test_examples": len(test),
        "model": {"n_gen": model.K, "lam": lam, "lm_beta": model.lm_beta, "add_k": model.add_k,
                  "omega": omega, "omega_no_lm": omega0,
                  "len_range": model.len_range, "max_len": model.max_len},
        "decode_sec": {"hmm": hmm_sec, "hmm_no_lm": nolm_sec},
        "systems": {
            "hmm": evaluate(hmm_preds, refs, sources, [origins_of(x) for x in hmm_paths]),
            "hmm_no_lm": evaluate(nolm_preds, refs, sources, [origins_of(x) for x in nolm_paths]),
            "lead10": evaluate(lead_preds, refs, sources),
            "lead14": evaluate(lead14_preds, refs, sources),
        },
        "hmm_decisions": decision_analysis(model, test, hmm_paths),
        "hmm_repetition": repetition_stats(hmm_paths, hmm_preds),
        "hmm_no_lm_repetition": repetition_stats(nolm_paths, nolm_preds),
        "alignment_test": alignment_stats(test, set(model.gen_words)),
        "identical_to_lead14": {
            "hmm": sum(x == y for x, y in zip(hmm_preds, lead14_preds)),
            "hmm_no_lm": sum(x == y for x, y in zip(nolm_preds, lead14_preds)),
            "of": len(test)},
        "gen_tokens_in_output": {
            "hmm": sum(o == "GEN" for pth in hmm_paths for o in origins_of(pth)),
            "hmm_no_lm": sum(o == "GEN" for pth in nolm_paths for o in origins_of(pth))},
    }
    save_json(metrics, RESULTS_DIR / "metrics.json")

    cm = metrics["systems"]["hmm"]["copy_confusion"]
    save_json(cm, RESULTS_DIR / "confusion_matrix.json")
    plot_confusion(np.array(cm["counts"]), COPY_ROWS, COPY_COLS, RESULTS_DIR / "confusion_matrix.png",
                   "HMM, test set: reference tokens by gold class vs what the output did")
    dec = metrics["hmm_decisions"]
    plot_confusion(np.array(dec["counts"]), DECISION_ROWS, DECISION_COLS,
                   RESULTS_DIR / "hmm_decisions.png",
                   f"HMM state type vs gold alignment (decision accuracy "
                   f"{100 * dec['decision_accuracy_on_produced_tokens']:.1f}% on produced tokens)")

    with open(RESULTS_DIR / "predictions.tsv", "w", encoding="utf-8", newline="") as f:
        f.write("source\treference\thmm\thmm_no_lm\tlead10\tlead14\n")
        for row in zip(sources, refs, hmm_preds, nolm_preds, lead_preds, lead14_preds):
            f.write("\t".join(" ".join(x).replace("\t", " ") for x in row) + "\n")

    write_examples(RESULTS_DIR / "examples.md", test, systems,
                   rouge_l_per_example(hmm_preds, refs))

    print(f"{'system':<14}{'R-1':>8}{'R-2':>8}{'R-L':>8}{'BLEU-4':>8}{'BoW F1':>8}{'EM':>7}{'len':>6}")
    for name, key in (("HMM", "hmm"), ("HMM (no LM)", "hmm_no_lm"), ("Lead-10", "lead10"),
                      ("Lead-14", "lead14")):
        s = metrics["systems"][key]
        r = s["rouge"]
        print(f"{name:<14}{100 * r['rouge1']['f1']:8.2f}{100 * r['rouge2']['f1']:8.2f}"
              f"{100 * r['rougeL']['f1']:8.2f}{100 * s['bleu4']:8.2f}{100 * s['bow']['f1']:8.2f}"
              f"{100 * s['exact_match']:7.2f}{s['length']['pred_mean']:6.1f}")
    print(f"done in {time.time() - t0:.0f}s -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
