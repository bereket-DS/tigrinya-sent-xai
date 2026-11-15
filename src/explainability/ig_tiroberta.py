"""
Integrated Gradients (IG) word attributions for the fine-tuned TiRoBERTa.

What is explained: the log-odds of POSITIVE, f(x) = logit_pos - logit_neg.
    attribution > 0  -> the word pushes the prediction toward positive
    attribution < 0  -> the word pushes the prediction toward negative
IG integrates gradients along a straight path from a baseline input (every real token
replaced by <pad>, special tokens kept) to the actual text, at the word-embedding layer.
Completeness: the token attributions sum to f(x) - f(baseline); the gap is reported as
the convergence delta (a quality check).

Outputs (results/explainability/ig_<run>/):
    texts.csv          one row per text: labels, prediction, log-odds, delta, ...
    words.csv          one row per word: test_row, word_index, word, attribution
    global_words.csv   per word type: number of texts, mean / total attribution
    global_top_words.png, examples/*.png, examples.md

    python src/explainability/ig_tiroberta.py                 # gold_dev, seed-13 model
    python src/explainability/ig_tiroberta.py --limit 20      # quick test
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from captum.attr import LayerIntegratedGradients  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from transformer_utils import (  # noqa: E402
    DEFAULT_RUN, ROOT, aggregate_to_words, load_model, word_alignment,
)

plt.rcParams["font.family"] = ["Noto Sans Ethiopic", "DejaVu Sans"]

TOKENS_PER_BATCH = 3000

SPLITS = {"gold_dev": ROOT / "data/processed/gold/gold_dev.csv"}


def make_forward(model):
    # RoBERTa derives position ids from input_ids, giving <pad> tokens a special position.
    # A <pad> baseline would then change positions as well as words, breaking IG's path.
    # Fixing position ids explicitly means only the word embeddings differ along the path.
    padding_idx = model.config.pad_token_id

    def forward(input_ids, attention_mask):
        n = input_ids.shape[1]
        position_ids = torch.arange(padding_idx + 1, padding_idx + 1 + n, device=input_ids.device)
        position_ids = position_ids.unsqueeze(0).expand_as(input_ids)
        logits = model(input_ids=input_ids, attention_mask=attention_mask,
                       position_ids=position_ids).logits.float()
        return logits[:, 1] - logits[:, 0]  # log-odds of positive
    return forward


def explain_text(text, lig, forward, tokenizer, device, n_steps):
    a = word_alignment(text, tokenizer)
    input_ids = a.input_ids.to(device)
    attention_mask = torch.ones_like(input_ids)
    special = torch.tensor([w is None for w in a.token_word], device=device)
    baseline_ids = torch.where(special, input_ids, torch.full_like(input_ids, tokenizer.pad_token_id))

    attr, delta = lig.attribute(
        inputs=input_ids,
        baselines=baseline_ids,
        additional_forward_args=(attention_mask,),
        n_steps=n_steps,
        # Bound GPU memory: ~3,000 tokens per forward/backward batch (8 GB card).
        internal_batch_size=max(1, min(n_steps, TOKENS_PER_BATCH // input_ids.shape[1])),
        return_convergence_delta=True,
    )
    token_attr = attr.sum(dim=-1)[0].detach().cpu().numpy()
    with torch.no_grad():
        f_x = forward(input_ids, attention_mask).item()
        f_b = forward(baseline_ids, attention_mask).item()
    return a, token_attr, aggregate_to_words(token_attr, a), f_x, f_b, float(delta.item())


# ---------------------------------------------------------------- figures
def plot_global(global_df, out_path, top_n=15):
    pos = global_df.sort_values("mean_attr", ascending=False).head(top_n)
    neg = global_df.sort_values("mean_attr").head(top_n)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, df, color, title in (
        (axes[0], neg, "#c0392b", "Strongest NEGATIVE words"),
        (axes[1], pos, "#2471a3", "Strongest POSITIVE words"),
    ):
        ax.barh(df["word"][::-1], df["mean_attr"][::-1], color=color)
        ax.set_title(title)
        ax.set_xlabel("mean IG attribution (log-odds)")
    fig.suptitle("TiRoBERTa — Integrated Gradients, gold-dev (words in ≥ 5 texts)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_example(words, attrs, title, out_path, max_width=0.95):
    """Draw the text with each word shaded by its attribution (blue = positive, red = negative)."""
    finite = np.nan_to_num(attrs, nan=0.0)
    scale = max(np.abs(finite).max(), 1e-6)
    fig = plt.figure(figsize=(10, 2.2))
    renderer = fig.canvas.get_renderer()
    x, y, line_h = 0.02, 0.70, 0.22
    for w, v in zip(words, finite):
        alpha = min(abs(v) / scale, 1.0) * 0.85
        color = (0.14, 0.44, 0.64, alpha) if v > 0 else (0.75, 0.22, 0.17, alpha)
        t = fig.text(x, y, w, fontsize=13, va="center",
                     bbox=dict(boxstyle="round,pad=0.25", fc=color, ec="none"))
        bb = t.get_window_extent(renderer=renderer).transformed(fig.transFigure.inverted())
        if x + bb.width > max_width and x > 0.02:  # wrap
            t.remove()
            x, y = 0.02, y - line_h
            t = fig.text(x, y, w, fontsize=13, va="center",
                         bbox=dict(boxstyle="round,pad=0.25", fc=color, ec="none"))
            bb = t.get_window_extent(renderer=renderer).transformed(fig.transFigure.inverted())
        x += bb.width + 0.012
    fig.text(0.02, 0.93, title, fontsize=10, family="DejaVu Sans")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def html_highlight(words, attrs):
    finite = np.nan_to_num(attrs, nan=0.0)
    scale = max(np.abs(finite).max(), 1e-6)
    spans = []
    for w, v in zip(words, finite):
        a = round(min(abs(v) / scale, 1.0) * 0.8, 2)
        rgb = "36,113,163" if v > 0 else "192,57,43"
        spans.append(f'<span style="background: rgba({rgb},{a}); padding: 1px 3px; border-radius: 3px">{w}</span>')
    return " ".join(spans)


def pick_examples(texts_df, max_words=25):
    """Deterministic, readable examples: most confident correct / wrong in each direction."""
    short = texts_df[texts_df["n_words"].between(3, max_words)]
    picks = []
    for name, cond, asc in (
        ("correct_positive", (short.true_label == 1) & (short.pred_label == 1), False),
        ("correct_negative", (short.true_label == 0) & (short.pred_label == 0), True),
        ("false_positive", (short.true_label == 0) & (short.pred_label == 1), False),
        ("false_negative", (short.true_label == 1) & (short.pred_label == 0), True),
    ):
        sub = short[cond].sort_values("logodds", ascending=asc).head(2)
        picks += [(f"{name}_{r.test_row}", r.test_row) for r in sub.itertuples()]
    return picks


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description="Integrated Gradients for TiRoBERTa.")
    parser.add_argument("--run", default=DEFAULT_RUN)
    parser.add_argument("--split", choices=SPLITS.keys(), default="gold_dev")
    parser.add_argument("--n-steps", type=int, default=50)
    parser.add_argument("--limit", type=int, default=None, help="Only the first N texts (testing).")
    parser.add_argument("--min-count", type=int, default=5, help="Min. texts per word for the global ranking.")
    args = parser.parse_args()

    out = ROOT / "results/explainability" / f"ig_{args.run}"
    (out / "examples").mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(SPLITS[args.split], sep=";", encoding="utf-8-sig")
    if args.limit:
        data = data.head(args.limit)

    model, tokenizer, device = load_model(args.run)
    model.zero_grad()
    forward = make_forward(model)
    lig = LayerIntegratedGradients(forward, model.get_input_embeddings())

    text_rows, word_rows = [], []
    start = time.time()
    for i, r in enumerate(data.itertuples(), start=1):
        a, _, word_attr, f_x, f_b, delta = explain_text(r.text, lig, forward, tokenizer, device, args.n_steps)
        text_rows.append({
            "test_row": r.test_row,
            "true_label": r.label,
            "pred_label": int(f_x > 0),
            "p_positive": float(1 / (1 + np.exp(-f_x))),
            "logodds": f_x,
            "baseline_logodds": f_b,
            "attr_sum": float(np.nansum(word_attr)),
            "convergence_delta": delta,
            "n_words": len(a.words),
            "truncated_words": a.truncated_words,
        })
        word_rows += [
            {"test_row": r.test_row, "word_index": j, "word": w, "attribution": v}
            for j, (w, v) in enumerate(zip(a.words, word_attr))
        ]
        if i % 100 == 0 or i == len(data):
            print(f"  {i}/{len(data)} texts  ({time.time() - start:.0f}s)", flush=True)

    texts_df = pd.DataFrame(text_rows)
    words_df = pd.DataFrame(word_rows)
    texts_df.to_csv(out / "texts.csv", index=False, encoding="utf-8-sig")
    words_df.to_csv(out / "words.csv", index=False, encoding="utf-8-sig")

    # Global view: average the word's attribution over the texts it appears in.
    per_text = words_df.dropna(subset=["attribution"]).groupby(["word", "test_row"])["attribution"].sum().reset_index()
    global_df = per_text.groupby("word")["attribution"].agg(n_texts="count", mean_attr="mean", total_attr="sum").reset_index()
    global_df = global_df[global_df["n_texts"] >= args.min_count].sort_values("mean_attr")
    global_df.to_csv(out / "global_words.csv", index=False, encoding="utf-8-sig")
    plot_global(global_df, out / "global_top_words.png")

    # Example figures + an Obsidian-ready markdown file with coloured words.
    md = ["# IG examples (TiRoBERTa)\n", "Blue = pushes toward positive, red = toward negative.\n"]
    for name, row in pick_examples(texts_df):
        t = texts_df[texts_df.test_row == row].iloc[0]
        w = words_df[words_df.test_row == row].sort_values("word_index")
        title = (f"{name}  |  true={'pos' if t.true_label else 'neg'}  "
                 f"pred={'pos' if t.pred_label else 'neg'}  P(pos)={t.p_positive:.2f}")
        plot_example(w["word"].tolist(), w["attribution"].to_numpy(), title, out / "examples" / f"{name}.png")
        md += [f"\n### {name}\n", f"`{title}`\n\n", html_highlight(w['word'].tolist(), w['attribution'].to_numpy()) + "\n"]
    (out / "examples.md").write_text("".join(md), encoding="utf-8")

    rel_delta = (texts_df.convergence_delta.abs() / (texts_df.logodds - texts_df.baseline_logodds).abs().clip(lower=1e-6))
    summary = {
        "run": args.run, "split": args.split, "n_texts": len(texts_df), "n_steps": args.n_steps,
        "seconds": round(time.time() - start, 1),
        "median_abs_convergence_delta": float(texts_df.convergence_delta.abs().median()),
        "median_relative_delta": float(rel_delta.median()),
        "share_relative_delta_below_5pct": float((rel_delta < 0.05).mean()),
        "accuracy_vs_gold": float((texts_df.true_label == texts_df.pred_label).mean()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Saved to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
