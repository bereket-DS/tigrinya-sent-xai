"""
Error analysis on gold_dev (797 human-labeled texts) for TF-IDF, TiRoBERTa (seed 13)
and the final ensemble.

1. Error rate by automatically detectable text properties (with 95 % Wilson CIs).
   The word lists below are HEURISTICS and should be checked by a Tigrinya speaker.
2. "Misleading words": for each TiRoBERTa error, the words SHAP says pushed the model
   toward its wrong answer (SHAP passed the faithfulness test, see faithfulness.py).
3. A review sheet of the most confident errors for manual labeling
   (sarcasm, mixed sentiment, wrong gold label, ...), which cannot be detected automatically.

Needs: results of train_tfidf.py, train_transformer.py (seed 13), ensemble.py and
src/explainability/shap_compare.py.

    python src/evaluation/error_analysis.py
"""

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/error_analysis"
plt.rcParams["font.family"] = ["Noto Sans Ethiopic", "DejaVu Sans"]

PREDICTIONS = {
    "TF-IDF": "results/baseline/tfidf_lr/tfidf_lr_test_predictions.csv",
    "TiRoBERTa": "results/transformer/tiroberta_E_seed13/tiroberta_E_seed13_test_predictions.csv",
    "Ensemble": "results/ensemble/tfidf_tiroberta_E3/tfidf_tiroberta_E3_test_predictions.csv",
}

# ---- heuristic word lists (substring match, so prefixes like ን-/ብ-/ኣብ- are covered) ----
POLITICAL = ["ኢሰያስ", "ህግደፍ", "ወያነ", "ሻዕብያ", "ሻዕቢያ", "ኤርትራ", "ኢትዮጵያ", "ኢትዮጲያ",
             "ትግራይ", "ትግራዋይ", "ተጋሩ", "ኣማሓራ", "መንግስቲ", "ኣብይ", "ደርጊ"]
NEGATION_WORDS = {"የለን", "የብሉን", "የብለይን", "የብልናን", "ኣይፋል", "ኣይኮነን", "ኣይኮንኩን"}
AMHARIC = {"ነው", "በጣም", "የኔ", "ነህ", "ናት", "ናችሁ", "አንተ", "እኔ", "ይሄ", "ቆንጆ", "ጎበዝ", "እንዴት", "አይደለም"}


def is_negated(word):
    # Tigrinya negation: ኣይ...ን circumfix (ኣይፈትዎን), relative ዘይ- (ዘይብሉ), and existential forms.
    return word in NEGATION_WORDS or (word.startswith("ኣይ") and word.endswith("ን") and len(word) > 3) \
        or word.startswith("ዘይ")


FLAGS = {
    "political / national term": lambda ws, t: any(p in t for p in POLITICAL),
    "negation marker": lambda ws, t: any(is_negated(w) for w in ws),
    "elongation / laughter": lambda ws, t: re.search(r"(.)\1\1", t) is not None,
    "Amharic marker": lambda ws, t: any(w in AMHARIC for w in ws),
    "long text (> 40 words)": lambda ws, t: len(ws) > 40,
}
LENGTH_BINS = [(1, 5), (6, 10), (11, 20), (21, 40), (41, 10_000)]


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def rate_row(group, model, subset, err):
    k, n = int(err[subset].sum()), int(subset.sum())
    lo, hi = wilson(k, n)
    return {"group": group, "model": model, "n": n, "errors": k, "error_rate": k / n if n else np.nan,
            "ci_low": lo, "ci_high": hi}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = pd.read_csv(ROOT / "data/processed/gold/gold_dev.csv", sep=";", encoding="utf-8-sig")
    dev["text"] = dev["text"].map(lambda t: " ".join(str(t).split()))
    words = dev["text"].str.split()

    df = dev[["test_row", "text", "label"]].copy()
    df["n_words"] = words.str.len()
    for name, path in PREDICTIONS.items():
        p = pd.read_csv(ROOT / path, sep=";", encoding="utf-8-sig").iloc[dev.test_row.to_numpy()]
        df[f"pred_{name}"] = p["predicted_label"].to_numpy()
        df[f"p_pos_{name}"] = p["positive_proba"].to_numpy()
        df[f"err_{name}"] = (df[f"pred_{name}"] != df["label"]).astype(int)
    df["models_disagree"] = (df["pred_TF-IDF"] != df["pred_TiRoBERTa"]).astype(int)
    for flag, fn in FLAGS.items():
        df[flag] = [int(fn(ws, t)) for ws, t in zip(words, df.text)]

    # ---- 1. error rates by group ----
    rows = []
    for model in PREDICTIONS:
        err = df[f"err_{model}"]
        rows.append(rate_row("ALL", model, pd.Series(True, index=df.index), err))
        for lo, hi in LENGTH_BINS:
            label = f"{lo}-{hi} words" if hi < 10_000 else f"{lo}+ words"
            rows.append(rate_row(f"length {label}", model, df.n_words.between(lo, hi), err))
        for flag in FLAGS:
            rows.append(rate_row(flag, model, df[flag] == 1, err))
            rows.append(rate_row(f"  (without: {flag})", model, df[flag] == 0, err))
        rows.append(rate_row("TF-IDF and TiRoBERTa disagree", model, df.models_disagree == 1, err))
        rows.append(rate_row("TF-IDF and TiRoBERTa agree", model, df.models_disagree == 0, err))
        rows.append(rate_row("true label negative", model, df.label == 0, err))
        rows.append(rate_row("true label positive", model, df.label == 1, err))
    rates = pd.DataFrame(rows)
    rates.round(4).to_csv(OUT / "error_rates.csv", index=False)

    # ---- 2. misleading words (TiRoBERTa SHAP) ----
    w = pd.read_csv(ROOT / "results/explainability/shap_compare/words.csv", encoding="utf-8-sig")
    w = w.merge(df[["test_row", "label", "pred_TiRoBERTa", "err_TiRoBERTa"]], on="test_row")
    # attribution toward the PREDICTED class (positive = supports the prediction)
    w["toward_pred"] = np.where(w.pred_TiRoBERTa == 1, w.shap_tiroberta, -w.shap_tiroberta)
    errs = w[w.err_TiRoBERTa == 1]
    top_mislead = (errs.sort_values("toward_pred", ascending=False).groupby("test_row").head(2))
    top_mislead = top_mislead[top_mislead.toward_pred > 0]
    mislead = (top_mislead.groupby(["word", "pred_TiRoBERTa"]).size().reset_index(name="n_errors")
               .sort_values("n_errors", ascending=False))
    mislead["pushed_toward"] = mislead.pred_TiRoBERTa.map({0: "negative", 1: "positive"})
    mislead["political_term"] = mislead.word.map(lambda x: int(any(p in x for p in POLITICAL)))
    mislead.drop(columns="pred_TiRoBERTa").to_csv(OUT / "misleading_words.csv", index=False, encoding="utf-8-sig")
    top_words = top_mislead.groupby("test_row")["word"].apply(lambda s: " · ".join(s))

    # ---- 3. review sheet: most confident ensemble / TiRoBERTa errors ----
    df["conf_wrong_TiRoBERTa"] = np.where(df.label == 1, 1 - df.p_pos_TiRoBERTa, df.p_pos_TiRoBERTa)
    df["conf_wrong_Ensemble"] = np.where(df.label == 1, 1 - df.p_pos_Ensemble, df.p_pos_Ensemble)
    df["all_models_wrong"] = df[[f"err_{m}" for m in PREDICTIONS]].min(axis=1)
    review = df[(df.err_Ensemble == 1) | (df.err_TiRoBERTa == 1)].copy()
    review["misleading_words_TiRoBERTa"] = review.test_row.map(top_words).fillna("")
    review["auto_flags"] = review.apply(lambda r: ", ".join(f for f in FLAGS if r[f]), axis=1)
    review["gold"] = review.label.map({0: "neg", 1: "pos"})
    review = review.sort_values(["all_models_wrong", "conf_wrong_Ensemble"], ascending=False)
    cols = ["test_row", "gold", "pred_TF-IDF", "pred_TiRoBERTa", "pred_Ensemble", "all_models_wrong",
            "conf_wrong_Ensemble", "n_words", "auto_flags", "misleading_words_TiRoBERTa", "text"]
    sheet = review[cols].copy()
    sheet["your_category"] = ""   # sarcasm/irony · mixed · gold label wrong · negation · topic/political · other
    sheet["your_note"] = ""
    sheet.round(3).to_csv(OUT / "error_review_sheet.csv", index=False, encoding="utf-8-sig")

    # ---- figure: error rate by length and by flag ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    colors = {"TF-IDF": "#7f8c8d", "TiRoBERTa": "#d68910", "Ensemble": "#2471a3"}
    length_groups = [g for g in rates.group.unique() if g.startswith("length")]
    flag_groups = list(FLAGS) + ["TF-IDF and TiRoBERTa disagree"]
    for ax, groups, title in ((axes[0], length_groups, "Error rate by text length"),
                              (axes[1], flag_groups, "Error rate by text property")):
        x = np.arange(len(groups))
        for i, model in enumerate(PREDICTIONS):
            r = rates[(rates.model == model)].set_index("group").loc[groups]
            ax.bar(x + (i - 1) * 0.27, r.error_rate, 0.27, color=colors[model], label=model,
                   yerr=[r.error_rate - r.ci_low, r.ci_high - r.error_rate], capsize=2, error_kw={"lw": 0.7})
        overall = rates[(rates.group == "ALL") & (rates.model == "Ensemble")].error_rate.iloc[0]
        ax.axhline(overall, color="#2471a3", ls=":", lw=1)
        n = rates[(rates.model == "Ensemble")].set_index("group").loc[groups, "n"]
        ax.set_xticks(x, [f"{g.replace('length ', '')}\n(n={k})" for g, k in zip(groups, n)], fontsize=8,
                      rotation=0 if ax is axes[0] else 25, ha="center" if ax is axes[0] else "right")
        ax.set_title(title)
        ax.set_ylabel("error rate (95 % CI)")
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(OUT / "error_rates.png", dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 220)
    show = rates[~rates.group.str.startswith("  (")].pivot(index="group", columns="model", values="error_rate")
    show["n"] = rates[rates.model == "Ensemble"].set_index("group")["n"]
    print(show.loc[[g for g in rates.group.unique() if not g.startswith("  (")]].round(3).to_string())
    print(f"\nTiRoBERTa errors: {int(df.err_TiRoBERTa.sum())}; all three models wrong: {int(df.all_models_wrong.sum())}")
    print("\nMost frequent misleading words (TiRoBERTa errors, SHAP):")
    print(mislead.head(20).to_string(index=False))
    print(f"\nSaved to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
