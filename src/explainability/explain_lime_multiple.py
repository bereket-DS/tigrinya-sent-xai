
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from lime.lime_text import LimeTextExplainer


# Tigrinya / Ge'ez font
plt.rcParams["font.family"] = [
    "Noto Sans Ethiopic",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT_DIR / "models" / "tfidf_logistic_regression.joblib"
TEST_PATH = ROOT_DIR / "data" / "processed" / "test_clean.csv"
OUTPUT_DIR = ROOT_DIR / "results" / "lime_expanded"

RANDOM_SEED = 42
N_PER_GROUP = 5
NUM_FEATURES = 12
NUM_SAMPLES = 3000


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = joblib.load(MODEL_PATH)

    test = pd.read_csv(
        TEST_PATH,
        sep=";",
        encoding="utf-8-sig",
    )

    required = {"text", "label"}
    missing = required - set(test.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {missing}. "
            f"Found columns: {test.columns.tolist()}"
        )

    test = test.dropna(subset=["label"]).copy()
    test["text"] = test["text"].fillna("").astype(str)
    test["label"] = pd.to_numeric(
        test["label"], errors="raise"
    ).astype(int)
    test = test.reset_index(drop=True)

    y_true = test["label"].to_numpy()
    texts = test["text"]

    predictions = model.predict(texts.tolist())
    probabilities = model.predict_proba(texts.tolist())
    classes = list(model.classes_)

    political_pattern = r"(?<!\S)(?:ኢሰያስ|ህግደፍ)(?!\S)"
    political = texts.str.contains(
        political_pattern,
        regex=True,
        na=False,
    ).to_numpy()

    groups = {
        "correct_positive": (
            (y_true == 1) & (predictions == 1)
        ),
        "correct_negative": (
            (y_true == 0) & (predictions == 0)
        ),
        "incorrect": y_true != predictions,
        "political": political,
        "non_political": ~political,
    }

    explainer = LimeTextExplainer(
        class_names=[str(c) for c in classes],
        random_state=RANDOM_SEED,
        bow=True,
    )

    weight_records = []
    example_records = []

    for group_name, mask in groups.items():
        candidates = test.index[mask].to_numpy()

        if len(candidates) == 0:
            print(f"Skipping {group_name}: no examples.")
            continue

        # Deterministic random sample, not just the most
        # confident examples in each group.
        selected = (
            pd.Series(candidates)
            .sample(
                n=min(N_PER_GROUP, len(candidates)),
                random_state=RANDOM_SEED,
            )
            .tolist()
        )

        print(
            f"\n{group_name}: explaining "
            f"{len(selected)} of {len(candidates)} examples"
        )

        for idx in selected:
            text = texts.iloc[idx]
            true_label = int(y_true[idx])
            predicted_label = int(predictions[idx])
            class_index = classes.index(predicted_label)
            confidence = float(
                probabilities[idx, class_index]
            )

            print(
                f"\nRow={idx}, true={true_label}, "
                f"predicted={predicted_label}, "
                f"confidence={confidence:.4f}"
            )
            print(f"Text: {text}")

            explanation = explainer.explain_instance(
                text_instance=text,
                classifier_fn=model.predict_proba,
                labels=[class_index],
                num_features=NUM_FEATURES,
                num_samples=NUM_SAMPLES,
            )

            weights = explanation.as_list(
                label=class_index
            )

            for feature, weight in weights:
                weight_records.append({
                    "group": group_name,
                    "test_index": idx,
                    "true_label": true_label,
                    "predicted_label": predicted_label,
                    "prediction_confidence": confidence,
                    "feature": feature,
                    "lime_weight": weight,
                })

            example_records.append({
                "group": group_name,
                "test_index": idx,
                "text": text,
                "true_label": true_label,
                "predicted_label": predicted_label,
                "prediction_confidence": confidence,
                "correct": true_label == predicted_label,
                "political_term_present": bool(political[idx]),
            })

            fig = explanation.as_pyplot_figure(
                label=class_index
            )

            # Apply the Tigrinya font to plot labels.
            for ax in fig.axes:
                for label in (
                    list(ax.get_xticklabels())
                    + list(ax.get_yticklabels())
                ):
                    label.set_fontfamily(
                        ["Noto Sans Ethiopic", "DejaVu Sans"]
                    )

                ax.xaxis.label.set_fontfamily(
                    ["Noto Sans Ethiopic", "DejaVu Sans"]
                )
                ax.yaxis.label.set_fontfamily(
                    ["Noto Sans Ethiopic", "DejaVu Sans"]
                )
                ax.title.set_fontfamily(
                    ["Noto Sans Ethiopic", "DejaVu Sans"]
                )

            fig.tight_layout()
            fig.savefig(
                OUTPUT_DIR / f"{group_name}_{idx}.png",
                dpi=200,
                bbox_inches="tight",
            )
            plt.close(fig)

    pd.DataFrame(weight_records).to_csv(
        OUTPUT_DIR / "lime_feature_weights.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(example_records).to_csv(
        OUTPUT_DIR / "lime_examples.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nFinished.")
    print(f"Examples explained: {len(example_records)}")
    print(f"Output directory: {OUTPUT_DIR}")
    print("Saved lime_examples.csv")
    print("Saved lime_feature_weights.csv")


if __name__ == "__main__":
    main()
