
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lime.lime_text import LimeTextExplainer


# Configure fonts to support Tigrinya (Ge'ez/Fidel).
plt.rcParams["font.family"] = ["Noto Sans Ethiopic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# Project paths
ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT_DIR / "models" / "tfidf_logistic_regression.joblib"
TEST_PATH = ROOT_DIR / "data" / "processed" / "test_clean.csv"
OUTPUT_DIR = ROOT_DIR / "results" / "lime"

RANDOM_SEED = 42
NUM_FEATURES = 12
NUM_SAMPLES = 3000


def apply_tigrinya_font(fig):
    """Apply the configured font to all plot text."""
    for ax in fig.axes:
        for text in (
            list(ax.get_xticklabels())
            + list(ax.get_yticklabels())
            + [ax.xaxis.label, ax.yaxis.label, ax.title]
        ):
            text.set_fontfamily(
                ["Noto Sans Ethiopic", "DejaVu Sans"]
            )

        legend = ax.get_legend()
        if legend is not None:
            for text in legend.get_texts():
                text.set_fontfamily(
                    ["Noto Sans Ethiopic", "DejaVu Sans"]
                )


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

    if not set(y_true).issubset(set(classes)):
        raise ValueError(
            "Test labels do not match the model's classes."
        )

    political_pattern = r"(?<!\S)(?:ኢሰያስ|ህግደፍ)(?!\S)"
    political = texts.str.contains(
        political_pattern,
        regex=True,
        na=False,
    ).to_numpy()

    masks = {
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

    all_weights = []
    example_records = []

    for group_name, mask in masks.items():
        candidate_indices = np.flatnonzero(mask)

        if len(candidate_indices) == 0:
            print(f"Skipping {group_name}: no examples found.")
            continue

        # Select the most confident example in each group.
        candidate_classes = [
            classes.index(predictions[i])
            for i in candidate_indices
        ]
        confidences = probabilities[
            candidate_indices, candidate_classes
        ]
        idx = int(
            candidate_indices[np.argmax(confidences)]
        )

        text = texts.iloc[idx]
        true_label = int(y_true[idx])
        predicted_label = int(predictions[idx])
        class_index = classes.index(predicted_label)
        confidence = float(probabilities[idx, class_index])

        print(f"\nGroup: {group_name}")
        print(f"Test row: {idx}")
        print(f"True label: {true_label}")
        print(f"Predicted label: {predicted_label}")
        print(f"Confidence: {confidence:.4f}")
        print(f"Text: {text}")

        explanation = explainer.explain_instance(
            text_instance=text,
            classifier_fn=model.predict_proba,
            labels=[class_index],
            num_features=NUM_FEATURES,
            num_samples=NUM_SAMPLES,
        )

        weights = explanation.as_list(label=class_index)

        for feature, weight in weights:
            all_weights.append({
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

        # Generate and save the explanation figure.
        fig = explanation.as_pyplot_figure(label=class_index)
        apply_tigrinya_font(fig)
        fig.tight_layout()

        fig.savefig(
            OUTPUT_DIR / f"{group_name}_{idx}.png",
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(fig)

        print("Local feature weights:")
        for feature, weight in weights:
            print(f"  {feature}: {weight:+.4f}")

    pd.DataFrame(all_weights).to_csv(
        OUTPUT_DIR / "lime_feature_weights.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(example_records).to_csv(
        OUTPUT_DIR / "lime_examples.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(f"\nOutputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
