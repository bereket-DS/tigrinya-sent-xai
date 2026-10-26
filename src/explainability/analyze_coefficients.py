
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.family"] = ["Noto Sans Ethiopic", "DejaVu Sans"]
# Project paths
ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT_DIR / "models" / "tfidf_logistic_regression.joblib"
RESULTS_DIR = ROOT_DIR / "results"

TOP_N = 30


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load the already-trained TF-IDF + Logistic Regression pipeline
    model = joblib.load(MODEL_PATH)

    # Access the fitted pipeline components
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    feature_names = vectorizer.get_feature_names_out()
    classes = classifier.classes_

    if classifier.coef_.shape[0] != 1:
        raise ValueError(
            "This script expects a binary Logistic Regression classifier."
        )

    # In binary sklearn Logistic Regression, coef_[0] points
    # toward classes_[1] and away from classes_[0].
    coefficients = classifier.coef_[0]

    # Prefer label 1 as positive when the dataset uses 0/1 labels.
    if 1 in classes:
        positive_class = 1
    else:
        positive_class = classes[1]

    if positive_class == classes[1]:
        positive_coefficients = coefficients
    else:
        positive_coefficients = -coefficients

    # Sort features by their coefficient for positive sentiment.
    order = np.argsort(positive_coefficients)

    negative_indices = order[:TOP_N]
    positive_indices = order[-TOP_N:][::-1]

    positive_df = pd.DataFrame({
        "feature": feature_names[positive_indices],
        "coefficient": positive_coefficients[positive_indices],
    })

    negative_df = pd.DataFrame({
        "feature": feature_names[negative_indices],
        "coefficient": positive_coefficients[negative_indices],
    }).sort_values("coefficient", ascending=True)

    # Export feature rankings
    positive_path = RESULTS_DIR / "top_positive_features.csv"
    negative_path = RESULTS_DIR / "top_negative_features.csv"

    positive_df.to_csv(positive_path, index=False)
    negative_df.to_csv(negative_path, index=False)

    # Export all learned coefficients for further analysis
    all_features = pd.DataFrame({
        "feature": feature_names,
        "coefficient": positive_coefficients,
    }).sort_values("coefficient", ascending=False)

    all_features.to_csv(
        RESULTS_DIR / "all_feature_coefficients.csv",
        index=False,
    )

    # Plot the strongest features in each direction
    plot_df = pd.concat(
        [negative_df, positive_df],
        ignore_index=True,
    ).drop_duplicates(subset="feature")

    plot_df = plot_df.sort_values("coefficient")

    height = max(8, len(plot_df) * 0.25)
    fig, ax = plt.subplots(figsize=(11, height))

    ax.barh(
        plot_df["feature"],
        plot_df["coefficient"],
    )
    ax.axvline(0, linewidth=1)
    ax.set_xlabel("Logistic Regression coefficient")
    ax.set_ylabel("TF-IDF feature")
    ax.set_title(
        f"Top {TOP_N} Negative and Positive Sentiment Features"
    )

    fig.tight_layout()
    plot_path = RESULTS_DIR / "baseline_feature_coefficients.png"
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"Classifier classes: {classes}")
    print(f"Positive class: {positive_class}")
    print(f"Features analyzed: {len(feature_names)}")

    print("\nTop positive sentiment features:")
    print(positive_df.to_string(index=False))

    print("\nTop negative sentiment features:")
    print(negative_df.to_string(index=False))

    print("\nSaved results:")
    print(f"  {positive_path}")
    print(f"  {negative_path}")
    print(f"  {RESULTS_DIR / 'all_feature_coefficients.csv'}")
    print(f"  {plot_path}")


if __name__ == "__main__":
    main()
