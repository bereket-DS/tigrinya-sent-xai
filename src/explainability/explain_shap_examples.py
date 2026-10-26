
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
import shap


# --------------------------------------------------
# 1. Paths and font configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models/tfidf_logistic_regression.joblib"
TEST_PATH = ROOT / "data/processed/test_clean.csv"
OUT_DIR = ROOT / "results/shap/local"

OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = [
    "Noto Sans Ethiopic",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

RANDOM_SEED = 42
BACKGROUND_SIZE = 100

# --------------------------------------------------
# 2. Load the saved model and test data
# --------------------------------------------------

model = joblib.load(MODEL_PATH)
vectorizer = model.named_steps["tfidf"]
classifier = model.named_steps["classifier"]

df = pd.read_csv(
    TEST_PATH,
    sep=";",
    encoding="utf-8-sig",
)

texts = df["text"].fillna("").astype(str)
y_true = df["label"].astype(int).to_numpy()

X = vectorizer.transform(texts)
predictions = classifier.predict(X)
probabilities = classifier.predict_proba(X)

classes = list(classifier.classes_)
positive_class = 1

positive_column = classes.index(positive_class)
positive_prob = probabilities[:, positive_column]

# --------------------------------------------------
# 3. Choose four representative examples
# --------------------------------------------------

correct_positive = np.where(
    (y_true == 1) & (predictions == 1)
)[0]

correct_negative = np.where(
    (y_true == 0) & (predictions == 0)
)[0]

incorrect = np.where(y_true != predictions)[0]

political_mask = texts.str.contains(
    r"(?<!\S)(?:ህግደፍ|ኢሰያስ)(?!\S)",
    regex=True,
    na=False,
).to_numpy()

political = np.where(political_mask)[0]

rng = np.random.default_rng(RANDOM_SEED)


def choose_one(indices, description, preferred=None):
    """Choose one example, optionally preferring a useful case."""
    if preferred is not None:
        preferred = np.asarray(
            [i for i in preferred if i in set(indices)]
        )
        if len(preferred):
            indices = preferred

    if len(indices) == 0:
        print(f"WARNING: No example available for {description}")
        return None

    return int(rng.choice(indices))


political_incorrect = political[
    y_true[political] != predictions[political]
] if len(political) else np.array([], dtype=int)

selected = [
    ("correct_positive", choose_one(
        correct_positive, "correct positive"
    )),
    ("correct_negative", choose_one(
        correct_negative, "correct negative"
    )),
    ("incorrect", choose_one(
        incorrect, "incorrect prediction"
    )),
    ("political", choose_one(
        political, "political example",
        preferred=political_incorrect,
    )),
]

selected = [
    (name, index)
    for name, index in selected
    if index is not None
]

# --------------------------------------------------
# 4. Build the SHAP explainer
# --------------------------------------------------

background_size = min(BACKGROUND_SIZE, X.shape[0])

background_indices = rng.choice(
    X.shape[0],
    size=background_size,
    replace=False,
)

explainer = shap.LinearExplainer(
    classifier,
    X[background_indices],
)

feature_names = vectorizer.get_feature_names_out()

# --------------------------------------------------
# 5. Explain each selected example
# --------------------------------------------------

records = []

for name, index in selected:
    print("\n" + "=" * 70)
    print("Example group:", name)
    print("Test index:", index)
    print("Text:", texts.iloc[index])
    print("True label:", y_true[index])
    print("Predicted label:", predictions[index])
    print("Probability of class 1:", round(
        float(positive_prob[index]), 4
    ))

    # Explain one sparse TF-IDF row.
    row = X[index]
    explanation = explainer(row)

    values = np.asarray(explanation.values).reshape(-1)

    # Only present TF-IDF features are relevant to this text.
    present_indices = row.indices
    present_values = values[present_indices]

    # Rank features by absolute SHAP contribution.
    order = np.argsort(np.abs(present_values))[::-1]
    top_order = order[:15]

    top_indices = present_indices[top_order]
    top_values = values[top_indices]

    print("\nTop SHAP contributions:")
    for feature_index, shap_value in zip(
        top_indices, top_values
    ):
        print(
            f"{feature_names[feature_index]:<20} "
            f"{shap_value:+.5f}"
        )

    for feature_index, shap_value in zip(
        top_indices, top_values
    ):
        records.append({
            "group": name,
            "test_index": index,
            "text": texts.iloc[index],
            "true_label": int(y_true[index]),
            "predicted_label": int(predictions[index]),
            "probability_class_1": float(positive_prob[index]),
            "feature": feature_names[feature_index],
            "shap_value": float(shap_value),
        })

    # Plot top features for this example.
    plot_df = pd.DataFrame({
        "feature": feature_names[top_indices],
        "shap_value": top_values,
    }).sort_values("shap_value")

    fig, ax = plt.subplots(figsize=(10, 7))

    # Color represents the direction of the SHAP contribution.
    colors = [
        "tab:blue" if value < 0 else "tab:red"
        for value in plot_df["shap_value"]
    ]

    ax.barh(
        plot_df["feature"],
        plot_df["shap_value"],
        color=colors,
    )

    ax.axvline(0, linewidth=0.8)
    ax.set_xlabel("SHAP value (classifier decision score)")
    ax.set_title(
        f"{name} | true={y_true[index]}, "
        f"predicted={predictions[index]}"
    )

    for label in ax.get_yticklabels():
        label.set_fontfamily([
            "Noto Sans Ethiopic",
            "DejaVu Sans",
        ])

    fig.tight_layout()

    fig.savefig(
        OUT_DIR / f"{name}_{index}.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)

# --------------------------------------------------
# 6. Save all local explanations
# --------------------------------------------------

results = pd.DataFrame(records)

results.to_csv(
    OUT_DIR / "local_shap_contributions.csv",
    index=False,
    encoding="utf-8-sig",
)

print("\n" + "=" * 70)
print("Local SHAP explanations complete.")
print("Output directory:", OUT_DIR)
print("Saved contributions:", len(results))
print("Selected examples:", len(selected))
