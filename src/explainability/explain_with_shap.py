
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures without requiring a GUI

import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
import shap


# ============================================================
# 1. Paths and configuration
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "models/tfidf_logistic_regression.joblib"
TEST_PATH = ROOT / "data/processed/test_clean.csv"
OUT_DIR = ROOT / "results/shap"

OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
BACKGROUND_SIZE = 100
EXPLAIN_SIZE = 200
TOP_N_FEATURES = 20

# Tigrinya / Ethiopic font support
plt.rcParams["font.family"] = [
    "Noto Sans Ethiopic",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


# ============================================================
# 2. Load model and test data
# ============================================================

print("Loading model...")

model = joblib.load(MODEL_PATH)

# Your saved model is a Pipeline with steps:
# tfidf -> classifier
vectorizer = model.named_steps["tfidf"]
classifier = model.named_steps["classifier"]

print("Model type:", type(model).__name__)
print("Pipeline steps:", list(model.named_steps.keys()))

print("\nLoading test dataset...")

test_df = pd.read_csv(
    TEST_PATH,
    sep=";",
    encoding="utf-8-sig",
)

required_columns = {"text", "label"}

if not required_columns.issubset(test_df.columns):
    raise ValueError(
        f"Test dataset must contain columns: {required_columns}. "
        f"Found: {list(test_df.columns)}"
    )

X_text = test_df["text"].fillna("").astype(str)
y_true = test_df["label"].astype(int).to_numpy()

# Transform text with the already-fitted TF-IDF vectorizer.
X = vectorizer.transform(X_text)

# Generate predictions with the existing classifier.
predictions = classifier.predict(X)

print("\nDataset information")
print("-------------------")
print("Test examples:", len(test_df))
print("Number of TF-IDF features:", X.shape[1])
print("Accuracy:", round(np.mean(predictions == y_true), 4))


# ============================================================
# 3. Select background and explanation samples
# ============================================================

rng = np.random.default_rng(RANDOM_SEED)

background_size = min(BACKGROUND_SIZE, X.shape[0])
explain_size = min(EXPLAIN_SIZE, X.shape[0])

background_indices = rng.choice(
    X.shape[0],
    size=background_size,
    replace=False,
)

# Use a separate random selection for explanation examples.
explain_indices = rng.choice(
    X.shape[0],
    size=explain_size,
    replace=False,
)

X_background = X[background_indices]
X_explain = X[explain_indices]

print("\nSHAP configuration")
print("------------------")
print("Background examples:", len(background_indices))
print("Examples to explain:", len(explain_indices))


# ============================================================
# 4. Calculate SHAP values
# ============================================================

print("\nInitializing SHAP LinearExplainer...")

explainer = shap.LinearExplainer(
    classifier,
    X_background,
)

print("Calculating SHAP values...")

shap_values = explainer(X_explain)

values = np.asarray(shap_values.values)

print("SHAP output shape:", values.shape)

# For binary Logistic Regression, SHAP normally returns
# (samples, features). Handle a possible class dimension too.
if values.ndim == 3:
    values = values[:, :, -1]

if values.ndim != 2:
    raise ValueError(
        f"Unexpected SHAP value dimensions: {values.shape}"
    )

feature_names = vectorizer.get_feature_names_out()

if values.shape[1] != len(feature_names):
    raise ValueError(
        "SHAP feature count does not match the TF-IDF vocabulary."
    )


# ============================================================
# 5. Save SHAP values and sample metadata
# ============================================================

np.save(
    OUT_DIR / "shap_values.npy",
    values,
)

np.save(
    OUT_DIR / "explained_test_indices.npy",
    explain_indices,
)

sample_metadata = pd.DataFrame({
    "test_index": explain_indices,
    "text": X_text.iloc[explain_indices].to_numpy(),
    "true_label": y_true[explain_indices],
    "predicted_label": predictions[explain_indices],
    "correct_prediction": (
        y_true[explain_indices]
        == predictions[explain_indices]
    ),
})

sample_metadata.to_csv(
    OUT_DIR / "explained_examples.csv",
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# 6. Global feature importance
# ============================================================

print("\nCalculating global feature importance...")

# Mean absolute SHAP value across explained examples.
# This measures the average magnitude of a feature's
# contribution to the classifier output.
mean_absolute_shap = np.abs(values).mean(axis=0)

# Mean signed SHAP value: direction of average contribution
# for this particular sample and reference background.
mean_shap = values.mean(axis=0)

global_summary = pd.DataFrame({
    "feature": feature_names,
    "mean_absolute_shap": mean_absolute_shap,
    "mean_shap": mean_shap,
})

global_summary = global_summary.sort_values(
    "mean_absolute_shap",
    ascending=False,
)

global_summary.to_csv(
    OUT_DIR / "global_feature_importance.csv",
    index=False,
    encoding="utf-8-sig",
)

print("\nTop 30 features by mean absolute SHAP value")
print("-------------------------------------------")

print(
    global_summary.head(30).to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)


# ============================================================
# 7. Plot global SHAP feature importance
# ============================================================

top = (
    global_summary.head(TOP_N_FEATURES)
    .sort_values("mean_absolute_shap")
)

fig, ax = plt.subplots(figsize=(11, 8))

ax.barh(
    top["feature"],
    top["mean_absolute_shap"],
)

ax.set_xlabel("Mean absolute SHAP value")
ax.set_ylabel("Tigrinya feature")
ax.set_title("Global SHAP Feature Importance")

# Explicitly apply the Ethiopic font to axis labels.
for label in ax.get_yticklabels():
    label.set_fontfamily(
        ["Noto Sans Ethiopic", "DejaVu Sans"]
    )

for label in ax.get_xticklabels():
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
    OUT_DIR / "global_feature_importance.png",
    dpi=200,
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# 8. Features pushing toward class 1 or class 0
# ============================================================

# For a binary Logistic Regression classifier, the linear SHAP
# values normally explain the decision score (log-odds).
# Positive SHAP values push toward class 1; negative values
# push toward class 0, assuming class 1 is the positive class.

directional_summary = pd.DataFrame({
    "feature": feature_names,
    "mean_shap": values.mean(axis=0),
    "mean_absolute_shap": np.abs(values).mean(axis=0),
})

toward_class_1 = directional_summary.sort_values(
    "mean_shap",
    ascending=False,
)

toward_class_0 = directional_summary.sort_values(
    "mean_shap",
    ascending=True,
)

toward_class_1.to_csv(
    OUT_DIR / "features_toward_class_1.csv",
    index=False,
    encoding="utf-8-sig",
)

toward_class_0.to_csv(
    OUT_DIR / "features_toward_class_0.csv",
    index=False,
    encoding="utf-8-sig",
)

print("\nTop 20 features pushing toward class 1")
print("--------------------------------------")
print(
    toward_class_1.head(20).to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)

print("\nTop 20 features pushing toward class 0")
print("--------------------------------------")
print(
    toward_class_0.head(20).to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)


# ============================================================
# 9. Summary
# ============================================================

print("\nSHAP experiment completed.")
print("Results saved in:", OUT_DIR)

print("\nGenerated files:")
for path in sorted(OUT_DIR.iterdir()):
    if path.is_file():
        print(" -", path.name)
