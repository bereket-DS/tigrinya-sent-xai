# TigrinyaSent-XAI Progress Summary

## Project status

The project is in the implementation and analysis phase. A working baseline sentiment-classification pipeline has been built, the model has been trained and saved, and multiple explainability workflows have been implemented to inspect how the model makes decisions on Tigrinya text.

## What has been completed

### 1. Project structure and data pipeline

The repository includes the core project scaffolding and data-processing scripts for preparing Tigrinya sentiment data:

- [src/data/explore_dataset.py](src/data/explore_dataset.py)
- [src/data/prepare_dataset.py](src/data/prepare_dataset.py)
- [src/data/clean_comments.py](src/data/clean_comments.py)
- [src/data/youtube_comments.py](src/data/youtube_comments.py)

These scripts support dataset exploration, cleaning, and preparation for modeling.

### 2. Baseline model implementation

The baseline model uses a TF-IDF + Logistic Regression pipeline, implemented in [src/models/train_baseline.py](src/models/train_baseline.py).

The model pipeline includes:

- TF-IDF vectorization with character/word n-grams
- Logistic Regression classifier
- train/test split using processed data
- evaluation metrics including accuracy, precision, recall, F1-score, classification report, and confusion matrix
- model serialization to [models/tfidf_logistic_regression.joblib](models/tfidf_logistic_regression.joblib)

This is the main working model artifact currently saved in the project.

### 3. Model interpretation and feature analysis

A set of explainability and feature-analysis scripts are already in place, including:

- [src/explainability/analyze_coefficients.py](src/explainability/analyze_coefficients.py)
- [src/explainability/explain_with_shap.py](src/explainability/explain_with_shap.py)
- [src/explainability/explain_with_lime.py](src/explainability/explain_with_lime.py)
- [src/explainability/term_specific_deletion.py](src/explainability/term_specific_deletion.py)
- [src/explainability/validate_features.py](src/explainability/validate_features.py)
- [src/explainability/political_feature_ablation.py](src/explainability/political_feature_ablation.py)
- [src/explainability/counterfactual_deletion_analysis.py](src/explainability/counterfactual_deletion_analysis.py)
- [src/explainability/analyze_political_subgroup.py](src/explainability/analyze_political_subgroup.py)

These scripts are aimed at:

- ranking the strongest positive and negative sentiment features
- computing SHAP and LIME explanations
- testing feature importance stability
- analyzing counterfactual behavior
- examining subgroup-specific effects and political content patterns

### 4. Results artifacts generated

The project has already produced output files in [results](results), including:

- [results/all_feature_coefficients.csv](results/all_feature_coefficients.csv)
- [results/top_positive_features.csv](results/top_positive_features.csv)
- [results/top_negative_features.csv](results/top_negative_features.csv)
- [results/baseline_feature_coefficients.png](results/baseline_feature_coefficients.png)
- [results/shap](results/shap)
- [results/lime](results/lime)
- [results/counterfactual_political_analysis.csv](results/counterfactual_political_analysis.csv)
- [results/political_feature_ablation.csv](results/political_feature_ablation.csv)
- [results/term_specific_deletion_summary.csv](results/term_specific_deletion_summary.csv)

These outputs represent the current analysis stage of the project and show that model interpretation work is already active and producing evidence.

### 5. Domain and research framing

The project’s research direction is clearly defined in [README.md](README.md):

- build an interpretable sentiment analysis system for Tigrinya
- compare baseline and transformer-based approaches
- use explainability methods to understand predictions
- investigate counterfactual explanations and model faithfulness

## Current state

The system currently has:

- a trained baseline model
- processed data and model artifacts
- explainability scripts and generated result files
- clear documentation of the overall research objective

## Planned next steps

The remaining work is aligned with the project goals in the README and includes:

1. improving or replacing the baseline with a transformer-based model
2. evaluating transformer performance against the TF-IDF baseline
3. expanding SHAP/LIME/Integrated Gradients comparisons
4. validating feature faithfulness and robustness
5. preparing final analysis and reporting of findings

## Summary

So far, the project has progressed from data preparation into a working baseline modeling and explainability pipeline. The repository contains trained model artifacts, result files, and multiple scripts for interpreting the model’s decisions, which means the core research groundwork is already in place.
