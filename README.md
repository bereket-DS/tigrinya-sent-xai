# TigrinyaSent-XAI

**Interpretable Sentiment Analysis for Tigrinya Social Media Text**

TigrinyaSent-XAI is a coursework research project on **binary sentiment classification for Tigrinya** — a low-resource language written in Ge'ez script — with a focus on explaining **why** a model makes each prediction and on **testing whether those explanations can be trusted**.

---

## Key results

**Models** — macro-F1 on a held-out, human-labeled test set (3,185 texts, evaluated once):

| Model | Macro-F1 | Δ vs TF-IDF [95 % CI] |
|---|---|---|
| **Ensemble: 0.70 · TF-IDF + 0.30 · TiRoBERTa** | **0.829** | **+2.2 [+1.1, +3.2]** |
| TiRoBERTa (Tigrinya-pretrained), mean of 3 seeds | 0.814 ± 0.007 | ≈ +0.7 |
| TF-IDF + Logistic Regression | 0.807 | — |
| TiRoBERTa selected on machine-labeled validation | 0.775 | −3.2 [−4.8, −1.7] |
| XLM-R base | 0.772 | −3.5 [−5.0, −2.0] |
| mBERT | 0.542 | −26.4 |

**Findings**

1. **Noisy supervision.** Training data is machine-labeled; the test set is human-labeled. Fitting the machine-labeled validation set better made human-label performance *worse*. Selecting checkpoints on a small human-labeled dev set gained ~4 F1 points.
2. **Models.** A Tigrinya-pretrained transformer matches but does not clearly beat TF-IDF; their errors are complementary, so a probability ensemble is significantly better than either.
3. **Tokenization decides usability.** mBERT maps 99.5 % of Tigrinya tokens to `[UNK]`; XLM-R needs ~2× more tokens than TiRoBERTa.
4. **What the models rely on** (SHAP). Both models learned the same sentiment vocabulary (ρ = 0.67) — and the same **shortcuts**: person names and political terms carry sentiment weight in both, so these cues come from the training labels.
5. **Explanations must be tested.** Integrated Gradients and SHAP disagree on individual predictions. In an ERASER-style test, SHAP is faithful (comprehensiveness 0.32, sufficiency ≈ 0) while IG is barely better than random (0.11 vs 0.07). SHAP explanations are also stable under Tigrinya-specific edits (homophone spelling ጸ↔ፀ, punctuation, elongation; ρ ≈ 0.9–1.0).
6. **Where models fail.** Political discourse (TiRoBERTa: 27.5 % errors vs 15.7 %) and long texts; misleading words are often praise words inside negative comments (sarcasm, mixed messages, or label noise).

---

## Data

| Split | Rows | Labels | Use |
|---|---|---|---|
| `data/processed/transformer/train.csv` | 44,343 | machine-labeled | training |
| `data/processed/transformer/validation.csv` | 4,927 | machine-labeled | monitoring only |
| `data/processed/gold/gold_dev.csv` | 797 | human-labeled | model selection, analysis |
| `data/processed/gold/gold_test.csv` | 3,185 | human-labeled | final evaluation (used once) |

Source dataset: Tela, A. F., Woubie, A., & Hautamäki, V. (2020). *Transferring Monolingual Model to Low-Resource Language: The Case of Tigrinya.* arXiv:2006.07698. Labels: `0 = negative`, `1 = positive`. Cleaning removed conflicting-label duplicates and train–test text overlaps.

An additional ~189k YouTube comments from Eritrean channels were collected for future in-domain evaluation (unlabeled).

Data, models and results are not tracked in Git.

---

## Methods

- **Baseline:** TF-IDF (word uni-/bigrams) + Logistic Regression.
- **Transformers:** TiRoBERTa (`fgaim/tiroberta-base`), XLM-R base, mBERT; fine-tuned with FP16, checkpoints selected on gold-dev macro-F1 evaluated every 1,000 steps.
- **Evaluation:** macro-F1, paired bootstrap confidence intervals, 3 seeds, one-time held-out test run enforced by code.
- **Explainability:** word-level SHAP (both models), Integrated Gradients (TiRoBERTa, Captum), earlier LIME / coefficient / deletion analyses of TF-IDF.
- **Explanation evaluation:** comprehensiveness and sufficiency (ERASER) with a random control and a `<mask>` robustness check; stability under meaning-preserving edits.
- **Error analysis:** error rates with Wilson intervals by text property; SHAP "misleading words" per error.

---

## Reproducing

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # install the CUDA build of torch for GPU use

# data
python src/data/prepare_dataset.py
python src/data/prepare_transformer_data.py
python src/data/make_gold_dev_split.py

# models
python src/training/train_tfidf.py
python src/training/train_transformer.py --model tiroberta --run-name tiroberta_E_seed13 \
    --epochs 2 --eval-every-steps 1000 --learning-rate 1e-5 --max-length 256 --seed 13 --evaluate-test
python src/evaluation/ensemble.py --transformer-runs RUN1 RUN2 RUN3 --name tfidf_tiroberta_E3
python src/evaluation/compare_models.py            # selection view (gold-dev)
python src/evaluation/final_report.py ...          # one-time gold-test report

# explainability and analysis
python src/explainability/ig_tiroberta.py
python src/explainability/shap_compare.py
python src/explainability/faithfulness.py
python src/explainability/stability.py
python src/evaluation/error_analysis.py
```

Experiments ran on a single 8 GB laptop GPU (TiRoBERTa ≈ 9 min per epoch).

---

## Project structure

```text
src/
├── data/            scraping, cleaning, dataset preparation, gold dev/test split
├── models/          original TF-IDF baseline
├── training/        shared evaluation code, TF-IDF and transformer training, tokenizer checks
├── evaluation/      model comparison, ensemble, final report, error analysis
└── explainability/  SHAP, IG, LIME, faithfulness, stability, deletion/counterfactual analyses
notebooks/           dataset exploration
```

---

## Research questions

| RQ | Question | Status |
|---|---|---|
| RQ1 | How well do transformers classify Tigrinya social-media sentiment? | ✅ 0.814 macro-F1 (TiRoBERTa) |
| RQ2 | How do they compare with TF-IDF? | ✅ comparable; ensemble best |
| RQ3 | Which explanation methods are faithful and stable? | ✅ SHAP yes, IG no |
| RQ4 | Do explanations identify meaningful Tigrinya expressions? | ✅ yes, plus name/political shortcuts |
| RQ5 | Are counterfactual explanations useful? | 🟡 word-deletion analyses only |
| RQ6 | Which phenomena cause errors? | ✅ political discourse, long texts, sarcasm-like praise; manual review ongoing |

---

## Limitations

- Training labels are automatic; one human-labeled set is split into dev and test.
- Heuristic word lists in the error analysis and word glosses need native-speaker verification.
- Integrated Gradients results depend on the chosen `<pad>` baseline.

---

## Author

**Bereket Weldemichael** — Tigrinya NLP / Machine Learning coursework project.

The dataset is used for research and educational purposes under the terms of its original release.
