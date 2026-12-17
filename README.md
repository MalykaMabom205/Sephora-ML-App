# Beauty Consumer Intelligence | Sephora Skincare

**Malyka Mabom · Data Science Portfolio**

An independent end-to-end data science research project investigating how skincare reviews reveal customer satisfaction, consumer language and representation across self-reported skin tones and skin types. It combines data engineering, SQL, machine learning, reproducible evaluation and explainable AI.

> **Project status:** Notebooks 01–04 are complete. The existing Streamlit application is preserved as the legacy prototype; it does **not** yet serve the newly validated Logistic Regression model. This repository is not affiliated with Sephora.

## Research question

Can review language classify existing product-review ratings reliably, including for lower-rated reviews, while identifying limitations caused by review overlap, mixed sentiment and uneven demographic coverage?

This is **retrospective review classification**, not a forecast of future consumer satisfaction, product success, sales or medical efficacy.

## Dataset and pipeline

Source: [Sephora Products and Skincare Reviews (Kaggle)](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews). Historical reviews and a product-catalog snapshot; original data is not distributed here. Obtain the dataset under its listed terms.

| Verified data audit | Count |
|---|---:|
| Catalog products (all categories) | 8,494 |
| Skincare catalog listings | 2,420 |
| Source review records | 1,094,411 |
| Duplicate-hash rows removed | 224 |
| Clean skincare reviews | 1,094,187 |
| Skincare products with retained reviews | 2,351 |
| Distinct observed reviewer IDs | 503,216 |
| High-rating reviews (4–5 stars) | 898,129 (82.08%) |
| Lower-rating reviews (1–3 stars) | 196,058 (17.92%) |

```mermaid
flowchart LR
    A[Kaggle CSV files] --> B[Chunked cleaning]
    B --> C[(SQLite product and review tables)]
    C --> D[SQL EDA and validation]
    D --> E[Product-disjoint sampled groups]
    E --> F[Training-only TF-IDF and classifiers]
    F --> G[Validation-only model and threshold selection]
    G --> H[Held-out test]
    H --> I[Explainability and representation audit]
```

## Research notebooks

| Notebook | Scope |
|---|---|
| [01 — Cleaning & EDA](notebooks/01_Cleaning_EDA.ipynb) | KaggleHub ingestion; chunked cleaning; duplicate-hash audit; SQLite indexes and exploratory analysis. |
| [02 — ML & Validation](notebooks/02_ML_Validation.ipynb) | Product-disjoint splitting; training-only text features; majority baseline, Logistic Regression, Random Forest and XGBoost; threshold selection on validation only. |
| [03 — Explainable AI & Fairness](notebooks/03_XAI_Fairness.ipynb) | Frozen-model reproducibility; author/text overlap sensitivity; rating-cue audit; linear feature contributions; subgroup performance and product-cluster bootstrap intervals. |
| [04 — NLP & Consumer Intelligence](notebooks/04_NLP_Consumer_Intelligence.ipynb) | Review-language sentiment heuristics, transparent theme mentions, star-balanced topic discovery, subgroup analysis, and private semantic retrieval. |

### Model development and evaluation

The full database was partitioned by product ID before sampling. The model used 60,000 training, 15,000 validation and 20,000 test reviews (95,000 total) with zero product overlap. The target is high (4–5 stars) versus lower (1–3 stars). Only review title and body are model inputs; the rating and demographic attributes were excluded. TF-IDF is fitted on training data only, and the winner and decision threshold (0.325) were chosen by validation macro F1.

| Model | Validation macro F1 (selected threshold) |
|---|---:|
| Logistic Regression | **0.8973** |
| XGBoost | 0.8524 |
| Random Forest | 0.8456 |
| Majority baseline | 0.4490 |

**Held-out test results (20,000 reviews):**

| Metric | Majority baseline | Logistic Regression |
|---|---:|---:|
| Accuracy | 81.07% | **93.90%** |
| Macro F1 | 0.4477 | **0.9005** |
| Balanced accuracy | 50.00% | **90.03%** |
| Lower-rating recall | 0.00% | **83.81%** |
| ROC-AUC | 0.5000 | **0.9740** |
| Negative-class average precision | 0.1894 | **0.9086** |

The selected model's higher accuracy and macro F1 relative to the majority baseline are evidence of improved classification on the sampled product-disjoint test set. The old application's approximate metrics are from a different experiment and not directly comparable. Full-precision aggregate reports are in [results/](results/README.md).

### Explainability, error analysis and fairness

- **Reproducibility:** Notebook 03 reloaded the frozen model and reproduced Notebook 02's test metrics without retraining.
- **Overlap sensitivity:** Removing sample-level shared authors, repeated or empty normalized text, and obvious explicit rating cues retained 14,976 test reviews with macro F1 of 0.9041 (versus 0.9005 originally). This is a sensitivity subset, not a new independent holdout or proof of absence of leakage.
- **Error analysis:** Three-star reviews had the highest misclassification rate (27.23%); five-star reviews had 1.14%. Mixed and neutral experiences are a motivation for the next NLP phase.
- **Explainability:** TF-IDF feature values multiplied by fitted Logistic Regression coefficients give exact contributions to model log-odds. Associations are not causal explanations.
- **Representation:** 15.58% of full-database reviews lack a known skin-tone label; some self-reported groups are sparsely represented. Deep skin-tone lower-rating recall was 78.79% (exploratory 95% product-cluster bootstrap interval 68.84–88.06%, n=367 overall group reviews). Fair-light recall was 87.00% (82.87–90.56%, n=1,035). Overlapping uncertainty intervals and unequal support preclude definitive disparity claims. Smaller groups are withheld where support is inadequate.

### Consumer NLP and semantic retrieval

Notebook 04 used 35,000 uniformly sampled reviews for descriptive analysis and a row-disjoint 20,000-review star-balanced topic discovery sample; 19,957 discovery reviews met the minimum text length. TF-IDF and NMF produced ten tentative topics. Among 34,961 nonempty analysis reviews, hydration or dryness was mentioned in 37.05%, results or longevity in 29.82%, and fragrance or scent in 25.11%. Mentions overlap and do not necessarily express complaints.

Mixed VADER language estimates ranged from 9.50% of one-star reviews to 1.44% of five-star reviews; 42.14% of one-star reviews received a positive lexicon label. This divergence illustrates why lexicon sentiment is not ground truth, and why review ratings, language and consumer satisfaction must be kept conceptually separate. Exploratory subgroup results are not evidence of causal differences or clinical outcomes.

A private semantic index contains 6,000 review embeddings (384 dimensions) using Sentence Transformers. Initial queries retrieved relevant themes but sometimes returned contradictory valence; semantic similarity alone is not evidence of agreement. The private index, row IDs and raw excerpts are excluded from GitHub. See [Notebook 04 aggregate reports](results/04_nlp/).

## Reproduce the research

1. Open each notebook from `notebooks/` in Google Colab, in numerical order.
2. Notebook 01 retrieves the five review CSVs and product catalog using KaggleHub, builds the private local database, and saves a verified backup to your own Google Drive.
3. Notebook 02 uses that database. It saves its private model and ML report archive to `MyDrive/Beauty_Consumer_Intelligence/Notebook_02/`. The reported run used pandas 2.2.3, scikit-learn 1.6.1 and XGBoost 3.4.1.
4. Notebook 03 restores the prior artifacts and saves the XAI/fairness report to `MyDrive/Beauty_Consumer_Intelligence/Notebook_03/`.
5. Notebook 04 computes the NLP reports and saves them to `MyDrive/Beauty_Consumer_Intelligence/Notebook_04/`; the private semantic index stays in `private_retrieval/` for Notebook 05.

Expect approximately 621 MiB for the SQLite database plus space for local copies and downloads. Colab runtime and package versions may vary. Notebook 03 checks scikit-learn compatibility before loading the model. Only load model artifacts you personally created and trust.

The public notebooks have their execution outputs cleared for privacy. Notebook 01's public copy removes obsolete ZIP troubleshooting cells and uses the KaggleHub-returned CSV directory; the cleaning and analytics logic is retained. This setup cleanup has been syntax-checked but has not been re-run end-to-end on the dataset. Results are from the original completed Colab runs. No private SQLite database, new model binary, review text or author IDs are committed.

## Existing Streamlit prototype (legacy)

The original `app.py`, `final_sephora_model.pkl`, `requirements.txt` and `runtime.txt` remain unchanged. The legacy app uses different text and structured features and an older model. Its displayed metrics belong to its original experiment, not the validated results above.

Run the legacy prototype in its own environment:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The new model must be integrated through its own input contract and validated with integration tests before switching the deployed application.

## Limitations and next steps

- Historical, self-selected reviews and catalog snapshots do not establish population demographics or causal relationships.
- Hash-based deduplication may miss near-duplicates; authors and some normalized review texts still overlap across original partitions. A fresh reviewer-disjoint or chronological evaluation is future work.
- Rating cue detection is incomplete. Existing review classification is not prospective forecasting.
- Skin tone and skin type are self-reported, with missing and uneven group support; results do not prove fairness or discrimination.

| Milestone | Status |
|---|---|
| 01 — Data engineering & EDA | Complete |
| 02 — Validated classification | Complete |
| 03 — Explainability and fairness | Complete |
| 04 — Consumer NLP: themes, mixed sentiment and semantic retrieval | Complete |
| 05 — Retrieval-augmented beauty assistant (RAG) | Next |
| 06 — Application integration, cloud deployment and monitoring | Planned |
| 07 — Foundation shade inclusivity (separate shade-level dataset) | Planned |

## Tools

Python · pandas · NumPy · SQLite · SQL · scikit-learn · XGBoost · Matplotlib · KaggleHub · Google Colab · Streamlit (legacy prototype).
