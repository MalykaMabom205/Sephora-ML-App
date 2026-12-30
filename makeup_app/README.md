# Makeup Intelligence Lab | Ulta consumer insights

**Malyka Mabom · Data Science Portfolio**

An interactive companion to the [Sephora Beauty Consumer Intelligence project](../README.md), focused on makeup product discovery and descriptive customer review analytics. The source datasets remain separate: Sephora skincare and Ulta makeup differ in retailer, sampling, product mix, period and grain. This is not a causal retailer comparison or a predictive recommendation system.

**Live app:** [Makeup Intelligence Lab on Streamlit](https://makeup-intelligence-lab.streamlit.app/)

## Connected beauty research suite

- [Makeup Intelligence Lab · Ulta](https://makeup-intelligence-lab.streamlit.app/) — Makeup reviews, AI rating classification, aspect sentiment and personalized product discovery.
- [Sephora Skincare Intelligence](https://beauty-consumer-intelligence-research.streamlit.app/) — Skincare consumer research, review classification evaluations and explainability.
- [Foundation Shade Equity Lab](https://foundation-shade-equity-lab.streamlit.app/) — Historical foundation shade coverage, equity auditing and cross-brand shade matching.

Source code: [Sephora skincare and Ulta makeup](https://github.com/MalykaMabom205/Sephora-ML-App) · [Foundation Shade Equity Lab](https://github.com/MalykaMabom205/Foundation-Shade-Equity-Lab).

The Makeup Intelligence Lab is the navigation hub for these companion studies. Each app retains its own historical source, data grain, scope and evaluation method. The links do not combine raw records, imply retailer-level comparisons, or establish current product availability. These are independent portfolio projects, not affiliated with Sephora or Ulta.

## Open locally

From the repository root, in a separate Python 3.12 environment:

```bash
pip install -r makeup_app/requirements.txt
streamlit run makeup_app/app.py
```

For Streamlit Community Cloud, select `MalykaMabom205/Sephora-ML-App`, branch `main`, main file `makeup_app/app.py`. Choose Python 3.12. Dependencies live beside the app and the compact, precomputed snapshots load immediately without credentials or raw Kaggle downloads. Do not deploy the root legacy app by mistake.

## Dashboard

- Filter all panels by product category, brand, catalog price, review year, marked verified-buyer flag, and rating. Reset all filters in the sidebar.
- Explore counts, weighted mean stars, high-rating share (4–5 stars) and explicit recommendation response rate; review volume over time, category-level satisfaction and catalog price.
- Rank known brands and discover products with minimum written-pair support, text search and CSV exports.
- Compare up to three listings and inspect normalized rating distributions, price and observed satisfaction.
- Compare keyword theme mentions for 1–3 vs 4–5 star review records and drill down by category. Mentions are descriptive, overlapping and not sentiment labels.
- Inspect the complete cleaning audit and the previous Sephora research headline statistics. Filter-specific outputs deliberately exclude raw review passages and author information.

## Data source and verified audit

Source: [Luxxify: Ulta Makeup Reviews](https://www.kaggle.com/datasets/zarasarkar/makeup-insights-customer-reviews), Zara Sarkar, version 1; Kaggle metadata lists MIT. Source files: `cleaned_makeup_products.csv` and `cleaned_makeup_reviews.csv`. The original files are not committed; the published snapshot uses catalog metadata plus grouped counts only.

| Cleaning stage | Count |
|---|---:|
| Catalog listing IDs | 1,373 |
| Raw source rows | 314,029 |
| Image rows excluded | 255,902 |
| Video rows excluded | 5,947 |
| Written source rows | 52,180 |
| Repeated written listing/review pairs removed | 23,680 |
| Pairs without catalog match removed | 685 |
| Retained written review–listing pairs | 27,815 |
| Distinct review IDs in retained pairs | 24,909 |
| Retained listing IDs with written reviews | 1,372 |
| Mean written-review stars | 4.059 |
| 4–5 star share | 73.72% |

Deduplication uses (product_link_id, review_id) after checking all analytical fields for conflicts; media rows are excluded. 2,516 review IDs still occur on multiple listings, so pairs are not independent people. The brand field contained 443 missing values and 286 obvious non-brand labels; all 729 were mapped to Unknown brand. No brand was inferred. Only 64 of 1,373 listings have a reported shade count, so the app does not infer shade inclusivity.

## Reproduce the dataset transformation

From the repository root:

```bash
python makeup_app/prepare_data.py
# or, use your pre-downloaded original CSV files
python makeup_app/prepare_data.py --source /path/to/kaggle_csvs
python -m unittest discover -s makeup_app -p 'test*.py' -v
```

The preparer retrieves Kaggle's version 1 archive if no local directory is supplied, validates catalog IDs and duplicate review pairs, and generates `data/audit.json` with original CSV SHA-256 hashes. The two text-armored gzip CSVs (`.csv.gz.b64`) are portable compact data snapshots: base64 decode, then gzip decompress. `analytics.py` handles this automatically. Data grain:

- Catalog: one product-link listing, with product name, brand, category, snapshot price, catalog stars, catalog recommendation ratio and reported shade count.
- Review facts: one listing × year × star rating × verified-buyer flag, with counts, explicit recommendation responses and keyword-mention counts. No individual review text, reviewer ID, review ID, nickname or location is stored.
- Full source totals and source provenance: audit JSON.

The app is tested against the real snapshot with Streamlit AppTest (default metrics, category filter, marked verified filter, rating filter and reset), plus aggregate reconciliation and denominator tests.

## AI Makeup Lab — validated classification, aspect sentiment, personalized recommendations

The live dashboard includes three new interactive tools within **AI Makeup Lab**. It uses the existing real Ulta snapshot, not synthetic customer reviews.

### Review rating classification

The task estimates an **existing review's high (4–5 stars) versus lower (1–3 stars) rating** from title and body language alone. It does not predict sales, future ratings, or a person's future experience. Before splitting, all 5,422 rows with review IDs shared across product links, 2 empty normalized texts, and 511 rows with repeated normalized texts were excluded, leaving 21,880 model-eligible rows. Training-only TF-IDF (5,000 unigrams/bigrams, minimum document frequency 7); Logistic Regression settings and score threshold were selected by validation macro F1. Product-link-disjoint train, validation and test contain 13,751, 3,664 and 4,465 reviews, respectively. Product-link IDs, review IDs and identical normalized text have zero overlap across splits. Distinct listing IDs can still represent related products; reviewer overlap and paraphrased duplicates were not audited.

| Held-out test metric | Logistic regression | Majority baseline |
|---|---:|---:|
| Accuracy | 92.70% | 74.56% |
| Macro F1 | 0.9040 | 0.4271 |
| Balanced accuracy | 90.49% | 50.00% |
| Lower-rating recall | 86.00% | 0.00% |
| ROC-AUC | 0.9707 | 0.5000 |

Chosen C = 1.0, no class balancing, decision threshold = 0.600, validation macro F1 = 0.9028. The raw score is not calibrated probability. Explicit rating cues are partially removed; residual cues can remain. The dashboard abstains on text without learned terms. It shows the actual linear contribution to log-odds for matched terms. Portable JSON weights/IDF were checked against scikit-learn on all 4,465 test records (max absolute score difference 3.89e-16); no raw text, author IDs, or pickled executable model are distributed.

### Aspect-based sentiment explorer

Ten named keyword aspects are attached to review clauses; VADER compound scores classify each mentioned aspect as positive (>=0.05), negative (<=-0.05), neutral, or mixed if opposing polarities appear in different clauses. This produced **41,311 aspect assignments** across 27,815 written pairs (25,912 positive, 4,641 negative, 9,355 neutral, 1,403 mixed). Counts reconcile with the original keyword-mention facts and respect sidebar filters. The same rule-based method analyzes user-entered text with matched clauses. **No independently annotated aspect sentiment gold set exists**; keyword omission, negation, sarcasm, multiple aspects sharing clauses and English-lexicon bias limit accuracy. These estimates are not human-validated aspect classifications or clinical conclusions.

### Personalized product finder

Transparent preference-constrained ranking: pick category, historical maximum price, preferred brands, review minimum and up to three priority aspects. Ratings are shrunk with 20 pseudo-counts at the dataset high-rating share; selected positive aspect shares are shrunk with 10 pseudo-counts at each aspect's global positive share. All selected aspects must have >=2 mentions. The adjustable weighted average combines rating and aspect signals; no selected aspects uses rating only. The ranking is **content-based and preference-driven**, not collaborative filtering, probability of purchase, or a claim of shade compatibility. No user interaction/purchase data is available for a personalized-ranking accuracy benchmark. Unit tests verify hard constraints, monotonic score ordering, unique listings, missing-result behavior and evidence coverage.

### Reproduce the ML extension

```bash
pip install -r makeup_app/requirements-training.txt
python makeup_app/train_intelligence.py --source /path/to/kaggle_csvs
python -m unittest discover -s makeup_app -p 'test*.py' -v
```

With no --source, the script retrieves Kaggle v1. The dataset checksum is recorded in the model evaluation. `data/review_model.json.gz.b64` is a safe text-armored JSON model. `data/ml_evaluation.json` records the split, metrics, threshold, baseline, exclusions and caveats. `data/aspect_facts_*.csv.gz.b64` stores counts by product listing, year, rating, verified flag, aspect, and estimated label (no raw excerpts); `data/aspect_evaluation.json` documents the method. All seven unit/AppTest checks passed against these real snapshots. Existing Sephora and original makeup analytic views are retained.

## Interpretation

This sample is historical, self-selected, potentially syndicated and not representative of all consumers. Ratings and keyword mentions are not independent outcomes, evidence of efficacy, or sentiment ground truth. Catalog prices are snapshot values, not prices paid; the last year (2024) is incomplete. Repeat IDs across products and missing data preclude naive inference. Explicit recommendation share is Yes divided by Yes + No; missing responses are excluded. No model trained on this dataset is served, and no claims about sales, future purchase behavior or population-level brand superiority are made.

The application does not reproduce the dataset creator's recommender; it implements a distinct analytics interface with its own data quality, comparison, and evidence work.
