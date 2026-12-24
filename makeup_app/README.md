# Makeup Intelligence Lab | Ulta consumer insights

**Malyka Mabom · Data Science Portfolio**

An interactive companion to the [Sephora Beauty Consumer Intelligence project](../README.md), focused on makeup product discovery and descriptive customer review analytics. The source datasets remain separate: Sephora skincare and Ulta makeup differ in retailer, sampling, product mix, period and grain. This is not a causal retailer comparison or a predictive recommendation system.

**Live app:** [Makeup Intelligence Lab on Streamlit](https://makeup-intelligence-lab.streamlit.app/)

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

## Interpretation

This sample is historical, self-selected, potentially syndicated and not representative of all consumers. Ratings and keyword mentions are not independent outcomes, evidence of efficacy, or sentiment ground truth. Catalog prices are snapshot values, not prices paid; the last year (2024) is incomplete. Repeat IDs across products and missing data preclude naive inference. Explicit recommendation share is Yes divided by Yes + No; missing responses are excluded. No model trained on this dataset is served, and no claims about sales, future purchase behavior or population-level brand superiority are made.

The application does not reproduce the dataset creator's recommender; it implements a distinct analytics interface with its own data quality, comparison, and evidence work.
