# Research results

These are aggregate outputs from the executed Colab notebooks (December 16–17, 2026). Notebook 01 totals were transcribed from the verified ingestion and EDA outputs; Notebooks 02, 03 and 04 tables and metadata were extracted from their saved report ZIPs, not simulated.

- `01_data/`: verified cleaning, rating distribution and product catalog counts.
- `02_ml/`: split, overlap, validation model/threshold comparisons, held-out evaluation, confusion matrix, errors, preliminary subgroup audit, and model metadata.
- `03_xai_fairness/`: frozen-model reproducibility, sensitivity analysis, error breakdown, subgroup uncertainty, coverage, and research metadata.
- `04_nlp/`: descriptive sampling, rating and lexicon sentiment comparisons, overlapping theme mention counts, topic assignment counts, subgroup mention rates and methods metadata. Private embeddings, vocabulary and review excerpts remain excluded.

**Public reporting:** Subgroup detail for groups not meeting the notebook's reporting rule is withheld; the group label and reporting flag remain. In the coverage table, full-database detail is withheld below 100 reviews and test detail withheld for groups without supported subgroup metrics. Blank fields indicate withheld or undefined statistics—not zero. All other aggregate table values are retained from the source archives. No review text, reviewer identifiers, individual predictions, raw dataset, or new serialized model is included.

Product-disjoint test results are descriptive of a historical review-classification task. The sensitivity subsets are derived from the original test set and not independent holdouts. Group results are exploratory and do not certify fairness.
