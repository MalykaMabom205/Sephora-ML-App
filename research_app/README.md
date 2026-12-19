# Beauty Consumer Intelligence — research dashboard

Independent research portfolio by Malyka Mabom; not affiliated with Sephora.

This aggregate-only Streamlit dashboard uses the exact public summary exported by
Notebook 06 from Notebook 05's completed experimental RAG benchmark. It does
not expose raw reviews, source IDs, individual judgments, reviewer identifiers,
private query packets, embeddings, model weights, generated claims, or live
retrieval. The existing root app.py and its dependencies remain unchanged.

## Run locally

From the repository root, use a clean Python virtual environment:

```bash
python -m pip install -r research_app/requirements.txt
python -m unittest discover -s research_app -p "test_*.py" -v
streamlit run research_app/app_research.py --server.address 127.0.0.1
```

For a separate Streamlit Community Cloud application, select this repository,
the reviewed branch, and main file path research_app/app_research.py. The
requirements.txt next to that entrypoint isolates it from the legacy app.
Do not configure secrets or private Drive data for this aggregate dashboard.

## Evidence and interpretation

- 103 pooled candidate/query relevance judgments across eight predefined
  questions; occasional AI-assisted grading guidance.
- Dense Precision@5 0.950, NDCG@5 0.8597; hybrid 0.900, 0.8373; lexical
  0.825, 0.8446. Notebook 06 reproduced all 24 query/method evaluations.
- All three in-scope generation demonstrations passed structural checks using
  programmatically source-bound citations. Two out-of-scope demonstrations abstained.
- Preliminary AI-assisted claim audit: 1/9 fully supported, 6/9 partially supported,
  2/9 unsupported or contradicted, normalized mean support 0.4444.
  These labels were not independently human-verified; this is not model accuracy.
- Notebook 06 passed 39 integration cases, seven software unit tests and a
  Streamlit AppTest on the exported app. The larger LLM and trusted classifier
  are optional experiments that were not run. No public model is served.

Historical self-selected reviews and a small judged pool limit generalization.
The dashboard makes no clinical efficacy, personalized skincare, purchasing,
or prospective product-success claims.

## Data attribution and release review

Underlying dataset: Nady Inky (nadyinky), [Sephora Products and Skincare Reviews](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews), version 2 (2023).
A [third-party catalog of Kaggle public dataset metadata](https://nichedb.dev/i/752387420)
lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); verify the
current upstream license and relevant terms before redistributing any dataset.
Only independently calculated aggregate metrics are included, not the dataset
or any individual review content.

## Release verification (2026-12-19)

- Clean Python 3.12.16 environment with Streamlit 1.68.0: six dashboard tests
  passed, including an automated Streamlit render test of the six displayed
  metrics, both benchmark tables, grounding warning, and dataset attribution.
- Local Streamlit server health endpoint returned `ok`.
- `pip check` reported no broken requirements. A point-in-time `pip-audit`
  scan of 33 resolved packages reported no known vulnerabilities; repeat before
  and after deployment.
- Direct verification of upstream dataset terms, browser-based desktop/mobile
  accessibility checks, and target-host deployment verification remain pending.

This is a candidate for owner review, not a claim of production readiness.
Never upload the private Notebook 06 viewer, notebook execution outputs or source
data to the public app.
