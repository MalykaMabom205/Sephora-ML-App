# Beauty Consumer Intelligence — research dashboard

Independent research portfolio by Malyka Mabom; not affiliated with Sephora.

This aggregate-only Streamlit dashboard uses the exact public summary exported by
Notebook 06 from Notebook 05's completed experimental RAG benchmark, plus the
finalized Notebook 07 aggregate tables. It does
not expose raw reviews, source IDs, individual judgments, reviewer identifiers,
private query packets, embeddings, model weights, generated claims, or live
retrieval. The existing root app.py and its dependencies remain unchanged.

## Connected beauty research suite

- [Makeup Intelligence Lab · Ulta](https://makeup-intelligence-lab.streamlit.app/) — Makeup reviews, AI rating classification, aspect sentiment and personalized product discovery.
- [Sephora Skincare Intelligence](https://beauty-consumer-intelligence-research.streamlit.app/) — Skincare consumer research, review classification evaluations and explainability.
- [Foundation Shade Equity Lab](https://foundation-shade-equity-lab.streamlit.app/) — Historical foundation shade coverage, equity auditing and cross-brand shade matching.

Source code: [Sephora skincare and Ulta makeup](https://github.com/MalykaMabom205/Sephora-ML-App) · [Foundation Shade Equity Lab](https://github.com/MalykaMabom205/Foundation-Shade-Equity-Lab).

The Makeup Intelligence Lab is the navigation hub for these companion studies. Each app retains its own historical source, data grain, scope and evaluation method. The links do not combine raw records, imply retailer-level comparisons, or establish current product availability. These are independent portfolio projects, not affiliated with Sephora or Ulta.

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
  Streamlit AppTest on the exported app. The larger LLM evaluation was subsequently completed privately in Notebook 07.
  No model is served publicly.

### Notebook 07 — finalized advanced RAG comparison (2026-12-21 UTC)

The original run `20261221T003644878621Z` completed 53 unique claim reviews
(77 emitted occurrences). The public [aggregate JSON](notebook07_summary.json)
contains the two finalized per-arm tables supplied by the project owner,
with displayed rates rounded to four decimal places. The completed export log
reported 14 aggregate files in private Drive; the full archive was not accessible
for independent retrieval during this update. No private evaluation records
are included.

| Arm | Full support | Unsupported | Direct relevance | Supported-relevant question coverage |
|---|---:|---:|---:|---:|
| A: smaller + hybrid | 14/21 (66.67%) | 2/21 | 95.24% | 7/8 |
| B: larger + hybrid | 16/21 (76.19%) | 0/21 | 76.19% | 6/8 |
| C: larger + hybrid + NLI | 14/16 (87.50%) | 0/16 | 87.50% | 6/8 |
| D: larger + reranked + NLI | 17/19 (89.47%) | 0/19 | 84.21% | 6/8 |

All arms answered 7/8, with 100% structural citation compliance among answers and
100% scope abstention on tested controls. D's higher observed grounding is not
proof of better coverage, statistical superiority, or production readiness.
The NLI pass rate for filtered arms is a selection statistic, not independent
truth verification. Audit grades were self-reviewed with AI guidance. The
benchmark is small and partly reused from development; shared claims are not
independent. The Notebook 05 pilot remains historical and is not the same cohort.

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

This public aggregate research demonstration is not a production-ready RAG service.
Never upload the private Notebook 06 viewer, notebook execution outputs or source
data to the public app.

## Notebook 07 dashboard release verification (2026-12-22)

- Python 3.12.16, Streamlit 1.68.0: all 13 unit and AppTest checks passed.
- The tests check both aggregate contracts, reject additional/private fields and
  inconsistent rates or counts, preserve the original six metrics, and render
  the four-arm grounding/coverage chart and diagnostic tables without errors.
- The existing Notebook 05 summary, pinned Streamlit version and root legacy
  application are unchanged. Hosted deployment verification is separate from
  these local tests.
