"""Public candidate: strictly aggregate-only. No retrieval or model imports."""
from pathlib import Path
import pandas as pd
import streamlit as st
from public_schema import load_public
from notebook07_schema import load_notebook07
st.set_page_config(page_title='Beauty Consumer Intelligence | Research',layout='wide')
st.sidebar.subheader("Beauty research suite")
st.sidebar.markdown("[Makeup Intelligence Lab · Ulta](https://makeup-intelligence-lab.streamlit.app/)")
st.sidebar.markdown("[Foundation Shade Equity Lab](https://foundation-shade-equity-lab.streamlit.app/)")
st.sidebar.caption("Independent companion studies; datasets and analytical methods remain separate.")
st.title('Beauty Consumer Intelligence')
st.caption('Malyka Mabom · Independent Sephora skincare consumer research · Not affiliated with Sephora.')
try:
    payload=load_public(Path(__file__).with_name('research_summary.json'))
    advanced=load_notebook07(Path(__file__).with_name('notebook07_summary.json'))
except Exception:
    st.error('Aggregate report unavailable or invalid. Check the aggregate-only public summaries.')
    st.stop()
best=max(payload['retrieval'],key=lambda row: row['precision_at_5'])
a,b,c=st.columns(3)
a.metric('Best Precision@5', f'{best["precision_at_5"]:.1%}')
b.metric('Best NDCG@5', f'{max(x["ndcg_at_5"] for x in payload["retrieval"]):.2%}')
c.metric('Judged candidate/query pairs',payload['evaluation']['judged_pairs'])
st.subheader('Retrieval comparison — Notebook 05')
st.dataframe(payload['retrieval'],width='stretch')
st.caption('Pooled benchmark across eight historical research queries; some relevance judgments received AI guidance.')
st.subheader('Historical generation and grounding — Notebook 05')
st.dataframe(payload['baseline_generation'],width='stretch')
g=payload['grounding']
a,b,c=st.columns(3)
a.metric('Fully supported claims',f'{g["fully_supported"]:.0f}/{g["total_claims"]:.0f}')
b.metric('Unsupported claims',f'{g["unsupported_rate"]:.1%}')
c.metric('Mean graded support',f'{g["mean_normalized_support"]:.1%}')
st.warning('Structural citations do not establish claim accuracy. Preliminary AI-assisted grounding audit; not independently human verified.')
st.divider()
st.header('Advanced RAG evaluation — Notebook 07')
st.caption('Finalized audit: 53 unique claims, 77 emitted claim occurrences across four arms. Eight in-scope questions per arm; shared claims reuse one judgment.')
labels={
    'A_small_hybrid':'A · Small + hybrid',
    'B_larger_hybrid':'B · Larger + hybrid',
    'C_larger_hybrid_nli':'C · Larger + hybrid + NLI',
    'D_larger_reranked_nli':'D · Larger + reranked + NLI',
}
arms=advanced['arms']
baseline, leading=arms[0], max(arms, key=lambda r:r['fully_supported_rate'])
a,b,c,d=st.columns(4)
a.metric('Highest full support',f'{leading["fully_supported_rate"]:.2%}',
         delta=f'{(leading["fully_supported_rate"]-baseline["fully_supported_rate"])*100:.2f} pp vs A')
b.metric('Unsupported in leading arm',f'{leading["unsupported"]}/{leading["claims_emitted"]}')
c.metric('In-scope questions answered',f'{leading["answered"]}/{leading["questions"]}')
d.metric('Supported + relevant coverage',f'{leading["questions_with_supported_relevant_claim"]}/{leading["questions"]}')
st.caption('Leading arm by full support: D (larger generator, reranked judged pool and NLI filtering).')
st.subheader('Claim grounding and relevance')
chart=pd.DataFrame([
    {'Configuration':labels[r['arm']],
     'Fully supported (%)':round(100*r['fully_supported_rate'],2),
     'Direct relevance (%)':round(100*r['direct_relevance_rate'],2)}
    for r in arms
]).set_index('Configuration')
st.bar_chart(chart, x_label='Experimental arm', y_label='Percent of emitted claims', stack=False)
st.dataframe([
    {'Configuration':labels[r['arm']],
     'Emitted':r['claims_emitted'],
     'Full support':f'{r["fully_supported"]}/{r["claims_emitted"]} ({r["fully_supported_rate"]:.2%})',
     'Partial support':r['partially_supported'],
     'Unsupported':r['unsupported'],
     'Normalized support':f'{r["mean_normalized_support"]:.2%}',
     'Direct relevance':f'{r["direct_relevance_rate"]:.2%}',
     'Full support + direct relevance':r['fully_supported_relevant_claims'],
     'Questions covered':f'{r["questions_with_supported_relevant_claim"]}/{r["questions"]}'}
    for r in arms
],width='stretch',hide_index=True)
st.subheader('Structural diagnostics')
st.dataframe([
    {'Configuration':labels[r['arm']],
     'Answered':f'{r["answered"]}/{r["questions"]} ({r["answer_rate"]:.1%})',
     'Citation format compliance':f'{r["citation_compliance_answered"]:.1%}',
     'Automatic NLI pass':f'{r["automatic_nli_pass_rate_emitted"]:.2%}',
     'NLI-scored claims':r['nli_scored_emitted'],
     'NLI contradiction flags':r['nli_contradiction_flag_emitted'],
     'NLI neutral flags':r['nli_neutral_argmax_emitted'],
     'Scope abstention':f'{r["scope_abstention_rate"]:.1%}'}
    for r in arms
],width='stretch',hide_index=True)
st.info('Grounding versus coverage: D had the highest observed full-support rate, but A covered 7/8 questions with at least one fully supported, directly relevant claim versus D’s 6/8. All four answered 7/8.')
st.warning('Self-review with AI guidance, not independent human verification. The small, reused benchmark and overlapping claims do not establish statistical superiority or production readiness. The 100% NLI pass rate for C and D reflects filtering, not independent accuracy. Scope abstention applies only to the tested controls.')
st.caption('Notebook 07 figures are transcribed from the owner’s finalized Colab aggregate tables and successful export log. The private audit and full export are not distributed here.')
st.caption('This aggregate-only demonstration does not provide live search, raw reviews, individualized advice, predictions, or generated answers.')

st.caption('Dataset attribution: [Sephora Products and Skincare Reviews](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews) by Nady Inky. Only aggregate evaluation results are displayed.')
