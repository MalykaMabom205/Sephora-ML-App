"""Public candidate: strictly aggregate-only. No retrieval or model imports."""
from pathlib import Path
import streamlit as st
from public_schema import load_public
st.set_page_config(page_title='Beauty Consumer Intelligence | Research',layout='wide')
st.title('Beauty Consumer Intelligence')
st.caption('Malyka Mabom · Independent Sephora skincare consumer research · Not affiliated with Sephora.')
try:
    payload=load_public(Path(__file__).with_name('research_summary.json'))
except Exception:
    st.error('Aggregate report unavailable or invalid. Rebuild the verified public candidate in Notebook 06.')
    st.stop()
best=max(payload['retrieval'],key=lambda row: row['precision_at_5'])
a,b,c=st.columns(3)
a.metric('Best Precision@5', f'{best["precision_at_5"]:.1%}')
b.metric('Best NDCG@5', f'{max(x["ndcg_at_5"] for x in payload["retrieval"]):.2%}')
c.metric('Judged candidate/query pairs',payload['evaluation']['judged_pairs'])
st.subheader('Retrieval comparison — Notebook 05')
st.dataframe(payload['retrieval'],width='stretch')
st.caption('Pooled benchmark across eight historical research queries; some relevance judgments received AI guidance.')
st.subheader('Generation and grounding')
st.dataframe(payload['baseline_generation'],width='stretch')
g=payload['grounding']
a,b,c=st.columns(3)
a.metric('Fully supported claims',f'{g["fully_supported"]:.0f}/{g["total_claims"]:.0f}')
b.metric('Unsupported claims',f'{g["unsupported_rate"]:.1%}')
c.metric('Mean graded support',f'{g["mean_normalized_support"]:.1%}')
st.warning('Structural citations do not establish claim accuracy. Preliminary AI-assisted grounding audit; not independently human verified.')
st.caption('This aggregate-only demonstration does not provide live search, raw reviews, individualized advice, predictions, or generated answers.')

st.caption('Dataset attribution: [Sephora Products and Skincare Reviews](https://www.kaggle.com/datasets/nadyinky/sephora-products-and-skincare-reviews) by Nady Inky. Only aggregate evaluation results are displayed.')
