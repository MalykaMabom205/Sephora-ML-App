"""Streamlit panels for the Makeup Intelligence Lab ML extension."""
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from intelligence import (load_model,load_aspects,predict_review,aspect_sentiment,
                          filter_aspects,aspect_summary,recommendations,THEMES,LABELS)
ROOT=Path(__file__).resolve().parent
COLORS={"positive":"#527c68","negative":"#ae5164","neutral":"#9a929a","mixed":"#c39457"}

@st.cache_resource
def cached_model():
    return load_model()

@st.cache_data
def cached_aspects():
    return load_aspects()

def chart(fig,height=380):
    fig.update_layout(template="plotly_white",height=height,margin=dict(l=10,r=10,t=10,b=20),paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font=dict(color="#493644"),legend=dict(orientation="h",y=-.25))
    fig.update_xaxes(gridcolor="#e9dfe2")
    fig.update_yaxes(gridcolor="#e9dfe2",automargin=True)
    st.plotly_chart(fig,width="stretch",config={"displayModeBar":False})

def local_aspects(text):
    found=aspect_sentiment(text)
    st.markdown("#### Aspect-level language estimates")
    if not found:
        st.info("No supported aspect keywords detected. Try describing coverage, finish, longevity, texture, price or packaging.")
        return
    rows=[]
    for key,v in found.items():
        rows.append({"Aspect":THEMES[key][0],"Estimated tone":v["label"].title(),"Matched clause(s)":" | ".join(s for s,_ in v["evidence"])})
    st.dataframe(pd.DataFrame(rows),hide_index=True,width="stretch")
    st.caption("Rules identify aspects and VADER estimates the tone of matched clauses. Shared clauses, sarcasm, negation and implicit aspects may be misread. This is not a human-validated ABSA model.")

def classifier_panel(model,report):
    st.subheader("Predict the rating class from review language")
    st.caption("Independent of dashboard filters. The trained classifier predicts the likely existing star category from review text, not product quality or future ratings.")
    left,right=st.columns([1.25,1],gap="large")
    with left:
        with st.form("review_classifier"):
            text=st.text_area("Enter a makeup review",placeholder="The coverage is excellent, but the packaging is awful.",height=150,max_chars=2500,help="Your text is analyzed in this session. Do not include personal identifying information.")
            submitted=st.form_submit_button("Analyze review",type="primary")
        if submitted:
            if not text.strip():
                st.warning("Enter a review to analyze.")
            else:
                result=predict_review(text,model)
                if result["score"] is None:
                    st.warning("No learned vocabulary detected. The classifier abstains.")
                else:
                    col1,col2=st.columns(2)
                    col1.metric("Predicted rating class",result["label"])
                    col2.metric("High-rating model score",f"{result['score']:.1%}")
                    st.caption(f"Validation-selected decision threshold: {model['threshold']:.3f}. Score is not calibrated probability; {result['matched_terms']} distinct learned features matched.")
                    terms=pd.DataFrame(result["contributions"][:10],columns=["term","contribution"])
                    terms["direction"]=terms.contribution.map(lambda x:"Higher-rating association" if x>0 else "Lower-rating association")
                    fig=px.bar(terms.sort_values("contribution"),x="contribution",y="term",orientation="h",color="direction",color_discrete_map={"Higher-rating association":"#527c68","Lower-rating association":"#ae5164"},labels={"contribution":"Contribution to model log-odds","term":"Learned feature"})
                    chart(fig,350)
                    st.caption("Linear TF-IDF contributions explain the classifier's score, not causes of satisfaction.")
                local_aspects(text)
        else:
            st.info("Enter your own review to see its rating prediction, contributing terms and aspect-level language estimates.")
    with right:
        st.markdown("#### Held-out model performance")
        st.caption(f"{report['splits']['test']['rows']:,} reviews from {report['splits']['test']['products']:,} held-out product-link IDs; no product-link, review-ID or exact normalized-text overlap.")
        t=report["test"]; b=report["majority_baseline"]
        c=st.columns(2)
        c[0].metric("Accuracy",f"{t['accuracy']:.1%}")
        c[1].metric("Macro F1",f"{t['macro_f1']:.3f}")
        c=st.columns(2)
        c[0].metric("Lower-rating recall",f"{t['lower_rating_recall']:.1%}")
        c[1].metric("ROC-AUC",f"{t['roc_auc']:.3f}")
        metrics=pd.DataFrame({"Metric":["Accuracy","Macro F1","Balanced accuracy","Lower-rating recall","ROC-AUC"],"Logistic regression":[t[x] for x in ["accuracy","macro_f1","balanced_accuracy","lower_rating_recall","roc_auc"]],"Majority baseline":[b[x] for x in ["accuracy","macro_f1","balanced_accuracy","lower_rating_recall","roc_auc"]]})
        st.dataframe(metrics,hide_index=True,width="stretch",column_config={"Logistic regression":st.column_config.NumberColumn(format="%.3f"),"Majority baseline":st.column_config.NumberColumn(format="%.3f")})
        cm=px.imshow(t["confusion"],x=["1–3","4–5"],y=["1–3","4–5"],labels={"x":"Predicted stars","y":"Observed stars","color":"Count"},text_auto=True,color_continuous_scale=["#f8e9e7","#85516b"],aspect="auto")
        chart(cm,285)
    with st.expander("Training design, data exclusions and limitations"):
        st.write(f"Model: {report['model']}; {report['feature_count']:,} learned features. Train-only TF-IDF; validation-only hyperparameter and threshold selection; test used for final evaluation.")
        st.dataframe(pd.DataFrame(report["splits"]).T,hide_index=False,width="stretch")
        st.write(f"From {report['source_written_pairs']:,} written review–listing pairs, excluded {report['shared_review_id_rows_excluded']:,} shared-review-ID rows, {report['empty_normalized_rows_excluded']:,} empty normalized rows, and {report['repeated_normalized_rows_excluded']:,} repeated normalized-text rows, leaving {report['eligible_rows']:,} for modeling.")
        for limitation in report["limitations"]:
            st.markdown("- "+limitation)
        st.caption(f"Portable inference was checked against scikit-learn on the entire held-out set (maximum score difference {report['portable_score_max_abs_error']:.2e}).")
        st.download_button("Download model evaluation (JSON)",json.dumps(report,indent=2),"makeup_ml_evaluation.json","application/json")

def aspect_panel(p,d,aspects):
    st.subheader("Aspect-based sentiment explorer")
    st.caption("Dataset-level estimates use keyword-matched clauses and VADER, not manually labeled aspect sentiment. Sidebar filters apply here. The same written pair may mention multiple aspects.")
    filtered=filter_aspects(aspects,d)
    if filtered.empty:
        st.info("No aspect matches for the selected review filters.")
        return
    summary=aspect_summary(filtered)
    summary["Aspect"]=summary.aspect.map(lambda k:THEMES[k][0])
    summary["Tone"]=summary.label.str.title()
    cols=st.columns(3)
    cols[0].metric("Aspect assignments",f"{int(filtered.n.sum()):,}")
    cols[1].metric("Positive estimates",f"{int(filtered.loc[filtered.label.eq('positive'),'n'].sum()):,}")
    cols[2].metric("Negative estimates",f"{int(filtered.loc[filtered.label.eq('negative'),'n'].sum()):,}")
    fig=px.bar(summary,x="share",y="Aspect",color="Tone",barmode="stack",hover_data={"n":":,","mentions":":,","share":":.1%"},labels={"share":"Share of assigned aspect labels","n":"Assignments","mentions":"Aspect mentions"},color_discrete_map={k.title():v for k,v in COLORS.items()},category_orders={"Tone":["Negative","Mixed","Neutral","Positive"]})
    fig.update_xaxes(tickformat=".0%",range=[0,1])
    chart(fig,465)
    left,right=st.columns([1,1],gap="large")
    with left:
        aspect=st.selectbox("Investigate an aspect",list(THEMES),format_func=lambda k:THEMES[k][0],key="absa_detail")
        min_mentions=st.slider("Minimum mentions per product",1,50,5,key="absa_support")
    with right:
        scope=st.radio("Rank product tone by",["Positive share","Negative share","Mention count"],horizontal=True,key="absa_rank")
    selected=filtered[filtered.aspect.eq(aspect)].copy()
    if not selected.empty:
        counts=selected.pivot_table(index="product_link_id",columns="label",values="n",aggfunc="sum",fill_value=0).reindex(columns=LABELS,fill_value=0).reset_index()
        counts["mentions"]=counts[list(LABELS)].sum(axis=1)
        counts["positive_share"]=counts.positive/counts.mentions
        counts["negative_share"]=counts.negative/counts.mentions
        counts=counts.merge(p[["product_link_id","product_name","brand","category"]],on="product_link_id",validate="many_to_one")
        sort={"Positive share":"positive_share","Negative share":"negative_share","Mention count":"mentions"}[scope]
        shown=counts[counts.mentions.ge(min_mentions)].sort_values([sort,"mentions"],ascending=False)
        if not shown.empty:
            st.dataframe(shown[["product_name","brand","category","mentions","positive","negative","mixed","neutral","positive_share","negative_share"]],hide_index=True,width="stretch",column_config={"positive_share":st.column_config.NumberColumn(format="percent"),"negative_share":st.column_config.NumberColumn(format="percent")})
        else: st.info("No products meet this aspect support threshold.")
    else: st.info("No mentions of this aspect under current filters.")
    st.download_button("Download aspect summary (CSV)",summary[["Aspect","Tone","n","mentions","share"]].to_csv(index=False).encode(),"makeup_aspect_sentiment.csv","text/csv")
    st.caption("Mixed means positive and negative matched clauses for the same aspect. A positive discomfort-related clause does not establish safety. No medical, efficacy or shade-match inference is supported.")

def recommender_panel(p,f,aspects):
    st.subheader("Find makeup that matches your priorities")
    st.caption("Set your preferences for a transparent content-based ranking of historical catalog listings. This panel uses the full retained dataset, independent of sidebar filters.")
    left,right=st.columns([1,1],gap="large")
    with left:
        category=st.selectbox("Makeup category",sorted(p.category.unique()),index=sorted(p.category.unique()).index("Foundation"),key="rec_category")
        budget=st.slider("Maximum catalog price (USD)",float(p.price.min()),float(p.price.max()),50.0,step=.5,key="rec_budget")
        brands=st.multiselect("Preferred brands (optional)",sorted(p.loc[p.category.eq(category)&p.brand.ne("Unknown brand"),"brand"].unique()),key="rec_brands",help="Leave blank to include all brands, including listings with unknown brand.")
    with right:
        keys=[k for k in THEMES if k!="irritation"]
        priorities=st.multiselect("What matters most to you?",keys,default=["coverage","wear"],format_func=lambda k:THEMES[k][0],max_selections=3,key="rec_aspects")
        minreviews=st.slider("Minimum written review pairs",1,100,10,key="rec_reviews")
        aspectweight=st.slider("Weight on selected aspect evidence (%)",0,80,35,5,disabled=not priorities,key="rec_weight")/100
    result=recommendations(p,f,aspects,category,budget,brands,priorities,minreviews,aspectweight,minimum_aspect=2)
    st.caption(f"{len(result):,} matched listings. Each selected aspect requires at least 2 historical mentions. No selected aspects = rating-only ranking.")
    if result.empty:
        st.warning("No matching listings. Increase the budget, remove brands/aspects, or lower the minimum written review count.")
        return
    top=result.head(10)
    st.markdown("#### Your top matches")
    for col,(_,r) in zip(st.columns(min(3,len(top))),top.head(3).iterrows()):
        with col:
            st.markdown("**"+str(r.product_name)+"**")
            st.caption(str(r.brand)+" · "+str(r.category))
            st.metric("Preference score",f"{100*r.score:.1f}/100")
            st.metric("Catalog price",f"${r.price:.2f}")
            st.caption(f"{int(r.n):,} written pairs · {r.high_share:.1%} rated 4–5")
            if priorities: st.caption(r.aspect_details)
    shown=top[["product_name","brand","price","n","mean_rating","high_share","rating_component","aspect_component","score","aspect_details"]].rename(columns={"product_name":"Product","brand":"Brand","price":"Snapshot price (USD)","n":"Written pairs","mean_rating":"Mean stars","high_share":"4–5 star share","rating_component":"Smoothed rating signal","aspect_component":"Smoothed aspect signal","score":"Preference ranking score","aspect_details":"Aspect evidence (positive / mentions)"})
    st.dataframe(shown,hide_index=True,width="stretch",column_config={"Snapshot price (USD)":st.column_config.NumberColumn(format="$%.2f"),"Mean stars":st.column_config.NumberColumn(format="%.2f"),"4–5 star share":st.column_config.NumberColumn(format="percent"),"Smoothed rating signal":st.column_config.NumberColumn(format="percent"),"Smoothed aspect signal":st.column_config.NumberColumn(format="percent"),"Preference ranking score":st.column_config.NumberColumn(format="percent")})
    st.download_button("Download recommendation shortlist (CSV)",shown.to_csv(index=False).encode(),"makeup_personalized_shortlist.csv","text/csv")
    with st.expander("How the recommendation score works"):
        st.markdown("**Hard constraints:** category, maximum snapshot price, optional preferred brands, minimum written pairs, and at least two mentions per selected aspect.\n\n**Ranking signals:** (high-rated pairs + 20 × dataset-wide high-rating share) / (written pairs + 20). For each chosen aspect, positive estimates plus 10 pseudo-counts at the global aspect-positive rate, divided by mention count + 10; average these smoothed aspect signals. Combine them using your chosen weight. The score is a ranking value, not your probability of liking the product. No user purchase or interaction history is available for personalization validation.")
        st.caption("Prices and review records are historical; check current availability, shade and ingredients independently. Aspect evidence is based on language heuristics, not verified clinical or product performance.")
        
def render_intelligence(p,f,d):
    model,report=cached_model()
    aspects=cached_aspects()
    st.markdown("### Interactive makeup AI lab")
    st.caption("Three complementary tools: supervised rating classification, estimated aspect language, and preference-constrained recommendations.")
    clf,absa,recs=st.tabs(["Review classifier","Aspect sentiment explorer","Personalized product finder"])
    with clf: classifier_panel(model,report)
    with absa: aspect_panel(p,d,aspects)
    with recs: recommender_panel(p,f,aspects)
