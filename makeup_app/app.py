"""Interactive makeup consumer intelligence — aggregate snapshots only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from analytics import load_data, filter_data, summarize, products, theme_table
from intelligence_ui import render_intelligence

st.set_page_config(page_title="Beauty Consumer Intelligence | Makeup", page_icon="💄",layout="wide")
st.markdown("""
<style>
.stApp {background:#faf7f5;color:#272027}
[data-testid="stSidebar"] {background:#f1e9e8}
[data-testid="stSidebar"] * {color:#382933}
.block-container {max-width:1440px; padding-top:4.5rem}
h1,h2,h3 {font-family:Georgia,serif;letter-spacing:-.035em;color:#34232f}
.hero {border:1px solid #ead9df;border-radius:16px;padding:30px 34px;margin-bottom:20px;background:linear-gradient(110deg,#2e2030,#664250);color:#fff}
.hero h1 {font-size:2.7rem;color:#fff;line-height:1.15;margin:12px 0}
.hero p {color:#f7e7eb;max-width:830px;margin:0;line-height:1.6}
.hero .eyebrow {font-size:.75rem;letter-spacing:.16em;text-transform:uppercase;color:#ead2db}
[data-testid="stMetric"] {background:#fff;border:1px solid #e9dee4;border-radius:12px;padding:14px 16px}
[data-testid="stMetricValue"] {color:#513345}
.stTabs [data-baseweb="tab-list"] {gap:18px}
.stTabs [data-baseweb="tab"] {padding:12px 5px;font-weight:600}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p {color:#73636f !important}
</style>
<div class="hero"><div class="eyebrow">Malyka Mabom · Beauty Consumer Intelligence</div>
<h1>Makeup Intelligence Lab</h1><p>Explore historical Ulta makeup reviews, compare products and brands, and investigate the language behind customer ratings. A companion to the Sephora skincare research.</p></div>
""",unsafe_allow_html=True)

@st.cache_data
def get_data():
    return load_data()

p,f,a=get_data()
PALETTE=["#8f526f","#b9838f","#d6a898","#5c6c88","#b4bdc8"]
def style(fig, height=370):
    fig.update_layout(template="plotly_white",height=height,font=dict(color="#493644",family="Arial"),paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",margin=dict(l=12,r=15,t=12,b=15),legend=dict(orientation="h",y=-.21),colorway=PALETTE)
    fig.update_xaxes(gridcolor="#e9dfe2")
    fig.update_yaxes(gridcolor="#e9dfe2",automargin=True)
    return fig

def fmt_pct(x):
    return f"{x:.1%}" if pd.notna(x) else "—"

def fmt_num(x):
    return f"{x:.2f}" if pd.notna(x) else "—"

def plot(fig):
    st.plotly_chart(style(fig),width="stretch",config={"displayModeBar":False})

st.sidebar.subheader("Beauty research suite")
st.sidebar.markdown("[Sephora Skincare Intelligence](https://beauty-consumer-intelligence-research.streamlit.app/)")
st.sidebar.markdown("[Foundation Shade Equity Lab](https://foundation-shade-equity-lab.streamlit.app/)")
st.sidebar.caption("Independent companion studies; datasets and analytical methods remain separate.")
st.sidebar.divider()
st.sidebar.header("Explore the data")
st.sidebar.caption("Filters apply to historical analytics, including aspect sentiment. The classifier and personal finder use independent inputs.")
def reset_filters():
    for key in list(st.session_state):
        if key.startswith("flt_"):
            del st.session_state[key]
st.sidebar.button("Reset filters",on_click=reset_filters)
categories=st.sidebar.multiselect("Product category",sorted(p.category.unique()),key="flt_category")
eligible=p[p.category.isin(categories)] if categories else p
brands=st.sidebar.multiselect("Brand",sorted(eligible.brand.unique()),key="flt_brand")
price=st.sidebar.slider("Catalog price (USD)",float(p.price.min()),float(p.price.max()),(float(p.price.min()),float(p.price.max())),step=.5,key="flt_price")
years=st.sidebar.slider("Written-review year",a["year_min"],a["year_max"],(a["year_min"],a["year_max"]),key="flt_year")
verified_label=st.sidebar.radio("Verified-buyer flag",["All records","Marked verified","Not marked verified"],key="flt_verified")
verified={"All records":"all","Marked verified":"yes","Not marked verified":"not_marked"}[verified_label]
selected_ratings=st.sidebar.multiselect("Rating (stars)",[1,2,3,4,5],help="Leave empty for all ratings. Selecting stars conditions all other rating statistics.",key="flt_rating")
min_n=st.sidebar.slider("Minimum review records for rankings",1,100,10,key="flt_min")
st.sidebar.divider()
st.sidebar.caption("Dataset: Luxxify / Ulta, version 1. Catalog snapshot and written reviews through July 2024. Independent research, not affiliated with Ulta or Sephora.")

q,d=filter_data(p,f,categories,brands,price,years,verified,selected_ratings)
s=summarize(d).iloc[0]
prod=products(q,d)
kpi=st.columns(5)
kpi[0].metric("Catalog listings",f"{len(q):,}")
kpi[1].metric("Written pairs",f"{int(s.n):,}",help="One retained written review ID per product listing; not a count of unique consumers.")
kpi[2].metric("Mean stars",fmt_num(s.mean_rating))
kpi[3].metric("4–5 star share",fmt_pct(s.high_share))
kpi[4].metric("Would recommend¹",fmt_pct(s.recommend_share))
st.caption(f"Written pairs = distinct review ID × product listing. ¹ Based on {int(s.recommend_n):,} filtered records with an explicit Yes/No response. Reviews can appear on more than one listing. Ratings describe this dataset, not sales or future product performance.")
if d.empty:
    st.warning("No written review records match these filters. Broaden your filters; catalog and audit information remain available.")

overview,brands_tab,compare_tab,themes_tab,ai_tab,bridge=st.tabs(["Market overview","Brand & product explorer","Compare products","Consumer language","AI Makeup Lab","Research & data audit"])

with overview:
    left,right=st.columns([1,1],gap="large")
    with left:
        st.subheader("Rating distribution")
        st.caption("Count of retained written review–listing pairs by star rating.")
        dist=d.groupby("rating").n.sum().reindex(range(1,6),fill_value=0).rename("reviews").reset_index()
        plot(px.bar(dist,x="rating",y="reviews",labels={"rating":"Stars","reviews":"Review–listing pairs"},color_discrete_sequence=["#93617a"],text_auto=",d"))
    with right:
        st.subheader("Category satisfaction")
        st.caption("Ranked by 4–5 star share; categories need the selected minimum support.")
        joined=d.merge(q[["product_link_id","category"]],on="product_link_id",validate="many_to_one")
        cat=summarize(joined,"category").query("n >= @min_n").sort_values("high_share")
        if not cat.empty:
            fig=px.bar(cat,x="high_share",y="category",orientation="h",hover_data={"n":":,","mean_rating":":.2f","high_share":":.1%"},labels={"high_share":"4–5 star share","category":"Category"},color_discrete_sequence=["#b9838f"])
            fig.update_xaxes(tickformat=".0%",range=[0,1])
            plot(fig)
        else: st.info("No categories meet the minimum review count.")
    l,r=st.columns([1.2,1],gap="large")
    with l:
        st.subheader("Review activity over time")
        st.caption("Historical dataset coverage, not demand or sales; 2024 is partial.")
        trend=summarize(d,"year").sort_values("year")
        if len(trend): plot(px.line(trend,x="year",y="n",markers=True,labels={"year":"Review year","n":"Review–listing pairs"},color_discrete_sequence=["#8f526f"]))
        else: st.info("No review activity for this selection.")
    with r:
        st.subheader("Catalog price distribution")
        st.caption("Listing prices at the source snapshot, not transaction prices.")
        if len(q): plot(px.histogram(q,x="price",nbins=18,labels={"price":"Catalog price (USD)"},color_discrete_sequence=["#777e97"]))
        else: st.info("No matching catalog listings.")

with brands_tab:
    st.subheader("Brand performance")
    st.caption("“Unknown brand” includes missing and malformed labels; it is not a brand. It is excluded from brand rankings, but retained elsewhere.")
    bd=d.merge(q[["product_link_id","brand"]],on="product_link_id",validate="many_to_one")
    b=summarize(bd[bd.brand.ne("Unknown brand")],"brand").query("n >= @min_n")
    order=st.radio("Rank brands by",["Review volume","Mean stars","4–5 star share"],horizontal=True)
    col={"Review volume":"n","Mean stars":"mean_rating","4–5 star share":"high_share"}[order]
    top=b.sort_values(col,ascending=False).head(20).sort_values(col)
    if len(top):
        fig=px.bar(top,x=col,y="brand",orientation="h",hover_data={"n":":,","mean_rating":":.2f","high_share":":.1%"},labels={"n":"Review–listing pairs","mean_rating":"Mean stars","high_share":"4–5 star share","brand":"Brand"},color_discrete_sequence=["#93617a"])
        if col=="high_share": fig.update_xaxes(tickformat=".0%",range=[0,1])
        st.plotly_chart(style(fig,height=max(370,25*len(top)+75)),width="stretch",config={"displayModeBar":False})
    else: st.info("No known brands meet your minimum review count.")
    st.subheader("Product discovery")
    term=st.text_input("Search product or brand",placeholder="e.g. foundation, Fenty, primer")
    rank=st.selectbox("Sort product table by",["Review volume","Mean stars","4–5 star share","Lowest price"])
    candidates=prod[prod.n.ge(min_n)].copy()
    if term:
        candidates=candidates[candidates.label.str.contains(term,case=False,regex=False,na=False)]
    field={"Review volume":"n","Mean stars":"mean_rating","4–5 star share":"high_share","Lowest price":"price"}[rank]
    candidates=candidates.sort_values(field,ascending=(rank=="Lowest price"))
    display=candidates[["product_name","brand","category","price","n","mean_rating","high_share","catalog_rating","num_shades"]].rename(columns={"product_name":"Product","brand":"Brand","category":"Category","price":"Price (USD)","n":"Written pairs","mean_rating":"Mean stars","high_share":"4–5 star share","catalog_rating":"Catalog stars","num_shades":"Reported shades"})
    st.dataframe(display,width="stretch",hide_index=True,column_config={"Price (USD)":st.column_config.NumberColumn(format="$%.2f"),"Mean stars":st.column_config.NumberColumn(format="%.2f"),"4–5 star share":st.column_config.NumberColumn(format="percent"),"Catalog stars":st.column_config.NumberColumn(format="%.1f")})
    # Export percentages as numerical fractions with clearly labeled columns.
    st.download_button("Download filtered product table (CSV)",display.to_csv(index=False).encode("utf-8"),"makeup_product_insights.csv","text/csv",disabled=display.empty)
    st.caption("Catalog stars and reported shade counts come from listing metadata; written-review stars are recomputed from this filtered dataset. A blank shade count is unknown, not zero.")

with compare_tab:
    st.subheader("Compare up to three products")
    st.caption("Choose from listings with enough retained written review records under your filters.")
    avail=prod[prod.n.ge(min_n)].sort_values("n",ascending=False)
    if len(avail):
        chosen=st.multiselect("Select products",avail.label.tolist(),default=avail.label.head(min(2,len(avail))).tolist(),max_selections=3)
        cp=avail[avail.label.isin(chosen)].copy()
        if len(cp):
            cards=st.columns(len(cp))
            for card,(_,row) in zip(cards,cp.iterrows()):
                with card:
                    st.markdown("**"+str(row.product_name)+"**")
                    st.caption(f"{row.brand} · {row.category}")
                    st.metric("Mean stars",fmt_num(row.mean_rating))
                    st.metric("4–5 star share",fmt_pct(row.high_share))
                    st.metric("Catalog price",f"${row.price:,.2f}")
                    st.caption(f"{int(row.n):,} written review–listing pairs")
            rd=d[d.product_link_id.isin(cp.product_link_id)].groupby(["product_link_id","rating"],as_index=False).n.sum()
            rd=rd.merge(cp[["product_link_id","label"]],on="product_link_id")
            # Normalize within each chosen listing, not across listings.
            rd["share"]=rd.n/rd.groupby("product_link_id").n.transform("sum")
            st.markdown("#### Rating mix")
            fig=px.bar(rd,x="rating",y="share",color="label",barmode="group",hover_data={"n":":,","share":":.1%","label":False},labels={"rating":"Stars","share":"Share of written pairs","label":"Product"},color_discrete_sequence=PALETTE)
            fig.update_yaxes(tickformat=".0%")
            plot(fig)
            st.markdown("#### Price vs. observed satisfaction")
            fig=px.scatter(cp,x="price",y="mean_rating",size="n",color="label",hover_name="product_name",labels={"price":"Catalog price (USD)","mean_rating":"Mean written-review stars","label":"Product","n":"Written pairs"},color_discrete_sequence=PALETTE)
            fig.update_yaxes(range=[1,5.1])
            plot(fig)
        else: st.info("Select at least one product.")
    else: st.info("No products meet your current minimum review count.")

with themes_tab:
    st.subheader("What consumers talk about")
    st.caption("Transparent keyword rules measure mentions, not positive/negative sentiment. One review can mention several themes.")
    table=theme_table(d,a["themes"])
    if d.empty: st.info("No eligible reviews for this selection.")
    else:
        fig=px.bar(table,x="share",y="theme",color="rating_group",barmode="group",hover_data={"mentions":":,","eligible":":,","share":":.1%","rating_group":False},labels={"share":"Share of nonempty written review pairs","theme":"Theme","rating_group":"Rating group"},color_discrete_sequence=["#a45d7a","#697b9b"])
        fig.update_xaxes(tickformat=".0%",range=[0, max(.05, table.share.max()*1.15)])
        st.plotly_chart(style(fig,height=520),width="stretch",config={"displayModeBar":False})
        st.markdown("#### Theme detail")
        theme=st.selectbox("Investigate a theme",list(a["themes"]),format_func=lambda x:a["themes"][x])
        td=d.merge(q[["product_link_id","category"]],on="product_link_id",validate="many_to_one")
        tg=td.groupby("category",as_index=False).agg(mentions=(theme,"sum"),eligible=("text_n","sum"))
        tg=tg[tg.eligible.ge(min_n)].copy()
        tg["share"]=tg.mentions/tg.eligible
        if len(tg):
            fig=px.bar(tg.sort_values("share"),x="share",y="category",orientation="h",hover_data={"mentions":":,","eligible":":,","share":":.1%"},labels={"share":"Mention share","category":"Category"},color_discrete_sequence=["#b9838f"])
            fig.update_xaxes(tickformat=".0%",range=[0,1])
            plot(fig)
        else: st.info("No categories meet the minimum text support.")
        st.dataframe(table.assign(share_pct=(100*table.share).round(2))[["theme","rating_group","mentions","eligible","share_pct"]],hide_index=True,width="stretch")
        st.download_button("Download theme counts (CSV)",table.to_csv(index=False).encode(),"makeup_theme_counts.csv","text/csv")
    st.info("Theme differences are descriptive associations. No individual text or reviewer identity is distributed; discomfort mentions do not establish an adverse effect or clinical diagnosis.")

with ai_tab:
    render_intelligence(p,f,d)

with bridge:
    st.subheader("A companion to the Sephora skincare research")
    st.markdown("The same 4–5 vs. 1–3 star outcome is used for descriptive comparison, but the retailers, product domains, years and sampling frames differ. These are not controlled comparisons or evidence that one retailer performs better.")
    ref=pd.DataFrame({"Study":["Sephora skincare (prior project)","Ulta makeup (full cleaned snapshot)"],"records":[1094187,a["retained_review_listing_pairs"]],"high_share":[898129/1094187,a["high_rating_count"]/a["retained_review_listing_pairs"]]})
    st.dataframe(ref.rename(columns={"records":"Retained records","high_share":"4–5 star share"}),hide_index=True,width="stretch",column_config={"4–5 star share":st.column_config.NumberColumn(format="percent")})
    st.markdown("[Sephora research dashboard](https://beauty-consumer-intelligence-research.streamlit.app/) · [Research repository](https://github.com/MalykaMabom205/Sephora-ML-App) · [Ulta dataset on Kaggle](https://www.kaggle.com/datasets/zarasarkar/makeup-insights-customer-reviews)")
    st.subheader("Data quality and audit")
    st.caption("Full dataset audit; these figures do not change with dashboard filters.")
    audit_rows=[
        ("Raw source rows",a["source_rows"]),("Image records excluded",a["type_counts"]["image"]),("Video records excluded",a["type_counts"]["video"]),("Written source rows",a["written_rows"]),("Repeated written listing/review pairs removed",a["repeated_written_pairs_removed"]),("Pairs without matching listing removed",a["unmatched_written_pairs_removed"]),("Invalid stars removed",a["invalid_ratings_removed"]),("Retained written review–listing pairs",a["retained_review_listing_pairs"]),("Distinct review IDs (not people)",a["unique_review_ids_retained"]),("Review IDs associated with multiple listings",a["review_ids_shared_across_listings"]),("Catalog listings with written reviews",a["listings_with_reviews"]),("Catalog listings with missing/malformed brand",a["missing_brand"]),("Catalog listings with reported shade count",a["reported_shade_count"])]
    st.dataframe(pd.DataFrame(audit_rows,columns=["Audit step","Count"]),hide_index=True,width="stretch")
    st.markdown(f"""
- **Unit of analysis:** one written review ID per product-link listing. Shared review IDs across listings can remain; counts are not independent consumers.
- **Brand coverage:** {a["missing_brand"]:,}/{a["catalog_listings"]:,} listings have missing or malformed brand labels. Three observed placeholder values were mapped to Unknown brand; no names were inferred.
- **Shade information:** only {a["reported_shade_count"]:,}/{a["catalog_listings"]:,} listings have a reported count. This is not a shade-inclusivity assessment or a proxy for complexion coverage.
- **Recommendation:** denominator includes only explicit Yes or No responses. Missing does not mean No.
- **Review language:** keyword mentions overlap. They are not human-validated sentiment labels. No causal or population inference is supported.
- **Catalog and time:** historical prices and catalog ratings can differ from written subsets; 2024 is partial. No sales, demographics or purchase intent is measured.
- **Privacy and provenance:** the public snapshot contains product metadata and aggregate statistics only; no reviewer IDs, review text, nicknames or locations. The source page lists MIT; credit: Zara Sarkar / Luxxify.
""")
    st.download_button("Download data audit (JSON)",__import__("json").dumps(a,indent=2), "makeup_data_audit.json","application/json")
