from pathlib import Path
import base64, gzip, io, json
import pandas as pd

ROOT = Path(__file__).resolve().parent

def load_data(root=ROOT):
    def read(name):
        compressed=base64.b64decode((root/"data"/name).read_text())
        return pd.read_csv(io.BytesIO(gzip.decompress(compressed)))
    p=read("catalog.csv.gz.b64")
    f=read("review_facts.csv.gz.b64")
    a=json.loads((root/"data"/"audit.json").read_text())
    return p,f,a

def filter_data(p,f,categories=(),brands=(),price=None,years=None,verified="all",ratings=()):
    q=p.copy()
    if categories: q=q[q.category.isin(categories)]
    if brands: q=q[q.brand.isin(brands)]
    if price is not None: q=q[q.price.between(*price)]
    d=f[f.product_link_id.isin(q.product_link_id)].copy()
    if years is not None: d=d[d.year.between(*years)]
    if verified!="all": d=d[d.verified.eq(verified)]
    if ratings: d=d[d.rating.isin(ratings)]
    return q,d

def summarize(f,group=None):
    d=f.assign(star_sum=f.rating*f.n,high_n=f.n.where(f.rating>=4,0),lower_n=f.n.where(f.rating<=3,0))
    fields=["n","star_sum","high_n","lower_n","text_n","recommend_n","recommend_yes"]
    if group is None:
        out=d[fields].sum().to_frame().T
    else:
        out=d.groupby(group,as_index=False,dropna=False)[fields].sum()
    out["mean_rating"]=out.star_sum/out.n.replace(0,float("nan"))
    out["high_share"]=out.high_n/out.n.replace(0,float("nan"))
    out["recommend_share"]=out.recommend_yes/out.recommend_n.replace(0,float("nan"))
    return out

def products(p,f):
    out=p.merge(summarize(f,"product_link_id"),on="product_link_id",how="left",validate="one_to_one")
    for c in ["n","high_n","lower_n","text_n","recommend_n","recommend_yes"]:
        out[c]=out[c].fillna(0).astype(int)
    out["label"]=out.product_name+" · "+out.brand+" (#"+out.product_link_id.astype(str)+")"
    return out

def theme_table(f,themes):
    rows=[]
    for label,group in [("1–3 stars",f[f.rating<=3]),("4–5 stars",f[f.rating>=4])]:
        denom=int(group.text_n.sum())
        for key,theme in themes.items():
            count=int(group[key].sum())
            rows.append({"rating_group":label,"theme":theme,"mentions":count,"eligible":denom,"share":count/denom if denom else float("nan")})
    return pd.DataFrame(rows)
