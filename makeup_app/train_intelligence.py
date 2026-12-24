"""Rebuild classifier and privacy-preserving aspect snapshot from Kaggle v1 CSVs.
Usage: python makeup_app/train_intelligence.py --source /path/to/original_csvs
No raw review or user identifiers are exported. Training needs scikit-learn.
"""
from pathlib import Path
import argparse, hashlib, json, base64, gzip
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, recall_score, roc_auc_score, confusion_matrix
from prepare_data import load_source,KEY,THEMES,save_csv
from intelligence import normalized,analyze,predict_review,aspect_sentiment,GRAIN

ROOT=Path(__file__).resolve().parent

def packed_json(obj,path):
    raw=json.dumps(obj,separators=(",",":"),ensure_ascii=True).encode()
    path.write_text(base64.b64encode(gzip.compress(raw,mtime=0)).decode()+"\n")

def cleaned(p,r):
    t=r[r.type.eq("pure_text")].copy()
    cols=["rating","headline","comments","created_date","is_verified_buyer","bottom_line"]
    assert not t.groupby(KEY,dropna=False)[cols].nunique(dropna=False).gt(1).any(axis=1).any()
    d=t.drop_duplicates(KEY)
    d=d[d.product_link_id.isin(p.product_link_id)&d.rating.isin([1,2,3,4,5])].copy()
    d["year"]=pd.to_numeric(d.created_date.astype("string").str.extract(r"^(\d{4})",expand=False),errors="coerce").fillna(0).astype(int)
    d["verified"]=d.is_verified_buyer.map({"t":"yes","f":"not_marked"}).fillna("unknown")
    d["text"]=(d.headline.fillna("").astype(str)+" "+d.comments.fillna("").astype(str)).str.strip()
    return d

def metrics(y,probs,threshold):
    pred=probs>=threshold
    return {"accuracy":float(accuracy_score(y,pred)),"macro_f1":float(f1_score(y,pred,average="macro",zero_division=0)),"balanced_accuracy":float(balanced_accuracy_score(y,pred)),"lower_rating_recall":float(recall_score(y,pred,pos_label=0,zero_division=0)),"roc_auc":float(roc_auc_score(y,probs)),"confusion":confusion_matrix(y,pred,labels=[0,1]).tolist()}

def train(d,out,hashes):
    # Exclude all review IDs shared across listing IDs and all repeated normalized
    # review strings, rather than letting syndicated reviews cross split boundaries.
    n_start=len(d)
    shared=d.review_id.duplicated(keep=False)
    m=d[~shared].copy()
    n_shared=int(shared.sum())
    m["normalized"]=m.text.map(normalized)
    nonempty=m.normalized.str.len().gt(0)
    n_empty=int((~nonempty).sum()); m=m[nonempty].copy()
    identical=m.normalized.duplicated(keep=False)
    n_repeated=int(identical.sum()); m=m[~identical].reset_index(drop=True)
    m["y"]=(m.rating>=4).astype(int)
    splitter=GroupShuffleSplit(n_splits=1,test_size=.20,random_state=42)
    fit_val,test=next(splitter.split(m,groups=m.product_link_id))
    train_rel,val_rel=next(GroupShuffleSplit(n_splits=1,test_size=.20,random_state=43).split(m.iloc[fit_val],groups=m.iloc[fit_val].product_link_id))
    train_idx,val_idx=fit_val[train_rel],fit_val[val_rel]
    splits={k:m.iloc[idx].copy() for k,idx in [("train",train_idx),("validation",val_idx),("test",test)]}
    for c in ["product_link_id","review_id","normalized"]:
        sets=[set(x[c]) for x in splits.values()]
        assert all(not sets[i]&sets[j] for i,j in [(0,1),(0,2),(1,2)])
    vec=TfidfVectorizer(analyzer=analyze,min_df=7,max_features=5000,sublinear_tf=True,norm="l2",dtype=np.float64)
    xtr=vec.fit_transform(splits["train"].text)
    xva=vec.transform(splits["validation"].text); xte=vec.transform(splits["test"].text)
    ytr=splits["train"].y.to_numpy(); yva=splits["validation"].y.to_numpy(); yte=splits["test"].y.to_numpy()
    candidates=[]; best=None
    for weight in [None,"balanced"]:
        for c in [.25,1.,4.]:
            clf=LogisticRegression(C=c,class_weight=weight,max_iter=1000,random_state=42).fit(xtr,ytr)
            prob=clf.predict_proba(xva)[:,1]
            for threshold in np.arange(.15,.851,.025):
                score=f1_score(yva,prob>=threshold,average="macro",zero_division=0)
                candidates.append((float(score),weight,c,float(threshold)))
                if best is None or score>best[0]:
                    best=(float(score),weight,c,float(threshold),clf)
    val_f1,weight,c,threshold,clf=best
    test_probs=clf.predict_proba(xte)[:,1]
    model={"terms":vec.get_feature_names_out().tolist(),"idf":vec.idf_.tolist(),"coef":clf.coef_[0].tolist(),"intercept":float(clf.intercept_[0]),"threshold":threshold,"target":"4–5 stars vs 1–3 stars"}
    model["index"]={t:i for i,t in enumerate(model["terms"])}
    # Validate the safe, portable runtime representation against sklearn scores.
    manual=np.array([predict_review(t,model)["score"] if predict_review(t,model)["score"] is not None else 1/(1+np.exp(-model["intercept"])) for t in splits["test"].text])
    error=float(np.max(np.abs(manual-test_probs)))
    assert error<1e-10
    model.pop("index")
    packed_json(model,out/"review_model.json.gz.b64")
    majority=int(ytr.mean()>=.5)
    baseline=metrics(yte,np.full(len(yte),float(majority)),.5)
    report={"source_sha256":hashes,"sklearn_version":sklearn.__version__,"source_written_pairs":n_start,"shared_review_id_rows_excluded":n_shared,"empty_normalized_rows_excluded":n_empty,"repeated_normalized_rows_excluded":n_repeated,"eligible_rows":len(m),"splits":{k:{"rows":len(x),"products":int(x.product_link_id.nunique()),"lower":int(x.y.eq(0).sum()),"high":int(x.y.eq(1).sum())} for k,x in splits.items()},"split_overlap":{"product_link_ids":0,"review_ids":0,"normalized_text":0},"model":"TF-IDF unigram/bigram + Logistic Regression","feature_count":len(model["terms"]),"chosen_C":c,"class_weight":weight,"threshold":threshold,"validation_macro_f1":val_f1,"validation_configurations":len(candidates),"test":metrics(yte,test_probs,threshold),"majority_baseline":baseline,"portable_score_max_abs_error":error,"test_no_vocabulary_rows":int((xte.getnnz(axis=1)==0).sum()),"limitations":["Retrospective classification of existing stars, not sentiment ground truth or future ratings.","Product-link-disjoint split; distinct IDs can still refer to similar products or syndicated prose. Reviewer overlap and near-duplicate paraphrases were not audited.","Obvious rating expressions are stripped; residual rating cues and selection bias remain.","Score is uncalibrated; no model prediction is published for zero matched terms."]}
    (out/"ml_evaluation.json").write_text(json.dumps(report,indent=2)+"\n")
    print("MODEL",json.dumps(report,indent=2),flush=True)

def aspects(d,out):
    rows=[]
    for row in d.itertuples(index=False):
        results=aspect_sentiment(row.text)
        for key,value in results.items():
            rows.append((row.product_link_id,row.year,row.rating,row.verified,key,value["label"]))
    agg=pd.DataFrame(rows,columns=GRAIN+["aspect","label"]).groupby(GRAIN+["aspect","label"],as_index=False).size().rename(columns={"size":"n"})
    # Shard for small, inspectable GitHub text assets.
    keys=list(THEMES)
    for stale in out.glob("aspect_facts_*.csv.gz.b64"): stale.unlink()
    for n,i in enumerate(range(0,len(keys),3)):
        save_csv(agg[agg.aspect.isin(keys[i:i+3])],out/f"aspect_facts_{n:02d}.csv.gz.b64")
    report={"method":"VADER compound on aspect-bearing clauses; mixed if both positive and negative clauses; neutral otherwise; thresholds ±0.05","written_pairs":len(d),"aspect_assignments":int(agg.n.sum()),"aspect_counts":{str(k):int(v) for k,v in agg.groupby("aspect").n.sum().items()},"label_counts":{str(k):int(v) for k,v in agg.groupby("label").n.sum().items()},"validation":"Rule-based estimates, no manually labeled aspect-sentiment gold set. Multiple aspects in the same clause can inherit the same polarity."}
    (out/"aspect_evaluation.json").write_text(json.dumps(report,indent=2)+"\n")
    print("ASPECTS",json.dumps(report,indent=2),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source"); parser.add_argument("--output",type=Path,default=ROOT/"data")
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    p,r,hashes=load_source(args.source)
    d=cleaned(p,r)
    train(d,args.output,hashes)
    aspects(d,args.output)
if __name__=="__main__": main()
