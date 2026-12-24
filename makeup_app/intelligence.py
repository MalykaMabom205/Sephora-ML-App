"""Privacy-preserving text inference, heuristic aspect sentiment and product ranking."""
from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache
import base64, gzip, io, json, math, re, unicodedata
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from prepare_data import THEMES
from analytics import products

ROOT=Path(__file__).resolve().parent
LABELS=("positive","negative","neutral","mixed")
GRAIN=["product_link_id","year","rating","verified"]
PATTERNS={k:re.compile(v[1],re.I) for k,v in THEMES.items()}
CUES=re.compile(r"\b(?:[1-5]|one|two|three|four|five)\s*[-–]?\s*stars?\b|\b[1-5]\s*(?:/|out of)\s*5\b|\b(?:rated?|rating)\s*[:=]?\s*[1-5]\b",re.I)
CLAUSES=re.compile(r"(?<=[.!?;])\s+|[\r\n]+|\s+(?:but|however|whereas|although|yet)\s+",re.I)
TOKEN=re.compile(r"[a-z]{2,}")
URLS=re.compile(r"https?://\S+|www\.\S+|\b\S+@\S+\.\S+|@\w+",re.I)

def normalized(text):
    text=URLS.sub(" ",str(text))
    text=CUES.sub(" ",text)
    text=unicodedata.normalize("NFKD",text).encode("ascii","ignore").decode().lower()
    return " ".join(TOKEN.findall(text))

def analyze(text):
    words=normalized(text).split()
    return words+[a+" "+b for a,b in zip(words,words[1:])]

def read_packed(path):
    return gzip.decompress(base64.b64decode(path.read_text()))

def load_model(root=ROOT):
    model=json.loads(read_packed(root/"data"/"review_model.json.gz.b64"))
    # Index terms once rather than on every prediction.
    model["index"]={term:i for i,term in enumerate(model["terms"])}
    return model,json.loads((root/"data"/"ml_evaluation.json").read_text())

def predict_review(text,model):
    counts=Counter(t for t in analyze(text) if t in model["index"])
    if not counts:
        return {"score":None,"label":None,"matched_terms":0,"contributions":[]}
    indices={term:model["index"][term] for term in counts}
    weighted={t:(1+math.log(n))*model["idf"][indices[t]] for t,n in counts.items()}
    norm=math.sqrt(sum(v*v for v in weighted.values()))
    contributions=[(t,v/norm*model["coef"][indices[t]]) for t,v in weighted.items()]
    logit=model["intercept"]+sum(v for t,v in contributions)
    score=1/(1+math.exp(-max(-700,min(700,logit))))
    return {"score":score,"label":"4–5 stars" if score>=model["threshold"] else "1–3 stars","matched_terms":len(counts),"contributions":sorted(contributions,key=lambda x:abs(x[1]),reverse=True)}

@lru_cache(maxsize=1)
def analyzer():
    return SentimentIntensityAnalyzer()

@lru_cache(maxsize=30000)
def clause_score(clause):
    return analyzer().polarity_scores(clause)["compound"]

def aspect_sentiment(text):
    """One label per mentioned aspect; mixed means opposing clause polarities."""
    text=str(text).strip()
    if not text: return {}
    present={k for k,pattern in PATTERNS.items() if pattern.search(text)}
    if not present: return {}
    segments=[s.strip() for s in CLAUSES.split(text) if s.strip()]
    matches=defaultdict(list)
    for s in segments:
        hits=[k for k in present if PATTERNS[k].search(s)]
        if hits:
            score=clause_score(s)
            for k in hits: matches[k].append((s,score))
    result={}
    for k in sorted(present):
        evidence=matches.get(k) or [(text,clause_score(text))]
        pos=any(s>=.05 for _,s in evidence)
        neg=any(s<=-.05 for _,s in evidence)
        label="mixed" if pos and neg else "positive" if pos else "negative" if neg else "neutral"
        result[k]={"label":label,"evidence":evidence}
    return result

def load_aspects(root=ROOT):
    parts=[]
    for path in sorted((root/"data").glob("aspect_facts_*.csv.gz.b64")):
        parts.append(pd.read_csv(io.BytesIO(read_packed(path))))
    if not parts: raise FileNotFoundError("Aspect snapshot missing")
    return pd.concat(parts,ignore_index=True)

def filter_aspects(aspects,filtered_facts):
    return aspects.merge(filtered_facts[GRAIN].drop_duplicates(),on=GRAIN,how="inner",validate="many_to_one")

def aspect_summary(aspects):
    out=aspects.groupby(["aspect","label"],as_index=False).n.sum()
    out["mentions"]=out.groupby("aspect").n.transform("sum")
    out["share"]=out.n/out.mentions
    return out

def recommendations(catalog,facts,aspects,category,budget,brands=(),priorities=(),minimum=10,aspect_weight=.35,minimum_aspect=2):
    """Preference-constrained descriptive ranking, not purchase propensity.
    Uses shrinkage to the dataset aggregate and evidence for every selected aspect.
    """
    full=products(catalog,facts)
    baseline=float(full.high_n.sum()/full.n.sum())
    cand=full[(full.category.eq(category)) & (full.price.le(budget)) & (full.n.ge(minimum))].copy()
    if brands: cand=cand[cand.brand.isin(brands)].copy()
    cand["rating_component"]=(cand.high_n+20*baseline)/(cand.n+20)
    cand["aspect_component"]=float("nan")
    cand["aspect_mentions"]=0
    cand["aspect_details"]=""
    if priorities and not cand.empty:
        group=aspects[aspects.aspect.isin(priorities)].copy()
        group["pos"]=group.n.where(group.label.eq("positive"),0)
        global_aspect=group.groupby("aspect")[["n","pos"]].sum()
        totals=group.groupby(["product_link_id","aspect"],as_index=False)[["n","pos"]].sum()
        totals["prior"]=totals.aspect.map(global_aspect.pos/global_aspect.n)
        totals["component"]=(totals.pos+10*totals.prior)/(totals.n+10)
        totals=totals[totals.n.ge(minimum_aspect)]
        totals["detail"]=totals.apply(lambda r: f"{THEMES[r.aspect][0]}: {int(r.pos)}/{int(r.n)} positive",axis=1)
        support=totals.groupby("product_link_id").agg(aspect_component=("component","mean"),aspect_mentions=("n","sum"),matched=("aspect","nunique"),aspect_details=("detail","; ".join)).reset_index()
        support=support[support.matched.eq(len(set(priorities)))]
        cand=cand.drop(columns=["aspect_component","aspect_mentions","aspect_details"]).merge(support,on="product_link_id",how="inner")
        cand["score"]=(1-aspect_weight)*cand.rating_component+aspect_weight*cand.aspect_component
    else:
        cand["score"]=cand.rating_component
    return cand.sort_values(["score","n","price","product_link_id"],ascending=[False,False,True,True]).reset_index(drop=True)
