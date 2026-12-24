"""Generate privacy-preserving, reproducible dashboard snapshots from Luxxify v1.
Run from any directory: python makeup_app/prepare_data.py --source /path/to/csvs
Without --source, retrieve the two CSVs from Kaggle's public dataset archive.
Never publishes raw review text, reviewer identifiers, or locations.
"""
from pathlib import Path
import argparse, base64, gzip, hashlib, io, json, re, urllib.request, zipfile
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = "zarasarkar/makeup-insights-customer-reviews"
URL = "https://www.kaggle.com/api/v1/datasets/download/" + SOURCE + "?datasetVersionNumber=1"
FILES = ("cleaned_makeup_products.csv", "cleaned_makeup_reviews.csv")
THEMES = {
    "shade": ("Shade & undertone", r"\b(?:shades?|undertones?|oxidiz\w*|oxidis\w*|colou?r match|shade range|too (?:dark|light|orange|pink|yellow))\b"),
    "coverage": ("Coverage", r"\b(?:coverage|buildable|full cover|light cover|sheer|conceal\w*)\b"),
    "finish": ("Finish & oil", r"\b(?:matte|dewy|glow\w*|shiny|shine|oily|greasy|radiant|satin|oil control)\b"),
    "wear": ("Wear & longevity", r"\b(?:long[- ]lasting|longevity|all day|lasting|lasts?|staying power|wears?|wear time|fades?|fading|creases?|creasing)\b"),
    "texture": ("Texture & feel", r"\b(?:texture|heavy|lightweight|cakey|caking|flaky|drying|smooth|sticky|settles?|patchy)\b"),
    "application": ("Application", r"\b(?:apply|appl\w+ation|blend\w*|brush|sponge|easy to use|difficult to use)\b"),
    "transfer": ("Transfer & smudging", r"\b(?:transfer\w*|smudg\w*|rubbed off|rubs off|waterproof|sweatproof)\b"),
    "value": ("Price & value", r"\b(?:price|cost|expensive|cheap|affordable|worth|value|money|overpriced)\b"),
    "packaging": ("Packaging", r"\b(?:packaging|bottle|pump|compact|container|dropper|tube|lid|cap|leak\w*)\b"),
    "irritation": ("Discomfort & irritation", r"\b(?:irritat\w*|breakouts?|broke me out|itch\w*|burning|stinging|rashes?|reaction|sensitive skin)\b"),
}
BAD_BRANDS = {"Ask A Question", "Find your shade", "Write A Review"}
PRODUCT_FIELDS = ["product_link_id","product_name","brand","category","price","num_shades","rating","recommended_ratio"]
REVIEW_FIELDS = ["product_link_id","review_id","type","rating","headline","comments","created_date","is_verified_buyer","bottom_line"]
KEY = ["product_link_id","review_id"]
NUMERIC_COUNTS = ["n","text_n","recommend_n","recommend_yes"] + list(THEMES)

def load_source(source):
    if source:
        streams = [Path(source)/name for name in FILES]
        digest = {x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in streams}
        return pd.read_csv(streams[0], usecols=PRODUCT_FIELDS), pd.read_csv(streams[1], usecols=REVIEW_FIELDS, low_memory=False), digest
    with urllib.request.urlopen(URL, timeout=180) as response:
        archive = response.read()
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        raw = [z.read(name) for name in FILES]
    digest = {name: hashlib.sha256(content).hexdigest() for name,content in zip(FILES, raw)}
    return pd.read_csv(io.BytesIO(raw[0]),usecols=PRODUCT_FIELDS), pd.read_csv(io.BytesIO(raw[1]),usecols=REVIEW_FIELDS,low_memory=False), digest

def save_csv(frame, path):
    raw = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    # Text-armored gzip for compatibility with ordinary GitHub text-file tooling.
    path.write_text(base64.b64encode(gzip.compress(raw,mtime=0)).decode("ascii")+"\n")

def build(p,r,digest):
    assert p.product_link_id.is_unique, "Expected unique catalog listing key."
    r = r.copy()
    t = r.loc[r.type.eq("pure_text")].copy()
    conflicts = t.groupby(KEY,dropna=False)[["rating","headline","comments","created_date","is_verified_buyer","bottom_line"]].nunique(dropna=False).gt(1).any(axis=1).sum()
    if conflicts:
        raise ValueError(f"{conflicts} conflicting duplicate review/listing pairs; investigate before export.")
    dedup = t.drop_duplicates(KEY).copy()
    matched = dedup[dedup.product_link_id.isin(p.product_link_id)].copy()
    valid = matched.rating.isin([1,2,3,4,5])
    d = matched.loc[valid].copy()
    d["year"] = pd.to_numeric(d.created_date.astype("string").str.extract(r"^(\d{4})",expand=False),errors="coerce").fillna(0).astype(int)
    d["verified"] = d.is_verified_buyer.map({"t":"yes","f":"not_marked"}).fillna("unknown")
    text = (d.headline.fillna("").astype(str)+" "+d.comments.fillna("").astype(str)).str.strip()
    d["n"] = 1
    d["text_n"] = text.ne("").astype(int)
    d["recommend_n"] = d.bottom_line.isin(["Yes","No"]).astype(int)
    d["recommend_yes"] = d.bottom_line.eq("Yes").astype(int)
    for key,(_,pattern) in THEMES.items():
        d[key] = text.str.contains(pattern, flags=re.I, regex=True, na=False).astype(int)
    facts = d.groupby(["product_link_id","year","rating","verified"],as_index=False,dropna=False)[NUMERIC_COUNTS].sum()
    p = p.copy()
    invalid_brand = p.brand.isin(BAD_BRANDS)
    p["brand"] = p.brand.mask(invalid_brand).fillna("Unknown brand")
    p["category"] = p.category.fillna("Uncategorized")
    p["catalog_rating"] = p.pop("rating")
    p["catalog_recommendation"] = p.pop("recommended_ratio")
    audit = {
        "source": SOURCE, "version": 1, "license_listed": "MIT",
        "source_sha256": digest,
        "catalog_listings": int(len(p)), "source_rows":int(len(r)),
        "type_counts": {str(k):int(v) for k,v in r.type.value_counts().items()},
        "written_rows":int(len(t)), "repeated_written_pairs_removed":int(len(t)-len(dedup)),
        "deduplicated_written_pairs":int(len(dedup)), "unmatched_written_pairs_removed":int(len(dedup)-len(matched)),
        "invalid_ratings_removed":int((~valid).sum()),"retained_review_listing_pairs":int(len(d)),
        "unique_review_ids_retained":int(d.review_id.nunique()),
        "review_ids_shared_across_listings":int(d.groupby("review_id").product_link_id.nunique().gt(1).sum()),
        "listings_with_reviews":int(d.product_link_id.nunique()),
        "missing_brand":int((p.brand=="Unknown brand").sum()),"invalid_brand_labels_removed":int(invalid_brand.sum()),
        "missing_category":int((p.category=="Uncategorized").sum()),"reported_shade_count":int(p.num_shades.notna().sum()),
        "nonempty_title_or_body":int(d.text_n.sum()),"year_min":int(d.loc[d.year.gt(0),"year"].min()),
        "year_max":int(d.year.max()),"high_rating_count":int(d.rating.ge(4).sum()),
        "mean_rating":float(d.rating.mean()),"verified_marked_count":int(d.verified.eq("yes").sum()),
        "recommend_answered_count":int(d.recommend_n.sum()),"recommend_yes_count":int(d.recommend_yes.sum()),
        "fact_rows":int(len(facts)),
        "themes":{k:v[0] for k,v in THEMES.items()},
    }
    assert facts.n.sum()==len(d)
    assert (facts[list(THEMES)].max(axis=1)<=facts.text_n).all()
    return p,facts,audit

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",help="Directory containing original two CSVs")
    parser.add_argument("--output",type=Path,default=ROOT/"data")
    args=parser.parse_args()
    p,r,digest=load_source(args.source)
    catalog,facts,audit=build(p,r,digest)
    args.output.mkdir(parents=True,exist_ok=True)
    save_csv(catalog,args.output/"catalog.csv.gz.b64")
    save_csv(facts,args.output/"review_facts.csv.gz.b64")
    (args.output/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(json.dumps(audit,indent=2))

if __name__=="__main__":
    main()
