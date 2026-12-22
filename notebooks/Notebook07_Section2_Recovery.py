# Run this once IMMEDIATELY BELOW the failed Section 2 cell, in the same runtime.
# Uses the verified corpus and original judgments already loaded by Section 2.
import numpy as np
import pandas as pd
import json
import importlib.metadata

required = ('retriever','grades','baseline','candidate_pool','packets','PACKETS','AGG',
            'PRIVATE','QUERIES','METHODS','K','base_ground','base_gen','atomic_csv',
            'evidence_gate','base_meta','DEVICE','pooled_metrics')
missing = [n for n in required if n not in globals()]
if missing:
    raise RuntimeError('Run Section 2 until the reported pool mismatch first. Missing: '+', '.join(missing))

KEYS = ['query_id','source_id']
def pool_keys(frame):
    return set(map(tuple,frame[KEYS].astype(str).drop_duplicates().to_numpy()))

expected_keys = pool_keys(grades)
observed_keys = pool_keys(candidate_pool)
if len(expected_keys)!=103 or len(grades)!=103:
    raise ValueError('Expected the original 103 unique judgments.')
if not pd.to_numeric(grades.relevance_0_1_2,errors='coerce').isin([0,1,2]).all():
    raise ValueError('Original relevance grades are incomplete or invalid.')
print('Original judged pairs:',len(expected_keys))
print('Currently retrieved unique pairs:',len(observed_keys))
print('Original pairs missing from current retrieval:',len(expected_keys-observed_keys))
print('New, unjudged pairs in current retrieval:',len(observed_keys-expected_keys))
print('Historical package versions:',base_meta.get('versions',{}))
print('Current packages:',{p:importlib.metadata.version(p) for p in
                          ('sentence-transformers','scikit-learn','transformers')})
# Re-use the original grade identifiers and ensure each belongs to the verified index.
corpus = retriever.corpus.reset_index(drop=True)
if not corpus.source_id.is_unique:
    raise ValueError('Verified corpus IDs are not unique.')
source_positions = {sid:i for i,sid in enumerate(corpus.source_id.astype(str))}
if not set(grades.source_id.astype(str)) <= set(source_positions):
    raise ValueError('Some original judged IDs are missing from the verified corpus.')
if set(grades.query_id)!=set(dict(QUERIES)):
    raise ValueError('Query IDs do not match the original benchmark.')

# Do not rerun or edit the old 103 annotations. Read original saved demo packets.
saved = pd.read_csv(PACKETS,usecols=['query_id','evidence'])
if set(saved.query_id)!={'Q01','Q02','Q03'} or not saved.query_id.is_unique:
    raise ValueError('Historical generation packets are missing or invalid.')
old_packets={row.query_id:json.loads(row.evidence) for row in saved.itertuples(index=False)}
for qid,records in old_packets.items():
    if not records or len(records)>K or len({r['source_id'] for r in records})!=len(records):
        raise ValueError('Invalid saved packet.')
    for r in records:
        sid=r['source_id']
        if (qid,sid) not in expected_keys: raise ValueError('Saved packet ID was not originally judged.')
        actual=corpus.iloc[source_positions[sid]]
        if (str(actual.product_name)!=str(r['product_name']) or
            float(actual.review_rating)!=float(r['review_rating']) or
            str(actual.text)!=str(r['text'])):
            raise ValueError('Saved evidence content does not match verified corpus.')
# Reproduction is only claimed when both the original pool and metrics match.
historical_pooled_metrics = globals().get('historical_pooled_metrics',pooled_metrics)
reproduction_ok=False
if expected_keys==observed_keys:
    try:
        reproduced=historical_pooled_metrics(candidate_pool,grades)
        check=reproduced.merge(baseline,on=['query_id','method'],suffixes=('_current','_05'),validate='one_to_one')
        reproduction_ok=(len(check)==24 and all(
            np.allclose(check[m+'_current'],check[m+'_05'],equal_nan=True,rtol=1e-9,atol=1e-10)
            for m in ('precision_at_5','ndcg_at_5')))
        if reproduction_ok:
            for qid,old in old_packets.items():
                e,_=evidence_gate(packets[qid,'hybrid'])
                if old!=e[['source_id','product_name','review_rating','text']].to_dict('records'):
                    reproduction_ok=False
                    break
    except ValueError:
        reproduction_ok=False

if reproduction_ok:
    retrieval_basis='exact_historical_reproduction'
    reproduced['verification_status']=retrieval_basis
    atomic_csv(reproduced,AGG/'reproduced_retrieval.csv')
    pooled_metrics=historical_pooled_metrics
    print('PASS: original pool, metrics, and ordered demo packets reproduced.')
else:
    retrieval_basis='current_rankings_on_original_judged_pool'
    # Recalculate scores, but only rank the 103 already-judged query/source pairs.
    # All grades are withheld from scoring and only used after ranking.
    catalog_parts=[]
    ranking_parts=[]
    packets={}
    for qid,q in QUERIES:
        ids=grades.loc[grades.query_id.eq(qid),'source_id'].astype(str).tolist()
        ix=np.array([source_positions[sid] for sid in ids],dtype=int)
        qvec=retriever.embedder.encode([q],normalize_embeddings=True,convert_to_numpy=True)[0].astype(np.float32)
        dense=np.asarray(retriever.vectors@qvec)
        lexical=np.asarray((retriever.lex_index@retriever.lex.transform([q]).T).toarray()).ravel()
        if not np.isfinite(dense).all() or not np.isfinite(lexical).all():
            raise ValueError('Nonfinite retrieval scores.')
        fused=np.zeros(len(corpus),dtype=float)
        # Same full-corpus RRF candidate depth and constant as Notebook 05.
        dorder=np.argsort(-dense,kind='stable')[:100]
        lorder=np.argsort(-lexical,kind='stable')[:100]
        lorder=lorder[lexical[lorder]>0]
        for order in (dorder,lorder):
            fused[order]+=1/(60+np.arange(1,len(order)+1))
        pool=corpus.iloc[ix][['source_id','product_id','product_name','brand_name','review_rating','text']].copy()
        pool['dense_similarity']=dense[ix]
        pool['lexical_similarity']=lexical[ix]
        pool['hybrid_rrf']=fused[ix]
        pool['query_id']=qid
        # Keep a separate catalog marker so Section 3 can rerank all judged pairs;
        # the catalog is never evaluated as a retrieval method.
        catalog_parts.append(pool.assign(method='_catalog',rank=0))
        for method,cols in [('dense',['dense_similarity']),('lexical',['lexical_similarity']),
                            ('hybrid',['hybrid_rrf','dense_similarity'])]:
            choices=pool.loc[pool.lexical_similarity.gt(0)].copy() if method=='lexical' else pool.copy()
            selected=(choices.sort_values(cols+['source_id'],ascending=[False]*len(cols)+[True],kind='stable')
                      .drop_duplicates('product_id').head(K).copy())
            selected['rank']=np.arange(1,len(selected)+1)
            ranking_parts.append(selected.assign(method=method))
            # For generation, keep the exact original demo evidence for Q01–Q03.
            # Q04–Q08 use the newly ranked hybrid packet from the original pool.
            if method=='hybrid' and qid in old_packets:
                old_ids=[r['source_id'] for r in old_packets[qid]]
                generation=pool.set_index('source_id').loc[old_ids].reset_index()
                generation['rank']=np.arange(1,len(generation)+1)
                # Never bypass the original evidence-similarity gate.
                gated,_=evidence_gate(generation)
                if gated.source_id.tolist()!=old_ids:
                    raise ValueError('Saved historical packet no longer passes the current evidence gate; stop for review.')
                packets[qid,method]=generation
            else:
                packets[qid,method]=selected.reset_index(drop=True)
    candidate_pool=pd.concat([*catalog_parts,*ranking_parts],ignore_index=True)
    if pool_keys(candidate_pool)!=expected_keys:
        raise ValueError('Fixed pool reconstruction did not preserve all 103 judged pairs.')
    def pooled_metrics(candidates,grades):
        """Evaluate ranked methods on a complete, fixed judged catalog. Never impute grades."""
        catalog=candidates.loc[candidates.method.eq('_catalog')]
        ranked=candidates.loc[~candidates.method.eq('_catalog')]
        keys=pool_keys(grades)
        if len(grades)!=103 or len(keys)!=103 or pool_keys(catalog)!=keys or len(catalog)!=103:
            raise ValueError('Fixed pool catalog differs from original 103 judgments.')
        if not pool_keys(ranked)<=keys or ranked.duplicated(['query_id','method','source_id']).any():
            raise ValueError('Ranking contains unjudged or duplicate candidates.')
        g=grades.copy(); g['grade']=pd.to_numeric(g.relevance_0_1_2,errors='coerce')
        if not g.grade.isin([0,1,2]).all(): raise ValueError('Invalid relevance grades.')
        lookup=g.set_index(KEYS).grade.to_dict()
        def dcg(values):
            v=np.asarray(values,dtype=float)
            return float(np.sum((2**v-1)/np.log2(np.arange(2,len(v)+2))))
        rows=[]
        methods=sorted(ranked.method.unique())
        for qid,_ in QUERIES:
            ideal=sorted(g.loc[g.query_id.eq(qid),'grade'],reverse=True)[:K]
            denom=dcg(ideal)
            for method in methods:
                d=ranked.loc[ranked.query_id.eq(qid)&ranked.method.eq(method)].sort_values('rank')
                if len(d)>K or not d.product_id.is_unique or d['rank'].tolist()!=list(range(1,len(d)+1)):
                    raise ValueError('Invalid ranking contract.')
                v=[lookup[(qid,sid)] for sid in d.source_id]
                rows.append({'query_id':qid,'method':method,'precision_at_5':sum(x>=1 for x in v)/K,
                             'ndcg_at_5':dcg(v)/denom if denom>0 else np.nan,
                             'evaluation_basis':'current_rankings_on_original_judged_pool'})
        return pd.DataFrame(rows)

    reproduced=pooled_metrics(candidate_pool,grades)
    # The legacy export filename is retained for compatibility with Section 10.
    # It contains the archived Notebook 05 metrics, NOT claimed reproductions.
    historical=baseline.copy()
    historical['verification_status']='historical_saved_not_reproduced'
    historical['new_experiment_basis']=retrieval_basis
    historical['generation_packet_basis']='Q01-Q03_exact_saved;Q04-Q08_current_fixed_pool_hybrid'
    atomic_csv(historical,AGG/'reproduced_retrieval.csv')
    print('Exact historical ranked-pool reproduction: NOT VERIFIED.')
    print('Continuing with an explicitly restricted fixed-pool experiment.')
    print('Original 103 source/query judgments preserved; no unjudged reviews included.')
    print('Q01–Q03 generation: exact saved evidence. Q04–Q08: current fixed-pool hybrid.')
    print('Current rankings within the original pool (not historical full-corpus scores):')
    display(reproduced.groupby('method')[['precision_at_5','ndcg_at_5']].mean().round(4))

atomic_csv(base_ground,AGG/'historical_grounding.csv')
atomic_csv(base_gen[['query_id','status','evidence_count','citation_count']],AGG/'historical_generation_structure.csv')
print('Historical input files remain untouched.')
print('PASS: ready to proceed to Section 3. Evaluation basis:',retrieval_basis)
