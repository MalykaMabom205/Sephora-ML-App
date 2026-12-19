"""Deliberately narrow public report contract. No private backend import."""
import json, math
from pathlib import Path
METHODS={'dense','lexical','hybrid'}
STATUS={'source_bound_format_pass','citation_format_pass','citation_format_normalized_pass','model_abstained','scope_abstained','retrieval_abstained','format_rejected','unknown_citation','generation_skipped'}
def require(condition):
    if not condition:
        raise ValueError("Invalid aggregate dashboard payload")

def load_public(path):
    payload=json.loads(Path(path).read_text())
    require(set(payload)=={'retrieval','baseline_generation','grounding','evaluation','readiness'})
    require(len(payload['retrieval'])==3)
    require({r['method'] for r in payload['retrieval']}==METHODS)
    for r in payload['retrieval']:
        require(set(r)=={'method','precision_at_5','ndcg_at_5'})
        require(all(isinstance(r[k],(int,float)) and math.isfinite(r[k]) and 0<=r[k]<=1 for k in ('precision_at_5','ndcg_at_5')))
    require(all(set(r)=={'status','count'} and r['status'] in STATUS and isinstance(r['count'],int) and r['count']>=0 for r in payload['baseline_generation']))
    require(set(payload['grounding'])=={'total_claims','fully_supported','partially_supported','unsupported','fully_supported_rate','unsupported_rate','mean_normalized_support'})
    g=payload['grounding']
    require(all(isinstance(v,(int,float)) and math.isfinite(v) and v>=0 for v in g.values()))
    require(all(g[k]==int(g[k]) for k in ('total_claims','fully_supported','partially_supported','unsupported')))
    require(g['total_claims']>0 and g['total_claims']==g['fully_supported']+g['partially_supported']+g['unsupported'])
    require(all(0<=g[k]<=1 for k in ('fully_supported_rate','unsupported_rate','mean_normalized_support')))
    require(abs(g['fully_supported_rate']-g['fully_supported']/g['total_claims'])<1e-8)
    require(abs(g['unsupported_rate']-g['unsupported']/g['total_claims'])<1e-8)
    require(abs(g['mean_normalized_support']-(2*g['fully_supported']+g['partially_supported'])/(2*g['total_claims']))<1e-8)
    require(set(payload['evaluation'])=={'questions','judged_pairs','index_size','embedding_dimension','retrieval_ai_assisted','grounding_ai_assisted'})
    require(all(type(payload['evaluation'][k]) is int and payload['evaluation'][k]>0 for k in ('questions','judged_pairs','index_size','embedding_dimension')))
    require(payload['evaluation']['retrieval_ai_assisted'] is True and payload['evaluation']['grounding_ai_assisted'] is True)
    require(payload['readiness']=='aggregate_demo_only')
    return payload
