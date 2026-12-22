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


NOTEBOOK07_ARMS = (
    'A_small_hybrid',
    'B_larger_hybrid',
    'C_larger_hybrid_nli',
    'D_larger_reranked_nli',
)
NOTEBOOK07_COUNTS = {
    'questions', 'answered', 'claims_emitted', 'fully_supported',
    'partially_supported', 'unsupported', 'fully_supported_relevant_claims',
    'questions_with_supported_relevant_claim', 'nli_scored_emitted',
    'nli_contradiction_flag_emitted', 'nli_neutral_argmax_emitted',
}
NOTEBOOK07_RATES = {
    'answer_rate', 'fully_supported_rate', 'unsupported_rate',
    'mean_normalized_support', 'direct_relevance_rate',
    'supported_relevant_question_rate', 'citation_compliance_answered',
    'automatic_nli_pass_rate_emitted', 'scope_abstention_rate',
}


def load_notebook07(path):
    """Validate only the aggregate four-arm report; reject extra fields."""
    p = json.loads(Path(path).read_text())
    require(isinstance(p, dict) and set(p) == {
        'run_id', 'audit_status', 'independent_human_verification',
        'unique_claims', 'claim_occurrences', 'provenance', 'arms',
    })
    require(p['run_id'] == '20261221T003644878621Z')
    require(p['audit_status'] == 'completed_self_with_ai_guidance')
    require(p['independent_human_verification'] is False)
    require(p['provenance'] == 'owner_reported_finalized_colab_tables')
    require(type(p['unique_claims']) is int and p['unique_claims'] == 53)
    require(type(p['claim_occurrences']) is int and p['claim_occurrences'] == 77)
    require(isinstance(p['arms'], list) and len(p['arms']) == len(NOTEBOOK07_ARMS))
    require(all(isinstance(r, dict) and set(r) == (
        NOTEBOOK07_COUNTS | NOTEBOOK07_RATES | {'arm'}
    ) for r in p['arms']))
    require(tuple(r['arm'] for r in p['arms']) == NOTEBOOK07_ARMS)

    def matches(actual, numerator, denominator):
        # Displayed Notebook 07 rates are rounded to four decimal places.
        return denominator > 0 and abs(actual - numerator / denominator) <= 0.00005001

    for r in p['arms']:
        require(all(type(r[k]) is int and r[k] >= 0 for k in NOTEBOOK07_COUNTS))
        require(all(type(r[k]) in (int, float) and math.isfinite(r[k])
                    and 0 <= r[k] <= 1 for k in NOTEBOOK07_RATES))
        n, q = r['claims_emitted'], r['questions']
        require(n > 0 and q == 8 and 0 < r['answered'] <= q)
        require(r['answered'] <= n <= 3 * r['answered'])
        require(r['fully_supported'] + r['partially_supported'] + r['unsupported'] == n)
        require(matches(r['answer_rate'], r['answered'], q))
        require(matches(r['fully_supported_rate'], r['fully_supported'], n))
        require(matches(r['unsupported_rate'], r['unsupported'], n))
        require(matches(r['mean_normalized_support'],
                        2 * r['fully_supported'] + r['partially_supported'], 2 * n))
        direct = round(r['direct_relevance_rate'] * n)
        require(matches(r['direct_relevance_rate'], direct, n))
        require(r['fully_supported_relevant_claims'] <= min(direct, r['fully_supported']))
        covered = r['questions_with_supported_relevant_claim']
        require(covered <= min(r['answered'], r['fully_supported_relevant_claims']))
        require(matches(r['supported_relevant_question_rate'], covered, q))
        scored = r['nli_scored_emitted']
        require(0 < scored <= n)
        require(r['nli_contradiction_flag_emitted'] <= scored)
        require(r['nli_neutral_argmax_emitted'] <= scored)
        require(matches(r['automatic_nli_pass_rate_emitted'],
                        round(r['automatic_nli_pass_rate_emitted'] * n), n))
        if r['arm'].endswith('_nli'):
            require(r['automatic_nli_pass_rate_emitted'] == 1)
            require(r['nli_contradiction_flag_emitted'] == 0)
            require(r['nli_neutral_argmax_emitted'] == 0)
    require(sum(r['claims_emitted'] for r in p['arms']) == p['claim_occurrences'])
    require(max(r['claims_emitted'] for r in p['arms']) <= p['unique_claims'] <= p['claim_occurrences'])
    return p
