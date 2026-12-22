"""Validation contract for the finalized Notebook 07 aggregate report."""
import json, math
from pathlib import Path
from public_schema import require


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
