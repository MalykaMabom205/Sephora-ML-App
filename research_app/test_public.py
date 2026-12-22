import copy
import json
import tempfile
import unittest
from pathlib import Path
from public_schema import load_public
from notebook07_schema import load_notebook07

HERE = Path(__file__).resolve().parent

class TestPublic(unittest.TestCase):
    def setUp(self):
        self.path = HERE / 'research_summary.json'
        self.payload = json.loads(self.path.read_text())

    def test_public_schema(self):
        self.assertEqual(load_public(self.path)['readiness'], 'aggregate_demo_only')

    def test_no_private_backend(self):
        source = (HERE / 'app_research.py').read_text()
        self.assertNotIn('research_core', source)
        self.assertNotIn('BEAUTY_RESEARCH_ROOT', source)

    def assert_rejected(self, payload):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'candidate.json'
            path.write_text(json.dumps(payload))
            with self.assertRaises(ValueError):
                load_public(path)

    def test_reject_unexpected_private_field(self):
        payload = copy.deepcopy(self.payload)
        payload['private_field'] = 'software-test marker'
        self.assert_rejected(payload)

    def test_reject_unknown_status(self):
        payload = copy.deepcopy(self.payload)
        payload['baseline_generation'][0]['status'] = 'unexpected'
        self.assert_rejected(payload)

    def test_reject_inconsistent_grounding_rate(self):
        payload = copy.deepcopy(self.payload)
        payload['grounding']['mean_normalized_support'] = 1.0
        self.assert_rejected(payload)

class TestNotebook07(unittest.TestCase):
    def setUp(self):
        self.path = HERE / 'notebook07_summary.json'
        self.payload = json.loads(self.path.read_text())

    def test_finalized_audit(self):
        data = load_notebook07(self.path)
        self.assertEqual(data['unique_claims'], 53)
        self.assertEqual(data['claim_occurrences'], 77)
        self.assertFalse(data['independent_human_verification'])
        self.assertEqual([r['fully_supported'] for r in data['arms']], [14,16,14,17])
        self.assertEqual([r['unsupported'] for r in data['arms']], [2,0,0,0])
        self.assertEqual([r['questions_with_supported_relevant_claim'] for r in data['arms']], [7,6,6,6])

    def assert_rejected(self, payload):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'invalid.json'
            path.write_text(json.dumps(payload))
            with self.assertRaises(ValueError):
                load_notebook07(path)

    def test_reject_private_fields(self):
        for level in ('root', 'arm'):
            with self.subTest(level=level):
                data = copy.deepcopy(self.payload)
                target = data if level == 'root' else data['arms'][0]
                target['original_review'] = 'synthetic private test marker'
                self.assert_rejected(data)

    def test_reject_wrong_grounding_rate(self):
        data = copy.deepcopy(self.payload)
        data['arms'][3]['fully_supported_rate'] = 1
        self.assert_rejected(data)

    def test_reject_wrong_coverage(self):
        data = copy.deepcopy(self.payload)
        data['arms'][0]['questions_with_supported_relevant_claim'] = 8
        self.assert_rejected(data)

    def test_reject_wrong_count(self):
        data = copy.deepcopy(self.payload)
        data['claim_occurrences'] += 1
        self.assert_rejected(data)

    def test_reject_false_independent_provenance(self):
        data = copy.deepcopy(self.payload)
        data['independent_human_verification'] = True
        self.assert_rejected(data)

    def test_reject_inconsistent_nli_gate(self):
        data = copy.deepcopy(self.payload)
        data['arms'][2]['automatic_nli_pass_rate_emitted'] = .5
        self.assert_rejected(data)


if __name__ == '__main__':
    unittest.main()
