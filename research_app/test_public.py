import copy
import json
import tempfile
import unittest
from pathlib import Path
from public_schema import load_public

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

if __name__ == '__main__':
    unittest.main()
