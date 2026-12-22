"""Smoke-test the public app against its verified aggregate-only payload."""
import sys
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


class TestStreamlitSmoke(unittest.TestCase):
    def test_dashboard_render(self):
        app = AppTest.from_file(str(HERE / "app_research.py"), default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(app.title[0].value, "Beauty Consumer Intelligence")
        self.assertEqual(
            {metric.label: metric.value for metric in app.metric},
            {
                "Best Precision@5": "95.0%",
                "Best NDCG@5": "85.97%",
                "Judged candidate/query pairs": "103",
                "Fully supported claims": "1/9",
                "Unsupported claims": "22.2%",
                "Mean graded support": "44.4%",
                "Highest full support": "89.47%",
                "Unsupported in leading arm": "0/19",
                "In-scope questions answered": "7/8",
                "Supported + relevant coverage": "6/8",
            },
        )
        self.assertEqual(len(app.dataframe), 4)
        self.assertTrue(any("Advanced RAG evaluation" in h.value for h in app.header))
        self.assertTrue(any("Self-review with AI guidance" in w.value for w in app.warning))
        self.assertTrue(any("do not establish claim accuracy" in w.value for w in app.warning))
        self.assertTrue(any("Dataset attribution" in c.value for c in app.caption))
        self.assertFalse(app.text_input)
        self.assertFalse(app.text_area)


if __name__ == "__main__":
    unittest.main()
