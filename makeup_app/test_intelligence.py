import json, math, sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from analytics import load_data,filter_data
from intelligence import *
from streamlit.testing.v1 import AppTest

class IntelligenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p,cls.f,cls.a=load_data()
        cls.model,cls.report=load_model()
        cls.aspects=load_aspects()

    def test_model_audit_and_inference(self):
        m,r=self.model,self.report
        self.assertEqual(r["source_sha256"],self.a["source_sha256"])
        self.assertEqual(sum(s["rows"] for s in r["splits"].values()),r["eligible_rows"])
        self.assertEqual(r["eligible_rows"]+r["shared_review_id_rows_excluded"]+r["empty_normalized_rows_excluded"]+r["repeated_normalized_rows_excluded"],r["source_written_pairs"])
        self.assertTrue(all(x==0 for x in r["split_overlap"].values()))
        self.assertLess(r["portable_score_max_abs_error"],1e-10)
        self.assertEqual(sum(map(sum,r["test"]["confusion"])),r["splits"]["test"]["rows"])
        self.assertGreater(r["test"]["macro_f1"],r["majority_baseline"]["macro_f1"])
        self.assertNotIn("five stars",normalized("five stars for this"))
        self.assertIsNone(predict_review("12345",m)["score"])
        x=predict_review("The foundation has wonderful coverage and blends beautifully.",m)
        y=predict_review("Terrible foundation, patchy and cakey. I hate it.",m)
        self.assertGreater(x["score"],y["score"])
        measured=1/(1+math.exp(-(m["intercept"]+sum(v for _,v in x["contributions"]))))
        self.assertAlmostEqual(measured,x["score"])

    def test_aspect_grain_and_reconciliation(self):
        a,f=self.aspects,self.f
        self.assertEqual(int(a.n.sum()),41311)
        self.assertFalse(a.duplicated(GRAIN+["aspect","label"]).any())
        for key in THEMES:
            self.assertEqual(int(a[a.aspect.eq(key)].n.sum()),int(f[key].sum()))
        _,d=filter_data(self.p,f,["Foundation"],(),(10,50),(2022,2024),"yes",[1,2,3])
        subset=filter_aspects(a,d)
        self.assertEqual(int(subset.n.sum()),int(d[list(THEMES)].sum().sum()))
        self.assertTrue(set(subset.label).issubset(LABELS))
        self.assertEqual(aspect_sentiment("The coverage is excellent, but the packaging is awful.")["coverage"]["label"],"positive")
        self.assertEqual(aspect_sentiment("The coverage is excellent, but the packaging is awful.")["packaging"]["label"],"negative")
        self.assertEqual(aspect_sentiment("I love the coverage. I hate the coverage.")["coverage"]["label"],"mixed")
        self.assertEqual(aspect_sentiment(""),{})

    def test_ranker_constraints(self):
        r=recommendations(self.p,self.f,self.aspects,"Foundation",50,priorities=["coverage","wear"],minimum=10)
        self.assertFalse(r.empty)
        self.assertTrue(r.category.eq("Foundation").all())
        self.assertTrue(r.price.le(50).all())
        self.assertTrue(r.n.ge(10).all())
        self.assertTrue(r.score.between(0,1).all())
        self.assertTrue(r.score.is_monotonic_decreasing)
        self.assertTrue(r.matched.eq(2).all())
        self.assertTrue(r.aspect_mentions.ge(4).all())
        self.assertTrue(r.product_link_id.is_unique)
        branded=recommendations(self.p,self.f,self.aspects,"Foundation",50,brands=["Milani"],minimum=1)
        self.assertTrue(branded.brand.eq("Milani").all())
        self.assertTrue(recommendations(self.p,self.f,self.aspects,"Foundation",0).empty)
        no_aspect=recommendations(self.p,self.f,self.aspects,"Foundation",50,minimum=10)
        self.assertTrue(no_aspect.score.eq(no_aspect.rating_component).all())

    def test_live_controls(self):
        app=AppTest.from_file(str(Path(__file__).parent/"app.py"),default_timeout=60).run()
        self.assertEqual(len(app.exception),0,repr(app.exception))
        app.text_area[0].set_value("The coverage is excellent, but the packaging is awful.")
        next(x for x in app.button if x.label=="Analyze review").click().run()
        self.assertEqual(len(app.exception),0,repr(app.exception))
        self.assertTrue(any(x.label=="Predicted rating class" for x in app.metric))
        self.assertTrue(any(x.label=="High-rating model score" for x in app.metric))
        app.selectbox(key="rec_category").set_value("Concealer").run()
        self.assertEqual(len(app.exception),0,repr(app.exception))
        app.slider(key="rec_budget").set_value(2.0).run()
        self.assertEqual(len(app.exception),0,repr(app.exception))
        app.multiselect(key="rec_aspects").set_value([]).run()
        self.assertEqual(len(app.exception),0,repr(app.exception))

if __name__=="__main__":
    unittest.main()
