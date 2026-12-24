import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from analytics import load_data,filter_data,summarize,products,theme_table
from streamlit.testing.v1 import AppTest

class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p,cls.f,cls.a=load_data()

    def test_snapshot_totals(self):
        p,f,a=self.p,self.f,self.a
        self.assertEqual(len(p),a["catalog_listings"])
        self.assertEqual(int(f.n.sum()),a["retained_review_listing_pairs"])
        self.assertEqual(int(f.loc[f.rating>=4,"n"].sum()),a["high_rating_count"])
        self.assertAlmostEqual(float(summarize(f).mean_rating.iloc[0]),a["mean_rating"])
        self.assertEqual(int(f.recommend_n.sum()),a["recommend_answered_count"])
        self.assertTrue((f[list(a["themes"])].max(axis=1)<=f.text_n).all())
        self.assertTrue(f.product_link_id.isin(p.product_link_id).all())
        self.assertFalse({"review_id","comments","nickname","location"}.intersection(f.columns))
        self.assertEqual(a["source_rows"],sum(a["type_counts"].values()))
        self.assertEqual(a["written_rows"]-a["repeated_written_pairs_removed"]-a["unmatched_written_pairs_removed"]-a["invalid_ratings_removed"],a["retained_review_listing_pairs"])

    def test_filters_and_denominators(self):
        q,d=filter_data(self.p,self.f,["Foundation"],(),(10,50),(2022,2024),"yes",[4,5])
        self.assertTrue(len(d)>0)
        self.assertTrue(q.category.eq("Foundation").all())
        self.assertTrue(d.verified.eq("yes").all())
        self.assertEqual(summarize(d).high_share.iloc[0],1)
        self.assertEqual(products(q,d).n.sum(),d.n.sum())
        tt=theme_table(d,self.a["themes"])
        self.assertTrue(tt[tt.rating_group.eq("1–3 stars")].share.isna().all())

    def test_streamlit_default_and_filters(self):
        app=AppTest.from_file(str(Path(__file__).parent/"app.py"),default_timeout=60).run()
        self.assertEqual(len(app.exception),0,repr(app.exception))
        self.assertEqual(app.metric[1].value,"27,815")
        app.sidebar.multiselect[0].set_value(["Foundation"]).run()
        self.assertEqual(len(app.exception),0,repr(app.exception))
        self.assertNotEqual(app.metric[1].value,"27,815")
        app.sidebar.radio[0].set_value("Marked verified").run()
        self.assertEqual(len(app.exception),0,repr(app.exception))
        app.sidebar.multiselect[2].set_value([1]).run()
        self.assertEqual(len(app.exception),0,repr(app.exception))
        self.assertEqual(app.metric[3].value,"0.0%")
        app.sidebar.button[0].click().run()
        self.assertEqual(len(app.exception),0,repr(app.exception))
        self.assertEqual(app.metric[1].value,"27,815")

if __name__=="__main__":
    unittest.main()
