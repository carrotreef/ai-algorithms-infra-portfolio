import unittest
import numpy as np
import retrieval
import anomaly

class RetrievalTests(unittest.TestCase):
    def test_scores(self):
        for method in ("word","char_wb","hybrid"):
            result=retrieval.evaluate(method)
            self.assertTrue(all(0<=v<=1.000001 for v in result.values()))
            hits=retrieval.search("astronomy red flashlight",method,3)
            self.assertEqual(len({h["id"] for h in hits}),3)
            self.assertEqual(hits[0]["id"],"d11")

class AnomalyTests(unittest.TestCase):
    def test_source_split(self):
        x,y,tr,va,te=anomaly.split_sources()
        self.assertEqual(len(set(tr)|set(va)|set(te)),len(x))
        self.assertFalse(set(tr)&set(va))
        self.assertFalse(set(tr)&set(te))
        self.assertFalse(set(va)&set(te))
        self.assertEqual(set(y[tr]),set(range(10)))
    def test_corrupt_determinism(self):
        x,_,_,_,te=anomaly.split_sources()
        original=x[te[:10]].copy()
        a,k=anomaly.corrupt(original,42)
        b,j=anomaly.corrupt(original,42)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(k,j)
        np.testing.assert_array_equal(original,x[te[:10]])
        self.assertTrue(np.any(a!=original))
    def test_detector(self):
        x,_,tr,va,te=anomaly.split_sources()
        detector=anomaly.Detector().fit(x[tr[:50]])
        for mode in ["global","local"]:
            s=detector.scores(x[va[:4]],mode)
            self.assertEqual(s.shape,(4,))
            self.assertTrue(np.isfinite(s).all())

if __name__ == "__main__":
    unittest.main()
