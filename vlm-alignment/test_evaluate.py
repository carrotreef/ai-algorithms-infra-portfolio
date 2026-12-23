import unittest
from pathlib import Path
from fashion import load_data
import numpy as np
from sklearn.datasets import load_digits
from evaluate import fixed_holdout,normalize,metrics,centroid_baseline,preprocess

class Tests(unittest.TestCase):
    def test_split(self):
        d=load_digits()
        tr,te=fixed_holdout(d.target)
        self.assertFalse(set(tr)&set(te))
        self.assertEqual(len(tr)+len(te),len(d.target))
        self.assertEqual(np.bincount(d.target[te]).tolist(),[12]*10)
        np.testing.assert_array_equal(te,fixed_holdout(d.target)[1])
    def test_metrics_perfect(self):
        labels=np.tile(np.arange(10),3)
        m=metrics(np.eye(10)[labels],labels)
        self.assertEqual(m["accuracy"],1.)
        self.assertEqual(m["macro_text_to_image_AP"],1.)
    def test_normalization(self):
        z=normalize(np.array([[3.,4.],[5.,12.]]))
        np.testing.assert_allclose(np.linalg.norm(z,axis=1),1.)
        with self.assertRaises(ValueError):normalize(np.zeros((1,2)))
    def test_preprocess(self):
        config={"crop_size":{"width":224,"height":224},"image_mean":[.5]*3,"image_std":[.5]*3}
        a=preprocess(np.zeros((1,8,8)),config)
        self.assertEqual(a.shape,(1,3,224,224))
        np.testing.assert_allclose(a,-1.)
    @unittest.skipUnless(Path(".data/t10k-images-idx3-ubyte.gz").exists(),"fetch Fashion-MNIST first")
    def test_fashion_source(self):
        x,y=load_data(Path(".data"))
        self.assertEqual(x.shape,(10000,28,28))
        self.assertEqual(np.bincount(y).tolist(),[1000]*10)
    def test_baseline(self):
        d=load_digits(); tr,te=fixed_holdout(d.target)
        out=centroid_baseline(d.data,d.target,tr,te)
        self.assertGreater(out["accuracy"],.1)

if __name__=="__main__":
    unittest.main()
