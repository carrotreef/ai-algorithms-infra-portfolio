import unittest
import numpy as np
from benchmark import split_sources,inject,make_pairs,knn_dist,local_map,calibrate,add_fusion,paired_bootstrap,metric
class Tests(unittest.TestCase):
    def test_splits(self):
        labels=np.repeat(np.arange(10),120)
        refs,cal,test,old=split_sources(labels,91,10,12,20)
        self.assertEqual(set(cal),set(range(5)))
        self.assertEqual(set(test),set(range(5,10)))
        s=[set(np.concatenate(list(x.values()))) for x in (refs,cal,test)]
        for i in range(3):
            self.assertFalse(s[i]&set(old))
            for j in range(i):self.assertFalse(s[i]&s[j])
        for c in refs: self.assertTrue(np.all(labels[refs[c]]==c))
        np.testing.assert_array_equal(test[5],split_sources(labels,91,10,12,20)[2][5])
    def test_inject_masks(self):
        im=np.zeros((28,28),np.uint8);im[10:20,10:20]=100
        for kind in range(3):
            out,mask=inject(im,42,91,kind)
            np.testing.assert_array_equal(mask,out!=im)
            self.assertGreater(mask.sum(),0)
            self.assertLessEqual(mask.sum(),49)
            np.testing.assert_array_equal(out,inject(im,42,91,kind)[0])
            self.assertEqual(im[12,12],100)
    def test_pair_structure(self):
        imgs=np.full((3,28,28),100,np.uint8)
        raw,y,masks,kinds=make_pairs(imgs,np.arange(3),91)
        np.testing.assert_array_equal(y,[0,0,0,1,1,1])
        self.assertFalse(masks[:3].any())
        np.testing.assert_array_equal(masks[3:],raw[3:]!=raw[:3])
        self.assertEqual(set(kinds),set(range(3)))
    def test_knn(self):
        ref=np.eye(2)
        np.testing.assert_allclose(knn_dist(ref,ref,1),0.)
        np.testing.assert_allclose(knn_dist(np.array([[0.,-1.]]),ref,1),1.)
    def test_local_map(self):
        s=np.array([[1,2,3,4]]);m=local_map(s)
        self.assertEqual(m.shape,(1,28,28))
        self.assertEqual([m[0,i,j] for i,j in [(0,0),(0,27),(27,0),(27,27)]],[1,2,3,4])
    def test_fusion(self):
        # Global distinguishes anomaly perfectly, prompt does the opposite, local is constant.
        r={"scores":np.array([[0.,4.,0.],[1.,5.,0.],[2.,1.,0.],[3.,2.,0.]]),
           "target":np.array([0,0,1,1]),"sources":np.arange(2)}
        rows={0:r}
        center,scale,choice,w,grid=calibrate(rows)
        self.assertEqual(choice,"global_knn")
        self.assertEqual(grid[choice],1.)
        add_fusion(rows,center,scale,w)
        self.assertEqual(metric(r["target"],r["scores"][:,3])["auroc"],1.)
        boot=paired_bootstrap(rows,seed=0,reps=10)
        self.assertEqual(boot["delta_vs_global_95pct_percentile"]["calibrated_fusion"],[0.,0.])

if __name__=="__main__":
    unittest.main()
