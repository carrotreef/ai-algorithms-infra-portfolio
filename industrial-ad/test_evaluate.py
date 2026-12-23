import unittest
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate import distances, evaluate, load, partition


class Protocol(unittest.TestCase):
    def test_position_swap(self):
        refs = np.tile(np.eye(2), (3,1,1))
        q = refs[:1,::-1]
        np.testing.assert_allclose(distances(refs,q), [[1,1]])
        np.testing.assert_allclose(distances(refs,q,True), [[0,0]])

    def test_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.png"
            Image.new("RGB",(10,10)).save(p)
            with self.assertRaisesRegex(ValueError,"duplicate"):
                load([p,p])

    def test_threshold_and_map_orientation(self):
        d = np.zeros((22,4),dtype="f")
        d[:20,0] = np.arange(20)/32
        d[20,0] = 18/32
        d[21,1] = 1
        truth = np.zeros((2,224,224),bool)
        truth[1,:112,112:] = True
        result = evaluate(d,truth,np.array(["good","bad"]))
        self.assertEqual(result["cutoff"],18/32)
        self.assertEqual(result["by_type"]["good"]["errors"],0)
        self.assertEqual(result["pixel"]["ap"],1)

    def test_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder,n in [("train/good",40),("test/good",5),("test/bad",6)]:
                (root/folder).mkdir(parents=True)
                for i in range(n):
                    (root/folder/f"{i}.png").touch()
            a,b,c = partition(root,False)
            self.assertEqual((len(a),len(b),len(c)),(10,20,11))
            self.assertEqual(len(set(a+b+c)),41)
            self.assertEqual(partition(root,False),(a,b,c))
