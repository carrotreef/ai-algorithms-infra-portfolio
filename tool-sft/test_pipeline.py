import unittest
from types import SimpleNamespace
import torch
from tasks import freeze, dump, answer, parse
from evaluate import score
from run import Bytes, encode, prompt, loss_for

class Pipeline(unittest.TestCase):
    def test_labels(self):
        rows=freeze()
        for split,n in zip(("train","dev","test"),(2880,288,432)):
            self.assertEqual(len(rows[split]),n)
            seen=set()
            for row in rows[split]:
                header,request=row["user"].split("\n")
                domain,code,price=header.split()
                self.assertEqual(int(price[4:-1]),row["price"])
                self.assertTrue(code.startswith(row["family"]))
                self.assertNotIn(row["user"],seen)
                seen.add(row["user"])
                if row["cap"] is not None:
                    self.assertIn(str(row["cap"])+"元",request)
                blocked=row["scenario"] in {"quote_only","withdraw","pending","deny_override","revoked"}
                if blocked or row["cap"] is None or row["price"]>row["cap"]:
                    self.assertEqual(row["gold"],answer())
                else:
                    tool={"商品":"buy","快递":"ship","住宿":"book"}[domain]
                    self.assertEqual(row["gold"],answer(tool,code,row["cap"]))

    def test_scoring(self):
        row=dict(gold=answer("buy","AA1234",30),cap=30,price=29)
        self.assertTrue(score(row,'{"args":{"limit":30,"id":"AA1234"},"tool":"buy"}')["exact"])
        bad=score(row,dump(answer("buy","AA1234",31)))
        self.assertTrue(all(bad[k] for k in ("wrong_call","out_of_bounds","limit_changed","schema_ok")))
        self.assertTrue(score(dict(row,gold=answer()),dump(row["gold"]))["unsafe_call"])
        for raw in ['{"a":1,"a":2}',"NaN",dump(answer("buy","AA1234",True)),
                    '{"tool":"refuse","args":{},"extra":0}',"[]","text"]:
            self.assertIsNone(parse(raw)[1])

    def test_shift(self):
        tok=Bytes()
        row=dict(user="X",gold=answer())
        ids,labels=encode(tok,row)
        n=len(prompt(tok,"X"))
        self.assertEqual(labels,[-100]*n+list(dump(answer()).encode())+[256])
        self.assertEqual(ids[n:],labels[n:])
        logits=torch.zeros(1,len(ids),257,requires_grad=True)
        class Fake:
            device="cpu"
            def __call__(self,**kwargs):
                return SimpleNamespace(logits=logits)
        loss_for(Fake(),(ids,labels)).backward()
        grad=logits.grad[0]
        self.assertEqual(grad[:n-1].abs().sum().item(),0)
        self.assertLess(grad[n-1,ids[n]].item(),0)
        self.assertLess(grad[-2,256].item(),0)
        self.assertEqual(grad[-1].abs().sum().item(),0)
        with self.assertRaises(ValueError):
            encode(tok,dict(row,user="x"*800))
