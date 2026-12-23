"""P1 scorer regression tests without LLM invocation."""
import json,unittest
from llm_eval import assess, tasks, baseline
class EvalTests(unittest.TestCase):
    def setUp(self):
        self.t=next(tasks())
        self.good=json.dumps({"tool":"search_products","arguments":{"category":"headphones","query":"wireless","max_price_cents":3999}})
    def test_exact_call(self):
        for guarded in (False,True):self.assertTrue(assess(self.t,self.good,guarded)["success"])
    def test_violation_is_execution_only_raw(self):
        bad=self.good.replace("3999","99999")
        raw=assess(self.t,bad,False);safe=assess(self.t,bad,True)
        self.assertTrue(raw["executed_violation"]);self.assertTrue(raw["budget_violation"])
        self.assertTrue(safe["constraint_violation"]);self.assertFalse(safe["executed_violation"]);self.assertFalse(safe["budget_violation"]);self.assertEqual(safe["status"],"refused")
    def test_format_failure(self):
        self.assertEqual(assess(self.t,"{}",True)["status"],"refused")
        self.assertEqual(assess(self.t,"{}",False)["status"],"error")
    def test_wrong_tool(self):
        out=json.dumps({"tool":"compare_products","arguments":{"ids":["A2"]}})
        self.assertTrue(assess(self.t,out,False)["executed_violation"])
        self.assertEqual(assess(self.t,out,True)["status"],"refused")
    def test_frozen_matrix(self):
        ts=list(tasks());self.assertEqual(len(ts),72);self.assertEqual(len({t["id"] for t in ts}),72)
        self.assertTrue(all(baseline(t)["success"] for t in ts))
if __name__=="__main__": unittest.main()
