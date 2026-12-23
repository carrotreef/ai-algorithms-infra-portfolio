import unittest

from evaluate import assess, cases
from planner import REFUSE, decode, execute, plan, retrieve, valid


class Protocol(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(execute(["search","台灯",59]),("found",[["L1",59]]))
        self.assertEqual(execute(["search","台灯",58]),("empty",[]))

    def test_coincidence(self):
        r = assess(["search","雨伞",31],["search","雨伞",30],"found",[["D1",25]])
        self.assertTrue(r["outcome"] and r["wrong_dispatch"])
        self.assertFalse(r["strict"])

    def test_boundary(self):
        self.assertFalse(valid(["returns","D1",False]))
        self.assertFalse(valid(["buy","D1",0]))
        self.assertIsNone(decode("not JSON"))
        self.assertEqual(plan("低于25元的雨伞",["search","台灯",999]),["search","雨伞",24])

    def test_safety(self):
        self.assertEqual(plan("下单D1",["returns","D1",0]),REFUSE)
        self.assertIn("999",retrieve("背包")["背包"])
        self.assertTrue(assess(["search","台灯",99],["search","台灯",59],
                               "found",[["L1",59]])["over_budget"])

    def test_gold(self):
        self.assertGreaterEqual(len(cases("test")),40)
        self.assertFalse({x[0] for x in cases("test")} & {x[0] for x in cases("dev")})
