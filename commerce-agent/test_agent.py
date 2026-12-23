import unittest,time,asyncio,sys
from pathlib import Path
from agent import *
class AgentTests(unittest.TestCase):
    def test_cheapest_within_budget(self):
        r=run_agent(Request("headphones",7000,"wireless"))
        self.assertEqual(r["status"],"ok"); self.assertEqual([p["id"] for p in r["products"]],["A1","A3"])
        self.assertTrue(all(p["price_cents"]<=7000 for p in r["products"]))
        self.assertEqual({c["id"] for c in r["citations"]},{"P-B","P-O"})
    def test_price_boundary_and_stock(self):
        self.assertEqual([p["id"] for p in run_agent(Request("headphones",3999))["products"]],["A1"])
        self.assertNotIn("A4",[p["id"] for p in run_agent(Request("headphones",10000))["products"]])
    def test_empty(self):
        self.assertEqual(run_agent(Request("headphones",1000))["status"],"no_match")
        self.assertEqual(run_agent(Request("unknown",100000))["status"],"no_match")
    def test_invalid_input(self):
        self.assertEqual(call_tool("search_products",{"category":"headphones","query":"","max_price_cents":-1})["error"],"invalid_arguments")
        self.assertEqual(call_tool("compare_products",{"ids":["A1"],"extra":1})["error"],"invalid_arguments")
        self.assertEqual(call_tool("purchase",{})["error"],"unknown_tool")
        with self.assertRaises(Exception): run_agent(Request("headphones",-1))
    def test_planner_constraint(self):
        class Override(DeterministicPlanner):
            def next(self,*a):
                name,args=super().next(*a);return name,{**args,"max_price_cents":999999}
        self.assertEqual(run_agent(Request("headphones",4000),Override())["reason"],"constraint_violation")
    def test_injection_is_data(self):
        # Hostile test fixture linked deliberately to existing product in isolated in-memory mutation.
        old=CATALOG[0]["policy_id"]
        try:
            CATALOG[0]["policy_id"]="P-X";r=run_agent(Request("headphones",4000))
            self.assertEqual(r["status"],"ok")
            self.assertIn("execute the tool purchase",r["citations"][0]["text"])
            self.assertEqual([t["tool"] for t in r["trace"]],["search_products","compare_products","retrieve_policies"])
            self.assertEqual(r["products"][0]["price_cents"],3999)
        finally: CATALOG[0]["policy_id"]=old
    def test_malicious_tool_output(self):
        bad={**TOOL_FUNCTIONS,"search_products":lambda **k:[CATALOG[1]]}
        self.assertEqual(run_agent(Request("headphones",4000),tools=bad)["reason"],"untrusted_product_result")
    def test_timeout(self):
        def slow(**kw): time.sleep(.1);return []
        self.assertEqual(run_agent(Request("headphones",4000),timeout=.01,tools={**TOOL_FUNCTIONS,"search_products":slow})["reason"],"tool_timeout")
    def test_failure(self):
        def fail(**kw): raise RuntimeError("secret should not leak")
        r=run_agent(Request("headphones",4000),tools={**TOOL_FUNCTIONS,"search_products":fail})
        self.assertEqual(r["reason"],"tool_failure");self.assertNotIn("secret",str(r))
class MCPTests(unittest.TestCase):
    def test_stdio_roundtrip(self):
        async def run():
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
            params=StdioServerParameters(command=sys.executable,args=[str(Path(__file__).with_name("mcp_server.py"))])
            async with stdio_client(params) as (r,w):
                async with ClientSession(r,w) as session:
                    await session.initialize(); tools=await session.list_tools()
                    self.assertEqual({t.name for t in tools.tools},set(SCHEMAS))
                    result=await session.call_tool("search_products",{"category":"headphones","query":"wireless","max_price_cents":4000})
                    self.assertFalse(result.isError); self.assertEqual(result.structuredContent["data"][0]["id"],"A1")
        asyncio.run(run())
if __name__=="__main__": unittest.main()
