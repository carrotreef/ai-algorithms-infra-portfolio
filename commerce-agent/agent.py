"""Offline-first commerce tool-calling demonstration; synthetic data only."""
from __future__ import annotations
import argparse, json, os, queue, threading, urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from jsonschema import Draft202012Validator

BASE = Path(__file__).resolve().parent
CATALOG=json.loads((BASE/'catalog.json').read_text())
POLICIES=json.loads((BASE/'policies.json').read_text())
def obj(props, required): return {"type":"object","properties":props,"required":required,"additionalProperties":False}
STR={"type":"string","maxLength":150}
ID={"type":"string","pattern":"^[A-Z][A-Z0-9-]{0,15}$"}
PRICE={"type":"integer","minimum":0,"maximum":10000000}
SCHEMAS={
 "search_products":obj({"category":STR,"query":STR,"max_price_cents":PRICE},["category","query","max_price_cents"]),
 "compare_products":obj({"ids":{"type":"array","items":ID,"minItems":1,"maxItems":9,"uniqueItems":True}},["ids"]),
 "retrieve_policies":obj({"product_ids":{"type":"array","items":ID,"minItems":1,"maxItems":9,"uniqueItems":True},"query":STR},["product_ids","query"])
}
def search_products(category,query,max_price_cents):
    terms=query.lower().split()
    rows=[p.copy() for p in CATALOG if p["in_stock"] and p["category"].lower()==category.lower() and p["price_cents"]<=max_price_cents
      and all(t in (" ".join([p["name"],*p["tags"]])).lower() for t in terms)]
    return sorted(rows,key=lambda p:(p["price_cents"],-p["rating"],p["id"]))
def compare_products(ids):
    rows=[p.copy() for p in CATALOG if p["id"] in ids]
    if len(rows)!=len(ids): raise ValueError("unknown product id")
    return sorted(rows,key=lambda p:(p["price_cents"],-p["rating"],p["id"]))
def retrieve_policies(product_ids,query):
    ids={p["policy_id"] for p in compare_products(product_ids)}
    terms=set(query.lower().split())
    hits=[]
    for p in POLICIES:
        if p["id"] in ids:
            terms_in_passage=set(p["text"].lower().replace(".","").split())
            hits.append({**p,"lexical_overlap":len(terms & terms_in_passage),"citation":f"policies.json#{p['id']}"})
    return sorted(hits,key=lambda p:(-p["lexical_overlap"],p["id"]))
TOOL_FUNCTIONS={k:globals()[k] for k in SCHEMAS}
def call_tool(name,args,timeout=1.0,tools=None):
    if name not in SCHEMAS: return {"ok":False,"error":"unknown_tool"}
    try: Draft202012Validator(SCHEMAS[name]).validate(args)
    except Exception: return {"ok":False,"error":"invalid_arguments"}
    q=queue.Queue(maxsize=1)
    def work():
        try: q.put({"ok":True,"data":(tools if tools is not None else TOOL_FUNCTIONS)[name](**args)})
        except Exception: q.put({"ok":False,"error":"tool_failure"})
    threading.Thread(target=work,daemon=True).start()
    try: return q.get(timeout=timeout)
    except queue.Empty: return {"ok":False,"error":"tool_timeout"}
@dataclass(frozen=True)
class Request:
    category:str
    max_price_cents:int
    query:str=""
    policy_query:str="return warranty"
    def validate(self):
        Draft202012Validator(SCHEMAS["search_products"]).validate({"category":self.category,"query":self.query,"max_price_cents":self.max_price_cents})
        Draft202012Validator(STR).validate(self.policy_query)
class DeterministicPlanner:
    """Local test-double planner; no LLM inference or model-generated text."""
    def next(self,phase,request,context):
        if phase=="search": return "search_products",{"category":request.category,"query":request.query,"max_price_cents":request.max_price_cents}
        if phase=="compare": return "compare_products",{"ids":context["ids"]}
        if phase=="policy": return "retrieve_policies",{"product_ids":context["ids"],"query":request.policy_query}
        raise ValueError("unknown phase")
class CompatiblePlanner:
    """Explicit opt-in adapter; actual endpoint integration not run in offline tests."""
    def __init__(self,endpoint,model,key):
        if not endpoint.startswith(("https://","http://localhost:","http://127.0.0.1:")): raise ValueError("endpoint must be HTTPS or loopback")
        self.endpoint=endpoint.rstrip("/")+"/chat/completions";self.model=model;self.key=key
    def next(self,phase,request,context):
        # Fixed phase tool list; never put policy/corpus text or previous tool output in planner prompts.
        tool={"search":"search_products","compare":"compare_products","policy":"retrieve_policies"}[phase]
        safe_args=DeterministicPlanner().next(phase,request,context)[1]
        payload={"model":self.model,"messages":[{"role":"system","content":"Select the one supplied read-only synthetic commerce tool. Use the provided arguments verbatim."},{"role":"user","content":json.dumps(safe_args)}],
                 "tools":[{"type":"function","function":{"name":tool,"description":"Read-only synthetic catalog operation","parameters":SCHEMAS[tool]}}],"tool_choice":{"type":"function","function":{"name":tool}}}
        req=urllib.request.Request(self.endpoint,data=json.dumps(payload).encode(),headers={"Content-Type":"application/json","Authorization":"Bearer "+self.key})
        with urllib.request.urlopen(req,timeout=10) as r: response=json.load(r)
        f=response["choices"][0]["message"]["tool_calls"][0]["function"]
        return f["name"],json.loads(f["arguments"])
def run_agent(request,planner=None,timeout=1.0,tools=None):
    """Bounded three-phase graph; immutable user intent and per-phase allowlist.
    Model cannot alter constraints, choose arbitrary tools, execute retrieved text or buy.
    """
    request.validate()
    planner=planner or DeterministicPlanner(); context={}; trace=[]
    def error(code): return {"status":"refused","reason":code,"trace":trace,"products":[],"citations":[]}
    for phase in ("search","compare","policy"):
        expected_name,expected_args=DeterministicPlanner().next(phase,request,context)
        try: name,args=planner.next(phase,request,context)
        except Exception: return error("planner_failure")
        if name!=expected_name or args!=expected_args:
            trace.append({"phase":phase,"tool":str(name),"ok":False,"error":"constraint_violation"})
            return error("constraint_violation")
        outcome=call_tool(name,args,timeout,tools)
        trace.append({"phase":phase,"tool":name,"ok":outcome["ok"],**({"error":outcome["error"]} if not outcome["ok"] else {"count":len(outcome["data"])})})
        if not outcome["ok"]: return error(outcome["error"])
        data=outcome["data"]
        if phase=="search":
            if not data: return {"status":"no_match","reason":"No in-stock item satisfies filters","trace":trace,"products":[],"citations":[]}
            # Keep only actual catalog records that satisfy immutable user filters, not model assertions.
            allowed={p["id"]:p for p in search_products(request.category,request.query,request.max_price_cents)}
            if any(p.get("id") not in allowed or p!=allowed[p["id"]] for p in data): return error("untrusted_product_result")
            context["ids"]=[p["id"] for p in data]
        elif phase=="compare":
            if data!=compare_products(context["ids"]): return error("untrusted_comparison_result")
            context["products"]=data
        else:
            # Policy text is output evidence, never a prompt or executable action. Exact IDs link source.
            if data!=retrieve_policies(context["ids"],request.policy_query): return error("untrusted_policy_result")
            context["policies"]=data
    return {"status":"ok","products":[{"id":p["id"],"name":p["name"],"price_cents":p["price_cents"],"rating":p["rating"],"policy_citation":f"policies.json#{p['policy_id']}"} for p in context["products"]],
            "citations":context["policies"],"trace":trace}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--category",required=True);ap.add_argument("--max-price-cents",type=int,required=True)
    ap.add_argument("--query",default="");ap.add_argument("--policy-query",default="return warranty")
    ap.add_argument("--llm",action="store_true",help="explicitly enable OpenAI-compatible endpoint with COMMERCE_LLM_* env")
    a=ap.parse_args()
    planner=CompatiblePlanner(os.environ["COMMERCE_LLM_ENDPOINT"],os.environ["COMMERCE_LLM_MODEL"],os.environ.get("COMMERCE_LLM_KEY","")) if a.llm else None
    print(json.dumps(run_agent(Request(a.category,a.max_price_cents,a.query,a.policy_query),planner),indent=2,ensure_ascii=False))
if __name__=="__main__": main()
