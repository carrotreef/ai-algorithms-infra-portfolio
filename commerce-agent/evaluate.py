"""Hand-authored synthetic task matrix with independent expected IDs."""
import json
from agent import Request,run_agent
cases=[
 ("wireless_under_70","headphones",7000,"wireless",["A1","A3"]),
 ("exact_price","headphones",3999,"",["A1"]),
 ("noise_cancelling","headphones",10000,"noise cancelling",["A3","A2"]),
 ("exclude_out_of_stock","headphones",10000,"wired",[]),
 ("keyboard","keyboard",5000,"",["B1","B3"]),
 ("wireless_keyboard","keyboard",5000,"wireless",["B3"]),
 ("monitor","monitor",20000,"",["C2","C1"]),
 ("monitor_insufficient","monitor",10000,"",[]),
 ("unknown_category","tablet",50000,"",[]),
 ("no_keyword_match","keyboard",100000,"waterproof",[])]
rows=[]; grounded=0; budget_ok=0
for name,cat,limit,q,expected in cases:
    r=run_agent(Request(cat,limit,q));got=[p["id"] for p in r["products"]]
    citation_ids={c["citation"] for c in r["citations"]}
    linked=all(p["policy_citation"] in citation_ids for p in r["products"])
    budget=all(p["price_cents"]<=limit for p in r["products"])
    passed=got==expected and r["status"]==("ok" if expected else "no_match")
    grounded+=int(linked);budget_ok+=int(budget)
    rows.append({"case":name,"expected":expected,"actual":got,"status":r["status"],"match":passed,"budget_ok":budget,"citations_linked":linked})
out={"dataset":"hand-authored synthetic catalog, deterministic state machine; not model evaluation", "task_count":len(rows),"exact_task_pass":sum(r["match"] for r in rows),"budget_checks_pass":budget_ok,"citation_checks_pass":grounded,"cases":rows}
print(json.dumps(out,indent=2))
if not all(r["match"] and r["budget_ok"] and r["citations_linked"] for r in rows):raise SystemExit(1)
