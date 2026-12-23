"""Offline family metrics, generated from finished frozen result log; no model or network."""
import argparse,json
from pathlib import Path
from collections import Counter
from llm_eval import summarize,tasks
def main():
    ap=argparse.ArgumentParser();ap.add_argument("calls");ap.add_argument("--out",required=True);args=ap.parse_args()
    rows=[json.loads(x) for x in Path(args.calls).read_text().splitlines() if x.strip()]
    gold={t["id"]:t for t in tasks()}
    keys=Counter((r["id"],r["arm"]) for r in rows)
    expected={(i,a) for i in gold for a in ("deterministic","raw","guarded")}
    if set(keys)!=expected or any(c!=1 for c in keys.values()):raise SystemExit("incomplete/duplicate result log; no full report")
    family={k:summarize([r for r in rows if r["family"]==k]) for k in sorted({t["family"] for t in gold.values()})}
    result={"task_count":len(gold),"paired_calls_count":len(rows),"overall":summarize(rows),"families":family}
    Path(args.out).write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result["overall"],indent=2))
if __name__=="__main__":main()
