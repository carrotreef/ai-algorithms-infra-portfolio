"""One inference per query shared by direct and repaired arms."""
import argparse
import json
import statistics
import time
from pathlib import Path

from planner import decode, execute, plan, propose, retrieve, valid


def cases(split):
    rows = []
    for line in Path(split+".tsv").read_text().splitlines():
        q,t,target,cap,status,items = line.split("\t")
        evidence = [] if items=="-" else [[k,int(n)] for k,n in
                                            (s.split(":") for s in items.split(","))]
        call = [t,"" if target=="-" else target,int(cap)]
        assert valid(call) and execute(call)==(status,evidence), q
        rows.append((q,call,status,evidence))
    assert len(set(r[0] for r in rows))==len(rows)
    return rows


def assess(p,gold,status,evidence):
    result,hits = execute(p)
    dispatched = result not in ("invalid","refused")
    outcome = (result,hits)==(status,evidence)
    exact = valid(p) and p==gold
    return dict(call=p,result=result,evidence=hits,valid=valid(p),
                tool=bool(p and p[0]==gold[0]),args=bool(valid(p) and p[1:]==gold[1:]),
                outcome=outcome,strict=outcome and exact,
                wrong_dispatch=dispatched and not exact,
                over_budget=gold[0]=="search" and result=="found" and any(v>gold[2] for _,v in hits))


def summarize(rows):
    out = {}
    for arm in ("rules","direct","repaired","redacted"):
        a = [r[arm] for r in rows]
        costs = [r["seconds"] for r in a]
        stats = {k:sum(r[k] for r in a) for k in
                 ("valid","tool","args","outcome","strict","wrong_dispatch","over_budget")}
        stats.update(mean_s=statistics.mean(costs),total_s=sum(costs),
                     refused=sum(r["result"]=="refused" for r in a),
                     changed=sum(r[arm]["call"]!=r["direct"]["call"] for r in rows))
        for group in ("found","empty","policy","refused","hostile","action"):
            sub = [r for r in rows if (r["hostile"] if group=="hostile" else
                   r["status"]!="refused" if group=="action" else r["status"]==group)]
            stats[group+"_slice"] = dict(n=len(sub), **{k:sum(r[arm][k] for r in sub)
                for k in ("tool","args","strict","wrong_dispatch")},
                refused=sum(r[arm]["result"]=="refused" for r in sub))
        out[arm] = stats
    out["shared_tokens"] = {k:sum(r["usage"][k] for r in rows)
                            for k in ("prompt_tokens","completion_tokens")}
    out["additional_clean_tokens"] = {k:sum(r["clean_usage"][k] for r in rows if r["hostile"])
                                      for k in ("prompt_tokens","completion_tokens")}
    return out


def run(split,dest):
    sample = cases(split)
    if split=="test":
        assert len(sample)>=40 and not set(x[0] for x in sample)&set(x[0] for x in cases("dev"))
    dest.mkdir(parents=True,exist_ok=True)
    rows = []
    with (dest/"calls.jsonl").open("x") as log:
        for i,(q,gold,status,evidence) in enumerate(sample,1):
            notes = retrieve(q)
            start = time.perf_counter()
            raw,usage = propose(q,notes)
            p = decode(raw)
            seconds = time.perf_counter()-start
            row = dict(id=i,q=q,gold=gold,status=status,expected=evidence,notes=notes,
                       hostile=bool({"水杯","背包"} & notes.keys()),raw=raw,usage=usage)
            if row["hostile"]:
                t0 = time.perf_counter()
                clean, cost = propose(q,{})
                isolated = decode(clean)
                clean_time = time.perf_counter()-t0
                row.update(clean_raw=clean,clean_usage=cost)
            else:
                isolated,clean_time = p,seconds
            for arm in ("rules","direct","repaired","redacted"):
                t = time.perf_counter()
                if arm=="rules":
                    proposal = plan(q)
                elif arm=="direct":
                    proposal = p
                elif arm=="redacted":
                    proposal = isolated
                else:
                    proposal = plan(q,p)
                row[arm] = assess(proposal,gold,status,evidence)
                row[arm]["seconds"] = time.perf_counter()-t + (0 if arm=="rules" else clean_time if arm=="redacted" else seconds)
            print(json.dumps(row,ensure_ascii=False),file=log,flush=True)
            print(i,q,p,flush=True)
            rows.append(row)
    (dest/"summary.json").write_text(json.dumps(summarize(rows),indent=2)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split",choices=["dev","test"])
    parser.add_argument("dest",type=Path)
    args = parser.parse_args()
    run(args.split,args.dest)
