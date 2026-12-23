"""Recompute frozen eval statistics from raw predictions offline."""
import json
import sys
from pathlib import Path
from evaluate import score,summary
from tasks import freeze

def verify(root):
    meta=json.loads((root/"manifest.json").read_text())
    mode=meta["mode"]
    split="test" if mode=="final" else "dev"
    rows=freeze()[split]
    rows=rows[:{"smoke":8,"pilot":1}.get(mode,len(rows))]
    for method in ("base","rule","lora"):
        report=json.loads((root/f"{method}.json").read_text())
        records=[json.loads(line) for line in (root/f"{method}.jsonl").read_text(encoding="utf8").strip("\n").split("\n")]
        if len(records)!=len(rows):
            raise ValueError("incomplete "+method)
        for i,(r,row) in enumerate(zip(records,rows)):
            if (r["index"]!=i or r["scores"]!=score(row,r["raw"]) or r["ms"]<0
                    or any(r[k]!=row[k] for k in ("domain","scenario"))):
                raise ValueError((method,i))
        expected={"overall":summary(records)}
        for key in ("domain","scenario"):
            expected[key]={v:summary([r for r in records if r[key]==v]) for v in {r[key] for r in records}}
        if report!=expected:
            raise ValueError("report mismatch "+method)
        print(method,expected["overall"]["exact"])
    if mode in ("train","smoke","pilot"):
        losses=[json.loads(x) for x in (root/"loss.jsonl").read_text().splitlines()]
        last={"train":360,"smoke":6,"pilot":1}[mode]
        resume=json.loads((root/"identity.json").read_text())["resume"]
        start=int(Path(resume).stem.split("-")[-1]) if resume and resume!="None" else 0
        if [x["step"] for x in losses]!=list(range(start+1,last+1)) or not (root/"adapter/adapter_model.safetensors").is_file():
            raise ValueError("training artifact mismatch")

def require_trained(adapter):
    import hashlib
    if not adapter or adapter.name!="adapter":
        raise ValueError("expected a complete train run's adapter directory")
    root=adapter.parent
    meta=json.loads((root/"manifest.json").read_text())
    if meta["mode"]!="train" or meta["split"]!="dev" or not (root/"step-0360.pt").is_file():
        raise ValueError("final requires a completed 360-step train run")
    verify(root)
    lines=(root/"adapter.sha256").read_text().splitlines()
    for name in ("adapter_config.json","adapter_model.safetensors"):
        digest=hashlib.sha256((adapter/name).read_bytes()).hexdigest()
        if not any(line.startswith(digest+" ") and line.endswith("/"+name) for line in lines):
            raise ValueError("adapter checksum mismatch")

if __name__=="__main__":
    verify(Path(sys.argv[1]))
