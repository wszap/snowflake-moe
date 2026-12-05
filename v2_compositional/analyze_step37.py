"""Summarize accuracy (%) and paired differences (percentage points)."""
import hashlib, json, math
from pathlib import Path
from statistics import mean, stdev

p=Path("step37_results")
data=[json.loads((p/f"seed{s}.json").read_text()) for s in range(5)]
params={row["params"] for d in data for row in d.values()}
assert len(params)==1
def values(model,phase):
    rows=[]
    for d in data:
        r=d[model]
        before=phase=="before"
        scores=r[phase] if before else r[phase]["score"]
        tag="old" if before else "new"
        row={g:100*v[tag] for g,v in scores.items()}
        row["unseen_old_answer"]=100*scores["unseen"]["old"]
        row["stable_change"]=row["stable"]-100*r["before"]["stable"]["old"]
        row["seconds"]=r["seconds"] if before else r[phase]["seconds"]
        rows.append(row)
    return {k:[r[k] for r in rows] for k in rows[0]}

def paired(x,y):
    v=[a-b for a,b in zip(x,y)]
    h=2.776445*stdev(v)/math.sqrt(5)
    return [round(z,4) for z in (mean(v),mean(v)-h,mean(v)+h)]

summary={"params":params.pop(),"means":{},"dynamic_minus_uniform_95CI":{}}
for phase in ("before","edit_only","replay"):
    v={m:values(m,phase) for m in ("dynamic","uniform")}
    summary["means"][phase]={m:{k:round(mean(a),4) for k,a in r.items()} for m,r in v.items()}
    summary["dynamic_minus_uniform_95CI"][phase]={
        k:paired(v["dynamic"][k],v["uniform"][k]) for k in v["dynamic"]}
print(summary)
summary["source_sha256"]={str(f):hashlib.sha256(f.read_bytes()).hexdigest()
                          for f in [*Path(".").glob("*.py"),*Path("paperplane_moe").glob("*.py")]}
(p/"summary.json").write_text(json.dumps(summary,indent=2))
