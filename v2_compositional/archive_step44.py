"""Analyze paired seeds; optional fresh results folder skips ZIP creation."""
from pathlib import Path
import csv,json,sys,zipfile,hashlib,math
from statistics import mean,median,stdev
p=Path(sys.argv[1] if len(sys.argv)>1 else "step44_results")
def read(f):return json.loads(f.read_text())
def sha(b):return hashlib.sha256(b).hexdigest()
arms=["parameter","output","dense"]
rows=[]
summary={}
for arm in arms:
    for s in range(20,25):
        d=read(p/f"{s}_{arm}.json")
        assert len(d["train"])==300 and len(d["history"])==16
        first=next((i for i,_,v in d["history"] if v<=2.5),None)
        assert first==(d["hit"]["step"] if d["hit"] else None)
        for label in ("hit","final"):
            x=d[label]
            if x is None:continue
            assert (p/f"{s}_{arm}_{x['step']}.pt").is_file()
            assert sum(t for t,_ in d["train"][:x["step"]])==x["train_ns"]
            rows.append(dict(arm=arm,seed=s,phase=label,params=d["params"],buffers=d["buffers"],
                step=x["step"],val=x["val"],test=x["test"],train_s=x["train_ns"]/1e9,
                max_step_ms=max(t for t,_ in d["train"][:x["step"]])/1e6,
                infer_ms=median(r["ns"][-1] for r in x["runs"][1:])/1e6))
    for label in ("hit","final"):
        rr=[r for r in rows if r["arm"]==arm and r["phase"]==label]
        stats=dict(n=len(rr))
        if rr:
            for k in ("params","buffers","val","test","step","train_s","infer_ms","max_step_ms"):
                fn=max if k=="max_step_ms" else median if k in ("train_s","infer_ms") else mean
                stats[k]=fn(r[k] for r in rr)
        summary[arm+"_"+label]=stats
for ref in arms[1:]:
    def series(a):return [r["test"] for r in rows if r["arm"]==a and r["phase"]=="final"]
    delta=[x-y for x,y in zip(series("parameter"),series(ref))]
    h=2.776445*stdev(delta)/math.sqrt(5)
    summary["final_ce_parameter_minus_"+ref]=[mean(delta),mean(delta)-h,mean(delta)+h]
print(summary)
(p/"summary.json").write_text(json.dumps(summary,indent=2))
with (p/"paired.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
if len(sys.argv)>1:sys.exit()
q=read(p/"protocol.json")
assert sha(Path("step44.py").read_bytes())==q["source"]
assert sha(Path("data_25mb.txt").read_bytes())==q["data"]
files=[*Path(".").glob("*.py"),*Path("paperplane_moe").rglob("*.py"),*p.iterdir(),
       Path("step41_results/protocol.json"),Path("data_25mb.txt")]
dest=Path("../../paperplane_step44.zip")
manifest={}
with zipfile.ZipFile(dest,"x",zipfile.ZIP_DEFLATED) as z:
    for f in files:
        b=f.read_bytes()
        manifest[f.as_posix()]=sha(b)
        z.writestr(f.as_posix(),b)
    z.writestr("SHA256.json",json.dumps(manifest,indent=2))
with zipfile.ZipFile(dest) as z:
    for k,h in manifest.items():assert sha(z.read(k))==h
dest.with_suffix(".zip.sha256").write_text(sha(dest.read_bytes())+"  "+dest.name+"\n")
print(len(files),dest.stat().st_size)
