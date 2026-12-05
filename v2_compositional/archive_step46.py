from pathlib import Path
import hashlib,json,math,sys,zipfile,csv
from statistics import mean,median,stdev
def read(f):return json.loads(f.read_text())
def sha(b):return hashlib.sha256(b).hexdigest()
p=Path(sys.argv[1] if len(sys.argv)>1 else "step46_results")
base=Path("step44_results")
q=read(p/"protocol.json")
rows=[]
probes=[]
for s in range(20,25):
    initial=set()
    for arm in q["arms"]:
        r=read(p/f"{s}_{arm}.json")
        initial.add(r["initial"])
        assert sha((base/f"data{s}.pt").read_bytes())==r["data"]
        assert len(r["train"])==300 and len(r["val"])==16 and len(r["infer_ns"])==25
        rows.append(dict(seed=s,arm=arm,test=r["ce"][arm],val=r["val"][-1],
            train_s=sum(t for t,l in r["train"])/1e9,infer_ms=median(r["infer_ns"][5:])/1e6,
            tv=r["audit"]["tv"]))
        if arm=="weighted":probes.append(r["ce"])
    assert len(initial)==1
def vals(arm,k):return [r[k] for r in rows if r["arm"]==arm]
def ci(v):
    h=2.776445*stdev(v)/math.sqrt(5)
    return [mean(v),mean(v)-h,mean(v)+h]
summary={a:{k:(median if k in ("train_s","infer_ms") else mean)(vals(a,k))
            for k in ("test","val","train_s","infer_ms","tv")} for a in q["arms"]}
for a in ("off","adaptive"):
    summary["weighted_minus_"+a]=ci([x-y for x,y in zip(vals("weighted","test"),vals(a,"test"))])
for a in ("off","adaptive","constant"):
    summary["same_weights_"+a+"_minus_weighted"]=ci([r[a]-r["weighted"] for r in probes])
print(summary)
(p/"summary.json").write_text(json.dumps(summary,indent=2))
with (p/"paired.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
if len(sys.argv)>1:sys.exit()
for k,h in q["sources"].items():assert sha(Path(k).read_bytes())==h
assert len(list(p.glob("*.pt")))==30
files=[*Path(".").glob("*.py"),*Path("paperplane_moe").rglob("*.py"),*p.iterdir(),
       Path("data_25mb.txt"),base/"protocol.json",*base.glob("data*.pt")]
dest=Path("../../paperplane_step46.zip")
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
