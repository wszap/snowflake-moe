"""Analyze and package Step42 with all inputs for an independent rerun."""
from pathlib import Path
from statistics import median
import hashlib,json,zipfile,sys
def sha(b):return hashlib.sha256(b).hexdigest()
def read(f):return json.loads(f.read_text(encoding="utf8"))
p=Path(sys.argv[1] if len(sys.argv)>1 else "step42_results")
q=read(p/"protocol.json")
seeds=range(10,15)
ds=[read(p/f"{s}.json") for s in seeds]
summary=dict(mismatches=[],local=[],changed_prompts=0)
texts=[]
def decode(ids):return "".join(q["chars"][i-1] if i else "�" for i in ids)
for phase in ("before","after"):
    curves={k:[] for k in ("original","first","warm")}
    prep=[]
    for s,d in zip(seeds,ds):
        assert d["prompt"]==ds[0]["prompt"] and len(d["loss"])==12
        runs=[r for r in d["runs"] if r["phase"]==phase]
        ref=next(r["ids"] for r in runs if r["mode"]=="original")
        if phase=="after":
            prev=next(r["ids"] for r in d["runs"] if r["phase"]=="before" and r["mode"]=="original")
            summary["changed_prompts"]+=sum(x!=y for x,y in zip(ref,prev))
        for k in curves:
            rr=[r for r in runs if r["mode"]==k]
            assert sorted(r["rep"] for r in rr)==[0,1,2]
            for r in rr:
                assert r["rebuilt"]==(list(range(6)) if k=="first" else [])
                assert len(r["ns"])==64 and sorted(r["ns"])==r["ns"]
                for j,row in enumerate(r["ids"]):
                    assert len(row)==64
                    first=next((i+1 for i,(a,b) in enumerate(zip(row,ref[j])) if a!=b),None)
                    if first:summary["mismatches"].append([s,phase,k,r["rep"],j,first])
                    texts.append(json.dumps([s,phase,k,r["rep"],j,decode(d["prompt"][j]),decode(row)],ensure_ascii=False))
            curves[k].append([median(col)/1e6 for col in zip(*(r["ns"] for r in rr))])
            if k=="first":prep.append(median(r["prep_ns"] for r in rr)/1e6)
    cross=[];saving=[]
    for a,b in zip(curves["original"],curves["first"]):
        last=max([i+1 for i,(x,y) in enumerate(zip(a,b)) if y>=x] or [0])
        cross.append(last+1 if last<64 else None)
        saving.append(100*(1-b[-1]/a[-1]))
    summary[phase]=dict(ms={k:[median(row[n-1] for row in rr) for n in (1,16,64)]
                            for k,rr in curves.items()},prep_ms=median(prep),
                        sustained_break_even=cross,paired_reduction_64_pct=saving)
for d in ds:
    r=d["local"]
    summary["local"].append([sum(x>0 for x in r["max_diff_per_row"]),
        *[median(n for i,j,n in r["timing"] if i>=5 and j==k)/1e6 for k in (0,1)]])
print(summary)
(p/"generated.jsonl").write_text("\n".join(texts),encoding="utf8")
(p/"summary.json").write_text(json.dumps(summary,indent=2))
if len(sys.argv)>1:sys.exit(0)
root=Path.cwd().parents[1]
kjv=root/"step35_kjv.json"
assert sha(kjv.read_bytes())==q["kjv_sha"] and sha(Path("step42.py").read_bytes())==q["source_sha"]
files=[kjv,*p.iterdir(),*Path(".").glob("*.py"),*Path("paperplane_moe").rglob("*.py"),
       Path("step41_results/protocol.json")]
for s,d in zip(seeds,ds):
    f=Path(f"step41_results/text_{s}.pt")
    assert sha(f.read_bytes())==d["base_sha"]
    files.append(f)
dest=root/"paperplane_step42.zip"
manifest={}
with zipfile.ZipFile(dest,"x",zipfile.ZIP_DEFLATED) as z:
    for f in files:
        k=f.resolve().relative_to(root).as_posix()
        b=f.read_bytes()
        manifest[k]=sha(b)
        z.writestr(k,b)
    z.writestr("SHA256.json",json.dumps(manifest,indent=2))
with zipfile.ZipFile(dest) as z:
    for k,h in manifest.items():assert sha(z.read(k))==h
dest.with_suffix(".zip.sha256").write_text(sha(dest.read_bytes())+"  "+dest.name+"\n")
print(len(manifest),dest.stat().st_size)
