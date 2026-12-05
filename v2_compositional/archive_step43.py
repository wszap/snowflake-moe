"""python archive_step43.py [rerun_folder] (argument skips packaging)."""
from step43 import MODES,sha,save,torch,Path,sys,json
from statistics import median
import zipfile,hashlib,csv
p=Path(sys.argv[1] if len(sys.argv)>1 else "step43_results")
def read(f):return json.loads(f.read_text(encoding="utf8"))
q=read(p/"protocol.json")
summary=dict(mismatches=[],max_error=0.,tasks={})
table=[]
texts=[]
def decode(row):return "".join(q["chars"][i-1] if i else "�" for i in row)
for n in (8,32,96):
    stats={k:[] for k in MODES}
    for s in range(10,15):
        r=read(p/f"{s}_{n}.json")
        assert r["weights"]==sha(Path(f"step42_results/{s}.pt"))
        y=torch.load(p/f"{s}_{n}.pt",weights_only=True)
        ref=y["original"].argmax(-1).T.tolist()
        for k in MODES:
            rr=[a for a in r["runs"] if a["mode"]==k]
            assert [a["rep"] for a in rr]==list(range(4))
            assert y[k].argmax(-1).T.tolist()==rr[0]["ids"]
            summary["max_error"]=max(summary["max_error"],float((y[k]-y["original"]).abs().max()))
            for a in rr:
                assert len(a["ns"])==24 and sorted(a["ns"])==a["ns"]
                assert len(a["ids"])==4
                for j,row in enumerate(a["ids"]):
                    assert len(row)==24
                    if row!=ref[j]:
                        first=next(i+1 for i in range(24) if row[i]!=ref[j][i])
                        summary["mismatches"].append([n,s,k,a["rep"],j,first])
                    if a["rep"]==0:
                        texts.append([n,s,k,j,decode(q["prompts"][str(n)]["ids"][j]),decode(row)])
            times=[median(a["ns"][i] for a in rr)/1e6 for i in (0,23)]
            table.append([n,s,k,*times])
            stats[k].append(times)
    ms={k:list(map(median,zip(*v))) for k,v in stats.items()}
    reductions={k:[100*(1-b[1]/a[1]) for a,b in zip(stats[k],stats["kv_fast"])]
                for k in MODES[:-1]}
    summary["tasks"][n]=dict(ms_first_total=ms,paired_reduction_pct=reductions)
    print(n,ms,{k:(median(v),min(v),max(v)) for k,v in reductions.items()})
print("mismatches",len(summary["mismatches"]),"max error",summary["max_error"])
save(p/"summary.json",summary)
for name,header,rows in [("times","length seed mode first_ms total_ms",table),
                         ("outputs","length seed mode prompt_id prefix generated",texts)]:
    with (p/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(header.split())
        w.writerows(rows)
if len(sys.argv)>1:sys.exit(0)
base=Path("../../paperplane_step42.zip")
assert sha(Path("step43.py"))==q["source"]
with zipfile.ZipFile(base) as z:
    for k,v in json.loads(z.read("SHA256.json")).items():
        assert sha(Path("../..")/k)==v
save(p/"archive.json",dict(base=base.name,sha256=sha(base),
    instructions="Extract both archives together, cd wholecell-dev/v2_compositional; python step43.py rerun43; python archive_step43.py rerun43",
    protocol="CPU warmed; fresh buffers each run. Four cyclically rotated repeats per seed. Batch: 2 stories, 2 KJV. Cumulative ns including cache setup, excluding loading. First repeat logits, all repeats IDs. Medians within seed then across seeds. Both KV arms trim last layer. Fast adds key reuse and quiet cell inference. Original/full_fast recompute prefixes."))
dest=Path("../../paperplane_step43.zip")
manifest={}
with zipfile.ZipFile(dest,"x",zipfile.ZIP_DEFLATED) as z:
    for f in [Path("step43.py"),Path("archive_step43.py"),*p.iterdir()]:
        k="wholecell-dev/v2_compositional/"+f.as_posix()
        manifest[k]=sha(f)
        z.write(f,k)
    z.writestr("SHA256_step43.json",json.dumps(manifest,indent=2))
with zipfile.ZipFile(dest) as z:
    for k,h in manifest.items(): assert hashlib.sha256(z.read(k)).hexdigest()==h
dest.with_suffix(".zip.sha256").write_text(sha(dest)+"  "+dest.name+"\n")
print(len(manifest),dest.stat().st_size)
