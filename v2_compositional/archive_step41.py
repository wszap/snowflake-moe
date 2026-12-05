"""Summarize and verify the Step41 supplement."""
import json,hashlib,zipfile
from pathlib import Path
from statistics import median
root=Path("../..")
p=Path("step41_results")
def sha(b):return hashlib.sha256(b).hexdigest()
def read(f):return json.loads(f.read_text())
q=read(p/"protocol.json")
prefix="wholecell-dev/v2_compositional/"
base=root/"paperplane_steps35-39.zip"
with zipfile.ZipFile(base) as z:
    source=json.loads(z.read("SHA256.json"))
    for k,v in source.items():
        if k.startswith(prefix) and (k.endswith(".py") or k.endswith("step35_results/seed0.json")):
            assert sha((root/k).read_bytes())==v
for name,h in q["hashes"].items():
    if name=="step41.py": assert sha(Path(name).read_bytes())==h
    else: assert source[prefix+("step39_results/" if name.endswith(".pt") else "")+name]==h
summary={}
for task in ("ring","text32","text128"):
    rr=[read(p/f"{task}_{s}.json") for s in q["seeds"]]
    assert all(len(r["rows"])==210 for r in rr)
    ms={k:median(r["ms"][k] for r in rr) for k in rr[0]["ms"]}
    effects={}
    for a,b in (("original","last"),("last","quiet"),("quiet","cached"),
                ("quiet","packed_only"),("cached","both"),("original","cached"),("original","both")):
        d=[100*(1-r["ms"][b]/r["ms"][a]) for r in rr]
        effects[a+"->"+b]=[median(d),min(d),max(d),sum(x>0 for x in d)]
    summary[task]=dict(ms=ms,paired_reduction_pct_median_min_max_wins=effects,
        prep_ms=[median(r["prep_ns"][j] for r in rr)/1e6 for j in range(2)],
        max_error=max(r["max_error"] for r in rr))
    print(task,ms,effects["original->cached"],effects["cached->both"],summary[task]["max_error"],summary[task]["prep_ms"])
summary["base_archive_sha256"]=sha(base.read_bytes())
summary["protocol"]="Extract over steps35-39 archive. python step41.py rerun41. Random interleaved CPU batch ns; exclude first 5 of 35 rounds, median within then across seeds. Prep ns: keys, bank. Last trims final layer positions only. Quiet also bypasses cell diagnostics and simplifies cell forward. Cached adds static keys (skips connect diagnostics too); packed_only adds combined bank instead; both adds both. No answer cache. Text batch 2 next-character only, ring batch 28 two calls. Timings exclude model loading and prep."
(p/"summary.json").write_text(json.dumps(summary,indent=2))
assert len(list(p.glob("*.pt")))==20
dest=root/"paperplane_step41.zip"
manifest={}
with zipfile.ZipFile(dest,"x",zipfile.ZIP_DEFLATED) as z:
    for f in [Path("step40.py"),Path("step41.py"),Path("archive_step41.py"),*p.iterdir()]:
        b=f.read_bytes()
        k=prefix+f.as_posix()
        manifest[k]=sha(b)
        z.writestr(k,b)
    z.writestr("SHA256_step41.json",json.dumps(manifest,indent=2))
with zipfile.ZipFile(dest) as z:
    for k,h in manifest.items():assert sha(z.read(k))==h
dest.with_suffix(".zip.sha256").write_text(sha(dest.read_bytes())+"  "+dest.name+"\n")
print(len(manifest),dest.stat().st_size)
