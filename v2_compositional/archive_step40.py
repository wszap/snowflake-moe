"""Archive supplement; weights, labels and dependencies remain in steps35-39."""
import json,hashlib,zipfile
from pathlib import Path
from statistics import median
def sha(b): return hashlib.sha256(b).hexdigest()
folder=Path("step40_results")
root=Path("../..")
base=root/"paperplane_steps35-39.zip"
prefix="wholecell-dev/v2_compositional/"
summary=json.loads((folder/"summary.json").read_text())
assert sha(Path("step40.py").read_bytes())==summary["source_sha256"]
data=[json.loads((folder/(name+".json")).read_text()) for name in summary["ms"]]
with zipfile.ZipFile(base) as z:
    source=json.loads(z.read("SHA256.json"))
    for key,value in source.items():
        if key.startswith(prefix) and key.endswith(".py"):
            assert sha((root/key).read_bytes())==value
    for name,r in zip(summary["ms"],data):
        assert r["weights_sha256"]==source[prefix+"step39_results/"+name+".pt"]
        assert sha(Path("step39_results",name+".json").read_bytes())==source[prefix+"step39_results/"+name+".json"]
        assert len(r["timing"])==175
info=dict(base_archive=base.name,base_sha256=sha(base.read_bytes()),
    max_abs_logit_error=max(max(r["max_logit_error"].values()) for r in data),
    pack_median_ms=median(r["pack_ns"] for n,r in zip(summary["ms"],data) if "mixed_after" in n)/1e6,
    protocol="CPU batch 28; random interleaving, 5 warmups + 30 repeats; median of seed medians. "
    "Timing rows = round, mode, ns. Model loading and one-time key/weight packing excluded. "
    "fresh includes building all 42 predictions; reuse is lookup only. Predictions = mid,end. "
    "Extract both archives together; run python step40.py rerun40 in v2_compositional.")
print(info)
(folder/"archive_info.json").write_text(json.dumps(info,indent=2))
dest=root/"paperplane_step40.zip"
manifest={}
with zipfile.ZipFile(dest,"x",zipfile.ZIP_DEFLATED) as z:
    for f in [Path("step40.py"),Path(__file__).relative_to(Path.cwd()),*folder.glob("*.json")]:
        b=f.read_bytes()
        name=prefix+f.as_posix()
        manifest[name]=sha(b)
        z.writestr(name,b)
    z.writestr("SHA256_step40.json",json.dumps(manifest,indent=2))
with zipfile.ZipFile(dest) as z:
    for k,v in manifest.items(): assert sha(z.read(k))==v
dest.with_suffix(".zip.sha256").write_text(sha(dest.read_bytes())+"  "+dest.name+"\n")
