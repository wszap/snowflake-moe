"""Build once, then re-read every archived file and verify SHA256."""
from pathlib import Path
import hashlib, json, zipfile
wd=Path.cwd()
root=wd.parents[1]
p=wd/"step39_results"
def sha(b): return hashlib.sha256(b).hexdigest()
q=json.loads((p/"protocol.json").read_text())
assert len(list(p.glob("*.pt")))==20 and (p/"summary.json").exists()
for name,digest in q["source_sha256"].items():
    assert sha((p/"source"/name).read_bytes())==digest==sha((wd/name).read_bytes())
files=[wd/"data_25mb.txt",root/"step35_kjv.json",*wd.glob("*.py"),
       *(wd/"paperplane_moe").rglob("*.py")]
for i in range(35,40):
    files.extend(f for f in (wd/f"step{i}_results").rglob("*")
                 if f.is_file() and "__pycache__" not in f.parts)
zpath=root/"paperplane_steps35-39.zip"
manifest={}
with zipfile.ZipFile(zpath,"x",zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for f in sorted(set(files)):
        name=f.relative_to(root).as_posix()
        blob=f.read_bytes()
        manifest[name]=sha(blob)
        z.writestr(name,blob)
    z.writestr("SHA256.json",json.dumps(manifest,indent=2))
with zipfile.ZipFile(zpath) as z:
    assert json.loads(z.read("SHA256.json"))==manifest
    for name,digest in manifest.items(): assert sha(z.read(name))==digest,name
checksum=sha(zpath.read_bytes())
zpath.with_suffix(".zip.sha256").write_text(checksum+"  "+zpath.name+"\n")
print(len(manifest),zpath.stat().st_size,checksum)
