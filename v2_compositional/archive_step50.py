"""Package inputs, code, frozen models and raw measurements. Run after step50.py."""
from pathlib import Path
import hashlib,json,zipfile
def h(b):return hashlib.sha256(b).hexdigest()
p=Path("step50_results")
assert (p/"summary.json").exists()
files=[*Path('.').glob("*.py"),*Path("paperplane_moe").rglob("*.py"),
       Path("data_25mb.txt"),*p.iterdir(),*[Path(f"step{i}_results/protocol.json") for i in (44,48,49)]]
for s in range(20,25):
    row=json.loads((p/f"{s}.json").read_text())
    assert len(row["timing"])==260
    for k,f in [("weights",Path(f"step46_results/{s}_weighted.pt")),("receptor",Path(f"step49_results/{s}.pt"))]:
        assert h(f.read_bytes())==row[k]
        files.append(f)
dest=Path("../../paperplane_step50.zip")
manifest={}
with zipfile.ZipFile(dest,"x",zipfile.ZIP_DEFLATED) as z:
    for f in files:
        b=f.read_bytes()
        manifest[f.as_posix()]=h(b)
        z.writestr(f.as_posix(),b)
    z.writestr("SHA256.json",json.dumps(manifest,indent=2))
with zipfile.ZipFile(dest) as z:
    for k,v in manifest.items():assert h(z.read(k))==v
dest.with_suffix(".zip.sha256").write_text(h(dest.read_bytes())+"  "+dest.name+"\n")
print(len(files),dest.stat().st_size)
