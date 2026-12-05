"""Native entrypoint smoke test; verifies both mixtures across division."""
import sys,json,torch
from pathlib import Path
import train_bio as t
out=Path(sys.argv[1] if len(sys.argv)>1 else "step46_results")
records=[]
def hook(c,args,result):
    if not isinstance(c,t.ResidualComposeCell):return
    d=result[1]
    assert c.enzymology.n_slots==c.n==len(c.enzyme_factors)
    gap=max(float((d[k].sum(-1)-1).abs().max()) for k in ["wiring","residual_scores"])
    assert gap<1e-5
    if c.training:
        assert torch.equal(c._last_mix,d["wiring"])
        assert len(c._substrate_obs)==c.n
    records.append([c.enzymology.cell_id,c.n,gap,c.training,c.enzyme_factors])
handle=torch.nn.modules.module.register_module_forward_hook(hook)
for mode in ("off","weighted"):
    records.clear()
    sys.argv=["train_bio.py","--data","data_25mb.txt","--outdir",str(out),
        "--tag","split_events_"+mode,"--temp-module-every","2","--bio-on","--causal-bio-route",mode,
        "--cell-type","residual","--max-steps","8","--split-at","4","--split-k","2",
        "--groups","4","--bs","2","--seq-len","32","--d","32","--h","16",
        "--L","2","--n-cells","1","--n","16","--compose-k","4","--cpu-threads","2",
        "--eval-batches","1","--device","cpu"]
    t.main()
    assert {r[1] for r in records}=={16,18}
    assert {r[0] for r in records}=={0,1}
    (out/("split_events_checks_"+mode+".json")).write_text(json.dumps(records))
    assert json.loads((out/("split_events_"+mode+".json")).read_text(encoding="utf8"))["telemetry_validation"]["pass"]
handle.remove()
