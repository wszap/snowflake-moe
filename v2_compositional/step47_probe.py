"""Frozen Step46 audit. Extract over Step46 archive; python step47_probe.py."""
from step45 import *
import paperplane_moe.biology as bio
from statistics import mean,stdev
native=bio.causal_signal
p=Path("step47_results")
p.mkdir()
rows=[]
@torch.no_grad()
def run(s):
    path=Path(f"step46_results/{s}_weighted.pt")
    m=build(s,"weighted")
    m.load_state_dict(torch.load(path,weights_only=True)["model"])
    m.eval()
    data=torch.load(base/f"data{s}.pt",weights_only=True)["test"]
    g=torch.Generator().manual_seed(47000+s)
    keynames=["native","zero","uniform"]+[f"random{i}" for i in range(10)]
    all_ce={k:[] for k in keynames}
    picks=[]; maxerr=0.
    for b in data.split(8):
        anchor=[]
        def capture(x,mode):
            sig=native(x,mode)
            bank,v=bio.Bloodstream.history(x)
            query=bio.Receptor.query(x,bio.Nucleoskeleton.prefix_frame(x))
            sim=(query.unsqueeze(-2)*F.normalize(bank,dim=-1)).sum(-1)
            top=sim.masked_fill(~v,-2.).topk(2)
            anchor.append((sig,top.values.softmax(-1)))
            picks.append(top.indices.byte())
            return sig
        bio.causal_signal=capture
        all_ce["native"].append(ce(m,b))
        assert len(anchor)==2
        bio.causal_signal=native
        m.causal_bio_route="off"
        all_ce["zero"].append(ce(m,b))
        for c in all_cells(m):c.uniform_param_mix=True
        all_ce["uniform"].append(ce(m,b))
        for c in all_cells(m):c.uniform_param_mix=False
        m.causal_bio_route="weighted"
        for tag in keynames[3:]:
            layers=iter(anchor)
            def randomized(x,mode):
                nonlocal maxerr
                sig,w=next(layers)
                bank,v=bio.Bloodstream.history(x)
                ix=torch.rand(bank.shape[:-1],generator=g).masked_fill(~v,-1).topk(2).indices
                picks.append(ix.byte())
                z=bank.gather(-2,ix[...,None].expand(*ix.shape,x.size(-1)))
                z=F.normalize((z*w[...,None]).sum(-2),dim=-1)*sig.norm(dim=-1,keepdim=True)
                z[:,:3]=sig[:,:3]  # no alternative pair exists
                maxerr=max(maxerr,float((z.norm(dim=-1)-sig.norm(dim=-1)).abs().max()))
                return z
            bio.causal_signal=randomized
            all_ce[tag].append(ce(m,b))
    bio.causal_signal=native
    errors={k:torch.cat(v).reshape(-1,32) for k,v in all_ce.items()}
    prior=torch.load(f"step46_results/{s}_weighted_outputs.pt",weights_only=True)["ce"]
    for k,ref in [("native","weighted"),("zero","off")]:
        assert torch.equal(errors[k].flatten(),prior[ref])
    assert maxerr<1e-5
    torch.save(dict(ce=errors,picks=torch.stack(picks)),p/f"{s}.pt")
    row={k:float(v.double().mean()) for k,v in errors.items()}
    row.update(seed=s,weights=sha(path),norm_error=maxerr,random=mean(row[k] for k in keynames[3:]))
    rows.append(row)
for s in range(20,25): run(s)
summary={}
for a,b in [("random","native"),("zero","native"),("uniform","zero")]:
    v=[r[a]-r[b] for r in rows]
    h=2.776445*stdev(v)/math.sqrt(5)
    summary[a+" minus "+b]=[mean(v),mean(v)-h,mean(v)+h,v]
print(summary)
save(p/"summary.json",dict(results=summary,rows=rows,source=sha(Path(__file__)),
    torch=torch.__version__,picks="batch, native then random0..9, layer; first 3 positions unchanged"))
