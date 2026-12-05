"""Matched recall ablation on the repaired architecture."""
import step45 as runner
from step45 import *
from paperplane_moe.biology import SparseRecall,Bloodstream
from paperplane_moe.enzymology import Enzymology

def checks():
    m=build(20,"weighted")
    c=all_cells(m)[0]
    x=torch.randn(2,32,32,requires_grad=True)
    query=F.normalize(x,dim=-1)
    b,v=Bloodstream.history(x)
    grad=torch.autograd.grad(SparseRecall.local(query,b,v,True).sum(),query)[0]
    assert grad.isfinite().all() and grad.norm()>0
    # Same expert changes rank across examples; compare against direct ID lookup.
    c.enzymology=Enzymology(c.n,enabled=True)
    c.enzyme_factors=list(range(1,c.n+1))
    z=x.detach()[:,0:1]
    weights=torch.zeros(2,c.n)
    weights[:,8:12]=torch.tensor([[.4,.3,.2,.1],[.1,.2,.3,.4]])
    actual=c._compose_delta(z,weights,z)
    ref=sum((F.silu(z@c.E1[i])@c.E2[i])*weights[:,i,None,None]*(i+1) for i in range(8,12))
    torch.testing.assert_close(actual,ref)
    assert {i for i,h in enumerate(c._substrate_obs) if h>0}==set(range(8,12))
    c.enzymology.expand_experts(1,[11])
    assert c.enzymology.pools[-1].slot_id==16
    return dict(query_grad_norm=float(grad.norm()),enzyme_max_error=float((actual-ref).abs().max()))

@torch.no_grad()
def audit(m,x):
    m.eval()
    cells=list(all_cells(m))
    saved=[(c.mix_ema.clone(),c.fitness_ema.clone(),getattr(c,"_last_mix",None)) for c in cells]
    old=m.causal_bio_route
    results={}
    for c in cells:c.audit_route=True
    for k in runner.arms:
        m.causal_bio_route=k
        y,d=m(x)
        assert torch.equal(d["wiring"],cells[-1].route_snapshot[0])
        assert torch.equal(d["residual_scores"],cells[-1].route_snapshot[1])
        w,r=cells[0].route_snapshot
        torch.testing.assert_close(w.sum(-1),torch.ones(len(w)))
        results[k]=(y,w,r)
    y,w,r=results["weighted"]
    assert torch.equal(r,results["adaptive"][2])
    changed=x.clone()
    changed[:,15:]=0
    assert torch.equal(m(changed)[0][:,:15],y[:,:15])
    changed=x.clone()
    changed[1:]=0
    assert torch.equal(m(changed)[0][0],y[0])
    for c,(mix,fit,last) in zip(cells,saved):
        assert torch.equal(mix,c.mix_ema) and torch.equal(fit,c.fitness_ema)
        assert last is getattr(c,"_last_mix",None)
        c.audit_route=False
    m.causal_bio_route=old
    return dict(tv=float((w-results["adaptive"][1]).abs().sum(-1).mean()/2)),results

if __name__=="__main__":
    p=Path(sys.argv[1] if len(sys.argv)>1 else "step46_results")
    check=checks()
    runner.arms=["off","adaptive","weighted"]
    runner.audit=audit
    runner.main(p,primary="weighted minus adaptive test CE",probe="weighted",
                extra_checks=check)
