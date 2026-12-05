"""Matched causal routing experiment; python step45.py [fresh_dir]."""
from step44 import *
from paperplane_moe.biology import causal_signal
import hashlib

base=Path("step44_results")
q=json.loads((base/"protocol.json").read_text())
arms=["off","adaptive","rotated"]
def build(s,arm):
    torch.manual_seed(s)
    a=SimpleNamespace(**dict(q["cfg"],seed=s,causal_bio_route=arm))
    m=build_bio(a,cfg_from_args(a),len(q["chars"])+1,16,"cpu")
    for c in all_cells(m):c.chunk_size=1
    return m

@torch.no_grad()
def audit(m,x):
    m.eval()
    c=all_cells(m)[0]
    c.audit_route=True
    mode=m.causal_bio_route
    results={}
    for k in arms:
        m.causal_bio_route=k
        y=m(x)[0]
        w,r=c.route_snapshot
        torch.testing.assert_close(w.sum(-1),torch.ones(len(w)))
        results[k]=(y,w,r)
    a,w,r=results["adaptive"]
    m.causal_bio_route="adaptive"
    changed=x.clone()
    changed[:,15:]=(changed[:,15:]+1)%len(q["chars"])
    torch.testing.assert_close(m(changed)[0][:,:15],a[:,:15],rtol=0,atol=0)
    changed=x.clone()
    changed[1:]=0
    torch.testing.assert_close(m(changed)[0][0],a[0],rtol=0,atol=0)
    torch.testing.assert_close(w[::32],r[::32])
    assert torch.equal(r,results["off"][2]) and torch.equal(r,results["rotated"][2])
    tv=float((w-results["rotated"][1]).abs().sum(-1).mean()/2)
    diff=float((a-results["rotated"][0]).abs().max())
    assert tv>0 and diff>0
    m.causal_bio_route="off"
    assert torch.equal(results["off"][0],Stack(m,"parameter").full(x))
    m.causal_bio_route=mode
    c.audit_route=False
    return dict(tv=tv,max_logit_change=diff),results

def ce(m,b):
    return F.cross_entropy(m(b[:,:-1].contiguous())[0].flatten(0,1),
                           b[:,1:].reshape(-1),reduction="none")
@torch.no_grad()
def score(m,data):
    m.eval()
    return torch.cat([ce(m,b) for b in data.split(8)])

def main(p,primary="final test CE adaptive minus off",probe="adaptive",extra_checks=None):
    p.mkdir()
    data=torch.load(base/"data20.pt",weights_only=True)
    check,_=audit(build(20,"adaptive"),data["val"][:4,:32].contiguous())
    print("checks passed",check,flush=True)
    save(p/"protocol.json",dict(check=check,arms=arms,primary=primary,extra_checks=extra_checks,
        torch=torch.__version__,threads=torch.get_num_threads(),python=sys.version,
        cpu=platform.processor(),sources={str(f):sha(f) for f in
        [Path(__file__).relative_to(Path.cwd()),Path("train_bio.py"),Path("snowflake_v4.py"),
         Path("paperplane_moe/biology.py"),Path("paperplane_moe/compose.py")]}))
    for s in range(20,25):
        path=base/f"data{s}.pt"
        data=torch.load(path,weights_only=True)
        initial=None
        for arm in arms[s%3:]+arms[:s%3]:
            m=build(s,arm)
            fingerprint=hashlib.sha256(b"".join(t.numpy().tobytes() for t in m.state_dict().values())).hexdigest()
            if initial is None:initial=fingerprint
            assert initial==fingerprint and count(m)==51719
            o=torch.optim.AdamW(m.parameters(),lr=.002,betas=(.9,.95))
            torch.manual_seed(4500+s)
            rec=dict(initial=initial,data=sha(path),train=[],val=[],infer_ns=[])
            for i,b in enumerate(data["stream"].split(4)):
                if i%20==0:rec["val"].append(float(score(m,data["val"]).mean()))
                m.train()
                t=clock()
                o.zero_grad(set_to_none=True)
                loss=ce(m,b).mean()
                (loss+m.heal_sum()).backward()
                nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
                o.step()
                rec["train"].append([clock()-t,float(loss.detach())])
            rec["val"].append(float(score(m,data["val"]).mean()))
            m.eval()
            x=data["test"][:4,:32].contiguous()
            stem=f"{s}_{arm}"
            torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),rng=torch.get_rng_state(),
                            route=arm),p/(stem+".pt"))
            with torch.no_grad():
                for _ in range(25):
                    t=clock()
                    m(x)
                    rec["infer_ns"].append(clock()-t)
            rec["audit"],raw=audit(m,x)
            errors={}
            for k in (arms+["constant"] if arm==probe else [arm]):
                m.causal_bio_route=k
                errors[k]=score(m,data["test"])
            rec["ce"]={k:float(v.mean()) for k,v in errors.items()}
            torch.save(dict(audit=raw,ce=errors),p/(stem+"_outputs.pt"))
            save(p/(stem+".json"),rec)
            print(stem,rec["ce"],flush=True)

if __name__=="__main__":main(Path(sys.argv[1] if len(sys.argv)>1 else "step45_results"))
