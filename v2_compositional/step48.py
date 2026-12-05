"""Frozen Step46 weighted checkpoints. python step48.py [new_folder]"""
from step45 import *
import paperplane_moe.biology as bio
from statistics import mean,median,stdev
from unittest.mock import patch

p=Path(sys.argv[1] if len(sys.argv)>1 else "step48_results")
p.mkdir()
text=Path("data_25mb.txt").read_text(encoding="utf8")
assert sha(Path("data_25mb.txt"))==q["data"]
ids={c:i+1 for i,c in enumerate(q["chars"])}
pool=sorted(set(range(q["split"][1],len(text)-32,33))-set(q["test"]))
starts=random.Random(48001).sample(pool,256)
data=torch.tensor([[ids.get(c,0) for c in text[i:i+33]] for i in starts])
save(p/"protocol.json",dict(starts=starts,data=data.tolist(),torch=torch.__version__,
    threads=torch.get_num_threads(),primary="demand minus random CE on positions 8:32",
    cpu=platform.processor(),source=sha(Path(__file__))))
native=bio.causal_signal
rows=[]
for s in range(20,25):
    path=Path(f"step46_results/{s}_weighted.pt")
    m=build(s,"demand")
    m.load_state_dict(torch.load(path,weights_only=True)["model"])
    x=data[:4,:32].contiguous()
    m.train()
    ce(m,data[:4]).mean().backward()
    assert all(v.grad is None or v.grad.isfinite().all() for v in m.parameters())
    m.load_state_dict(torch.load(path,weights_only=True)["model"])
    m.zero_grad(set_to_none=True)
    m.eval()
    rng=torch.Generator().manual_seed(4800+s)
    err={}; masks={}; timing=[]
    with torch.no_grad():
        y=m(x)[0]
        for n in (7,9,11,17,31):
            torch.testing.assert_close(m(x[:,:n].contiguous())[0],y[:,:n],atol=1e-4,rtol=1e-4)
        z=x.clone(); z[1:]=0
        assert torch.equal(y[0],m(z)[0][0])
        for arm in ["off","weighted","eligible","demand"]+[f"rand{i}" for i in range(10)]:
            selected=[]
            def signal(z,mode):
                if arm=="weighted":return native(z,mode)
                if arm=="eligible":
                    h=native(z,"weighted"); h[:,:8]=0
                    return h
                mask=None
                if arm.startswith("rand"):
                    draw=torch.randint(4,(z.size(0),6),generator=rng)
                    mask=F.pad(F.one_hot(draw,4).flatten(1).bool(),(8,0))
                h,mask=bio.selective_signal(z,mask)
                assert (mask[:,8:].reshape(-1,6,4).sum(-1)==1).all()
                if not selected:
                    torch.testing.assert_close(h[mask],native(z,"weighted")[mask])
                selected.append(mask)
                return h
            m.causal_bio_route=arm
            with patch.object(bio,"causal_signal",signal):
                err[arm]=score(m,data).reshape(-1,32)
            if selected:masks[arm]=torch.stack(selected)
        order=random.Random(s)
        for i in range(45):
            for k in order.sample(["off","weighted","demand"],3):
                m.causal_bio_route=k
                t=clock(); m(x)
                timing.append([i,k,clock()-t])
    torch.save(dict(ce=err,masks=masks),p/f"{s}.pt")
    row=dict(seed=s,checkpoint=sha(path),timing=timing)
    for label,lo in [("all",0),("eligible",8)]:
        v={k:float(e[:,lo:].double().mean()) for k,e in err.items()}
        v["random"]=mean(v[f"rand{i}"] for i in range(10))
        row[label]=v
    rows.append(row)
    save(p/f"{s}.json",row)
    print(s,flush=True)
summary={}
for label in ("eligible","all"):
    stats={}
    for k in ("off","weighted","eligible","random","demand"):
        v=[r[label]["demand"]-r[label][k] for r in rows]
        h=2.776445*stdev(v)/math.sqrt(5)
        stats[k]=[mean(r[label][k] for r in rows),mean(v),mean(v)-h,mean(v)+h]
    summary[label]=stats
summary["ms"]={k:median(median(t for i,a,t in r["timing"] if i>=5 and a==k)
    for r in rows)/1e6 for k in ("off","weighted","demand")}
print(summary)
save(p/"summary.json",summary)
