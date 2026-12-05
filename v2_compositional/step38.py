"""Run python step38.py. Train single operations only; relay predicted states.
Gate: >=26/28 correct before, then >=26/28 correct at BOTH stages.
Report all seeds regardless of gate; no early stopping or test-based selection.
"""
import json, time, hashlib
from pathlib import Path
from statistics import mean
import torch
from step37 import X, old, new, idx, train, init

p=Path("step38_results")
p.mkdir(exist_ok=True)
single=torch.where(X[:,2]==13)[0]
changed=idx["single"]
stable=single[old[single]==new[single]]
test=idx["unseen"]
other=idx["stable"][X[idx["stable"],2]!=13]
assert (len(single),len(changed),len(stable),len(test),len(other))==(42,7,35,28,140)

@torch.no_grad()
def predict(m):
    m.eval()
    def move(x,op):
        tokens=torch.stack([x,op,torch.full_like(x,13)],1)
        return torch.cat([m(b)[0][:,-1,:7].argmax(-1) for b in tokens.split(32)])
    mid=move(X[:,0],X[:,1])
    end=mid.clone()
    pair=X[:,2]!=13
    end[pair]=move(mid[pair],X[pair,2])
    m.train()
    return mid,end

results=[]
for seed in range(5):
    g=torch.Generator().manual_seed(3800+seed)
    def draw(pool,n,k):
        return pool[torch.randint(len(pool),(n,k),generator=g)]
    first=draw(single,300,32)
    second=torch.cat([draw(changed,120,24),draw(stable,120,8)],1)
    for uniform in (bool(seed%2),not bool(seed%2)):
        m,o=init(seed,uniform)
        t=train(m,o,first,old)
        mid0,y0=predict(m)
        for pg in o.param_groups: pg["lr"]=.001
        u=train(m,o,second,new)
        mid1,y1=predict(m)
        before=y0==old
        after=y1==new
        joint=before & after
        # Check both intermediate steps too, so cancelling errors cannot pass.
        target0=(X[:,0]+X[:,1]-6)%7
        target1=(target0+2*(X[:,1]==7))%7
        strict=joint & (mid0==target0) & (mid1==target1)
        r=dict(seed=seed,arm="uniform" if uniform else "dynamic",
               before=int(before[test].sum()),after=int(after[test].sum()),
               joint=int(joint[test].sum()),strict=int(strict[test].sum()),
               stale=int((y1[test]==old[test]).sum()),
               stable_before=int(before[other].sum()),stable_after=int(after[other].sum()),
               single_before=int(before[single].sum()),single_after=int(after[single].sum()),
               params=sum(v.numel() for v in m.parameters()),train_s=t,edit_s=u)
        r["pass"]=r["before"]>=26 and r["joint"]>=26
        print(r,flush=True)
        results.append(r)
        (p/f"{seed}_{r['arm']}.json").write_text(json.dumps(dict(summary=r,
            inputs=X.tolist(),test=test.tolist(),old=old.tolist(),new=new.tolist(),
            mid_before=mid0.tolist(),mid_after=mid1.tolist(),before=y0.tolist(),after=y1.tolist())))
summary={a:{k:mean(r[k] for r in results if r["arm"]==a)
            for k in results[0] if k not in ("seed","arm")} for a in ("dynamic","uniform")}
print(summary)
summary["source_sha256"]={str(f):hashlib.sha256(f.read_bytes()).hexdigest()
    for f in [*Path(".").glob("*.py"),*Path("paperplane_moe").glob("*.py")]}
(p/"summary.json").write_text(json.dumps(summary,indent=2))
