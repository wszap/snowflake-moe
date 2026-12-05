"""Selective edits on a seven-position ring. Run: python step37.py 0 1 2 3 4"""
import copy, json, sys, time
from pathlib import Path
from types import SimpleNamespace
import torch
from train_bio import build_bio, cfg_from_args, all_cells

torch.set_num_threads(2)
out=Path("step37_results")
out.mkdir(exist_ok=True)
# Token 13 means no second operation. Hold out both orders, all starts,
# in BOTH phases. Rule 0 changes +1 to +3 (an already familiar shift).
X=[]; old=[]; new=[]; groups=[]
for i in range(6):
    for j in range(7):
        if j==i: continue
        changed=0 in (i,j)
        unseen=changed and (4 in (i,j) or 5 in (i,j))
        for x in range(7):
            X.append([x,7+i,7+j])
            y=(x+i+1+(j+1 if j<6 else 0))%7
            old.append(y)
            new.append((y+2*changed)%7)
            groups.append("unseen" if unseen else "single" if changed and j==6
                          else "edited" if changed else "stable")
X,old,new=map(torch.tensor,(X,old,new))
idx={g:torch.tensor([i for i,v in enumerate(groups) if v==g])
     for g in ("single","edited","stable","unseen")}
edit=torch.cat([idx["single"],idx["edited"]])
seen=torch.cat([edit,idx["stable"]])
assert len(set(map(tuple,X.tolist())))==252 and len(idx["unseen"])==28
assert torch.equal(old==new,torch.tensor([g=="stable" for g in groups]))

def init(s,uniform):
    torch.manual_seed(s)
    a=SimpleNamespace(seed=s,cell_type="residual",d=48,L=1,h=24,n_cells=2,
        seq_len=3,rank=4,temp=5.,n_head=4,scaffold_top_k=3,select_mode="soft",
        variant="shared",shared_mult=4,clone_temp=2.,compose_k=4,h_cell=3,
        compose_mode="fixed",bio_on=False,temp_module_ttl=0,bio_gain=0.)
    m=build_bio(a,cfg_from_args(a),14,32,"cpu")
    for c in all_cells(m):
        c.chunk_size=1
        c.uniform_param_mix=uniform
    return m,torch.optim.AdamW(m.parameters(),lr=.003,betas=(.9,.95))

def train(m,o,stream,y):
    t=time.perf_counter()
    for ids in stream:
        o.zero_grad(set_to_none=True)
        logits=m(X[ids])[0][:,-1,:7]
        loss=torch.nn.functional.cross_entropy(logits,y[ids])
        heal=m.heal_sum()
        if heal is not None: loss=loss+heal
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True)
        o.step()
    return time.perf_counter()-t

@torch.no_grad()
def score(m):
    m.eval()
    pred=torch.cat([m(x)[0][:,-1,:7].argmax(-1) for x in X.split(32)])
    m.train()
    return {g:{tag:float((pred[ii]==y[ii]).double().mean())
               for tag,y in (("old",old),("new",new))} for g,ii in idx.items()}

def run(s):
    rng=torch.Generator().manual_seed(3700+s)
    def draw(pool,n,k):
        return pool[torch.randint(len(pool),(n,k),generator=rng)]
    first=draw(seen,600,32)
    edits=draw(edit,120,32)
    replay=torch.cat([edits[:,:24],draw(idx["stable"],120,8)],1)
    result={}
    for uniform in (bool(s%2),not bool(s%2)):
        name="uniform" if uniform else "dynamic"
        m,o=init(s,uniform)
        seconds=train(m,o,first,old)
        r=dict(params=sum(p.numel() for p in m.parameters()),before=score(m),seconds=seconds)
        result[name]=r
        state=copy.deepcopy((m.state_dict(),o.state_dict()))
        for arm,stream in (("edit_only",edits),("replay",replay)):
            m,o=init(s,uniform)
            m.load_state_dict(state[0])
            o.load_state_dict(copy.deepcopy(state[1]))
            assert score(m)==r["before"]
            for pg in o.param_groups: pg["lr"]=.001
            elapsed=train(m,o,stream,new)
            r[arm]=dict(seconds=elapsed,score=score(m))
        print(s,name,r["before"]["stable"],r["replay"]["score"]["unseen"],flush=True)
    (out/f"seed{s}.json").write_text(json.dumps(result,allow_nan=False,indent=2))

if __name__ == "__main__":
    for s in map(int,sys.argv[1:]): run(s)
