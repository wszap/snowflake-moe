"""From v2_compositional: python step39.py [new_output_directory].
Primary comparison: mixed training, paired relay minus direct joint accuracy.
Exploratory: reused Step37 test problems, new seeds; same dynamic weights.
"""
import json, platform, sys, time, hashlib, subprocess
from pathlib import Path
import torch
from step37 import X,old,new,idx,seen,edit,init,train

def save(path,obj):
    path.write_text(json.dumps(obj,allow_nan=False),encoding="utf8")

@torch.no_grad()
def evaluate(m,s):
    m.eval()
    def direct(x):
        return m(x)[0][:,-1,:7].argmax(-1)
    def relay(x):
        pad=torch.full_like(x[:,0],13)
        mid=direct(torch.stack((x[:,0],x[:,1],pad),1))
        end=direct(torch.stack((mid,x[:,2],pad),1))
        return mid,torch.where(x[:,2]==13,mid,end)
    x=X[idx["unseen"]]
    rows=[]
    for b in X.split(32):
        rows.extend(torch.stack((direct(b),*relay(b)),1).tolist())
    timing=[]
    for i in range(35):
        for name in (("relay","direct") if (i+s)%2 else ("direct","relay")):
            t=time.perf_counter_ns()
            pred=direct(x) if name=="direct" else relay(x)[1]
            ns=time.perf_counter_ns()-t
            assert pred.tolist()==[rows[j][0 if name=="direct" else 2] for j in idx["unseen"]]
            timing.append([i,name,ns])
    return dict(predictions=rows,timing=timing)

def main(p):
    p.mkdir(exist_ok=False)
    sources=[*Path(".").glob("*.py"),*Path("paperplane_moe").rglob("*.py")]
    for f in sources:
        dest=p/"source"/f
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(f.read_bytes())
    save(p/"protocol.json",dict(python=sys.version,platform=platform.platform(),
        cpu=platform.processor(),torch=torch.__version__,threads=torch.get_num_threads(),
        git_base=subprocess.run(["git","rev-parse","HEAD"],capture_output=True,text=True).stdout.strip(),
        source_sha256={f.as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in sources},
        primary="mixed: relay minus direct joint accuracy on 28 held-out pairs",
        seeds=list(range(10,15)),steps=[600,120],lr=[.003,.001],batch=32,
        predictions=["direct","relay_mid","relay_end"],timing=["round","mode","batch_ns"],
        warmup=5,test_batch=28,X=X.tolist(),old=old.tolist(),new=new.tolist(),
        groups={k:v.tolist() for k,v in idx.items()}))
    single=X[:,2]==13
    for s in range(10,15):
        for mode in (("single","mixed") if s%2==0 else ("mixed","single")):
            g=torch.Generator().manual_seed(3900+s)
            def draw(pool,n,k):
                def sample(mask,width):
                    sub=pool[mask[pool]]
                    return sub[torch.randint(len(sub),(n,width),generator=g)]
                if mode=="single": return sample(single,k)
                return torch.cat((sample(single,k//2),sample(~single,k//2)),1)
            streams=[draw(seen,600,32),torch.cat((draw(edit,120,24),draw(idx["stable"],120,8)),1)]
            m,o=init(s,False)
            for phase,stream,y,lr in zip(("before","after"),streams,(old,new),(.003,.001)):
                assert not torch.isin(stream,idx["unseen"]).any()
                stem=f"{s}_{mode}_{phase}"
                for pg in o.param_groups: pg["lr"]=lr
                seconds=train(m,o,stream,y)
                path=p/(stem+".pt")
                torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),
                                rng=torch.get_rng_state()),path)
                # Score a restored copy so diagnostics never mutate training buffers.
                with torch.random.fork_rng(devices=[]):
                    clone,_=init(s,False)
                    clone.load_state_dict(torch.load(path,weights_only=True)["model"])
                    result=evaluate(clone,s)
                save(p/(stem+".json"),dict(seed=s,mode=mode,phase=phase,
                    params=sum(v.numel() for v in m.parameters()),stream=stream.tolist(),
                    train_seconds=seconds,**result))
                print(stem,round(seconds,2),flush=True)

if __name__=="__main__":
    main(Path(sys.argv[1] if len(sys.argv)>1 else "step39_results"))
