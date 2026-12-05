"""Frozen residual/shared inference ablations. python step41.py [fresh folder]"""
import json, random, time, math, platform, sys
from pathlib import Path
from statistics import median
from types import SimpleNamespace
import torch
from step37 import init,X,idx
from step40 import sha
from train_bio import build_bio,cfg_from_args,all_cells

MODES=("original","last","quiet","cached","packed_only","both")
clock=time.perf_counter_ns

def key(c):
    return c.organelle_memory+c.connect()[0].T@c.organelle_memory

class FrozenStack:
    """Step41 fixed residual/shared models only; rebuild after training."""
    def __init__(self,m):
        if getattr(m,"causal_bio_route","off")!="off":
            raise ValueError("FrozenStack lacks causal routing history; use full model forward")
        self.m=m.eval().requires_grad_(False)
        assert m.cell_logits is m.flippers is m.pair_P is None
        cells=list(all_cells(m))
        for c in cells:
            assert c.chunk_size==1 and not getattr(c,"uniform_param_mix",False)
            assert all(getattr(c,k,None) is None for k in
                       ("soft_groups","_split_c","_split_child_w","enzymology","temp_delta_w"))
            assert getattr(c,"wiring_mode","soft")=="soft"
        t=clock()
        self.keys={c:key(c) for c in cells}
        t1=clock()
        self.bank={c:torch.cat((c.W1_U.flatten(1),c.W2_U.flatten(1)),1) for c in cells}
        self.prep_ns=[t1-t,clock()-t1]

    def cell(self,c,x,mode):
        if mode=="last":
            y,info=c(x)
            return y,info["wiring"]
        k=self.keys[c] if mode in ("cached","both") else key(c)
        w=torch.softmax(x@k.T/math.sqrt(c.d)*c.temp,-1)
        if c.min_eff_organs>0: w=c.enforce_min_effective(w,c.min_eff_organs)
        if mode in ("packed_only","both"):
            u,v=(w@self.bank[c]).reshape(-1,c.d+c.h,c.rank).split([c.d,c.h],1)
        else:
            u=(w@c.W1_U.flatten(1)).reshape(-1,c.d,c.rank)
            v=(w@c.W2_U.flatten(1)).reshape(-1,c.h,c.rank)
        x=x.unsqueeze(1)
        h=torch.nn.functional.silu(x@c.W1_base+torch.bmm(x,u)@c.W1_V)
        z=h@c.W2_base+torch.bmm(h,v)@c.W2_V
        return c.head((z+c.gate_comp*c._compose_delta(x,w,z))[:,0]),w

    def logits(self,tokens,mode):
        m=self.m
        if mode=="original": return m(tokens)[0][:,-1]
        x=m.in_proj(m.embed(tokens)+m.pos(torch.arange(tokens.size(1))))
        for i,layer in enumerate(m.layers):
            x=x+m.scaffolds[i](x)
            if i==len(m.layers)-1: x=x[:,-1:,:].contiguous()
            ys=[]
            for c in layer:
                y,w=self.cell(c,x.reshape(-1,m.d),mode)
                ys.append(y.reshape_as(x))
            delta=sum(ys)/len(ys)+m.shared[i](x)
            x=m.norms[i](x+delta)
        x,_=m.safety(m.final_norm(x),wiring=w)
        return m.head(x)[:,-1]

@torch.no_grad()
def measure(f,name,batches,ring,p):
    def solve(x,mode):
        if not ring: return f.logits(x,mode)
        a,b,c=x.unbind(1)
        pad=torch.full_like(a,13)
        y=f.logits(torch.stack([a,b,pad],1),mode)[:,:7]
        z=f.logits(torch.stack([y.argmax(-1),c,pad],1),mode)[:,:7]
        return torch.stack([y,z])
    outputs={mode:torch.stack([solve(x,mode) for x in batches]) for mode in MODES}
    ref=outputs["original"]
    torch.save(dict(inputs=batches,logits=outputs),p/(name+"_outputs.pt"))
    for val in outputs.values():
        torch.testing.assert_close(val,ref,atol=1e-4,rtol=1e-4)
        assert torch.equal(val.argmax(-1),ref.argmax(-1))
    rng=random.Random(name)
    rows=[]
    for i in range(35):
        x=batches[i%len(batches)]
        for mode in rng.sample(MODES,len(MODES)):
            t=clock()
            pred=solve(x,mode).argmax(-1)
            rows.append([i,mode,clock()-t])
            assert torch.equal(pred,ref[i%len(batches)].argmax(-1))
    ms={k:median(n for i,m,n in rows if m==k and i>=5)/1e6 for k in MODES}
    rec=dict(ms=ms,rows=rows,prep_ns=f.prep_ns,
             max_error=max(float((v-ref).abs().max()) for v in outputs.values()))
    (p/(name+".json")).write_text(json.dumps(rec))
    print(name,ms,flush=True)

def main(p):
    p.mkdir()
    file=Path("data_25mb.txt")
    corpus=file.read_text(encoding="utf8")
    cut=len(corpus)*9//10
    chars=sorted(set(corpus[:cut]))
    ids={c:i+1 for i,c in enumerate(chars)}
    def batch(r,lo,hi):
        starts=[r.randrange(lo,hi-128) for _ in range(2)]
        return torch.tensor([[ids.get(c,0) for c in corpus[j:j+129]] for j in starts])
    rng=random.Random(41000)
    exam=[batch(rng,cut,len(corpus)) for _ in range(10)]
    cfg=json.loads(Path("step35_results/seed0.json").read_text())["config"]
    cfg.update(L=3,seq_len=128)
    seeds=range(10,15)
    files=[file,Path(__file__),*[Path(f"step39_results/{s}_mixed_after.pt") for s in seeds]]
    (p/"protocol.json").write_text(json.dumps(dict(config=cfg,chars=chars,cut=cut,
        hashes={f.name:sha(f) for f in files},torch=torch.__version__,python=sys.version,
        threads=torch.get_num_threads(),cpu=platform.processor(),seeds=list(seeds))))
    for s in seeds:
        m,_=init(s,False)
        m.load_state_dict(torch.load(files[2+s-10],weights_only=True)["model"])
        measure(FrozenStack(m),f"ring_{s}",[X[idx["unseen"]]],True,p)
        torch.manual_seed(s)
        a=SimpleNamespace(**dict(cfg,seed=s))
        m=build_bio(a,cfg_from_args(a),len(ids)+1,32,"cpu")
        for c in all_cells(m): c.chunk_size=1
        opt=torch.optim.AdamW(m.parameters(),lr=.001)
        rng=random.Random(4100+s)
        stream=[batch(rng,0,cut) for _ in range(60)]
        losses=[]
        for b in stream:
            opt.zero_grad(set_to_none=True)
            logits,_=m(b[:,:128].contiguous())
            ce=torch.nn.functional.cross_entropy(logits.flatten(0,1),b[:,1:].reshape(-1))
            losses.append(float(ce.detach()))
            (ce+m.heal_sum()).backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),stream=stream,
                        exam=exam,loss=losses,rng=torch.get_rng_state()),p/f"text_{s}.pt")
        f=FrozenStack(m)
        for n in (32,128):
            measure(f,f"text{n}_{s}",[b[:,:n].contiguous() for b in exam],False,p)

if __name__=="__main__": main(Path(sys.argv[1] if len(sys.argv)>1 else "step41_results"))
