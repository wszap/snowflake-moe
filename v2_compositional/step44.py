"""Same skeleton, paired initialization and batches. Run python step44.py [new_dir]."""
from step43 import *
from step41 import key
from torch import nn

arms=["parameter","output","dense"]
target=2.5
def count(m):return sum(p.numel() for p in m.parameters())

class Stack(Live):
    def __init__(self,m,arm):
        super().__init__(m)
        self.arm=arm
        for layer in m.layers:
            c=layer[0]
            c.chunk_size=1
            assert not c.min_eff_organs and len(layer)==1
            if arm=="dense":
                h=round((count(c)-count(c.head))/(2*c.d))
                layer[0]=nn.Sequential(nn.Linear(c.d,h,bias=False),nn.SiLU(),
                                       nn.Linear(h,c.d,bias=False),c.head)

    def cell(self,c,x,mode):
        if self.arm=="dense":return c(x),None
        if self.arm=="parameter":return super().cell(c,x,mode)
        k=self.keys[c] if mode=="cached" else key(c)
        w=torch.softmax(x@k.T/math.sqrt(c.d)*c.temp,-1)
        # Each expert gets its own nonlinearity. Move common linear maps
        # outside the weighted sum without changing the output mixture.
        h=F.silu((x@c.W1_base)[:,None,:]+torch.einsum("bd,ndr->bnr",x,c.W1_U)@c.W1_V)
        wh=h*w[:,:,None]
        z=wh.sum(1)@c.W2_base+torch.einsum("bnh,nhr->br",wh,c.W2_U)@c.W2_V
        return c.head(z+c.gate_comp*c._compose_delta(x[:,None],w,z[:,None])[:,0]),w

    def full(self,tokens):
        m=self.m
        x=m.in_proj(m.embed(tokens)+m.pos(torch.arange(tokens.size(1))))
        for i,layer in enumerate(m.layers):
            x=x+m.scaffolds[i](x)
            y,w=self.cell(layer[0],x.reshape(-1,m.d),"quiet")
            x=m.norms[i](x+(y.reshape_as(x)+m.shared[i](x)))
        x,_=m.safety(m.final_norm(x),wiring=w)
        return m.head(x)

def losses(f,b):
    y=f.full(b[:,:-1].contiguous())
    return F.cross_entropy(y.flatten(0,1),b[:,1:].reshape(-1),reduction="none")

@torch.no_grad()
def exam(f,data):
    f.m.eval()
    return torch.cat([losses(f,b) for b in data.split(8)])

@torch.no_grad()
def latency(f,x):
    runs=[]
    # Compare against uncached predictions on the exact same generated prefixes.
    for rep in range(6):
        tokens=x
        ns=[]; yy=[]
        t=clock()
        if f.arm!="dense":f.refresh(force=True)
        buffers=[{} for _ in f.m.layers]
        for j in range(16):
            y=incremental(f,tokens if j==0 else tokens[:,-1:],buffers,
                          0 if not j else tokens.size(1)-1,32,True)
            tokens=torch.cat((tokens,y.argmax(-1,keepdim=True)),1)
            ns.append(clock()-t)
            yy.append(y)
        runs.append(dict(ns=ns,ids=tokens[:,16:].tolist()))
        if rep==0:
            cached=torch.stack(yy)
            full=f.full(tokens[:,:31])[:,15:].transpose(0,1)
            torch.testing.assert_close(cached,full,atol=1e-4,rtol=1e-4)
            assert torch.equal(cached.argmax(-1),full.argmax(-1))
        assert runs[-1]["ids"]==runs[0]["ids"]
    return runs,cached,full

def main(p):
    p.mkdir()
    path=Path("data_25mb.txt")
    text=path.read_text(encoding="utf8")
    cut=len(text)*9//10
    mid=(cut+len(text))//2
    chars=sorted(set(text[:cut]))
    ids={c:i+1 for i,c in enumerate(chars)}
    def draw(seed,n,lo,hi):
        r=random.Random(seed)
        starts=r.sample(range(lo,hi-32,33),n)
        return starts,torch.tensor([[ids.get(c,0) for c in text[j:j+33]] for j in starts])
    vs,val=draw(44001,64,cut,mid)
    ts,test=draw(44002,128,mid,len(text))
    cfg=json.loads(Path("step41_results/protocol.json").read_text())["config"]
    cfg.update(d=32,h=16,L=2,n_cells=1,seq_len=32)
    save(p/"protocol.json",dict(cfg=cfg,n=16,chars=chars,split=[cut,mid],val=vs,test=ts,
        target=target,source=sha(Path(__file__)),data=sha(path),cpu=platform.processor(),
        python=sys.version,torch=torch.__version__,threads=torch.get_num_threads()))
    for s in range(20,25):
        starts,stream=draw(4400+s,1200,0,cut)
        torch.save(dict(starts=starts,stream=stream,val=val,test=test),p/f"data{s}.pt")
        for arm in arms[s%3:]+arms[:s%3]:
            torch.manual_seed(s)
            a=SimpleNamespace(**dict(cfg,seed=s))
            m=build_bio(a,cfg_from_args(a),len(chars)+1,16,"cpu")
            f=Stack(m,arm)
            o=torch.optim.AdamW(m.parameters(),lr=.002,betas=(.9,.95))
            torch.manual_seed(4500+s)
            rec=dict(params=count(m),buffers=sum(b.numel() for b in m.buffers()),
                     history=[],train=[],hit=None)
            stem=f"{s}_{arm}"
            total=0
            for i in range(301):
                if i%20==0:
                    v=float(exam(f,val).mean())
                    rec["history"].append([i,total,v])
                    hit=v<=target and rec["hit"] is None
                    if hit or i==300:
                        err=exam(f,test)
                        runs,cached,full=latency(f,test[:4,:16].contiguous())
                        point=dict(step=i,train_ns=total,val=v,test=float(err.mean()),runs=runs)
                        if hit:rec["hit"]=point
                        if i==300:rec["final"]=point
                        torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),
                            rng=torch.get_rng_state(),test_ce=err,cached=cached,full=full),
                            p/f"{stem}_{i}.pt")
                    if i==300:break
                    m.train()
                b=stream[4*i:4*i+4]
                t=clock()
                o.zero_grad(set_to_none=True)
                loss=losses(f,b).mean()
                objective=loss if arm=="dense" else loss+m.heal_sum()
                objective.backward()
                nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                o.step()
                ns=clock()-t
                total+=ns
                rec["train"].append([ns,float(loss.detach())])
            save(p/(stem+".json"),rec)
            print(stem,rec["params"],rec["final"]["test"],flush=True)

if __name__=="__main__":main(Path(sys.argv[1] if len(sys.argv)>1 else "step44_results"))
