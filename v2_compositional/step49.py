"""Last-layer counterfactual recall, frozen backbone. python step49.py [new_dir]"""
from step45 import *
import paperplane_moe.biology as bio
from statistics import mean,median,stdev
from unittest.mock import patch

def features(x):
    frame=bio.Nucleoskeleton.prefix_frame(x)
    return torch.cat([x,frame,x*frame,x.square(),F.cosine_similarity(x,frame,dim=-1)[...,None]],-1)

def trigger(scores,threshold):
    fire=scores[:,8:]>threshold
    fire[:,3::4]=True
    b=F.pad(fire,(0,(-fire.size(1))%4)).reshape(len(scores),-1,4)
    return F.pad((b & (b.cumsum(-1)==1)).flatten(1)[:,:fire.size(1)],(8,0))

@torch.no_grad()
def main(p):
    p.mkdir()
    corpus=Path("data_25mb.txt")
    assert sha(corpus)==q["data"]
    text=corpus.read_text(encoding="utf8")
    ids={c:i+1 for i,c in enumerate(q["chars"])}
    rng=random.Random(49001)
    used=set(q["test"])|set(json.loads(Path("step48_results/protocol.json").read_text())["starts"])
    starts=[rng.sample(range(0,q["split"][0]-32,33),1024),
            rng.sample(sorted(set(range(q["split"][1],len(text)-32,33))-used),256)]
    train,test=[torch.tensor([[ids.get(c,0) for c in text[j:j+33]] for j in ss]) for ss in starts]
    save(p/"protocol.json",dict(starts=starts,source=sha(Path(__file__)),torch=torch.__version__,
        primary="learned minus expected random CE positions 8:32",threads=torch.get_num_threads(),
        ridge=.01,quantile=.75,layer="last only"))
    torch.save((train,test),p/"data.pt")
    native=bio.causal_signal
    rows=[]
    for s in range(20,25):
        path=Path(f"step46_results/{s}_weighted.pt")
        m=build(s,"off")
        m.load_state_dict(torch.load(path,weights_only=True)["model"])
        m.eval()
        # Only final cell receives the signal; no later attention mixes positions.
        c=list(all_cells(m))[-1]
        def forward(x,mode,collector=None):
            if mode=="off":return m(x)[0]
            def pre(cell,args,kw):
                z=args[0].reshape(*x.shape,-1)
                if mode=="all":
                    if collector is not None:collector.append(z.clone())
                    h=native(z,"weighted")
                    h[:,:8]=0
                else:
                    mask=trigger(features(z)@coef+bias,threshold) if mode=="learned" else None
                    h,_=bio.selective_signal(z,mask)
                kw["route_signal"]=h.flatten(0,1)
                return args,kw
            handle=c.register_forward_pre_hook(pre,with_kwargs=True)
            try:return m(x)[0]
            finally:handle.remove()
        def error(b,mode,col=None):
            y=forward(b[:,:-1].contiguous(),mode,col)
            return F.cross_entropy(y.transpose(1,2),b[:,1:],reduction="none")
        raw={}
        for name,data in [("train",train),("test",test)]:
            col=[]
            off=torch.cat([error(b,"off") for b in data.split(16)])
            on=torch.cat([error(b,"all",col) for b in data.split(16)])
            z=torch.cat(col)
            feat=features(z)
            gain=(off-on)[:,8:]
            if name=="train":
                a=feat[:,8:].flatten(0,1).double()
                mu=a.mean(0); sd=a.std(0).clamp_min(1e-6)
                a=(a-mu)/sd
                y=gain.flatten().double()
                coef=torch.linalg.solve(a.T@a+len(a)*.01*torch.eye(a.size(1)),a.T@(y-y.mean()))/sd
                bias=(y.mean()-mu@coef).float()
                coef=coef.float()
                threshold=torch.quantile((feat@coef+bias)[:,8:],.75)
            scores=feat@coef+bias
            masks=dict(learned=trigger(scores,threshold),deviation=bio.demand_mask(z,bio.Nucleoskeleton.prefix_frame(z)))
            raw[name]=dict(off=off,on=on,scores=scores,masks=masks)
        row=dict(seed=s,weights=sha(path),benefit=float((gain>0).float().mean()),
                 above_01=float((gain>.01).float().mean()),below_minus01=float((gain<-.01).float().mean()),
                 off=float(off[:,8:].double().mean()),all=float(on[:,8:].double().mean()))
        row["random"]=row["off"]-float(gain.double().mean())/4
        row["oracle"]=row["off"]-float(gain.reshape(-1,4).max(-1).values.double().mean())/4
        for mode,mask in masks.items():
            assert (mask[:,8:].reshape(-1,4).sum(-1)==1).all()
            actual=torch.cat([error(b,mode) for b in test.split(16)])
            torch.testing.assert_close(actual,torch.where(mask,on,off),atol=1e-5,rtol=1e-5)
            raw["test"][mode]=actual
            row[mode]=float(actual[:,8:].double().mean())
        x=test[:4,:32].contiguous()
        y=forward(x,"learned")
        for n in (9,15,27):
            torch.testing.assert_close(forward(x[:,:n].contiguous(),"learned"),y[:,:n],atol=1e-4,rtol=1e-4)
        timing=[]
        for i in range(35):
            for k in rng.sample(["off","all","learned","deviation"],4):
                t=clock();forward(x,k);timing.append([i,k,clock()-t])
        torch.save(dict(raw=raw,coef=coef,bias=bias,threshold=threshold),p/f"{s}.pt")
        save(p/f"{s}.json",dict(row=row,timing=timing))
        for k in ("off","all","learned","deviation"):
            row[k+"_ms"]=median(t for i,a,t in timing if i>=5 and a==k)/1e6
        rows.append(row)
        print(s,row["learned"]-row["random"],flush=True)
    stats={k:(median if k.endswith("_ms") else mean)(r[k] for r in rows)
           for k in rows[0] if k not in ("seed","weights")}
    for k in ("random","deviation","off"):
        v=[r["learned"]-r[k] for r in rows]
        h=2.776445*stdev(v)/math.sqrt(5)
        stats["learned_minus_"+k]=[mean(v),mean(v)-h,mean(v)+h]
    print(stats)
    save(p/"summary.json",dict(stats=stats,rows=rows))

if __name__=="__main__":main(Path(sys.argv[1] if len(sys.argv)>1 else "step49_results"))
