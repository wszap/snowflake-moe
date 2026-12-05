"""Frozen Step49 receptor: isolate the mandatory fallback. python step50.py [fresh_dir]"""
from step49 import *

def select(scores,threshold,mandatory):
    if scores.size(1)<=8:return torch.zeros_like(scores,dtype=torch.bool)
    fire=scores[:,8:]>threshold
    if mandatory:fire[:,3::4]=True
    blocks=F.pad(fire,(0,(-fire.size(1))%4)).reshape(len(scores),-1,4)
    return F.pad((blocks & (blocks.cumsum(-1)==1)).flatten(1)[:,:fire.size(1)],(8,0))

@torch.no_grad()
def main(p):
    p.mkdir()
    file=Path("data_25mb.txt")
    assert sha(file)==q["data"]
    corpus=file.read_text(encoding="utf8")
    used=set(q["test"])
    for i in (48,49):
        ss=json.loads(Path(f"step{i}_results/protocol.json").read_text())["starts"]
        used.update(ss if i==48 else ss[1])
    starts=random.Random(50001).sample(sorted(set(range(q["split"][1],len(corpus)-32,33))-used),512)
    ids={a:i+1 for i,a in enumerate(q["chars"])}
    test=torch.tensor([[ids.get(a,0) for a in corpus[j:j+33]] for j in starts])
    torch.save(test,p/"test.pt")
    save(p/"protocol.json",dict(starts=starts,primary="optional minus forced CE, positions 8:32",
        source=sha(Path(__file__)),torch=torch.__version__,python=sys.version,
        cpu=platform.processor(),threads=torch.get_num_threads()))
    rows=[]
    for s in range(20,25):
        weight=Path(f"step46_results/{s}_weighted.pt")
        receptor=Path(f"step49_results/{s}.pt")
        r=torch.load(receptor,weights_only=True)
        m=build(s,"off")
        m.load_state_dict(torch.load(weight,weights_only=True)["model"])
        m.eval()
        c=list(all_cells(m))[-1]
        records=[]
        def forward(x,mode,record=False):
            def hook(cell,args,kw):
                z=args[0].reshape(*x.shape,-1)
                if mode=="all":
                    h=bio.causal_signal(z,"weighted")
                    h[:,:8]=0
                else:
                    scores=features(z)@r["coef"]+r["bias"]
                    mask=select(scores,r["threshold"],mode=="forced")
                    if record:records.append((scores,mask))
                    h,_=bio.selective_signal(z,mask)
                kw["route_signal"]=h.flatten(0,1)
                return args,kw
            if mode=="off":return m(x)[0]
            handle=c.register_forward_pre_hook(hook,with_kwargs=True)
            try:return m(x)[0]
            finally:handle.remove()
        errors={}; masks={}
        for mode in ("off","all","forced","optional"):
            records.clear()
            losses=[]
            for b in test.split(16):
                y=forward(b[:,:32].contiguous(),mode,True)
                losses.append(F.cross_entropy(y.transpose(1,2),b[:,1:],reduction="none"))
            errors[mode]=torch.cat(losses)
            if records:
                scores,mask=map(torch.cat,zip(*records))
                masks[mode]=mask
                torch.testing.assert_close(errors[mode],torch.where(mask,errors["all"],errors["off"]),
                                           atol=1e-5,rtol=1e-5)
        forced,opt=masks["forced"],masks["optional"]
        assert torch.equal(forced,trigger(scores,r["threshold"]))
        assert torch.equal(opt,forced & (scores>r["threshold"]))
        dropped=forced & ~opt
        assert not (dropped & (torch.arange(32)%4!=3)).any()
        active=opt[:,8:].reshape(-1,6,4).sum(-1)
        assert active.max()<=1
        gain=errors["off"].double()-errors["all"].double()
        block=gain[:,8:].reshape(-1,6,4).mean(-1)
        row={k:float(v[:,8:].double().mean()) for k,v in errors.items()}
        row.update(random_count=row["off"]-float((block.mean(-1)*active.sum(-1)).mean())/24,
                   random_active=row["off"]-float((block*active).sum(-1).mean())/24,
                   reads=int(opt.sum()),skip_pct=100*float(dropped.sum())/float(forced.sum()),
                   dropped_gain=float(gain[dropped].mean()),kept_gain=float(gain[opt].mean()))
        x=test[:4,:32].contiguous()
        ref=forward(x,"optional")
        for n in (7,10,19,30):
            torch.testing.assert_close(forward(x[:,:n].contiguous(),"optional"),ref[:,:n],atol=1e-4,rtol=1e-4)
        timing=[]
        rng=random.Random(s)
        for i in range(65):
            j=(i%10)*4
            x=test[j:j+4,:32].contiguous()
            for k in rng.sample(list(errors),4):
                t=clock();forward(x,k);timing.append([i,k,clock()-t])
        for k in errors:row[k+"_ms"]=median(t for i,a,t in timing if i>=5 and a==k)/1e6
        torch.save(dict(ce=errors,masks=masks,scores=scores),p/f"{s}.pt")
        save(p/f"{s}.json",dict(seed=s,row=row,timing=timing,weights=sha(weight),receptor=sha(receptor)))
        rows.append(row)
        print(s,row["optional"]-row["forced"],flush=True)
    stats={k:(median if k.endswith("_ms") else mean)(r[k] for r in rows) for k in rows[0]}
    for k in ("forced","random_count","random_active","off","forced_ms"):
        v=[r["optional_ms" if k.endswith("_ms") else "optional"]-r[k] for r in rows]
        h=2.776445*stdev(v)/math.sqrt(5)
        stats["optional_minus_"+k]=[mean(v),mean(v)-h,mean(v)+h]
    print(stats)
    save(p/"summary.json",dict(stats=stats,rows=rows))

if __name__=="__main__":main(Path(sys.argv[1] if len(sys.argv)>1 else "step50_results"))
