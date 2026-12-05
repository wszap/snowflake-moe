"""CPU greedy generation, Step41 residual/shared only. python step42.py [fresh_dir]"""
from step41 import (FrozenStack,key,clock,build_bio,cfg_from_args,all_cells,sha,
                    torch,Path,SimpleNamespace,json,random,sys,platform)

class Live(FrozenStack):
    """Refresh at request boundaries. No concurrent updates or .data writes."""
    def __init__(self,m):
        if getattr(m,"causal_bio_route","off")!="off":
            raise ValueError("Live cache lacks causal routing history; use full model forward")
        self.m=m
        self.keys={}
        self.stamps={}

    @torch.no_grad()
    def refresh(self,force=False):
        assert not self.m.training
        rebuilt=[]
        for i,c in enumerate(all_cells(self.m)):
            a=c.organelle_memory
            stamp=(id(a),a._version,c.band,c.width,c.target_partners,c.hinge_mode,c.hinge_start)
            if force or self.stamps.get(c)!=stamp:
                self.keys[c]=key(c)
                self.stamps[c]=stamp
                rebuilt.append(i)
        return rebuilt

@torch.no_grad()
def generate(m,x,mode,cache):
    times=[]
    t=clock()
    rebuilt=[]
    if mode!="original":
        if cache is None: cache=Live(m)
        rebuilt=cache.refresh()
    prep=clock()-t
    for _ in range(64):
        y=m(x)[0][:,-1] if mode=="original" else cache.logits(x,"cached")
        x=torch.cat((x,y.argmax(-1,keepdim=True)),1)
        times.append(clock()-t)
    return dict(ns=times,prep_ns=prep,rebuilt=rebuilt,ids=x[:,32:].tolist())

@torch.no_grad()
def local(m):
    cells=list(all_cells(m))
    c=cells[0]
    original=c.organelle_memory[0].clone()
    caches=[Live(m),Live(m)]
    for f in caches:f.refresh()
    before=caches[0].keys[c].clone()
    rows=[]
    for i in range(35):
        c.organelle_memory[0,0]=original[0]+(.01 if i%2==0 else 0.)
        for j in (i%2,1-i%2):
            t=clock()
            rebuilt=caches[j].refresh(force=bool(j))
            rows.append([i,j,clock()-t])
            assert rebuilt==([0] if j==0 else list(range(len(cells))))
        for cell in cells:
            assert torch.equal(caches[0].keys[cell],caches[1].keys[cell])
    delta=(before-caches[0].keys[c]).abs().amax(1).tolist()
    c.organelle_memory[0].copy_(original)
    return dict(max_diff_per_row=delta,timing=rows)

def save(path,obj):path.write_text(json.dumps(obj,allow_nan=False),encoding="utf8")

def main(p):
    p.mkdir()
    src=Path("step41_results")
    q=json.loads((src/"protocol.json").read_text())
    kjv=Path("../../step35_kjv.json")
    text="\n".join(v["text"] for b in json.loads(kjv.read_bytes())["books"]
                   for c in b["chapters"] for v in c["verses"])
    ids={c:i+1 for i,c in enumerate(q["chars"])}
    rng=random.Random(4200)
    starts=[rng.randrange(len(text)*9//10-128) for _ in range(24)]
    stream=torch.tensor([[ids.get(c,0) for c in text[j:j+129]] for j in starts]).reshape(12,2,129)
    save(p/"protocol.json",dict(chars=q["chars"],starts=starts,stream=stream.tolist(),
        kjv_sha=sha(kjv),source_sha=sha(Path(__file__)),cpu=platform.processor(),
        python=sys.version,torch=torch.__version__,threads=torch.get_num_threads()))
    for s in q["seeds"]:
        path=src/f"text_{s}.pt"
        ck=torch.load(path,weights_only=True)
        a=SimpleNamespace(**dict(q["config"],seed=s))
        m=build_bio(a,cfg_from_args(a),len(ids)+1,32,"cpu")
        for c in all_cells(m):c.chunk_size=1
        m.load_state_dict(ck["model"])
        o=torch.optim.AdamW(m.parameters(),lr=.001)
        o.load_state_dict(ck["optimizer"])
        x=ck["exam"][0][:,:32].contiguous()
        m.eval()
        stale=[Live(m) for _ in range(3)]
        for f in stale:f.refresh()
        record=dict(base_sha=sha(path),prompt=x.tolist(),loss=[],runs=[])
        for phase in ("before","after"):
            if phase=="after":
                # Restore training buffers touched by original inference diagnostics.
                # Do not reload parameters: invalidation must come from optimizer writes.
                for name,b in m.named_buffers():
                    if name in ck["model"]: b.copy_(ck["model"][name])
                torch.set_rng_state(ck["rng"])
                m.train()
                for b in stream:
                    o.zero_grad(set_to_none=True)
                    y=m(b[:,:128].contiguous())[0]
                    ce=torch.nn.functional.cross_entropy(y.flatten(0,1),b[:,1:].reshape(-1))
                    record["loss"].append(float(ce.detach()))
                    (ce+m.heal_sum()).backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                    o.step()
                torch.save(dict(model=m.state_dict(),optimizer=o.state_dict(),rng=torch.get_rng_state()),p/f"{s}.pt")
                m.eval()
            warm=Live(m)
            warm.refresh()
            with torch.no_grad():
                m(x)
                warm.logits(x,"cached")
            for rep in range(3):
                modes=["original","first","warm"]
                k=(rep+s)%3
                for mode in modes[k:]+modes[:k]:
                    cache=warm if mode=="warm" else stale[rep] if phase=="after" else None
                    r=generate(m,x,mode,cache)
                    record["runs"].append(dict(phase=phase,rep=rep,mode=mode,**r))
            save(p/f"{s}.json",record)
            print(s,phase,flush=True)
        record["local"]=local(m)
        save(p/f"{s}.json",record)

if __name__=="__main__":main(Path(sys.argv[1] if len(sys.argv)>1 else "step42_results"))
