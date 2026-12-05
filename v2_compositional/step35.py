"""CPU sequential-domain probe. Run here: python step35.py 99, then 0 1 2 3 4.
B: scrollmapper/bible_databases, formats/json/KJV.json (verse text only).
Primary endpoint: A loss change at first observed B improvement >= 0.20 nats.
"""
from types import SimpleNamespace
from pathlib import Path
import hashlib, json, sys, time, random
import torch
from train_bio import build_bio, cfg_from_args, all_cells, BioUpdate

out = Path("step35_results")
out.mkdir(exist_ok=True)
torch.set_num_threads(2)
paths = [Path("data_25mb.txt"), Path("../../step35_kjv.json")]
texts = [paths[0].read_text(encoding="utf8"),
         "\n".join(v["text"] for b in json.loads(paths[1].read_bytes())["books"]
                   for c in b["chapters"] for v in c["verses"])]
cuts = [len(t)*9//10 for t in texts]
alphabet = sorted(set().union(*(set(t[:k]) for t,k in zip(texts,cuts))))
ids = {ch:i+1 for i,ch in enumerate(alphabet)}
hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]

def batches(domain, seed, steps, test=False):
    rng = random.Random(seed)
    t,k = texts[domain],cuts[domain]
    lo, hi = (k,len(t)) if test else (0,k)
    for _ in range(steps):
        rows = []
        for j in range(8):
            i = rng.randrange(lo,hi-32)
            rows.append([ids.get(ch,0) for ch in t[i:i+33]])
        yield torch.tensor(rows)

exam = [list(batches(i,3510+i,8,True)) for i in range(2)]

def loss(m,b):
    logits,_ = m(b[:,:-1].contiguous())
    return torch.nn.functional.cross_entropy(logits.flatten(0,1),b[:,1:].reshape(-1))

@torch.no_grad()
def score(m):
    m.eval()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3520)
        result = [sum(float(loss(m,b)) for b in e)/len(e) for e in exam]
    m.train()
    return result

lr = .001
def update(m,o,b,u=None,step=0):
    o.zero_grad(set_to_none=True)
    l = loss(m,b)
    heal = m.heal_sum()
    if heal is not None: l = l+heal
    l.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    if u:
        u.observe(float(l.detach()))
        u.write_trace(step,u.step(lr))
    o.step()

def run(s):
    a = SimpleNamespace(seed=s,cell_type="residual",d=48,L=1,h=24,n_cells=2,
        seq_len=32,rank=4,temp=5.,n_head=4,scaffold_top_k=8,select_mode="soft",
        variant="shared",shared_mult=4,clone_temp=2.,compose_k=4,h_cell=3,
        compose_mode="fixed",bio_on=False,temp_module_ttl=0,bio_gain=0.)
    def init():
        torch.manual_seed(s)
        m=build_bio(a,cfg_from_args(a),len(ids)+1,32,"cpu")
        for cell in all_cells(m):
            cell.chunk_size=1
            assert cell._chunk_view(torch.zeros(256,a.d)).shape[1]==1
        return m,torch.optim.AdamW(m.parameters(),lr=lr,betas=(.9,.95))
    m,o=init()
    for b in batches(0,s,400): update(m,o,b)
    ck=out/f"A{s}.pt"
    torch.save((m.state_dict(),o.state_dict()),ck)
    start=score(m)
    report=dict(seed=s,config=vars(a).copy(),hashes=hashes,alphabet=alphabet,
                params=sum(p.numel() for p in m.parameters()),start=start,
                target=start[1]-.20,arms={})
    arms=["plain","budget","pressure"]
    stream=list(batches(1,1000+s,200))
    for arm in arms[s%3:]+arms[:s%3]:
        m,o=init()
        ms,os=torch.load(ck,weights_only=True)
        m.load_state_dict(ms)
        o.load_state_dict(os)
        assert score(m)==start, "checkpoint score mismatch"
        a.bio_update="off" if arm=="plain" else "on"
        a.bio_c_weight=float(arm=="pressure")
        u=BioUpdate.from_args(a,o,m,all_cells(m),lr,trace_path=str(out/f"{s}_{arm}.jsonl"))
        assert all(int(v['step'])==400 for v in o.state.values()) and o.state
        torch.manual_seed(2000+s)
        rows=[[0,0.,*start]]
        elapsed=0.
        for i,b in enumerate(stream,1):
            t=time.perf_counter()
            update(m,o,b,u,i)
            elapsed+=time.perf_counter()-t
            if i%10==0 or i<=10:
                rows.append([i,elapsed,*score(m)])
        if u:
            u.close()
            if arm=="pressure": u.require_active()
        report["arms"][arm]=dict(rows=rows,bio=u.summary() if u else None)
        print(s,arm,start,rows[-1],flush=True)
    (out/f"seed{s}.json").write_text(json.dumps(report,allow_nan=False),encoding="utf8")

if __name__ == "__main__":
    for seed in sys.argv[1:]: run(int(seed))
