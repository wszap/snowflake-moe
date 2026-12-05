"""Paired follow-up: run here with python step36.py after step35."""
import json, time
from pathlib import Path
from types import SimpleNamespace
import torch
import step35 as base

out = Path("step36_results")
out.mkdir(exist_ok=True)
for s in range(5):
    d=json.loads((base.out/f"seed{s}.json").read_text())
    assert base.hashes==d["hashes"] and base.alphabet==d["alphabet"]
    a=SimpleNamespace(**d["config"],bio_update="on")
    stream=list(base.batches(1,1000+s,200))
    arms=["budget","pressure","fixed"]
    for arm in arms[s%3:]+arms[:s%3]:
        torch.manual_seed(s)
        m=base.build_bio(a,base.cfg_from_args(a),len(base.ids)+1,32,"cpu")
        cells=base.all_cells(m)
        for c in cells: c.chunk_size=1
        o=torch.optim.AdamW(m.parameters(),lr=base.lr,betas=(.9,.95))
        ms,os=torch.load(base.out/f"A{s}.pt",weights_only=True)
        m.load_state_dict(ms)
        o.load_state_dict(os)
        assert base.score(m)==d["start"]
        a.bio_c_weight=float(arm!="budget")
        u=base.BioUpdate.from_args(a,o,m,cells,base.lr,trace_path=str(out/f"{s}_{arm}.jsonl"))
        u.fixed_shared_budget=(arm=="fixed")
        torch.manual_seed(2000+s)
        elapsed=0.
        rows=[[0,0.,*d["start"]]]
        for i,b in enumerate(stream,1):
            t=time.perf_counter()
            base.update(m,o,b,u,i)
            elapsed+=time.perf_counter()-t
            if i<=10 or i%10==0: rows.append([i,elapsed,*base.score(m)])
        u.close()
        if arm!="fixed":
            assert [r[2:] for r in rows]==[r[2:] for r in d["arms"][arm]["rows"]]
        d["arms"][arm]=dict(rows=rows,bio=u.summary())
        print(s,arm,rows[-1],flush=True)
    del d["arms"]["plain"]
    (out/f"seed{s}.json").write_text(json.dumps(d,allow_nan=False))
