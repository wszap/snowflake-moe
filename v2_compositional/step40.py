"""Inference-only specialization for immutable Step39 checkpoints.
Run from v2_compositional: python step40.py [new_output_folder].
"""
import hashlib, json, math, platform, random, sys, time
from pathlib import Path
from statistics import median
import torch
from step37 import init,X,idx

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

class Frozen:
    """Own a fresh model per checkpoint. Never reuse after weight updates."""
    def __init__(self,path):
        self.m,_=init(int(path.name.split("_")[0]),False)
        m=self.m
        m.load_state_dict(torch.load(path,weights_only=True)["model"])
        m.eval().requires_grad_(False)
        assert len(m.layers)==1 and m.cell_logits is m.flippers is m.pair_P is None
        self.parts=[]
        t=time.perf_counter_ns()
        for c in m.layers[0]:
            assert c.chunk_size==1 and not c.uniform_param_mix
            assert getattr(c,"soft_groups",None) is None and getattr(c,"wiring_mode","soft")!="argmax"
            key=c.organelle_memory+c.connect()[0].T@c.organelle_memory
            packed=torch.cat((c.W1_U.flatten(1),c.W2_U.flatten(1)),1)
            self.parts.append((c,key,packed))
        self.pack_ns=time.perf_counter_ns()-t

    def logits(self,tokens,mode):
        m=self.m
        if mode=="original": return m(tokens)[0][:,-1,:7]
        x=m.in_proj(m.embed(tokens)+m.pos(torch.arange(tokens.size(1))))
        x=(x+m.scaffolds[0](x))[:,-1:,:].contiguous()
        ys=[]
        for c,key,packed in self.parts:
            if mode=="last":
                y,info=c(x[:,0])
                w=info["wiring"]
            else:
                w=torch.softmax(x[:,0]@key.T/math.sqrt(c.d)*c.temp,-1)
                if c.min_eff_organs>0: w=c.enforce_min_effective(w,c.min_eff_organs)
                u,v=(w@packed).reshape(-1,c.d+c.h,c.rank).split([c.d,c.h],1)
                h=torch.nn.functional.silu(x@c.W1_base+torch.bmm(x,u)@c.W1_V)
                z=h@c.W2_base+torch.bmm(h,v)@c.W2_V
                y=c.head((z+c.gate_comp*c._compose_delta(x,w,z))[:,0])
            ys.append(y[:,None])
        delta=sum(ys)/len(ys)+m.shared[0](x)
        x,_=m.safety(m.final_norm(m.norms[0](x+delta)),wiring=w)
        return m.head(x)[:,0,:7]

    def build(self):
        # Only state/rule IDs go into the table. No oracle labels or pair answers.
        i=torch.arange(42)
        tokens=torch.stack([i//6,i%6+7,torch.full_like(i,13)],1)
        return self.logits(tokens,"packed").argmax(-1).reshape(7,6)

    def solve(self,x,mode):
        start,a,b=x.unbind(1)
        if mode in ("fresh","reuse"):
            table=self.build() if mode=="fresh" else self.table
            mid=table[start,a-7]
            return mid,table[mid,b-7]
        pad=torch.full_like(start,13)
        mid=self.logits(torch.stack([start,a,pad],1),mode).argmax(-1)
        end=self.logits(torch.stack([mid,b,pad],1),mode).argmax(-1)
        return mid,end

@torch.no_grad()
def main(out):
    out.mkdir()
    root=Path("step39_results")
    modes=["original","last","packed","fresh","reuse"]
    pairs=torch.where(X[:,2]!=13)[0]
    batch=X[idx["unseen"]]
    rng=random.Random(40)
    summary={}
    for path in sorted(root.glob("*.pt")):
        f=Frozen(path)
        f.table=f.build()
        ref=torch.tensor(json.loads(path.with_suffix(".json").read_text())["predictions"])
        record=dict(weights_sha256=sha(path),pack_ns=f.pack_ns,table=f.table.tolist(),
                    pair_ids=pairs.tolist(),predictions={},timing=[],max_logit_error={})
        oracle=f.logits(X,"original")
        for mode in ("last","packed"):
            val=f.logits(X,mode)
            record["max_logit_error"][mode]=float((oracle-val).abs().max())
            torch.testing.assert_close(val,oracle,atol=1e-4,rtol=1e-4)
        single=X[:,2]==13
        assert torch.equal(f.table[X[single,0],X[single,1]-7],ref[single,1])
        for mode in modes:
            pred=torch.stack(f.solve(X[pairs],mode),1)
            assert torch.equal(pred,ref[pairs,1:])
            record["predictions"][mode]=pred.tolist()
        for i in range(35):
            for mode in rng.sample(modes,len(modes)):
                t=time.perf_counter_ns()
                pred=f.solve(batch,mode)
                ns=time.perf_counter_ns()-t
                record["timing"].append([i,mode,ns])
                assert torch.equal(torch.stack(pred,1),ref[idx["unseen"],1:])
        (out/(path.stem+".json")).write_text(json.dumps(record))
        summary[path.stem]={k:median(ns for i,m,ns in record["timing"] if m==k and i>=5)/1e6 for k in modes}
        print(path.stem,summary[path.stem],flush=True)
    assert len(summary)==20
    primary={k:median(v[k] for n,v in summary.items() if "mixed_after" in n) for k in modes}
    print("primary",primary)
    (out/"summary.json").write_text(json.dumps(dict(ms=summary,mixed_after_ms=primary,
        threads=torch.get_num_threads(),torch=torch.__version__,cpu=platform.processor(),
        python=sys.version,source_sha256=sha(Path(__file__))),indent=2))

if __name__=="__main__":
    main(Path(sys.argv[1] if len(sys.argv)>1 else "step40_results"))
