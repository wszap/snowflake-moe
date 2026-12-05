"""Two-stage attention cache for fixed Step42 residual/shared CPU models."""
from step42 import Live,torch,Path,json,sys,clock,sha,save,SimpleNamespace,build_bio,cfg_from_args,all_cells,platform
import math,random
import torch.nn.functional as F

MODES=["original","full_fast","kv_base","kv_fast"]

def attention(sc,x,buf,pos,capacity):
    B,T,d=x.shape
    assert sc.select_mode=="soft" and (not pos or T==1)
    def append(name,v):
        if not pos:
            buf[name]=v.new_empty((*v.shape[:-2],capacity,v.size(-1)))
        buf[name][...,pos:pos+T,:]=v
        return buf[name][...,:pos+T,:]
    q,k,v=sc.qkv(sc.norm1(x)).view(B,T,3,sc.n_head,sc.head_dim).permute(2,0,3,1,4)
    # For a single new query every stored position is visible.
    z=F.scaled_dot_product_attention(q,append("k",k),append("v",v),is_causal=not pos)
    h=sc.norm2(x+sc.proj(z.transpose(1,2).reshape(B,T,d)))
    q,k,v=sc.gate_q(h),append("g",sc.gate_k(h)),append("h",h)
    if getattr(sc,"soft_sdpa",False):
        z=F.scaled_dot_product_attention(q[:,None],k[:,None],v[:,None],is_causal=not pos)[:,0]
    else:
        scores=q@k.transpose(1,2)/math.sqrt(d)
        if not pos:scores.masked_fill_(torch.ones(T,T,dtype=torch.bool).triu(1),-torch.inf)
        z=scores.softmax(-1)@v
    return sc.gate_out(z)

def incremental(f,tokens,buffers,pos,capacity,fast):
    m=f.m
    x=m.in_proj(m.embed(tokens)+m.pos(torch.arange(pos,pos+tokens.size(1))))
    for i,layer in enumerate(m.layers):
        x=x+attention(m.scaffolds[i],x,buffers[i],pos,capacity)
        if i==len(m.layers)-1:x=x[:,-1:].contiguous()
        parts=[]
        for c in layer:
            y,w=f.cell(c,x.reshape(-1,m.d),"cached" if fast else "last")
            parts.append(y.reshape_as(x))
        delta=sum(parts)/len(parts)+m.shared[i](x)
        x=m.norms[i](x+delta)
    x,_=m.safety(m.final_norm(x),wiring=w)
    return m.head(x)[:,-1]

@torch.no_grad()
def generate(m,x,mode,n=24):
    ns=[]; scores=[]
    length=x.size(1)
    t=clock()
    f=Live(m)
    if mode.endswith("fast"):f.refresh()
    buffers=[{} for _ in m.layers]
    for j in range(n):
        if mode.startswith("kv"):
            y=incremental(f,x if not j else x[:,-1:],buffers,
                          0 if not j else x.size(1)-1,length+n,mode=="kv_fast")
        elif mode=="original":y=m(x)[0][:,-1]
        else:y=f.logits(x,"cached")
        x=torch.cat((x,y.argmax(-1,keepdim=True)),1)
        ns.append(clock()-t)
        scores.append(y)
    return ns,x[:,length:].tolist(),torch.stack(scores)

def main(p):
    p.mkdir()
    q=json.loads(Path("step41_results/protocol.json").read_text())
    ids={c:i+1 for i,c in enumerate(q["chars"])}
    kjv=Path("../../step35_kjv.json")
    text="\n".join(v["text"] for b in json.loads(kjv.read_bytes())["books"]
                   for c in b["chapters"] for v in c["verses"])
    rng=random.Random(4300)
    stories=torch.load("step41_results/text_10.pt",weights_only=True)["exam"]
    prompts={}
    for i,n in enumerate((8,32,96)):
        starts=[rng.randrange(len(text)*9//10,len(text)-n) for _ in range(2)]
        rows=stories[i+1][:,:n].tolist()+[[ids.get(c,0) for c in text[j:j+n]] for j in starts]
        prompts[n]=dict(ids=rows,kjv_starts=starts,story_exam=i+1)
    save(p/"protocol.json",dict(prompts=prompts,chars=q["chars"],modes=MODES,
        cpu=platform.processor(),python=sys.version,torch=torch.__version__,
        threads=torch.get_num_threads(),source=sha(Path(__file__)),kjv=sha(kjv)))
    for s in q["seeds"]:
        a=SimpleNamespace(**dict(q["config"],seed=s))
        m=build_bio(a,cfg_from_args(a),len(ids)+1,32,"cpu")
        for c in all_cells(m):c.chunk_size=1
        path=Path(f"step42_results/{s}.pt")
        m.load_state_dict(torch.load(path,weights_only=True)["model"])
        m.eval()
        for n in rng.sample(list(prompts),3):
            x=torch.tensor(prompts[n]["ids"])
            rows=[]; logits={}
            order=rng.sample(MODES,4)
            for k in order:generate(m,x,k,2)
            for r in range(4):
                for k in order[r:]+order[:r]:
                    ns,pred,y=generate(m,x,k)
                    rows.append(dict(mode=k,rep=r,ns=ns,ids=pred))
                    if r==0:logits[k]=y
            save(p/f"{s}_{n}.json",dict(weights=sha(path),runs=rows))
            torch.save(logits,p/f"{s}_{n}.pt")
            print(s,n,flush=True)

if __name__=="__main__":main(Path(sys.argv[1] if len(sys.argv)>1 else "step43_results"))
