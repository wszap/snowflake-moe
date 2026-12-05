"""Run after step35.py 0 1 2 3 4. Timing excludes exams and checkpoint I/O."""
import json, math, hashlib, sys
from pathlib import Path
from statistics import mean, stdev

followup = "--step36" in sys.argv
number = 36 if followup else 35
p = Path(f"step{number}_results")
ds = [json.loads((p/f"seed{s}.json").read_text()) for s in range(5)]
arms = ["fixed" if followup else "plain","budget","pressure"]
activity=[]
max_gap = 0.
for s,d in enumerate(ds):
    assert d["seed"]==s and d["hashes"]==ds[0]["hashes"]
    for arm in (arms if followup else arms[1:]):
        trace=[json.loads(line) for line in (p/f"{s}_{arm}.jsonl").read_text().splitlines()]
        assert [r["step"] for r in trace]==list(range(1,201))
        for r in trace:
            assert r["G"]==3
            gap=abs(sum(a*b for a,b in zip(r["scale"],r["phi0"]))-1)
            assert gap<1e-10
            max_gap=max(max_gap,gap)
        if arm=="pressure": assert max(r["scale_std"] for r in trace)>=.005
        if arm=="fixed":
            assert all(r["scale"][0]==1 and r["group_keys"][0]=="shared" for r in trace)
            activity.append(max(r["scale_std"] for r in trace))
def metrics(d,arm):
    rows=d["arms"][arm]["rows"]
    A,B=d["start"]
    result=dict(forget=rows[-1][2]-A,gain=B-rows[-1][3],seconds=rows[-1][1])
    for prev,r in zip(rows,rows[1:]):
        if r[3]<=d["target"]:
            f=(prev[3]-d["target"])/(prev[3]-r[3])
            result.update(step=r[0],hit_seconds=r[1],hit_forget=r[2]-A,
                          overshoot=d["target"]-r[3],
                          interpolated_forget=prev[2]+f*(r[2]-prev[2])-A)
            break
    return result

raw={a:[metrics(d,a) for d in ds] for a in arms}
averages={a:dict(hits=sum("step" in r for r in rr),
                **{k:mean(r[k] for r in rr if k in r) for k in set().union(*rr)})
          for a,rr in raw.items()}
def paired(k,left="pressure",right="budget"):
    v=[x[k]-y[k] for x,y in zip(raw[left],raw[right]) if k in x and k in y]
    if len(v)!=5: return dict(n=len(v))
    h=2.776445*stdev(v)/math.sqrt(5)
    return [mean(v),mean(v)-h,mean(v)+h]
same=all([r[2:] for r in d["arms"][arms[0]]["rows"]]==
         [r[2:] for r in d["arms"]["budget"]["rows"]] for d in ds)
summary=dict(means=averages,pressure_minus_budget_95CI={k:paired(k) for k in averages["budget"] if k!="hits"},
             identical_control_scores=same,shared_final=[d["arms"]["pressure"]["bio"]["phi"][0] for d in ds])
summary["max_budget_gap"]=max_gap
if followup:
    summary["fixed_max_scale_std"]=activity
    for ref in arms[1:]:
        summary[f"fixed_minus_{ref}_95CI"]={k:paired(k,"fixed",ref) for k in averages[ref] if k!="hits"}
print(summary)
summary["source_sha256"]={str(f):hashlib.sha256(f.read_bytes()).hexdigest()
                          for f in [*Path(".").glob("*.py"),*Path("paperplane_moe").glob("*.py")]}
(p/"summary.json").write_text(json.dumps(dict(summary,by_seed=raw),indent=2))

svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1020 440" style="background:white;font:15px sans-serif">']
def label(x,y,t,color="#20354a"):
    svg.append(f'<text x="{x}" y="{y}" fill="{color}">{t}</text>')
colors=["#4050a0","#079197","#d45127"]
label(50,32,f"Step {number}   ·   五个种子的平均交叉熵变化（nats / 字符）")
first = "固定共享" if followup else "普通续训"
for i,t in enumerate([first,"守恒基线","压力分配"]):
    label(575+135*i,32,"━ "+t,colors[i])
for j,title in enumerate(["旧域 A：退步量（越低越好）","新域 B：进步量（越高越好）"]):
    x=70+500*j
    label(x,78,title)
    lines=[]
    for arm in arms:
        series=zip(*(d["arms"][arm]["rows"] for d in ds))
        lines.append([(rr[0][0],mean((r[2+j]-d["start"][j])*(1-2*j) for r,d in zip(rr,ds))) for rr in series])
    vals=[v for line in lines for _,v in line]
    lo,hi=math.floor(min(vals)*20),math.ceil(max(vals)*20)
    def Y(v): return 345-235*(v*20-lo)/(hi-lo)
    for tick in range(lo,hi+1):
        y=Y(tick/20)
        label(x-48,y+5,f"{tick/20:.2f}")
        svg.append(f'<path d="M{x} {y}h400" stroke="#dde3ea"/>')
    for n in range(0,201,50): label(x+2*n-6,370,n)
    label(x+145,397,"学习 B 的步数")
    for i,line in enumerate(lines):
        pts=" ".join(f"{x+2*n},{Y(v):.2f}" for n,v in line)
        dash="5 5" if i==1 else "none"
        svg.append(f'<polyline points="{pts}" stroke="{colors[i]}" stroke-dasharray="{dash}" stroke-width="2.5" fill="none"/>')
if same: label(50,426,first+"与守恒基线在全部评分点重合。")
(p/"curves.svg").write_text("".join(svg)+"</svg>",encoding="utf8")
