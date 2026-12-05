"""python analyze_step39.py [results_directory]; counts in CSV, percentages in JSON."""
import csv,json,sys,math
from statistics import mean,median,stdev
from pathlib import Path
p=Path(sys.argv[1] if len(sys.argv)>1 else "step39_results")
def read(f): return json.loads((p/f).read_text(encoding="utf8"))
q=read("protocol.json")
test=q["groups"]["unseen"]
stable=[i for i in q["groups"]["stable"] if q["X"][i][2]!=13]
assert len(test)==28 and len(stable)==140
rows=[]
problems=[]
summary={}
for mode in ("mixed","single"):
    differences=[]
    for s in q["seeds"]:
        stages=[read(f"{s}_{mode}_{phase}.json") for phase in ("before","after")]
        for i,(x,a,b) in enumerate(q["X"]):
            def shift(op,updated):
                return 0 if op==13 else 3 if op==7 and updated else op-6
            for t,tag in enumerate(("old","new")):
                mid=(x+shift(a,t))%7
                assert q[tag][i]==(mid+shift(b,t))%7
                problems.append([s,mode,tag,i,int(i in test),x,a,b,mid,q[tag][i],
                                 *stages[t]["predictions"][i]])
        for n,r in zip(q["steps"],stages):
            assert len(r["stream"])==n and len(r["predictions"])==252
            assert all(len(b)==32 and not set(test).intersection(b) for b in r["stream"])
            assert len(r["timing"])==70 and r["params"]==70337
        for name,col in (("direct",0),("relay",2)):
            hits=[]
            row=dict(mode=mode,seed=s,method=name)
            for tag,r in zip(("old","new"),stages):
                ok={i for i,v in enumerate(r["predictions"]) if v[col]==q[tag][i]}
                hits.append(ok)
                row[tag]=len(ok.intersection(test))
                row["stable_"+tag]=len(ok.intersection(stable))
                ns=[v for k,a,v in r["timing"] if k>=5 and a==name]
                assert len(ns)==30 and min(ns)>0
                row["ms_"+tag]=median(ns)/1e6
            row["joint"]=len(hits[0].intersection(hits[1],test))
            row["strict_joint"]="" if name=="direct" else sum(
                all(r["predictions"][i][1]==(q["X"][i][0]+shift(q["X"][i][1],t))%7
                    for t,r in enumerate(stages)) for i in hits[0].intersection(hits[1],test))
            row["stable_lost"]=len((hits[0]-hits[1]).intersection(stable))
            row["stale"]=sum(stages[1]["predictions"][i][col]==q["old"][i] for i in test)
            rows.append(row)
        differences.append(100*(rows[-1]["joint"]-rows[-2]["joint"])/28)
    h=2.776445*stdev(differences)/math.sqrt(5)
    summary[mode]=dict(joint_difference_pp=[mean(differences),mean(differences)-h,mean(differences)+h])
    for name in ("direct","relay"):
        rr=[r for r in rows if r["mode"]==mode and r["method"]==name]
        summary[mode][name]={k:100*mean(r[k] for r in rr)/28 for k in ("old","new","joint","stale")}
        summary[mode][name]["post_batch_ms"]=median(r["ms_new"] for r in rr)
with (p/"by_seed.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
with (p/"predictions.csv").open("w",newline="") as f:
    w=csv.writer(f)
    w.writerow("seed mode stage id held_out start rule1 rule2 mid_truth truth direct relay_mid relay".split())
    w.writerows(problems)
(p/"summary.json").write_text(json.dumps(summary,indent=2))
print(summary)
