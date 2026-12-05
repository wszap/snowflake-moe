"""Recompute joint success and losses on previously correct unchanged pairs."""
import json, math
from pathlib import Path
from statistics import mean, stdev
p=Path("step38_results")
stats={}
for arm in ("dynamic","uniform"):
    lost=kept=0
    joint=[]
    for seed in range(5):
        d=json.loads((p/f"{seed}_{arm}.json").read_text())
        n=0
        for i,(x,a,b) in enumerate(d["inputs"]):
            ok=[]
            for phase,tag in (("before","old"),("after","new")):
                def shift(t):
                    return 0 if t==13 else 3 if t==7 and tag=="new" else t-6
                mid=(x+shift(a))%7
                assert (mid+shift(b))%7==d[tag][i]
                ok.append(d[phase][i]==d[tag][i])
            if i in d["test"] and all(ok): n+=1
            if b!=13 and 7 not in (a,b) and ok[0]:
                kept+=ok[1]
                lost+=not ok[1]
        assert n==d["summary"]["joint"]
        joint.append(n)
    stats[arm]=dict(joint=joint,kept=kept,lost=lost)
v=[100*(x-y)/28 for x,y in zip(stats["dynamic"]["joint"],stats["uniform"]["joint"])]
h=2.776445*stdev(v)/math.sqrt(5)
stats["joint_difference_pp_95ci"]=[mean(v),mean(v)-h,mean(v)+h]
print(stats)
(p/"paired.json").write_text(json.dumps(stats,indent=2))
