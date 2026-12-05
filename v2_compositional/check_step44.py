"""Verify the optimized parameter model and factored output sum independently."""
from step44 import *
p=Path(sys.argv[1] if len(sys.argv)>1 else "step44_results")
q=json.loads((p/"protocol.json").read_text())
errors=[]
with torch.no_grad():
    for s in range(20,25):
        x=torch.load(p/f"data{s}.pt",weights_only=True)["test"][:4,:32].contiguous()
        for arm in arms[:2]:
            a=SimpleNamespace(**dict(q["cfg"],seed=s))
            m=build_bio(a,cfg_from_args(a),len(q["chars"])+1,16,"cpu")
            f=Stack(m,arm)
            m.load_state_dict(torch.load(p/f"{s}_{arm}_300.pt",weights_only=True)["model"])
            m.eval()
            actual=f.full(x)
            def explicit(c,z,mode):
                w=(z@key(c).T/math.sqrt(c.d)*c.temp).softmax(-1)
                total=torch.zeros_like(z)
                for i in range(c.n):
                    h=F.silu(z@c.W1_base+(z@c.W1_U[i])@c.W1_V)
                    total+=w[:,i,None]*(h@c.W2_base+(h@c.W2_U[i])@c.W2_V)
                return c.head(total+c.gate_comp*c._compose_delta(z[:,None],w,total[:,None])[:,0]),w
            if arm=="output":f.cell=explicit
            ref=m(x)[0] if arm=="parameter" else f.full(x)
            torch.testing.assert_close(actual,ref,atol=1e-4,rtol=1e-4)
            errors.append([s,arm,float((actual-ref).abs().max())])
save(p/"verification.json",errors)
print(errors)
