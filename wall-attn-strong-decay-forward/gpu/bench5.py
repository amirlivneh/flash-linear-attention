"""Autotuned forward latency and correctness of parallel_wall_attn; fla comes from PYTHONPATH."""
import json, statistics, sys
import torch, torch.nn.functional as F
from triton.runtime.autotuner import Autotuner
from triton.testing import do_bench
import fla.ops.wall_attn.parallel as wp
from fla.ops.wall_attn import parallel_wall_attn
from fla.ops.wall_attn.naive import naive_wall_attn

def tuner():
    for obj in vars(wp).values():
        for _ in range(8):
            if isinstance(obj, Autotuner):
                if obj.base_fn.__name__ == "parallel_wall_attn_fwd_kernel": return obj
                break
            obj = getattr(obj, "fn", None)
T_ = tuner()


res = {"bench": [], "check": []}
# correctness, small shape, against float64 reference
torch.manual_seed(1)
B, T, H, K, V = 2, 384, 2, 64, 64
for dt in (torch.float32, torch.bfloat16):
    for gname, g in [("mild", -torch.rand(B, T, H, K, device="cuda") * 0.05), ("g=-1.5", torch.full((B, T, H, K), -1.5, device="cuda")),
                     ("g=-4", torch.full((B, T, H, K), -4.0, device="cuda")), ("g=-8", torch.full((B, T, H, K), -8.0, device="cuda")),
                     ("logsigmoid(2randn-1)", F.logsigmoid(torch.randn(B, T, H, K, device="cuda") * 2 - 1))]:
        q, k, v = (torch.randn(B, T, H, d, device="cuda") for d in (K, K, V))
        o = parallel_wall_attn(q.to(dt), k.to(dt), v.to(dt), g, scale=K ** -0.5)
        o = o[0] if isinstance(o, tuple) else o
        ref = naive_wall_attn(q.double(), k.double(), v.double(), g.double(), scale=K ** -0.5)
        ref = ref[0] if isinstance(ref, tuple) else ref
        err = (o.double() - ref).abs().max().item()
        tol = 1e-3 if dt == torch.float32 else 3e-2
        ok = err <= tol * max(1, ref.abs().max().item())
        res["check"].append((str(dt), gname, err, ok)); print(f"check {str(dt):15s} {gname:22s} err {err:.3g} {'ok' if ok else 'WRONG'}", flush=True)
# varlen with uneven lengths (sequences that start mid-block)
cu_c = torch.tensor([0, 100, 333, 768], device="cuda", dtype=torch.long)
for dt in (torch.float32, torch.bfloat16):
    for gname, gv in [("mild", -0.02), ("g=-4", -4.0), ("g=-8", -8.0)]:
        q, k, v = (torch.randn(1, 768, H, d, device="cuda") for d in (K, K, V))
        g = torch.full((1, 768, H, K), gv, device="cuda")
        o = parallel_wall_attn(q.to(dt), k.to(dt), v.to(dt), g, scale=K ** -0.5, cu_seqlens=cu_c)
        o = o[0] if isinstance(o, tuple) else o
        err, mx = 0.0, 1.0
        for a, b in zip(cu_c[:-1].tolist(), cu_c[1:].tolist()):
            ref = naive_wall_attn(q[:, a:b].double(), k[:, a:b].double(), v[:, a:b].double(), g[:, a:b].double(), scale=K ** -0.5)
            ref = ref[0] if isinstance(ref, tuple) else ref
            err = max(err, (o[:, a:b].double() - ref).abs().max().item()); mx = max(mx, ref.abs().max().item())
        tol = 1e-3 if dt == torch.float32 else 3e-2
        ok = err <= tol * mx
        res["check"].append((str(dt), "varlen " + gname, err, ok)); print(f"check {str(dt):15s} varlen {gname:15s} err {err:.3g} {'ok' if ok else 'WRONG'}", flush=True)
# speed
torch.manual_seed(0)
B, T, H, K, V = 8, 4096, 16, 128, 128
dt = torch.bfloat16
q, k, v = (torch.randn(B, T, H, d, device="cuda", dtype=dt) for d in (K, K, V))
gates = {"mild": -torch.randn(B, T, H, K, device="cuda").abs() * 0.05,
         "logsigmoid(2*randn-1)": F.logsigmoid(torch.randn(B, T, H, K, device="cuda") * 2 - 1),
         "strong g=-4": torch.full((B, T, H, K), -4.0, device="cuda"),
         "extreme g=-8": torch.full((B, T, H, K), -8.0, device="cuda")}
cu = torch.arange(0, B * T + 1, T, device="cuda", dtype=torch.long)
qf, kf, vf = (x.reshape(1, B * T, H, -1) for x in (q, k, v))
work = [(f"dense fwd autotuned, {n}", (lambda g=g: parallel_wall_attn(q, k, v, g, scale=K ** -0.5))) for n, g in gates.items()]
for n in ("mild", "strong g=-4"):
    gm = gates[n].reshape(1, B * T, H, K)
    work.append((f"varlen fwd BT128/BS64, {n}", (lambda gm=gm: parallel_wall_attn(qf, kf, vf, gm, scale=K ** -0.5, cu_seqlens=cu))))
for name, fn in work:
    fn(); torch.cuda.synchronize()
    ts = [do_bench(fn, warmup=25, rep=300) * 1000 for _ in range(5)]
    res["bench"].append((name, statistics.median(ts), min(ts), max(ts)))
    if "dense" in name: print("  best config", T_.best_config, flush=True)
    print(f"bench {name:40s} median {statistics.median(ts):9.1f} us (min {min(ts):.1f}, max {max(ts):.1f})", flush=True)
json.dump(res, open(sys.argv[1], "w"))
