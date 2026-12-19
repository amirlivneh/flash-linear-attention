"""Forward latency of parallel_wall_attn for several gate regimes; fla comes from PYTHONPATH.
Usage: bench2.py OUT.json [warm]"""
import json, statistics, sys
import torch, torch.nn.functional as F
from triton.testing import do_bench
from fla.ops.wall_attn import parallel_wall_attn
warm = len(sys.argv) > 2
torch.manual_seed(0)
B, T, H, K, V = 8, 4096, 16, 128, 128
dt = torch.bfloat16
q = torch.randn(B, T, H, K, device="cuda", dtype=dt)
k = torch.randn(B, T, H, K, device="cuda", dtype=dt)
v = torch.randn(B, T, H, V, device="cuda", dtype=dt)
gates = {
    "mild": -torch.randn(B, T, H, K, device="cuda").abs() * 0.05,
    "logsigmoid(2*randn-1)": F.logsigmoid(torch.randn(B, T, H, K, device="cuda") * 2 - 1),
    "strong g=-4": torch.full((B, T, H, K), -4.0, device="cuda"),
    "extreme g=-8": torch.full((B, T, H, K), -8.0, device="cuda"),
}
cu = torch.arange(0, B * T + 1, T, device="cuda", dtype=torch.long)
qf, kf, vf = (x.reshape(1, B * T, H, -1) for x in (q, k, v))
work = [(f"dense fwd, {n}", (lambda g=g: parallel_wall_attn(q, k, v, g, scale=K ** -0.5))) for n, g in gates.items()]
for n in ("mild", "strong g=-4"):
    gf = gates[n].reshape(1, B * T, H, K)
    work.append((f"varlen fwd, {n}", (lambda gf=gf: parallel_wall_attn(qf, kf, vf, gf, scale=K ** -0.5, cu_seqlens=cu))))
res = []
for name, fn in work:
    fn(); torch.cuda.synchronize()
    if warm: continue
    ts = [do_bench(fn, warmup=25, rep=300) * 1000 for _ in range(5)]
    res.append((name, statistics.median(ts), min(ts), max(ts)))
    print(f"{name:40s} median {res[-1][1]:9.1f} us  (min {min(ts):.1f}, max {max(ts):.1f})", flush=True)
json.dump(res, open(sys.argv[1], "w"))
