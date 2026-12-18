"""Forward (and fwd+bwd) latency of parallel_wall_attn; the fla version comes from PYTHONPATH."""
import json, sys
import torch, torch.nn.functional as F
from triton.testing import do_bench
from fla.ops.wall_attn import parallel_wall_attn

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
}
res = []
def bench(name, fn):
    fn(); torch.cuda.synchronize()
    ms = do_bench(fn, warmup=25, rep=200)
    res.append((name, ms * 1000)); print(f"{name:60s} {ms*1000:10.1f} us", flush=True)
for gname, g in gates.items():
    bench(f"dense fwd, {gname}", lambda: parallel_wall_attn(q, k, v, g, scale=K ** -0.5))
# varlen: the same tokens packed as 8 sequences of 4096 in one row
cu = torch.arange(0, B * T + 1, T, device="cuda", dtype=torch.long)
qf, kf, vf = (x.reshape(1, B * T, H, -1) for x in (q, k, v))
for gname in ("mild", "strong g=-4"):
    gf = gates[gname].reshape(1, B * T, H, K)
    bench(f"varlen fwd, {gname}", lambda: parallel_wall_attn(qf, kf, vf, gf, scale=K ** -0.5, cu_seqlens=cu))
qg, kg, vg = (x.clone().requires_grad_() for x in (q, k, v)); gg = gates["mild"].clone().requires_grad_()
do = torch.randn_like(v)
def fb():
    o = parallel_wall_attn(qg, kg, vg, gg, scale=K ** -0.5); o = o[0] if isinstance(o, tuple) else o
    o.backward(do)
bench("dense fwd+bwd, mild", fb)
json.dump(res, open(sys.argv[1], "w"))
