"""parallel_wall_attn forward is wrong when key channels decay strongly.

Compares fla's parallel_wall_attn with fla's own naive_wall_attn (float64) on a GPU.
Run: python wall_forward_repro.py   (needs torch, triton, flash-linear-attention)
"""
import torch
from triton.runtime.autotuner import Autotuner

import fla
import fla.ops.wall_attn.parallel as wall_parallel
from fla.ops.wall_attn import parallel_wall_attn
from fla.ops.wall_attn.naive import naive_wall_attn

print("torch", torch.__version__, "| GPU", torch.cuda.get_device_name(), "| fla", getattr(fla, "__version__", "?"))
FWD = "parallel_wall_attn_fwd_kernel"


def tuner():
    for obj in vars(wall_parallel).values():
        for _ in range(8):
            if isinstance(obj, Autotuner):
                if obj.base_fn.__name__ == FWD:
                    return obj
                break
            obj = getattr(obj, "fn", None)
    raise RuntimeError("forward autotuner not found")


T_ = tuner()
ALL_CONFIGS = list(T_.configs)


def pin(BT, BS):
    """Run the forward kernel with one (BT, BS) config, or autotune if BT is None."""
    T_.configs = ALL_CONFIGS if BT is None else [
        c for c in ALL_CONFIGS if c.kwargs["BT"] == BT and c.kwargs["BS"] == BS][:1]
    T_.cache.clear()


def run(dtype, g, seed=0):
    B, T, H, K, V = g.shape[0], g.shape[1], g.shape[2], g.shape[3], 64
    gen = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(B, T, H, K, device="cuda", generator=gen)
    k = torch.randn(B, T, H, K, device="cuda", generator=gen)
    v = torch.randn(B, T, H, V, device="cuda", generator=gen)
    o = parallel_wall_attn(q.to(dtype), k.to(dtype), v.to(dtype), g, scale=K ** -0.5)
    o = o[0] if isinstance(o, tuple) else o
    ref = naive_wall_attn(q.double(), k.double(), v.double(), g.double(), scale=K ** -0.5)
    ref = ref[0] if isinstance(ref, tuple) else ref
    return (o.double() - ref).abs().max().item(), ref.abs().max().item()


B, T, H, K = 2, 512, 4, 64
failures = 0
print(f"\nshape B={B} T={T} H={H} K=V=64; error = max |kernel - float64 reference|")
for BT, BS in [(64, 32), (64, 64), (None, None)]:
    pin(BT, BS)
    label = "autotuned" if BT is None else f"BT={BT} BS={BS}"
    for dtype in (torch.float32, torch.bfloat16):
        tol = 1e-3 if dtype == torch.float32 else 3e-2
        cases = [(f"all channels g={x}", torch.full((B, T, H, K), x, device="cuda")) for x in (-0.5, -1.0, -1.5, -2.0, -4.0)]
        g = torch.full((B, T, H, K), -0.01, device="cuda")
        g[..., :4] = -3.0
        cases.append(("4 of 64 channels g=-3, rest -0.01", g))
        g = torch.nn.functional.logsigmoid(torch.randn(B, T, H, K, device="cuda") * 2 - 1)
        cases.append(("g = logsigmoid(2*randn - 1)", g))
        for name, g in cases:
            err, scale = run(dtype, g)
            bad = err > tol * max(1.0, scale)
            failures += bad
            print(f"{label:10} {str(dtype)[6:]:8} {name:36} err {err:9.3g}  max|ref| {scale:6.3g}  {'WRONG' if bad else 'ok'}")
print(f"\n{failures} wrong cases")
