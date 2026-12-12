"""Memory and single-image latency of the image encoder: CLIP fp32, TinyCLIP 50% fp32, CLIP fp16,
CLIP weight-only int8 (int8 storage, dequantised per module on the fly: no int8 kernels)."""
import json, sys, time, statistics
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import eval_models as E

DEV = E.DEV
MiB = 2 ** 20


def int8_store(model):
    """Replace every >=2-D parameter by int8 + fp16 scale; dequantise right before its module runs.
    nn.MultiheadAttention reads out_proj.weight directly, so its hook also covers out_proj."""
    names = {id(p): n for n, p in model.named_parameters()}
    done = set()
    for mod in model.modules():
        owners = [mod]
        if isinstance(mod, torch.nn.MultiheadAttention):
            owners.append(mod.out_proj)
        store = []
        for o in owners:
            for k, p in list(o._parameters.items()):
                if p is None or p.ndim < 2 or id(p) in done:
                    continue
                done.add(id(p))
                axis = E._axis(names[id(p)])
                dims = [d for d in range(p.ndim) if d != axis]
                scale = p.detach().abs().float().amax(dim=dims, keepdim=True).clamp_min(1e-8) / 127
                q = (p.detach().float() / scale).round().clamp(-127, 127).to(torch.int8)
                store.append((p, q, scale.half()))
                p.data = torch.empty(0, device=p.device, dtype=p.dtype)
        if not store:
            continue

        def pre(m, _, store=store):
            for p, q, sc in store:
                p.data = q.half() * sc

        def post(m, _, __, store=store):
            for p, q, sc in store:
                p.data = torch.empty(0, device=DEV, dtype=torch.float16)

        mod.register_forward_pre_hook(pre)
        mod.register_forward_hook(post)


def measure(model, dtype, reps=200, warm=30):
    x = torch.randn(1, 3, 224, 224, device=DEV, dtype=dtype)
    runs = []
    with torch.no_grad():
        for _ in range(warm):
            model.encode_image(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            ts = []
            for _ in range(reps):
                torch.cuda.synchronize()
                t = time.perf_counter()
                model.encode_image(x)
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t) * 1000)
            runs.append(statistics.median(ts))
    return statistics.median(runs), runs, torch.cuda.max_memory_allocated()


def fresh(spec):
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    model, _ = E.build(spec)
    return model, base


out = {"gpu": torch.cuda.get_device_name(0), "setup": "image encoder, batch 1, median of 3x200 runs, no autocast"}
rows = [("CLIP (origin, fp32)", "teacher", "fp32"), ("TinyCLIP 50% (fp32)", "random:TinyCLIP-ViT-40M-32-Text-19M", "fp32"),
        ("CLIP fp16", "teacher", "fp16"), ("CLIP int8 weights", "teacher", "int8"),
        ("TinyCLIP 50% fp16", "random:TinyCLIP-ViT-40M-32-Text-19M", "fp16")]
for name, spec, prec in rows:
    model, _ = E.build(spec)
    model = model.cpu()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    dtype = torch.float32
    if prec in ("fp16", "int8"):
        model = model.half(); dtype = torch.float16
    model = model.to(DEV).eval()
    if prec == "int8":
        int8_store(model)
        torch.cuda.empty_cache()
    resident = torch.cuda.memory_allocated() - base
    ms, runs, peak = measure(model, dtype)
    out[name] = {"resident_MiB": round(resident / MiB, 1), "peak_MiB": round((peak - base) / MiB, 1),
                 "latency_ms": round(ms, 2), "runs_ms": [round(r, 2) for r in runs]}
    print(name, out[name], flush=True)
    del model
    torch.cuda.empty_cache()
Path(__file__).resolve().parent.parent.joinpath("out/latency.json").write_text(json.dumps(out, indent=1))
