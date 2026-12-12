"""Which cut of the image tower breaks the untrained student, and what repairs it?

Cuts the teacher's image tower along one dimension at a time (residual width, heads, MLP
neurons) or all three as in the TinyCLIP configs, keeping the first k units of a source whose
units are either in their original order or ranked by importance_inherit.py (act, taylor, flap),
with and without bias compensation. For each cut it measures zero-shot CIFAR-10 with the
teacher's text tower, and the cosine between the student's and the teacher's image embeddings
on held-out CC3M images.

usage: python src/diagnose_cuts.py --out out/diagnose_cuts.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F

import eval_models as E
import importance_inherit as I

V, D = I.V, I.HEAD_DIM


def cut(sd, res=None, heads=None, mlp=None):
    """Image tower that keeps the first res residual channels, heads and MLP neurons of each block."""
    g = lambda k: sd[V + k]
    width = g("conv1.weight").shape[0]
    r = slice(0, res or width)
    out = {V + "conv1.weight": g("conv1.weight")[r], V + "class_embedding": g("class_embedding")[r],
           V + "positional_embedding": g("positional_embedding")[:, r], V + "proj": g("proj")[r]}
    for n in ("ln_pre", "ln_post"):
        out[V + n + ".weight"], out[V + n + ".bias"] = g(n + ".weight")[r], g(n + ".bias")[r]
    for i in range(I.n_blocks(sd)):
        p = f"transformer.resblocks.{i}."
        H = g(p + "attn.in_proj_weight").shape[0] // (3 * D)
        h = slice(0, heads or H)
        m = slice(0, mlp or g(p + "mlp.c_fc.weight").shape[0])
        put = lambda k, t: out.__setitem__(V + p + k, t)
        for n in ("ln_1", "ln_2"):
            put(n + ".weight", g(p + n + ".weight")[r])
            put(n + ".bias", g(p + n + ".bias")[r])
        put("attn.in_proj_weight", g(p + "attn.in_proj_weight").view(3, H, D, width)[:, h][..., r].flatten(0, 2))
        put("attn.in_proj_bias", g(p + "attn.in_proj_bias").view(3, H, D)[:, h].flatten())
        put("attn.out_proj.weight", g(p + "attn.out_proj.weight")[r].view(-1, H, D)[:, h].flatten(1))
        put("attn.out_proj.bias", g(p + "attn.out_proj.bias")[r])
        put("mlp.c_fc.weight", g(p + "mlp.c_fc.weight")[m][:, r])
        put("mlp.c_fc.bias", g(p + "mlp.c_fc.bias")[m])
        put("mlp.c_proj.weight", g(p + "mlp.c_proj.weight")[r][:, m])
        put("mlp.c_proj.bias", g(p + "mlp.c_proj.bias")[r])
    return out


CUTS = [("residual", dict(res=k)) for k in (760, 752, 736, 704, 640, 512)] + \
       [("heads", dict(heads=h)) for h in (10, 8)] + [("mlp", dict(mlp=m)) for m in (2560, 2048)] + \
       [("all 75%", dict(res=640, heads=10, mlp=2560)), ("all 50%", dict(res=512, heads=8, mlp=2048))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shard", default=str(E.ROOT / "data/cc3m/cc3m-train-0575.tar"),
                   help="CC3M shard: the first --n pairs calibrate, up to 1024 more measure cosine")
    p.add_argument("--cifar", default=str(E.ROOT / "data/cifar10/test.parquet"))
    p.add_argument("--n", type=int, default=4096)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False

    teacher, pre = E.build("teacher")
    for q in teacher.parameters():
        q.requires_grad_(False)
    base = {k: v.clone() for k, v in teacher.state_dict().items()}
    loaded = I.load_samples([a.shard], a.n + 1024, strict=False)
    samples, held_out = loaded[:a.n], loaded[a.n:]
    assert len(samples) == a.n and held_out, f"{a.shard} has only {len(loaded)} image-caption pairs"
    px = torch.cat([x for x, _ in I.batches(held_out, pre, 256)])
    t_emb = I.embed(teacher.encode_image, px)

    act, flap, means = I.calibrate(base, I.batches(samples, pre, 256))
    taylor = I.taylor_scores(teacher, base, I.batches(samples, pre, 256))
    L, H = act["head"].shape
    ident = {"res": torch.arange(act["res"].numel(), device=E.DEV),
             "head": torch.arange(H, device=E.DEV).expand(L, H),
             "mlp": torch.arange(act["mlp"].shape[1], device=E.DEV).expand(L, -1)}
    orders = {"first_k": ident}
    orders.update({name: {k: v.argsort(-1, descending=True) for k, v in s.items()}
                   for name, s in (("act", act), ("taylor", taylor), ("flap", flap))})

    @torch.no_grad()
    def measure(sd):
        class Student:
            encode_image = staticmethod(lambda x: I.vit(sd, x))
            encode_text = staticmethod(teacher.encode_text)
        return {"cifar10": round(E.cifar(Student, pre, a.cifar, "label")["1tmpl"], 1),
                "cos": round((I.embed(Student.encode_image, px) * t_emb).sum(-1).mean().item(), 3)}

    out = {"setup": {"calibration_images": len(samples), "held_out_images": len(px),
                     "metric": "zero-shot CIFAR-10 (1 template, teacher text tower); cos = mean "
                               "cosine to the teacher's image embedding"},
           "teacher": measure(base)}
    print("teacher", out["teacher"], flush=True)
    for oname, order in orders.items():
        sd = I.permute(base, order)
        m = {"head": torch.stack([x[o] for x, o in zip(means["head"], order["head"])]),
             "mlp": torch.stack([x[o] for x, o in zip(means["mlp"], order["mlp"])])}
        for name, kw in CUTS:
            for comp in (False, True):
                if comp and not ({"heads", "mlp"} & kw.keys()):
                    continue   # nothing to compensate for a residual-only cut
                src = I.compensate(sd, m, kw.get("heads", H), kw.get("mlp", 4 * H * D)) if comp else sd
                key = f"{name} | {json.dumps(kw)} | order={oname} | bias_comp={comp}"
                out[key] = measure(cut(src, **kw))
                print(key, out[key], flush=True)
    a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
