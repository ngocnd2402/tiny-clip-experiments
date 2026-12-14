"""Importance-ordered weight inheritance for the image tower.

TinyCLIP's manual inheritance keeps the FIRST k residual channels, attention heads and MLP neurons
of the image encoder (768 -> 640 -> 512 channels, 12 -> 10 -> 8 heads, 3072 -> 2560 -> 2048
neurons). Cutting the image tower that way leaves the untrained student at chance level on
CIFAR-10 (out/check_inherit.json), while cutting the text tower costs almost nothing.

This script scores every residual channel, head and MLP neuron of a source model on CC3M images
and permutes the source weights so that the most important units come first. A consistent
permutation of the residual stream (and of the heads and neurons inside each block) does not
change the function, so the unchanged "keep the first k" inheritance of the training code then
keeps the top k. The text tower is not touched.

Scores (--score):
  act     size of the contribution: mean square of each residual channel (normalised per site),
          of each head's output after out_proj, and of each neuron times its c_proj column norm.
  taylor  first-order Taylor estimate |sum a * dL/da| with L the CLIP contrastive loss on CC3M
          image-caption pairs (Molchanov et al., 2019).
  flap    heads and neurons ranked by the variance of their contribution, residual channels as
          in act (fluctuation, An et al., 2024). Without --compensate the untrained cut collapses
          (src/diagnose_cuts.py), but after training it does as well (KET_QUA_SO_BO.md).

--compensate <student config> adds the mean output of every head and neuron that inheritance
into that config will drop to the bias it writes to (bias compensation). The checkpoint is then
no longer the source model: only the student cut from it is meant to be used.
src/diagnose_cuts.py measures the effect of each option on untrained students.

The source may be CLIP ViT-B/32 or MobileCLIP-B (src/mobileclip.py): the latter has a convolutional
stem instead of one patch convolution, no LayerNorm before the first block, GELU, and a bias on
the output projection.

usage:
  python src/importance_inherit.py teacher --score flap --compensate TinyCLIP-ViT-61M-32-Text-29M \
      --out runs/s_source100.pt
  python src/importance_inherit.py ckpt:<config>:<checkpoint> ... --out runs/s_source75.pt
The output works as --pretrained-image-file / --pretrained-text-file for the training code, and
an untrained student cut from it is evaluated with
  python src/eval_models.py s75=inherit:TinyCLIP-ViT-61M-32-Text-29M:ViT-B-32:runs/s_source100.pt
"""
import argparse
import io
import json
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F
from PIL import Image

import eval_models as E
import open_clip

V = "_image_encoder.visual."
HEAD_DIM = 64
IMAGE_EXT = ("jpg", "jpeg", "png", "webp")
# residual widths of the TinyCLIP students, only for the report
WIDTHS = {"75%": 640, "50%": 512}


def is_mobileclip(sd):
    return V + "conv1.6.weight" in sd          # last convolution of the MobileCLIP stem


def patch_conv(sd):
    """Name of the convolution whose output channels are the residual channels."""
    return "conv1.6" if is_mobileclip(sd) else "conv1"


def patch_embed(sd, px):
    g = lambda k: sd[V + k]
    if not is_mobileclip(sd):
        return F.conv2d(px, g("conv1.weight"), stride=g("conv1.weight").shape[-1])
    x = px
    for conv, bn, stride in ((0, 1, 4), (3, 4, 2)):
        x = F.conv2d(x, g(f"conv1.{conv}.weight"), stride=stride)
        x = F.gelu(F.batch_norm(x, g(f"conv1.{bn}.running_mean"), g(f"conv1.{bn}.running_var"),
                                g(f"conv1.{bn}.weight"), g(f"conv1.{bn}.bias")))
    return F.conv2d(x, g("conv1.6.weight"), g("conv1.6.bias"), stride=2)


def n_blocks(sd):
    n = 0
    while f"{V}transformer.resblocks.{n}.ln_1.weight" in sd:
        n += 1
    return n


def vit(sd, px, masks=None, stats=None):
    """Image tower of OpenAI CLIP (QuickGELU) or MobileCLIP-B computed from its state dict, so that every ranked
    unit can be multiplied by a mask of ones (Taylor scores) or measured (calibration).
    Heads and MLP width are read from each block, so cut models work too."""
    g = lambda k: sd[V + k]
    width = g(patch_conv(sd) + ".weight").shape[0]
    mobile = is_mobileclip(sd)
    eps = 1e-6 if mobile else 1e-5

    def residual(x):  # every point where the residual stream is read
        if masks is not None:
            x = x * masks["res"]
        if stats is not None:
            ms = x.pow(2).mean((0, 1))
            stats["res"] += ms / ms.mean()
        return x

    x = patch_embed(sd, px).flatten(2).transpose(1, 2)
    x = torch.cat([g("class_embedding").expand(len(x), 1, -1), x], 1) + g("positional_embedding")
    if not mobile:
        x = F.layer_norm(x, (width,), g("ln_pre.weight"), g("ln_pre.bias"))
    if stats is not None:
        stats["tokens"] += x.shape[0] * x.shape[1]
    for i in range(n_blocks(sd)):
        b = lambda k: g(f"transformer.resblocks.{i}.{k}")
        heads = b("attn.in_proj_weight").shape[0] // (3 * HEAD_DIM)
        x = residual(x)
        h = F.layer_norm(x, (width,), b("ln_1.weight"), b("ln_1.bias"), eps)
        q, k, v = F.linear(h, b("attn.in_proj_weight"), b("attn.in_proj_bias")).chunk(3, -1)
        split = lambda t: t.unflatten(-1, (heads, HEAD_DIM)).transpose(1, 2)    # B, H, L, D
        o = F.scaled_dot_product_attention(split(q), split(k), split(v))
        if masks is not None:
            o = o * masks["head"][i][None, :, None, None]
        if stats is not None:
            wo = b("attn.out_proj.weight").unflatten(1, (heads, HEAD_DIM))     # W, H, D
            stats["head"][i] += torch.einsum("bhld,whd->bhlw", o, wo).pow(2).sum(-1).mean((0, 2))
            flat = o.transpose(0, 1).flatten(1, 2)                              # H, N, D
            stats["head_sum"][i] += flat.sum(1)
            stats["head_cov"][i] += flat.transpose(1, 2) @ flat
        x = x + F.linear(o.transpose(1, 2).flatten(2), b("attn.out_proj.weight"), b("attn.out_proj.bias"))

        x = residual(x)
        h = F.layer_norm(x, (width,), b("ln_2.weight"), b("ln_2.bias"), eps)
        a = F.linear(h, b("mlp.c_fc.weight"), b("mlp.c_fc.bias"))
        a = F.gelu(a) if mobile else a * torch.sigmoid(1.702 * a)
        if masks is not None:
            a = a * masks["mlp"][i]
        if stats is not None:
            stats["mlp"][i] += a.pow(2).mean((0, 1)) * b("mlp.c_proj.weight").pow(2).sum(0)
            stats["mlp_sum"][i] += a.sum((0, 1))
            stats["mlp_sq"][i] += a.pow(2).sum((0, 1))
        x = x + F.linear(a, b("mlp.c_proj.weight"), b("mlp.c_proj.bias"))
    x = residual(x)
    x = F.layer_norm(x[:, 0], (width,), g("ln_post.weight"), g("ln_post.bias"), eps) @ g("proj")
    return x + g("proj_bias") if mobile else x


def units(sd):
    """Zero tensors with one entry per ranked unit."""
    width = sd[V + patch_conv(sd) + ".weight"].shape[0]
    L = n_blocks(sd)
    z = lambda *s: torch.zeros(*s, device=E.DEV)
    return {"res": z(width), "head": z(L, width // HEAD_DIM), "mlp": z(L, 4 * width)}


@torch.no_grad()
def calibrate(sd, batches):
    """One pass over the calibration images. Returns the act and flap scores, and the mean output
    of every head (H x D per layer) and MLP neuron, for bias compensation."""
    st = units(sd)
    L, H = st["head"].shape
    z = lambda *s: torch.zeros(*s, device=E.DEV)
    st.update(tokens=0, head_sum=z(L, H, HEAD_DIM), head_cov=z(L, H, HEAD_DIM, HEAD_DIM),
              mlp_sum=z(L, 4 * H * HEAD_DIM), mlp_sq=z(L, 4 * H * HEAD_DIM))
    for px, _ in batches:
        vit(sd, px, stats=st)
    n = st["tokens"]
    act = {k: st[k] for k in ("res", "head", "mlp")}
    means = {"head": st["head_sum"] / n, "mlp": st["mlp_sum"] / n}
    mlp_var = st["mlp_sq"] / n - means["mlp"] ** 2
    cov = st["head_cov"] / n - means["head"][..., :, None] * means["head"][..., None, :]
    flap = {"res": act["res"], "head": z(L, H), "mlp": z(L, 4 * H * HEAD_DIM)}
    for i in range(L):
        p = f"{V}transformer.resblocks.{i}."
        flap["mlp"][i] = mlp_var[i] * sd[p + "mlp.c_proj.weight"].pow(2).sum(0)
        wo = sd[p + "attn.out_proj.weight"].unflatten(1, (H, HEAD_DIM))         # W, H, D
        flap["head"][i] = torch.einsum("whd,hde,whe->h", wo, cov[i], wo)       # E|W_h (o_h - mean)|^2
    return act, flap, means


def taylor_scores(model, sd, batches):
    scores = units(sd)
    masks = {k: torch.ones_like(v, requires_grad=True) for k, v in scores.items()}
    scale = model.logit_scale.exp().detach()
    for px, captions in batches:
        with torch.no_grad():
            txt = F.normalize(model.encode_text(E.tokenize(captions).to(E.DEV)).float(), dim=-1)
        img = F.normalize(vit(sd, px, masks=masks), dim=-1)
        logits = scale * img @ txt.T
        target = torch.arange(len(img), device=E.DEV)
        loss = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
        loss.backward()
        for k in scores:
            scores[k] += masks[k].grad.abs()
            masks[k].grad = None
    return scores


@torch.no_grad()
def permute(sd, order):
    """Reorder residual channels, heads and MLP neurons. The model computes the same function."""
    sd, done = dict(sd), set()
    g = lambda k: sd[V + k]

    def put(k, t):
        sd[V + k] = t.contiguous()
        done.add(V + k)

    r = order["res"]
    width = r.numel()
    put(patch_conv(sd) + ".weight", g(patch_conv(sd) + ".weight")[r])
    if is_mobileclip(sd):
        put("conv1.6.bias", g("conv1.6.bias")[r])
        # the first two stem convolutions and the output bias do not index residual channels
        done |= {k for k in sd if k.startswith((V + "conv1.0.", V + "conv1.1.", V + "conv1.3.",
                                                V + "conv1.4.", V + "proj_bias"))}
    put("class_embedding", g("class_embedding")[r])
    put("positional_embedding", g("positional_embedding")[:, r])
    put("proj", g("proj")[r])
    for n in ("ln_post",) if is_mobileclip(sd) else ("ln_pre", "ln_post"):
        put(f"{n}.weight", g(f"{n}.weight")[r])
        put(f"{n}.bias", g(f"{n}.bias")[r])
    for i in range(n_blocks(sd)):
        p = f"transformer.resblocks.{i}."
        hp, mp = order["head"][i], order["mlp"][i]
        heads = hp.numel()
        for n in ("ln_1", "ln_2"):
            put(f"{p}{n}.weight", g(f"{p}{n}.weight")[r])
            put(f"{p}{n}.bias", g(f"{p}{n}.bias")[r])
        # in_proj rows are [q | k | v], each heads x HEAD_DIM; columns are residual channels
        w = g(p + "attn.in_proj_weight").view(3, heads, HEAD_DIM, width)
        put(p + "attn.in_proj_weight", w[:, hp][..., r].reshape(3 * heads * HEAD_DIM, width))
        put(p + "attn.in_proj_bias", g(p + "attn.in_proj_bias").view(3, heads, HEAD_DIM)[:, hp].reshape(-1))
        # out_proj rows are residual channels, columns are the concatenated heads
        w = g(p + "attn.out_proj.weight")[r].view(width, heads, HEAD_DIM)
        put(p + "attn.out_proj.weight", w[:, hp].reshape(width, heads * HEAD_DIM))
        put(p + "attn.out_proj.bias", g(p + "attn.out_proj.bias")[r])
        put(p + "mlp.c_fc.weight", g(p + "mlp.c_fc.weight")[mp][:, r])
        put(p + "mlp.c_fc.bias", g(p + "mlp.c_fc.bias")[mp])
        put(p + "mlp.c_proj.weight", g(p + "mlp.c_proj.weight")[r][:, mp])
        put(p + "mlp.c_proj.bias", g(p + "mlp.c_proj.bias")[r])
    left = {k for k in sd if k.startswith(V) and "l0_module" not in k} - done
    assert not left, f"parameters not permuted: {left}"
    return sd


@torch.no_grad()
def compensate(sd, means, heads, mlp):
    """Bias compensation for a cut to the first `heads` heads and `mlp` neurons of every block of
    the (already permuted) sd: the mean output of each dropped unit, `means` being in the same
    order as sd, is added to the bias of the layer it writes to."""
    sd = dict(sd)
    for i in range(n_blocks(sd)):
        p = f"{V}transformer.resblocks.{i}."
        w = sd[p + "mlp.c_proj.weight"][:, mlp:]
        sd[p + "mlp.c_proj.bias"] = sd[p + "mlp.c_proj.bias"] + w @ means["mlp"][i, mlp:]
        H = means["head"].shape[1]
        w = sd[p + "attn.out_proj.weight"].view(-1, H, HEAD_DIM)[:, heads:].flatten(1)
        sd[p + "attn.out_proj.bias"] = sd[p + "attn.out_proj.bias"] + w @ means["head"][i, heads:].flatten()
    return sd


def target_dims(config):
    """(heads, MLP width) of the image tower of a model config."""
    path = Path(open_clip.__file__).parent / "model_configs" / f"{config}.json"
    cfg = json.loads(path.read_text())["vision_cfg"]
    return cfg["width"] // HEAD_DIM, int(cfg["width"] * cfg.get("mlp_ratio", 4.0))


def load_samples(shards, n, strict=True):
    """First n (image bytes, caption) pairs of the given webdataset shards (fewer if not strict)."""
    out, cur, seen = [], {}, set()
    for path in shards:
        with tarfile.open(path) as tar:
            for m in tar:
                if not m.isfile():
                    continue
                stem, _, ext = m.name.rpartition(".")
                s = cur.setdefault(stem, {})
                s[ext.lower()] = tar.extractfile(m).read()
                img = next((s[e] for e in IMAGE_EXT if e in s), None)
                if img is not None and "txt" in s and stem not in seen:
                    seen.add(stem)
                    out.append((img, s["txt"].decode("utf-8", "replace").strip()))
                    del cur[stem]
                    if len(out) == n:
                        return out
    if not strict:
        return out
    raise SystemExit(f"only {len(out)} image-caption pairs in {shards}, asked for {n}")


def batches(samples, preprocess, size):
    for i in range(0, len(samples), size):
        chunk = samples[i:i + size]
        px = torch.stack([preprocess(Image.open(io.BytesIO(b)).convert("RGB")) for b, _ in chunk])
        yield px.to(E.DEV), [c for _, c in chunk]


@torch.no_grad()
def embed(f, px):
    return F.normalize(f(px).float(), dim=-1)


def max_diff(a, b):
    return (a - b).abs().max().item()


def report(scores, order):
    """Share of the total importance that "first k" and "top k" keep."""
    res = scores["res"]
    out = {"top10_residual_channels": order["res"][:10].tolist()}
    for name, k in WIDTHS.items():
        if k >= res.numel():
            continue
        h, m = k // HEAD_DIM, 4 * k
        share = lambda s, idx: (s.gather(-1, idx).sum() / s.sum()).item()
        first = lambda s, kk: torch.arange(kk, device=s.device).expand(*s.shape[:-1], kk)
        out[name] = {
            "residual": {"first_k": share(res, first(res, k)), "top_k": share(res, order["res"][:k])},
            "heads": {"first_k": share(scores["head"], first(scores["head"], h)),
                      "top_k": share(scores["head"], order["head"][:, :h])},
            "mlp": {"first_k": share(scores["mlp"], first(scores["mlp"], m)),
                    "top_k": share(scores["mlp"], order["mlp"][:, :m])},
            "top10_channels_cut_by_first_k": int((order["res"][:10] >= k).sum()),
        }
    return out


def ordered_source(source, score, shards, n, batch, compensate_for=None):
    """Load a source model, rank its units and return (model, permuted and possibly compensated
    state dict, info). Asserts that the permutation leaves the function unchanged."""
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    model, preprocess = E.build(source)
    for q in model.parameters():
        q.requires_grad_(False)
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    probe = torch.randn(8, 3, 224, 224, device=E.DEV)
    ref = embed(model.encode_image, probe)
    diff = max_diff(ref, embed(lambda x: vit(sd, x), probe))
    assert diff < 1e-3, f"the functional forward does not match the model ({diff})"

    samples = load_samples(shards, n)
    act, flap, means = calibrate(sd, batches(samples, preprocess, batch))
    scores = {"act": act, "flap": flap}.get(score) or taylor_scores(model, sd, batches(samples, preprocess, batch))
    order = {k: v.argsort(dim=-1, descending=True) for k, v in scores.items()}

    new = permute(sd, order)
    model.load_state_dict(new, strict=True)
    diff = max_diff(ref, embed(model.encode_image, probe))
    assert diff < 1e-3, f"the permuted checkpoint is not the same function ({diff})"
    info = {"source": source, "score": score, "n_images": len(samples), "shards": shards,
            "max_abs_diff_after_permutation": diff, "importance_kept": report(scores, order)}
    if compensate_for:
        heads, mlp = target_dims(compensate_for)
        means = {"head": torch.stack([m[o] for m, o in zip(means["head"], order["head"])]),
                 "mlp": torch.stack([m[o] for m, o in zip(means["mlp"], order["mlp"])])}
        new = compensate(new, means, heads, mlp)
        info["bias_compensation_for"] = {"config": compensate_for, "heads": heads, "mlp": mlp}
    return model, new, scores, info


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", help="teacher | ckpt:<config>:<checkpoint>")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--score", choices=["act", "taylor", "flap"], default="flap")
    p.add_argument("--compensate", metavar="CONFIG",
                   help="bake bias compensation for inheritance into this student config")
    p.add_argument("--shards", nargs="+", default=[str(E.ROOT / "data/cc3m/cc3m-train-0575.tar")],
                   help="webdataset shards with the calibration images (default: last CC3M shard)")
    p.add_argument("--n", type=int, default=4096, help="number of calibration images")
    p.add_argument("--batch", type=int, default=256)
    a = p.parse_args()

    _, new, scores, info = ordered_source(a.source, a.score, a.shards, a.n, a.batch, a.compensate)
    print(json.dumps(info, indent=1))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.cpu() for k, v in new.items()},
                "importance": {k: v.cpu() for k, v in scores.items()}, **info}, a.out)
    a.out.with_suffix(".json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
