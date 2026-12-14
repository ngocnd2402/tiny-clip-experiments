"""Build and evaluate the models of the proposal with the original TinyCLIP code.

Model specs:
  teacher                       OpenAI CLIP ViT-B/32
  mobileclip                    released MobileCLIP-B (MOBILECLIP_WEIGHTS)
  inherit:<config>              pruned copy of the teacher (manual weight inheritance), not trained;
                                MobileCLIP-B-75/-50 are cut from MobileCLIP-B
  inherit:<config>:<src config>:<checkpoint>
                                same, cut from a checkpoint instead of the teacher
                                (e.g. one written by importance_inherit.py)
  random:<config>               random initialisation, not trained
  ckpt:<config>:<checkpoint>    a trained checkpoint written by the TinyCLIP training code

Metrics: zero-shot CIFAR-10/100, image-text retrieval on Flickr30k test and COCO val2017,
parameter counts and (optionally) throughput.
"""
import argparse
import csv
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "base_code/TinyCLIP/src"))

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image

import mobileclip  # noqa: E402,F401  registers MobileCLIP-B in open_clip
from open_clip import create_model_and_transforms
from open_clip.model import convert_to_new_checkpoint
from open_clip.tokenizer import tokenize
from open_clip.weight_inherit import weight_inherit

# CIFAR-100, Flickr30k and COCO; EVAL_DATA overrides the default location
PILOT = Path(os.environ.get("EVAL_DATA", ROOT.parent / "bow_pilot/data"))
DEV = "cuda"
TEMPLATES = ["a photo of a {}.", "a blurry photo of a {}.", "a photo of the {}.",
             "a photo of a small {}.", "a photo of a large {}.", "a low resolution photo of a {}.",
             "a good photo of a {}."]


# ------------------------------------------------------------------ models
def inherit(student, teacher):
    """Same steps as encoder_weight_inherit in training/main.py."""
    s = convert_to_new_checkpoint(student.state_dict())
    t = convert_to_new_checkpoint(teacher.state_dict())
    for prefix, head_dim in [("_image_encoder.visual", student.visual.head_dim),
                             ("_text_encoder", student.transformer.head_dim)]:
        pick = lambda d: {k: v for k, v in d.items() if k.startswith(prefix) and "l0_module" not in k}
        part = pick(s)
        weight_inherit(part, pick(t), head_dim)
        s.update(part)
    student.load_state_dict(s, strict=True)


def _axis(name):
    """Output-channel axis of a weight: x @ W for the projections, rows otherwise."""
    return 1 if name.endswith(("visual.proj", "text_projection")) else 0


@torch.no_grad()
def fake_quantize_int8(model):
    """Weight-only int8, symmetric, one scale per output channel, then dequantised.
    Every parameter with 2 or more dimensions is quantised (conv, linear, embeddings,
    projections); norms, biases and the temperature stay in floating point.
    Accuracy is that of an int8 model; speed is not measured."""
    for name, p in model.named_parameters():
        if p.ndim < 2:
            continue
        axis = _axis(name)
        dims = [d for d in range(p.ndim) if d != axis]
        scale = p.abs().amax(dim=dims, keepdim=True).clamp_min(1e-8) / 127
        p.copy_((p / scale).round().clamp(-127, 127) * scale)


MOBILECLIP = os.environ.get("MOBILECLIP_WEIGHTS",
                            str(ROOT / "pretrained/mobileclip_b/open_clip_pytorch_model.bin"))


def source_model(config):
    """The released model that <config> is cut from."""
    name, pretrained = ("MobileCLIP-B", MOBILECLIP) if config.startswith("MobileCLIP") \
        else ("ViT-B-32", "openai")
    model, _, preprocess = create_model_and_transforms(name, pretrained)
    return model, preprocess


def build(spec):
    if spec.startswith("w8:"):          # int8 weights on top of any other spec
        model, preprocess = build(spec[3:])
        fake_quantize_int8(model)
        return model, preprocess
    kind, _, rest = spec.partition(":")
    if kind == "teacher":
        model, preprocess = source_model("ViT-B-32")
    elif kind == "mobileclip":
        model, preprocess = source_model("MobileCLIP-B")
    else:
        config, _, path = rest.partition(":")
        torch.manual_seed(0)
        # QuickGELU, because the weights and the teacher come from OpenAI CLIP
        model, _, preprocess = create_model_and_transforms(config, force_quick_gelu=True)
        if kind == "inherit":
            if path:
                source, _ = build("ckpt:" + path)
            else:
                source, _ = source_model(config)
            inherit(model, source)
        elif kind == "ckpt":
            state = torch.load(path, map_location="cpu", weights_only=False)
            state = state.get("state_dict", state)
            state = {k.replace("module.", ""): v for k, v in state.items()}
            model.load_state_dict(convert_to_new_checkpoint(state), strict=True)
        elif kind != "random":
            raise ValueError(spec)
    return model.float().to(DEV).eval(), preprocess


def count_params(model):
    n = lambda m: sum(p.numel() for p in m.parameters()) / 1e6
    total = n(model)
    image = n(model.visual)
    emb = model.text_encoder_without_ddp.token_embedding.weight.numel() / 1e6
    # stored size in MB: fp32, fp16, and weight-only int8 (1 byte per weight, one fp16
    # scale per output channel, everything else fp16)
    quant = sum(p.numel() for p in model.parameters() if p.ndim >= 2) / 1e6
    scales = sum(p.shape[_axis(n)] for n, p in model.named_parameters() if p.ndim >= 2) / 1e6
    size = {"fp32": 4 * total, "fp16": 2 * total,
            "int8": quant + 2 * scales + 2 * (total - quant)}
    return {"total": total, "image": image, "text_without_embedding": total - image - emb,
            "token_embedding": emb, "size_MB": size}


# ------------------------------------------------------------------ data
class Images(torch.utils.data.Dataset):
    def __init__(self, items, preprocess, zip_path=None):
        self.items, self.preprocess, self.zip_path, self.z = items, preprocess, zip_path, None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        x = self.items[i]
        if self.zip_path:
            if self.z is None:
                self.z = zipfile.ZipFile(self.zip_path)
            x = self.z.read(x)
        return self.preprocess(Image.open(io.BytesIO(x)).convert("RGB"))


@torch.no_grad()
def encode_images(model, preprocess, items, zip_path=None, workers=6):
    loader = torch.utils.data.DataLoader(Images(items, preprocess, zip_path), batch_size=256,
                                         num_workers=workers)
    out = []
    for px in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            f = model.encode_image(px.to(DEV))
        out.append(F.normalize(f.float(), dim=-1))
    return torch.cat(out)


@torch.no_grad()
def encode_text(model, texts, bs=512):
    out = []
    for i in range(0, len(texts), bs):
        ids = tokenize(texts[i:i + bs]).to(DEV)
        with torch.autocast("cuda", dtype=torch.float16):
            f = model.encode_text(ids)
        out.append(F.normalize(f.float(), dim=-1))
    return torch.cat(out)


def cifar(model, preprocess, path, label_col):
    t = pq.read_table(path)
    meta = json.loads(t.schema.metadata[b"huggingface"])
    names = [c.replace("_", " ") for c in meta["info"]["features"][label_col]["names"]]
    img = encode_images(model, preprocess, [r["bytes"] for r in t.column("img").to_pylist()])
    lab = torch.tensor(t.column(label_col).to_pylist(), device=DEV)
    out = {}
    for key, templates in [("1tmpl", TEMPLATES[:1]), ("7tmpl", TEMPLATES)]:
        w = F.normalize(sum(encode_text(model, [x.format(c) for c in names]) for x in templates), dim=-1)
        out[key] = (img @ w.T).argmax(1).eq(lab).float().mean().item() * 100
    return out


def retrieval(img, txt, cap_img):
    """Hit rates per image (i2t) and per caption (t2i)."""
    sim = img @ txt.T
    top = sim.topk(10, dim=1).indices
    hit = cap_img[top] == torch.arange(len(img), device=DEV)[:, None]
    hit2 = sim.T.topk(10, dim=1).indices == cap_img[:, None]
    return {f"{d}_R{k}": (h[:, :k].any(1).float().mean().item() * 100)
            for d, h in (("i2t", hit), ("t2i", hit2)) for k in (1, 5, 10)}


def flickr(model, preprocess):
    rows = list(csv.DictReader(open(PILOT / "flickr/test.csv", newline="", encoding="utf-8")))
    assert len(rows) == 1000
    caps = [c.strip() for r in rows for c in json.loads(r["raw"])]
    cap_img = torch.arange(1000, device=DEV).repeat_interleave(5)
    assert len(caps) == 5000
    img = encode_images(model, preprocess, ["images_flickr_1k_test/" + r["filename"] for r in rows],
                        PILOT / "flickr/images.zip")
    return retrieval(img, encode_text(model, caps), cap_img)


def coco(model, preprocess):
    z = zipfile.ZipFile(PILOT / "coco/ann.zip")
    val = json.loads(z.read("annotations/captions_val2017.json"))
    names = {im["id"]: im["file_name"] for im in val["images"]}
    ids = sorted(names)
    row = {k: i for i, k in enumerate(ids)}
    caps = [a["caption"].strip() for a in val["annotations"]]
    cap_img = torch.tensor([row[a["image_id"]] for a in val["annotations"]], device=DEV)
    img = encode_images(model, preprocess, ["val2017/" + names[k] for k in ids], PILOT / "coco/val2017.zip")
    return retrieval(img, encode_text(model, caps), cap_img)


@torch.no_grad()
def throughput(model, batch=256, reps=50, warm=10):
    px = torch.randn(batch, 3, 224, 224, device=DEV)
    ids = tokenize(["a photo of a dog."] * batch).to(DEV)
    out = {}
    for name, fn, x in [("image", model.encode_image, px), ("text", model.encode_text, ids)]:
        runs = []
        for _ in range(3):
            with torch.autocast("cuda", dtype=torch.float16):
                for _ in range(warm):
                    fn(x)
                torch.cuda.synchronize()
                start = time.time()
                for _ in range(reps):
                    fn(x)
                torch.cuda.synchronize()
            runs.append(batch * reps / (time.time() - start))
        out[name] = runs
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", help="name=spec")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--speed", action="store_true")
    a = p.parse_args()
    results = json.loads(a.out.read_text()) if a.out.exists() else {}
    for item in a.models:
        name, spec = item.split("=", 1)
        model, preprocess = build(spec)
        r = {"spec": spec, "params_M": count_params(model),
             "cifar10": cifar(model, preprocess, ROOT / "data/cifar10/test.parquet", "label"),
             "cifar100": cifar(model, preprocess, PILOT / "cifar/test.parquet", "fine_label"),
             "flickr30k": flickr(model, preprocess),
             "coco": coco(model, preprocess)}
        if a.speed:
            r["throughput_per_s"] = throughput(model)
            r["gpu"] = torch.cuda.get_device_name(0)
        results[name] = r
        a.out.write_text(json.dumps(results, indent=1))
        print(name, json.dumps(r), flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
