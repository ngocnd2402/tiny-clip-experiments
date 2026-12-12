import sys, json
sys.path.insert(0, "/mmlab_students/tuanld_store_VBS/clip_slides/tinyclip/base_code/TinyCLIP/src"); sys.path.insert(0, "/mmlab_students/tuanld_store_VBS/clip_slides/tiny-clip-experiments/src")
import torch, eval_models as E
from open_clip.tokenizer import tokenize
dev = E.DEV
def mb(x): return round(x / 2**20, 1)
res = {"gpu": torch.cuda.get_device_name(0)}
for name, spec in [("CLIP (teacher)", "teacher"), ("TinyCLIP 75%", "random:TinyCLIP-ViT-61M-32-Text-29M"), ("TinyCLIP 50%", "random:TinyCLIP-ViT-40M-32-Text-19M")]:
    model, _ = E.build(spec)
    model = model.cpu()
    torch.cuda.empty_cache(); torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    m = model.half().to(dev).eval()
    w16 = torch.cuda.memory_allocated() - base
    # int8-stored weights (tensors really allocated on GPU): int8 for ndim>=2, fp16 scales, fp16 rest
    q = 0
    keep = []
    for n, p in m.named_parameters():
        if p.ndim >= 2:
            keep.append(torch.empty(p.shape, dtype=torch.int8, device=dev))
            keep.append(torch.empty(p.shape[E._axis(n)], dtype=torch.float16, device=dev))
    others = sum(p.numel() * 2 for p in m.parameters() if p.ndim < 2)
    w8 = sum(t.numel() * t.element_size() for t in keep) + others
    del keep
    r = {"weights_fp16_MB": mb(w16), "weights_int8_MB": mb(w8)}
    for b in (1, 256):
        px = torch.randn(b, 3, 224, 224, device=dev, dtype=torch.float16)
        ids = tokenize(["a photo of a dog."] * b).to(dev)
        with torch.no_grad():
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            m.encode_image(px); torch.cuda.synchronize()
            pi = torch.cuda.max_memory_allocated() - before
            torch.cuda.reset_peak_memory_stats()
            m.encode_text(ids); torch.cuda.synchronize()
            pt = torch.cuda.max_memory_allocated() - before
        r[f"extra_peak_batch{b}_image_MB"] = mb(pi)
        r[f"extra_peak_batch{b}_text_MB"] = mb(pt)
    res[name] = r
    del m, model, px, ids; torch.cuda.empty_cache()
print(json.dumps(res, indent=1))
