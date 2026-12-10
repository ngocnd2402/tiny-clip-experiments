"""Model 1 of the proposal: OpenAI CLIP ViT-B/32 (baseline and teacher).
CIFAR-10/100 zero-shot, parameter counts and throughput. Reuses the pilot's data and code."""
import io, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "bow_pilot/src"))     # needed under python -I
import pilot as P
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

teacher = P.Teacher()
model = teacher.model
res = {"model": P.MODEL_ID}


def zero_shot(path, label_col):
    t = pq.read_table(path)
    meta = json.loads(t.schema.metadata[b"huggingface"])
    names = [c.replace("_", " ") for c in meta["info"]["features"][label_col]["names"]]
    img = P.encode_images(teacher, [r["bytes"] for r in t.column("img").to_pylist()])
    lab = torch.tensor(t.column(label_col).to_pylist(), device=P.DEV)
    out = {"n": len(lab)}
    for key, tmpls in [("1tmpl", P.TEMPLATES[:1]), ("7tmpl", P.TEMPLATES)]:
        w = F.normalize(sum(teacher.text([x.format(c) for c in names]) for x in tmpls), dim=-1)
        out[key] = (img @ w.T).argmax(1).eq(lab).float().mean().item() * 100
    return out


res["cifar10"] = zero_shot(HERE.parent / "data/cifar10/test.parquet", "label")
res["cifar100"] = zero_shot(P.DATA / "cifar/test.parquet", "fine_label")
count = lambda *p: sum(v.numel() for n, v in model.named_parameters() if n.startswith(p)) / 1e6
res["params_M"] = {"image": count("vision_model", "visual_projection"),
                   "text": count("text_model", "text_projection"),
                   "token_embedding": model.text_model.embeddings.token_embedding.weight.numel() / 1e6,
                   "total": sum(v.numel() for v in model.parameters()) / 1e6}


@torch.no_grad()
def throughput(fn, batch, reps=50, warm=10):
    for _ in range(warm):
        fn(batch)
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(reps):
        fn(batch)
    torch.cuda.synchronize()
    return len(batch) * reps / (time.time() - t)


px = torch.randn(256, 3, 224, 224, device=P.DEV)
ids = teacher.tokenize(["a photo of a dog."] * 256).input_ids.to(P.DEV)
with torch.autocast("cuda", dtype=torch.float16):
    res["throughput_per_s"] = {
        "image": [throughput(lambda x: model.get_image_features(pixel_values=x), px) for _ in range(3)],
        "text": [throughput(lambda x: model.get_text_features(input_ids=x), ids) for _ in range(3)]}
res["gpu"] = torch.cuda.get_device_name(0)
res["setup"] = "batch 256, fp16 autocast, 50 timed batches after 10 warm-up, 3 repeats"
(HERE.parent / "out/baseline.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
