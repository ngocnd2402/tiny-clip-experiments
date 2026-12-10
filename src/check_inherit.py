"""Sanity checks for weight inheritance: (a) full-size copy must equal the teacher,
(b) pruning only one tower shows which cut breaks the untrained model."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import eval_models as E

teacher, pre = E.build("teacher")
copy, _ = E.build("inherit:ViT-B-32")
out = {}
with torch.no_grad():
    x = torch.randn(4, 3, 224, 224, device=E.DEV)
    t = E.tokenize(["a photo of a dog.", "a red car", "two people", "the sea"]).to(E.DEV)
    out["full_copy_max_abs_diff"] = {
        "image": (teacher.encode_image(x) - copy.encode_image(x)).abs().max().item(),
        "text": (teacher.encode_text(t) - copy.encode_text(t)).abs().max().item()}
path = E.ROOT / "data/cifar10/test.parquet"
for cfg in ["TinyCLIP-ViT-61M-32-Text-29M", "TinyCLIP-ViT-40M-32-Text-19M"]:
    small, _ = E.build("inherit:" + cfg)
    for name, image_from, text_from in [("pruned_image_only", small, teacher), ("pruned_text_only", teacher, small)]:
        class Mix:
            encode_image = staticmethod(image_from.encode_image)
            encode_text = staticmethod(text_from.encode_text)
        out[f"{cfg}:{name}:cifar10"] = E.cifar(Mix, pre, path, "label")["1tmpl"]
(E.ROOT / "out/check_inherit.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
