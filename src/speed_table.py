"""Throughput of the three architectures, all measured back to back on the same GPU."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import eval_models as E

out = {"gpu": torch.cuda.get_device_name(0), "setup": "batch 256, fp16 autocast, 50 timed batches, median of 3"}
for name, spec in [("teacher", "teacher"), ("75%", "random:TinyCLIP-ViT-61M-32-Text-29M"),
                   ("50%", "random:TinyCLIP-ViT-40M-32-Text-19M")]:
    model, _ = E.build(spec)
    out[name] = {k: sorted(v)[1] for k, v in E.throughput(model).items()}
    del model
(E.ROOT / "out/speed.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
