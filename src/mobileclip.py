"""MobileCLIP-B inside the unchanged TinyCLIP code.

Importing this module registers the configs MobileCLIP-B (the source model), MobileCLIP-B-75 and
MobileCLIP-B-50 (the same widths and text depths as the two TinyCLIP stages) and wraps
open_clip's create_model. base_code is not modified.

MobileCLIP-B's image encoder (timm vit_base_mci_224) is a ViT-B/16 that differs from CLIP's ViT in:
  * the patch embedding is a three-layer convolutional stem with BatchNorm, not one convolution,
  * there is no LayerNorm before the first block,
  * GELU instead of QuickGELU, LayerNorm eps 1e-6,
  * the class token gets no positional embedding, and the output projection has a bias,
  * pixels are in [0, 1] (mean 0, std 1).
The text encoder has the shape of CLIP ViT-B/32's text encoder (12 layers, width 512).

Only the last convolution of the stem is narrowed with the residual width; the first two keep their
192 channels.

Weights: apple/MobileCLIP-B-OpenCLIP (open_clip_pytorch_model.bin), Apple's research-only licence.
Vasu et al., MobileCLIP, CVPR 2024, arXiv 2311.17049.
"""
import torch
import torch.nn as nn
from open_clip import factory

NAME = "MobileCLIP-B"
_TEXT = {"context_length": 77, "vocab_size": 49408, "width": 512, "heads": 8}
for suffix, width, text_layers in (("", 768, 12), ("-75", 640, 9), ("-50", 512, 6)):
    factory._MODEL_CONFIGS[NAME + suffix] = {
        "embed_dim": 512,
        "vision_cfg": {"image_size": 224, "layers": 12, "width": width, "patch_size": 16},
        "text_cfg": {**_TEXT, "layers": text_layers},
    }


class MciStem(nn.Sequential):
    """(3 -> 192, /4) BN GELU, (192 -> 192, /2) BN GELU, (192 -> width, /2). Total stride 16."""

    def __init__(self, width):
        super().__init__(nn.Conv2d(3, 192, 4, 4, bias=False), nn.BatchNorm2d(192), nn.GELU(),
                         nn.Conv2d(192, 192, 2, 2, bias=False), nn.BatchNorm2d(192), nn.GELU(),
                         nn.Conv2d(192, width, 2, 2))

    @property
    def weight(self):  # the image encoder reads conv1.weight.device
        return self[-1].weight


class NoNorm(nn.Module):
    def forward(self, x, hidden_z=None):
        return x


def _add_bias(module, inputs, output):
    return output + module.proj_bias


def adapt(model):
    v = model.visual
    device = v.proj.device
    v.conv1 = MciStem(v.embed_dim).to(device)
    v.ln_pre = NoNorm()
    v.proj_bias = nn.Parameter(torch.zeros(v.proj.shape[1], device=device))
    v.register_forward_hook(_add_bias)
    for m in v.modules():
        if isinstance(m, nn.LayerNorm):
            m.eps = 1e-6
    v.image_mean, v.image_std = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    return model


def convert(sd):
    """Released MobileCLIP-B weights (timm names) -> the names of the TinyCLIP code's ViT."""
    stem = "visual.trunk.patch_embed.backbone."
    block = {"norm1": "ln_1", "norm2": "ln_2", "attn.qkv.weight": "attn.in_proj_weight",
             "attn.qkv.bias": "attn.in_proj_bias", "attn.proj": "attn.out_proj",
             "mlp.fc1": "mlp.c_fc", "mlp.fc2": "mlp.c_proj"}
    out = {}
    for k, v in sd.items():
        if k.startswith("text."):
            out[k[len("text."):]] = v
        elif k.startswith(stem):
            i, _, rest = k[len(stem):].partition(".")
            layer, _, param = rest.partition(".")
            out[f"visual.conv1.{3 * int(i) + (layer == 'bn')}.{param}"] = v
        elif k.startswith("visual.trunk.blocks."):
            i, _, rest = k[len("visual.trunk.blocks."):].partition(".")
            for old, new in block.items():
                if rest.startswith(old):
                    rest = new + rest[len(old):]
                    break
            out[f"visual.transformer.resblocks.{i}.{rest}"] = v
        elif k == "visual.trunk.cls_token":
            out["visual.class_embedding"] = v[0, 0]
        elif k == "visual.trunk.pos_embed":  # the class token has no positional embedding
            out["visual.positional_embedding"] = torch.cat([torch.zeros_like(v[0, :1]), v[0]])
        elif k.startswith("visual.trunk.norm."):
            out["visual.ln_post." + k.rsplit(".", 1)[1]] = v
        elif k == "visual.trunk.head.weight":
            out["visual.proj"] = v.T.contiguous()
        elif k == "visual.trunk.head.bias":
            out["visual.proj_bias"] = v
        elif k == "logit_scale":
            out[k] = v
        else:
            raise KeyError(f"unexpected MobileCLIP parameter {k}")
    return out


_create = factory.create_model


def create_model(model_name, pretrained="", precision="fp32", device=torch.device("cpu"), jit=False,
                 force_quick_gelu=False, **kwargs):
    if not model_name.startswith(NAME):
        return _create(model_name, pretrained, precision, device, jit,
                       force_quick_gelu=force_quick_gelu, **kwargs)
    assert precision in ("fp32", "amp") and not jit
    # MobileCLIP uses GELU: the QuickGELU flag meant for OpenAI weights is ignored
    model = adapt(_create(model_name, "", precision, device, jit, force_quick_gelu=False, **kwargs))
    if pretrained:
        sd = torch.load(pretrained, map_location="cpu", weights_only=True)
        sd = sd.get("state_dict", sd)
        if "visual.trunk.cls_token" in sd:
            sd = convert(sd)
        model.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=True)
    return model


factory.create_model = create_model
