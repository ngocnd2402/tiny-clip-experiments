"""Entry point for the unchanged TinyCLIP training code.

The released code reads options that its argument parser never defines when training on
webdataset shards, and the loader lacks batch_size and len(). All are added here, so base_code
stays untouched.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import mobileclip  # noqa: F401  registers MobileCLIP-B in open_clip
import training.data as d
import training.main as m

_parse = m.parse_args
MISSING = {"train_data_upsampling_factors": None}


def parse_args():
    args = _parse()
    for key, value in MISSING.items():
        if not hasattr(args, key):
            setattr(args, key, value)
    return args


m.parse_args = parse_args

# the training loop reads dataloader.batch_size, which the webdataset loader does not set
_wds = d.get_wds_dataset


def get_wds_dataset(args, *a, **kw):
    info = _wds(args, *a, **kw)
    loader = info.dataloader
    loader.batch_size = args.batch_size
    # checkpoint saving calls len(loader)
    loader.__class__ = type("SizedWebLoader", (type(loader),), {"__len__": lambda self: self.num_batches})
    return info


d.get_wds_dataset = get_wds_dataset

# a checkpoint written at the end of an epoch must resume at the start of the next epoch
_save = torch.save


def save(obj, *a, **kw):
    if isinstance(obj, dict) and obj.get("iter_in_epoch", -2) + 1 >= obj.get("num_batches", 0) > 0:
        obj = {**obj, "epoch": obj["epoch"] + 1, "iter_in_epoch": -1}
    return _save(obj, *a, **kw)


torch.save = save

if __name__ == "__main__":
    m.main()
