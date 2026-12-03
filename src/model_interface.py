import contextlib
import io
import sys
from pathlib import Path

import timm
import torch
import torch.nn as nn

try:
    from src.models_list import PAPER_CNN_MODELS
    from src.third_party_models.replknet import RepLKNet
    from src.third_party_models.unireplknet import unireplknet_t
except ImportError:
    from models_list import PAPER_CNN_MODELS
    from third_party_models.replknet import RepLKNet
    from third_party_models.unireplknet import unireplknet_t

CKPT_DIR = Path(__file__).resolve().parent.parent / "checkpoints"

RB_DIR = Path(__file__).resolve().parent.parent / "third_party" / "refined-bias" / "refined_bias"
if str(RB_DIR) not in sys.path:
    sys.path.insert(0, str(RB_DIR))

from utils import load_model
from models.model_zoo import NormalizedModel, IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

def _load_state_dict(path):
    ckpt = torch.load(path, map_location="cpu")
    return ckpt.get("model", ckpt)


def _replknet31b():
    # create_RepLKNet31B impose use_sync_bn=True
    with contextlib.redirect_stdout(io.StringIO()):
        model = RepLKNet(large_kernel_sizes=[31, 29, 27, 13], layers=[2, 2, 18, 2],
                         channels=[128, 256, 512, 1024], drop_path_rate=0.0,
                         small_kernel=5, use_sync_bn=False)
    model.load_state_dict(_load_state_dict(CKPT_DIR / "RepLKNet-31B_ImageNet-1K_224.pth"), strict=True)
    return model


def _unireplknet_t():
    with contextlib.redirect_stdout(io.StringIO()):
        model = unireplknet_t()
    model.load_state_dict(_load_state_dict(CKPT_DIR / "unireplknet_t_in1k_224_acc83.21.pth"), strict=True)
    return model


LARGE_KERNEL_MODELS = {
    "replknet31b": _replknet31b,
    "unireplknet_t": _unireplknet_t,
}

def get_model(name, device="cpu") -> nn.Module:
    if name in LARGE_KERNEL_MODELS:
        model = NormalizedModel(LARGE_KERNEL_MODELS[name](), IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)
    elif name in PAPER_CNN_MODELS:
        source = PAPER_CNN_MODELS[name]["source"]
        package = "torchvision" if source in ("torchvision", "bagnet") else source
        model = load_model(name, package, device=device)
    elif timm.is_model(name):
        model = load_model(name, "timm", device=device)
    else:
        raise ValueError(f"Unknown model: {name}")
    model.to(device).eval()
    return model
