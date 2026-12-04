import contextlib
import io
import sys
from pathlib import Path

import timm
import torch
import torchvision.models as tv_models
from torch import nn

try:
    from src.models_list import ALL_CNN_MODELS
    from src.third_party_models.replknet import RepLKNet
    from src.third_party_models.unireplknet import unireplknet_t
except ImportError:
    from models_list import ALL_CNN_MODELS
    from third_party_models.replknet import RepLKNet
    from third_party_models.unireplknet import unireplknet_t

CKPT_DIR = Path(__file__).resolve().parent.parent / "checkpoints"

RB_DIR = Path(__file__).resolve().parent.parent / "third_party" / "refined-bias" / "refined_bias"
if str(RB_DIR) not in sys.path:
    sys.path.insert(0, str(RB_DIR))

from models.model_zoo import (
    IMAGENET_DEFAULT_MEAN,
    IMAGENET_DEFAULT_STD,
    NormalizedModel,
)
from utils import load_model


def _load_state_dict(path):
    ckpt = torch.load(path, map_location="cpu")
    return ckpt.get("model", ckpt)


def _replknet31b():
    with contextlib.redirect_stdout(io.StringIO()):
        model = RepLKNet(
            large_kernel_sizes=[31, 29, 27, 13],
            layers=[2, 2, 18, 2],
            channels=[128, 256, 512, 1024],
            drop_path_rate=0.0,
            small_kernel=5,
            use_sync_bn=False,
        )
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


def get_model(name: str, device="cpu") -> nn.Module:
    if name in LARGE_KERNEL_MODELS:
        model = NormalizedModel(LARGE_KERNEL_MODELS[name](), IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)
    elif name in ALL_CNN_MODELS:
        info = ALL_CNN_MODELS[name]
        source = info["source"]
        if source in ("torchvision", "bagnet"):
            model = load_model(name, "torchvision", device=device)
        elif source == "torchvision_direct":
            raw = tv_models.get_model(name, weights=info.get("tv_weights", "DEFAULT"))
            model = NormalizedModel(raw, IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)
        elif source == "timm":
            timm_id = str(info.get("timm_name") or name)
            model = load_model(timm_id, "timm", device=device)
        else:
            raise ValueError(f"Unsupported source '{source}' for model '{name}'")
    elif timm.is_model(name):
        model = load_model(name, "timm", device=device)
    else:
        raise ValueError(f"Unknown model: {name}")
    model.to(device).eval()
    return model
