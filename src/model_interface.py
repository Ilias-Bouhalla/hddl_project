import sys
from pathlib import Path

import torch.nn as nn

try:
    from src.models_list import PAPER_CNN_MODELS
except ImportError:
    from models_list import PAPER_CNN_MODELS

RB_DIR = Path(__file__).resolve().parent.parent / "third_party" / "refined-bias" / "refined_bias"
if str(RB_DIR) not in sys.path:
    sys.path.insert(0, str(RB_DIR))

from utils import load_model

# Pour le moment charge uniquement les modèles du papier. A refaire pour les model custom

def get_model(name, device="cpu") -> nn.Module:
    if name not in PAPER_CNN_MODELS:
        raise ValueError(f"Unknown model: {name}")

    source = PAPER_CNN_MODELS[name]["source"]
    package = "torchvision" if source in ("torchvision", "bagnet") else source
    model = load_model(name, package, device=device)
    model.eval()
    return model
