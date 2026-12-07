"""Vérification rapide du chargement des modèles : taux de top-5 sur des textures en grille 4x4,
comparé à convnext_tiny.fb_in1k. Un taux proche du hasard signale un checkpoint mal chargé.
"""

import argparse
import os
import random
import sys
from pathlib import Path

import timm
import torch
from torch.utils.data import DataLoader, Subset

ROOT_DIR = Path(__file__).resolve().parent.parent
RB_DIR = ROOT_DIR / "third_party" / "refined-bias" / "refined_bias"
if str(RB_DIR) not in sys.path:
    sys.path.insert(0, str(RB_DIR))

from models.model_zoo import NormalizedModel
from utils import load_dataset, set_class_mappings

try:
    from src.model_interface import LARGE_KERNEL_MODELS, get_model
    from src.models_list import PAPER_CNN_MODELS
except ImportError:
    from model_interface import LARGE_KERNEL_MODELS, get_model
    from models_list import PAPER_CNN_MODELS

GROUPS = {
    "paper": list(PAPER_CNN_MODELS),
    "large_kernel": list(LARGE_KERNEL_MODELS),
}
GROUPS["all"] = GROUPS["paper"] + GROUPS["large_kernel"]

REFERENCE = "convnext_tiny.fb_in1k"


def reference_model():
    model = timm.create_model(REFERENCE, pretrained=True)
    cfg = model.pretrained_cfg
    return NormalizedModel(model, cfg["mean"], cfg["std"]).eval()


def top5_rate(model, loader, id_to_class, class_mapping, device):
    hits = 0
    for images, targets, _ in loader:
        with torch.no_grad():
            probs = torch.softmax(model(images.to(device)), dim=1).cpu().numpy()
        for preds, target in zip(class_mapping(probs), targets):
            mapped = [id_to_class.get(p, p) for p in preds]
            hits += target in mapped[:5]
    return hits / len(loader.dataset)


def parse_args():
    parser = argparse.ArgumentParser(description="Vérification top-5 sur des textures en grille 4x4.")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--group", choices=GROUPS, default="all")
    target.add_argument("--model", choices=GROUPS["all"])
    parser.add_argument("--n-images", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    names = [args.model] if args.model else GROUPS[args.group]
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"device : {device}")

    os.chdir(RB_DIR)
    id_to_class, class_mapping = set_class_mappings("refined_bias_texture")
    dataset = load_dataset("refined_bias_texture").dataset
    idx = [i for i, (path, _) in enumerate(dataset.samples) if Path(path).name.startswith("4x4_")]
    idx = random.Random(args.seed).sample(idx, args.n_images)
    loader = DataLoader(Subset(dataset, idx), batch_size=20)

    print(f"hasard : {5 / len(dataset.classes):.2f}")
    builders = [(REFERENCE, reference_model)] + [(n, lambda n=n: get_model(n, device=device)) for n in names]
    for name, build in builders:
        model = None
        try:
            model = build().to(device)
            print(f"{name} : {top5_rate(model, loader, id_to_class, class_mapping, device):.2f}")
        except (OSError, RuntimeError, ValueError) as e:
            print(f"{name} : ÉCHEC ({type(e).__name__}: {e})")
        finally:
            model = None


if __name__ == "__main__":
    main()
