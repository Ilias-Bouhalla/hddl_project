from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
RB_DIR = ROOT_DIR / "third_party" / "refined-bias" / "refined_bias"
SHAPE_DIR = RB_DIR / "datasets" / "refined_bias_shape"
RANKS_CSV = ROOT_DIR / "results" / "ranks.csv"
FIG_PATH = ROOT_DIR / "results" / "figures" / "hypotheses" / "shift_border_effect.png"

if str(RB_DIR) not in sys.path:
    sys.path.insert(0, str(RB_DIR))

from utils import set_class_mappings

try:
    from src.model_interface import get_model
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from model_interface import get_model

DEFAULT_MODELS = ["bagnet17", "vgg16_bn", "resnet50", "replknet31b", "unireplknet_t"]
TO_TENSOR = transforms.ToTensor()
FULL_TF = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])


def place_in_canvas(pil_img: Image.Image, obj_size: int, pos: str) -> Image.Image:
    base = FULL_TF(pil_img.convert("RGB"))
    if pos == "full":
        return base
    small = base.resize((obj_size, obj_size), Image.BILINEAR)
    canvas = Image.new("RGB", (224, 224), color=(0, 0, 0))
    offset = (224 - obj_size) // 2 if pos == "center" else 0
    canvas.paste(small, (offset, offset))
    return canvas


def sample_shape_images(n_per_class: int = 20, seed: int = 42) -> list[tuple[Path, str]]:
    rng = random.Random(seed)
    samples: list[tuple[Path, str]] = []
    for cls_dir in sorted(p for p in SHAPE_DIR.iterdir() if p.is_dir()):
        imgs = sorted(cls_dir.glob("*.png"))
        for p in rng.sample(imgs, min(n_per_class, len(imgs))):
            samples.append((p, cls_dir.name))
    return samples


def eval_condition(
    model: torch.nn.Module,
    samples: list[tuple[Path, str]],
    pos: str,
    obj_size: int,
    device: torch.device,
    id_to_class: dict,
    class_mapping,
    batch_size: int = 32,
) -> float:
    rr_vals: list[float] = []
    for start in range(0, len(samples), batch_size):
        chunk = samples[start : start + batch_size]
        imgs = [TO_TENSOR(place_in_canvas(Image.open(p), obj_size, pos)) for p, _ in chunk]
        targets = [t for _, t in chunk]
        x = torch.stack(imgs).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1).cpu().numpy()
        for preds, target in zip(class_mapping(probs), targets):
            mapped = [id_to_class.get(item, item) for item in preds]
            rank = int(np.where(np.array(mapped) == target)[0][0] + 1)
            rr_vals.append(1.0 / rank)
    return float(np.mean(rr_vals))


def load_texture_mrr(csv_path: Path = RANKS_CSV) -> dict[str, float]:
    df = pd.read_csv(csv_path)
    tex = df[df["cue"] == "texture"].copy()
    tex["rr"] = 1.0 / tex["rank"].astype(float)
    return tex.groupby("model")["rr"].mean().to_dict()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--n-per-class", type=int, default=20)
    parser.add_argument("--obj-size", type=int, default=112)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prev_cwd = os.getcwd()
    try:
        os.chdir(RB_DIR)
        id_to_class, class_mapping = set_class_mappings("refined_bias_shape")
    finally:
        os.chdir(prev_cwd)
    samples = sample_shape_images(n_per_class=args.n_per_class)
    tex_mrr = load_texture_mrr()

    results: dict[str, dict[str, float]] = {}
    print(f"{'Modèle':<15} | {'Shape full':>10} | {'Center 112':>10} | {'Corner 112':>10} | {'Drop C→B':>9} | {'Texture':>8}")
    print("-" * 78)

    for name in args.models:
        model = get_model(name, device=device)
        s_full = eval_condition(model, samples, "full", args.obj_size, device, id_to_class, class_mapping)
        s_center = eval_condition(model, samples, "center", args.obj_size, device, id_to_class, class_mapping)
        s_corner = eval_condition(model, samples, "corner", args.obj_size, device, id_to_class, class_mapping)
        t_ref = tex_mrr.get(name, float("nan"))
        results[name] = {"full": s_full, "center": s_center, "corner": s_corner, "texture": t_ref}
        print(f"{name:<15} | {s_full:>10.4f} | {s_center:>10.4f} | {s_corner:>10.4f} | {s_corner - s_center:>+9.4f} | {t_ref:>8.4f}")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Plot stimuli + bar comparison
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(13.5, 4.8), dpi=150)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 2.2])

    ex_img = Image.open(samples[0][0])
    sub_gs = gs[0].subgridspec(1, 3, wspace=0.08)
    for i, (pos, title) in enumerate((("full", "Full 224"), ("center", f"Center {args.obj_size}"), ("corner", f"Corner {args.obj_size}"))):
        ax_i = fig.add_subplot(sub_gs[0, i])
        ax_i.imshow(place_in_canvas(ex_img, args.obj_size, pos))
        ax_i.set_title(title, fontsize=8.5)
        ax_i.axis("off")

    ax = fig.add_subplot(gs[1])
    x = np.arange(len(args.models))
    w = 0.2
    ax.bar(x - 1.5 * w, [results[m]["full"] for m in args.models], width=w, label="Shape (full 224)", color="#1f77b4")
    ax.bar(x - 0.5 * w, [results[m]["center"] for m in args.models], width=w, label=f"Shape (center {args.obj_size})", color="#6baed6")
    ax.bar(x + 0.5 * w, [results[m]["corner"] for m in args.models], width=w, label=f"Shape (corner {args.obj_size})", color="#08519c")
    ax.bar(x + 1.5 * w, [results[m]["texture"] for m in args.models], width=w, label="Texture-Sens (ref)", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(args.models, fontsize=9)
    ax.set_ylim(0, 0.95)
    ax.set_ylabel("MRR")
    ax.set_title(f"Effet du décalage vers le bord sur Shape-Sens ({len(samples)} images)")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_PATH)
    plt.close(fig)
    print(f"\nFigure sauvegardée : {FIG_PATH}")


if __name__ == "__main__":
    main()
