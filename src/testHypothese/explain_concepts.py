from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.models import ConvNeXt_Tiny_Weights

try:
    from src.model_interface import get_model
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from model_interface import get_model

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
RB_DATASETS = ROOT_DIR / "third_party" / "refined-bias" / "refined_bias" / "datasets"
OUT_DIR = ROOT_DIR / "results" / "figures" / "concepts"

DEFAULT_MODELS = ["bagnet17", "resnet50", "replknet31b", "unireplknet_t"]
DEFAULT_IMAGES = [
    RB_DATASETS / "refined_bias_shape" / "clock" / "clock_0.png",
    RB_DATASETS / "refined_bias_shape" / "balloon" / "balloon_0.png",
    RB_DATASETS / "refined_bias_texture" / "zebra" / "4x4_zebra_0.png",
    RB_DATASETS / "refined_bias_texture" / "elephant" / "4x4_elephant_0.png",
]

PREPROCESS = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
])


def load_image_tensor(path: Path) -> tuple[np.ndarray, torch.Tensor]:
    pil_img = Image.open(path).convert("RGB")
    tensor = PREPROCESS(pil_img)
    img_np = tensor.permute(1, 2, 0).numpy()
    return img_np, tensor.unsqueeze(0)


def compute_gradcam(
    model: torch.nn.Module,
    x: torch.Tensor,
    target_class: int | None = None,
) -> tuple[np.ndarray, int, float]:
    model.eval().requires_grad_(False)
    inner = model.model if hasattr(model, "model") else model
    last_feat: list[torch.Tensor | None] = [None]
    hooks = []

    def hook_fn(_m, _i, out):
        if isinstance(out, torch.Tensor) and out.ndim == 4 and out.shape[2] > 1 and out.shape[3] > 1:
            last_feat[0] = out

    for child in inner.children():
        hooks.append(child.register_forward_hook(hook_fn))
        if isinstance(child, (torch.nn.Sequential, torch.nn.ModuleList)):
            hooks.extend(sub.register_forward_hook(hook_fn) for sub in child.children())

    x_in = x.clone().detach().requires_grad_(True)
    try:
        logits = model(x_in)
        feat = last_feat[0]
        feat.retain_grad()
        probs = torch.softmax(logits, dim=1)
        cls_idx = int(logits.argmax(dim=1).item()) if target_class is None else target_class
        conf = float(probs[0, cls_idx].item())
        model.zero_grad(set_to_none=True)
        logits[0, cls_idx].backward()
    finally:
        for h in hooks:
            h.remove()

    weights = feat.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * feat.detach()).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
    cam_np = cam.squeeze().cpu().numpy()
    cam_np = cam_np / max(float(cam_np.max()), 1e-8)
    return cam_np, cls_idx, conf


def compute_smoothgrad(
    model: torch.nn.Module,
    x: torch.Tensor,
    target_class: int | None = None,
    n_samples: int = 16,
    noise_std: float = 0.08,
) -> tuple[np.ndarray, int, float]:
    model.eval().requires_grad_(False)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        cls_idx = int(logits.argmax(dim=1).item()) if target_class is None else target_class
        conf = float(probs[0, cls_idx].item())

    accum = torch.zeros(x.shape[-2:], device=x.device)
    for _ in range(n_samples):
        noisy = (x + noise_std * torch.randn_like(x)).clamp(0.0, 1.0).detach().requires_grad_(True)
        out = model(noisy)
        out[0, cls_idx].backward()
        accum += noisy.grad.detach().abs().sum(dim=1).squeeze(0)

    sal = (accum / n_samples).cpu().numpy()
    p99 = float(np.percentile(sal, 99))
    sal = np.clip(sal / max(p99, 1e-8), 0.0, 1.0)
    return sal, cls_idx, conf


def render_comparison(
    models: list[str],
    image_paths: list[Path],
    out_dir: Path = OUT_DIR,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    categories = ConvNeXt_Tiny_Weights.IMAGENET1K_V1.meta["categories"]

    loaded_imgs = [load_image_tensor(p) for p in image_paths]
    cam_grid: dict[str, list[tuple[np.ndarray, str]]] = {m: [] for m in models}
    sal_grid: dict[str, list[tuple[np.ndarray, str]]] = {m: [] for m in models}

    for model_name in models:
        model = get_model(model_name, device=device)
        for _, tensor in loaded_imgs:
            x = tensor.to(device)
            cam, cls_idx, conf = compute_gradcam(model, x)
            sal, _, _ = compute_smoothgrad(model, x, target_class=cls_idx)
            label = f"{categories[cls_idx]} ({conf:.0%})"
            cam_grid[model_name].append((cam, label))
            sal_grid[model_name].append((sal, label))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    n_rows, n_cols = len(image_paths), len(models) + 1

    # 1. Grad-CAM overlay grid
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.3 * n_rows), dpi=150)
    axes = np.atleast_2d(axes)
    for r, (path, (img_np, _)) in enumerate(zip(image_paths, loaded_imgs)):
        axes[r, 0].imshow(img_np)
        axes[r, 0].set_title(path.stem, fontsize=9)
        axes[r, 0].axis("off")
        for c, m in enumerate(models, start=1):
            cam, pred_lbl = cam_grid[m][r]
            axes[r, c].imshow(img_np)
            axes[r, c].imshow(cam, cmap="jet", alpha=0.45)
            title = f"{m}\n{pred_lbl}" if r == 0 else pred_lbl
            axes[r, c].set_title(title, fontsize=8.5)
            axes[r, c].axis("off")
    fig.suptitle("Grad-CAM — Zones utilisées par chaque modèle", fontsize=12)
    fig.tight_layout()
    cam_path = out_dir / "gradcam_comparison.png"
    fig.savefig(cam_path)
    plt.close(fig)

    # 2. SmoothGrad pixel saliency grid
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.3 * n_rows), dpi=150)
    axes = np.atleast_2d(axes)
    for r, (path, (img_np, _)) in enumerate(zip(image_paths, loaded_imgs)):
        axes[r, 0].imshow(img_np)
        axes[r, 0].set_title(path.stem, fontsize=9)
        axes[r, 0].axis("off")
        for c, m in enumerate(models, start=1):
            sal, pred_lbl = sal_grid[m][r]
            axes[r, c].imshow(sal, cmap="inferno")
            title = f"{m}\n{pred_lbl}" if r == 0 else pred_lbl
            axes[r, c].set_title(title, fontsize=8.5)
            axes[r, c].axis("off")
    fig.suptitle("SmoothGrad — Attribution pixel (contours vs textures)", fontsize=12)
    fig.tight_layout()
    sal_path = out_dir / "smoothgrad_comparison.png"
    fig.savefig(sal_path)
    plt.close(fig)

    return cam_path, sal_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--images", nargs="+", type=Path, default=None)
    args = parser.parse_args()

    if args.images:
        img_paths = args.images
    else:
        img_paths = []
        for p in DEFAULT_IMAGES:
            if p.is_file():
                img_paths.append(p)
            else:
                img_paths.append(sorted(p.parent.glob("*.png"))[0])

    cam_path, sal_path = render_comparison(args.models, img_paths)
    print(f"Grad-CAM   -> {cam_path}")
    print(f"SmoothGrad -> {sal_path}")


if __name__ == "__main__":
    main()
