import argparse
import csv
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import patches
from matplotlib.colors import PowerNorm
from torch.utils.data import ConcatDataset, DataLoader, Subset

ROOT_DIR = Path(__file__).resolve().parent.parent
RB_DIR = ROOT_DIR / "third_party" / "refined-bias" / "refined_bias"
if str(RB_DIR) not in sys.path:
    sys.path.insert(0, str(RB_DIR))

from utils import load_dataset

try:
    from src.model_interface import get_model
    from src.models_list import ALL_CNN_MODELS
except ImportError:
    from model_interface import get_model
    from models_list import ALL_CNN_MODELS

IMAGES_LIST_PATH = ROOT_DIR / "results" / "erf_images.txt"
ERF_CSV_PATH = ROOT_DIR / "results" / "erf.csv"
FIG_DIR = ROOT_DIR / "results" / "figures"
ALL_MODELS = list(ALL_CNN_MODELS)


def build_erf_loader(list_path: Path = IMAGES_LIST_PATH, n_per_cue: int = 50, seed: int = 42, batch_size: int = 4) -> DataLoader:
    datasets_root = (RB_DIR / "datasets").resolve()
    prev_cwd = os.getcwd()
    try:
        os.chdir(RB_DIR)
        ds_shape = load_dataset("refined_bias_shape").dataset
        ds_tex = load_dataset("refined_bias_texture").dataset
        for ds in (ds_shape, ds_tex):
            ds.samples = [(str(Path(p).resolve()), y) for p, y in ds.samples]
            ds.imgs = ds.samples
    finally:
        os.chdir(prev_cwd)

    if not list_path.is_file():
        rng, selected = random.Random(seed), []
        for ds in (ds_shape, ds_tex):
            rels = [str(Path(p).relative_to(datasets_root)) for p, _ in ds.samples]
            selected.extend(sorted(rng.sample(rels, n_per_cue)))
        list_path.parent.mkdir(parents=True, exist_ok=True)
        list_path.write_text("\n".join(selected) + "\n", encoding="utf-8")

    wanted = {l.strip() for l in list_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    subsets = []
    for ds in (ds_shape, ds_tex):
        idx = [i for i, (p, _) in enumerate(ds.samples) if str(Path(p).relative_to(datasets_root)) in wanted]
        subsets.append(Subset(ds, idx))
    return DataLoader(ConcatDataset(subsets), batch_size=batch_size, shuffle=False)


def forward_last_spatial(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    inner = model.model if hasattr(model, "model") else model
    last_feat = [None]
    hooks = []

    def hook_fn(_m, _i, out):
        if isinstance(out, torch.Tensor) and out.ndim == 4 and out.shape[2] > 1 and out.shape[3] > 1:
            last_feat[0] = out

    for child in inner.children():
        hooks.append(child.register_forward_hook(hook_fn))
        if isinstance(child, (torch.nn.Sequential, torch.nn.ModuleList)):
            hooks.extend(sub.register_forward_hook(hook_fn) for sub in child.children())
    try:
        model(x)
    finally:
        for h in hooks:
            h.remove()
    return last_feat[0]


def compute_erf_map(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, int]:
    model.eval().requires_grad_(False)
    accum = torch.zeros((224, 224), dtype=torch.float64)
    n_total = 0
    for images, _, _ in loader:
        x = images.to(device).requires_grad_(True)
        feat = forward_last_spatial(model, x)
        feat[:, :, feat.shape[2] // 2, feat.shape[3] // 2].sum().backward()
        accum += x.grad.detach().abs().sum(dim=1).sum(dim=0).cpu().to(torch.float64)
        n_total += x.shape[0]
    return (accum / n_total).numpy(), n_total


def erf_radii(erf_map: np.ndarray) -> tuple[float, float]:
    h, w = erf_map.shape
    norm_map = erf_map / erf_map.sum()
    yy, xx = np.indices((h, w))
    cy, cx = round(float((yy * norm_map).sum())), round(float((xx * norm_map).sum()))
    masses = [float(norm_map[max(0, cy - r) : min(h, cy + r + 1), max(0, cx - r) : min(w, cx + r + 1)].sum()) for r in range(max(h, w))]

    def interp(target: float) -> float:
        for r, m in enumerate(masses):
            if m >= target:
                return 0.0 if r == 0 else (r - 1) + (target - masses[r - 1]) / max(m - masses[r - 1], 1e-12)
        return float(len(masses) - 1)
    return interp(0.50), interp(0.90)


def save_erf_heatmap(erf_map: np.ndarray, model_name: str, r50: float, r90: float, out_dir: Path = FIG_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    disp, norm_map = erf_map / max(float(erf_map.max()), 1e-12), erf_map / erf_map.sum()
    yy, xx = np.indices(erf_map.shape)
    cy, cx = float((yy * norm_map).sum()), float((xx * norm_map).sum())
    fig, ax = plt.subplots(figsize=(4.6, 4.2), dpi=150)
    im = ax.imshow(disp, cmap="inferno", norm=PowerNorm(gamma=0.3, vmin=0.0, vmax=1.0))
    for r, color, label in ((r50, "#00e5ff", f"r50={r50:.1f}px"), (r90, "#76ff03", f"r90={r90:.1f}px")):
        ax.add_patch(patches.Rectangle((cx - r, cy - r), 2 * r, 2 * r, fill=False, edgecolor=color, linestyle="--", linewidth=1.3, label=label))
    ax.set_title(f"ERF — {model_name}")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_path = out_dir / f"erf_{model_name}.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def update_erf_csv(csv_path: Path, model_name: str, r50: float, r90: float, n_images: int) -> None:
    rows = {r["model"]: r for r in csv.DictReader(csv_path.open(encoding="utf-8"))} if csv_path.is_file() else {}
    rows[model_name] = {"model": model_name, "erf_r50_px": f"{r50:.2f}", "erf_r90_px": f"{r90:.2f}", "n_images": str(n_images)}
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "erf_r50_px", "erf_r90_px", "n_images"])
        writer.writeheader()
        writer.writerows(rows.values())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--check", action="store_true", help="Contrôle BagNet/ResNet, n'écrit aucun fichier.")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.check and args.plot:
        parser.error("--check n'écrit aucun fichier : --plot n'y est pas disponible.")

    check_models = ["bagnet9", "bagnet17", "bagnet33", "resnet18", "resnet50", "resnet152"]
    target_models = ALL_MODELS if args.all else (check_models if args.check else args.models)
    if not target_models:
        parser.error("Spécifiez des modèles, --check ou --all.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = build_erf_loader()
    plot_set = set(target_models) if args.plot else set()
    res: dict[str, tuple[float, float]] = {}

    for name in target_models:
        model = get_model(name, device=device)
        erf_map, n_img = compute_erf_map(model, loader, device=device)
        r50, r90 = erf_radii(erf_map)
        if not args.check:
            update_erf_csv(ERF_CSV_PATH, name, r50, r90, n_img)
        res[name] = (r50, r90)
        print(f"{name:<15} | erf_r50_px={r50:6.2f} | erf_r90_px={r90:6.2f} | n={n_img}")
        if name in plot_set:
            save_erf_heatmap(erf_map, name, r50, r90)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if args.check:
        assert res["bagnet9"][1] < res["bagnet17"][1] < res["bagnet33"][1]
        assert res["resnet152"][1] > res["resnet50"][1]
        print("OK : BagNet(9) < BagNet(17) < BagNet(33) et ResNet-152 > ResNet-50.")


if __name__ == "__main__":
    main()
