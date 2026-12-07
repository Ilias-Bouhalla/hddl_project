"""
Ce fichier permet de produire les figures
en tirant les résultats de ranks.csv


le champ réceptif est le théorique pris depuis le papier Refined Bias.
"""

from __future__ import annotations

import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

try:
    from src.models_list import ALL_CNN_MODELS, PAPER_CNN_MODELS
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from models_list import ALL_CNN_MODELS, PAPER_CNN_MODELS

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
RANKS_CSV = ROOT_DIR / "results" / "ranks.csv"
OUT_DIR = ROOT_DIR / "doc" / "illustration" / "ranks"

FAMILY_COLORS = {
    "bagnet": "#d62728",
    "alexnet": "#ff7f0e",
    "vgg": "#2ca02c",
    "resnet": "#1f77b4",
    "inception": "#9467bd",
    "depthwise_3x3": "#17becf",
    "large_k": "#e377c2",
}


def load_ranks_df(csv_path: str | Path = RANKS_CSV) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["rr"] = 1.0 / df["rank"].astype(float)
    df["family"] = df["model"].map(
        lambda m: ALL_CNN_MODELS.get(m, {}).get("family", "other")
    )
    df["paper_rf"] = df["model"].map(
        lambda m: PAPER_CNN_MODELS.get(m, {}).get("paper_rf", np.nan)
    )
    return df


def compute_mrr(csv_path: str | Path = RANKS_CSV) -> dict[str, dict[str, float]]:
    df = load_ranks_df(csv_path)
    grouped = df.groupby(["model", "cue"], sort=False)["rr"].mean().unstack("cue")
    results: dict[str, dict[str, float]] = {}
    for model, row in grouped.iterrows():
        shape_mrr = float(row.get("shape", np.nan))
        texture_mrr = float(row.get("texture", np.nan))
        denom = shape_mrr + texture_mrr
        results[str(model)] = {
            "shape_mrr": shape_mrr,
            "texture_mrr": texture_mrr,
            "shape_pref": shape_mrr / denom if denom > 0 else float("nan"),
            "texture_pref": texture_mrr / denom if denom > 0 else float("nan"),
        }
    return results


def plot_shape_vs_texture(df: pd.DataFrame, out_dir: Path) -> Path:
    summary = df.groupby(["model", "cue"], as_index=False)["rr"].mean()
    piv = summary.pivot(index="model", columns="cue", values="rr").reset_index()
    piv["family"] = piv["model"].map(
        lambda m: ALL_CNN_MODELS.get(m, {}).get("family", "other")
    )

    fig, ax = plt.subplots(figsize=(8, 6.5), dpi=150)
    for family, sub in piv.groupby("family"):
        ax.scatter(
            sub["shape"],
            sub["texture"],
            s=90,
            color=FAMILY_COLORS.get(family, "#7f7f7f"),
            label=family.capitalize(),
            edgecolors="white",
            linewidth=0.8,
            zorder=3,
        )

    offsets = {
        "resnet50": (-42, 6),
        "resnet34": (6, -9),
        "resnet18": (6, 4),
        "replknet31b": (-58, 7),
        "convnext_tiny.fb_in1k": (-75, -13),
        "unireplknet_t": (-55, -13),
        "mobilenetv3_large_100.ra_in1k": (5, 7),
        "mobilenet_v2": (-62, -12),
        "legacy_xception": (-78, -11),
        "resnet50.a1_in1k": (-98, -3),
    }
    for _, row in piv.iterrows():
        ax.annotate(
            row["model"],
            (row["shape"], row["texture"]),
            xytext=offsets.get(row["model"], (5, 4)),
            textcoords="offset points",
            fontsize=8,
            alpha=0.9,
        )

    lims = [0.0, 0.9]
    ax.plot(lims, lims, "--", color="gray", alpha=0.6, label="Équilibre (Shape = Texture)")
    ax.set_xlim(lims)
    ax.set_ylim(0.35, 0.9)
    ax.set_xlabel("Shape-Sens (MRR sur refined_bias_shape)")
    ax.set_ylabel("Texture-Sens (MRR sur refined_bias_texture)")
    ax.set_title("Sensibilité Forme vs Texture par modèle (REFINED-BIAS)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()

    out_path = out_dir / "01_shape_vs_texture_mrr.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_mrr_bars_and_rf(df: pd.DataFrame, out_dir: Path) -> Path:
    summary = df.groupby(["model", "cue"], as_index=False)["rr"].mean()
    piv = summary.pivot(index="model", columns="cue", values="rr")
    piv["rf"] = [PAPER_CNN_MODELS.get(m, {}).get("paper_rf", np.nan) for m in piv.index]
    piv["family"] = [ALL_CNN_MODELS.get(m, {}).get("family", "other") for m in piv.index]
    piv = piv.sort_values("shape", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=150)

    y = np.arange(len(piv))
    h = 0.38
    ax1.barh(y - h / 2, piv["shape"], height=h, label="Shape-Sens", color="#1f77b4")
    ax1.barh(y + h / 2, piv["texture"], height=h, label="Texture-Sens", color="#ff7f0e")
    ax1.set_yticks(y)
    ax1.set_yticklabels(piv.index, fontsize=9)
    ax1.set_xlim(0, 0.9)
    ax1.set_xlabel("MRR")
    ax1.set_title("Scores MRR par modèle (triés par Shape-Sens)")
    ax1.grid(True, axis="x", linestyle=":", alpha=0.5)
    ax1.legend()

    valid = piv.dropna(subset=["rf"])
    rho_s, p_s = spearmanr(valid["rf"], valid["shape"])
    rho_t, p_t = spearmanr(valid["rf"], valid["texture"])

    ax2.scatter(
        valid["rf"],
        valid["shape"],
        color="#1f77b4",
        s=75,
        label=f"Shape-Sens (ρ={rho_s:.2f}, p={p_s:.1e})",
        zorder=3,
    )
    ax2.scatter(
        valid["rf"],
        valid["texture"],
        color="#ff7f0e",
        marker="^",
        s=75,
        label=f"Texture-Sens (ρ={rho_t:.2f}, p={p_t:.1e})",
        zorder=3,
    )
    for model_name, row in valid.iterrows():
        ax2.annotate(
            model_name,
            (row["rf"], row["shape"]),
            xytext=(4, 3),
            textcoords="offset points",
            fontsize=7.5,
            color="#1f77b4",
        )

    ax2.set_xscale("log")
    ax2.set_xlabel("Champ réceptif théorique (px, échelle log)")
    ax2.set_ylabel("MRR")
    ax2.set_ylim(0, 0.9)
    ax2.set_title("Corrélation entre champ réceptif et sensibilité")
    ax2.grid(True, which="both", linestyle=":", alpha=0.45)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    out_path = out_dir / "02_mrr_by_model_and_rf.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_texture_by_grid(df: pd.DataFrame, out_dir: Path) -> Path:
    tex = df[df["cue"] == "texture"].copy()
    tex["grid_int"] = tex["grid"].astype(int)
    grid_mrr = (
        tex.groupby(["model", "family", "grid_int"], as_index=False)["rr"]
        .mean()
        .sort_values("grid_int")
    )

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
    grids = [4, 8, 16, 32]
    for model_name, sub in grid_mrr.groupby("model", sort=False):
        family = sub["family"].iloc[0]
        ax.plot(
            sub["grid_int"],
            sub["rr"],
            marker="o",
            linewidth=1.8,
            alpha=0.85,
            color=FAMILY_COLORS.get(family, "#7f7f7f"),
            label=f"{model_name} ({family})",
        )

    ax.set_xscale("log", base=2)
    ax.set_xticks(grids)
    ax.set_xticklabels([f"{g}×{g}" for g in grids])
    ax.set_ylim(0.1, 1.0)
    ax.set_xlabel("Taille de la grille de patchs")
    ax.set_ylabel("Texture-Sens (MRR)")
    ax.set_title("Texture-Sens par taille de grille (artefact de mélange de patchs)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8, frameon=True)
    fig.tight_layout()

    out_path = out_dir / "03_texture_by_grid.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_classwise_heatmap(df: pd.DataFrame, out_dir: Path) -> Path:
    model_order = (
        df[df["cue"] == "shape"]
        .groupby("model")["rr"]
        .mean()
        .sort_values()
        .index.tolist()
    )

    fig, axes = plt.subplots(2, 1, figsize=(12, 8.5), dpi=150)
    for ax, cue, title in (
        (axes[0], "shape", "MRR par classe — Shape"),
        (axes[1], "texture", "MRR par classe — Texture"),
    ):
        sub = df[df["cue"] == cue]
        piv = sub.groupby(["cls", "model"])["rr"].mean().unstack("model")[model_order]
        im = ax.imshow(piv.values, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
        ax.set_yticks(np.arange(len(piv.index)))
        ax.set_yticklabels(piv.index, fontsize=9)
        ax.set_xticks(np.arange(len(model_order)))
        ax.set_xticklabels(model_order, rotation=35, ha="right", fontsize=8.5)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label="MRR")

    fig.tight_layout()
    out_path = out_dir / "04_classwise_mrr_heatmap.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_all_figures(
    csv_path: str | Path = RANKS_CSV, out_dir: str | Path = OUT_DIR
) -> list[Path]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    df = load_ranks_df(csv_path)
    return [
        plot_shape_vs_texture(df, out_path),
        plot_mrr_bars_and_rf(df, out_path),
        plot_texture_by_grid(df, out_path),
        plot_classwise_heatmap(df, out_path),
    ]


def main() -> None:
    results = compute_mrr()
    print(
        f"{'Modèle':<16} | {'Shape-Sens (MRR)':>16} | {'Texture-Sens (MRR)':>18} | {'Shape-Pref':>10}"
    )
    print("-" * 70)
    for model, m in results.items():
        print(
            f"{model:<16} | {m['shape_mrr']:>16.4f} | {m['texture_mrr']:>18.4f} | {m['shape_pref']:>10.4f}"
        )

    paths = generate_all_figures()
    print("\nFigures générées :")
    for p in paths:
        print(f" - {p}")


if __name__ == "__main__":
    main()
