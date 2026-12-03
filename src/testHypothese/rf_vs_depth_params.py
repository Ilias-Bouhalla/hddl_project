from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, rankdata, spearmanr, t as student_t

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
RANKS_CSV = ROOT_DIR / "results" / "ranks.csv"
ERF_CSV = ROOT_DIR / "results" / "erf.csv"
FIG_DIR = ROOT_DIR / "results" / "figures" / "hypotheses"

# Metadata: (family, recipe, depth_layers, params_M, paper_rf)
MODEL_META: dict[str, dict[str, object]] = {
    "bagnet9":       {"family": "bagnet",    "recipe": "tv1",    "depth": 50,  "params_M": 15.69, "paper_rf": 9},
    "bagnet17":      {"family": "bagnet",    "recipe": "tv1",    "depth": 50,  "params_M": 16.21, "paper_rf": 17},
    "bagnet33":      {"family": "bagnet",    "recipe": "tv1",    "depth": 50,  "params_M": 18.31, "paper_rf": 33},
    "alexnet":       {"family": "alexnet",   "recipe": "tv1",    "depth": 8,   "params_M": 61.10, "paper_rf": 167},
    "vgg11_bn":      {"family": "vgg",       "recipe": "tv1",    "depth": 11,  "params_M": 132.86,"paper_rf": 150},
    "vgg16":         {"family": "vgg",       "recipe": "tv1",    "depth": 16,  "params_M": 138.36,"paper_rf": 212},
    "vgg16_bn":      {"family": "vgg",       "recipe": "tv1",    "depth": 16,  "params_M": 138.37,"paper_rf": 212},
    "vgg19_bn":      {"family": "vgg",       "recipe": "tv1",    "depth": 19,  "params_M": 143.68,"paper_rf": 268},
    "resnet18":      {"family": "resnet",    "recipe": "tv1",    "depth": 18,  "params_M": 11.69, "paper_rf": 435},
    "resnet34":      {"family": "resnet",    "recipe": "tv1",    "depth": 34,  "params_M": 21.80, "paper_rf": 899},
    "resnet50":      {"family": "resnet",    "recipe": "tv1",    "depth": 50,  "params_M": 25.56, "paper_rf": 427},
    "resnet101":     {"family": "resnet",    "recipe": "tv1",    "depth": 101, "params_M": 44.55, "paper_rf": 971},
    "resnet152":     {"family": "resnet",    "recipe": "tv1",    "depth": 152, "params_M": 60.19, "paper_rf": 1451},
    "inception_v3":        {"family": "inception", "recipe": "tv1",    "depth": 48,  "params_M": 27.16, "paper_rf": 1311},
    "resnet50.a1_in1k":    {"family": "resnet",    "recipe": "modern", "depth": 50,  "params_M": 25.56, "paper_rf": 427},
    "convnext_tiny.fb_in1k":{"family": "large_k",  "recipe": "modern", "depth": 28,  "params_M": 28.59, "paper_rf": np.nan},
    "unireplknet_t":       {"family": "large_k",   "recipe": "modern", "depth": 31,  "params_M": 31.69, "paper_rf": np.nan},
    "replknet31b":         {"family": "large_k",   "recipe": "modern", "depth": 31,  "params_M": 79.86, "paper_rf": np.nan},
}

FAMILY_COLORS = {
    "bagnet": "#d62728",
    "alexnet": "#ff7f0e",
    "vgg": "#2ca02c",
    "resnet": "#1f77b4",
    "inception": "#9467bd",
    "large_k": "#e377c2",
}


def load_merged_data(ranks_csv: Path = RANKS_CSV, erf_csv: Path = ERF_CSV) -> pd.DataFrame:
    ranks = pd.read_csv(ranks_csv)
    ranks["rr"] = 1.0 / ranks["rank"].astype(float)
    mrr = ranks.groupby(["model", "cue"])["rr"].mean().unstack("cue").reset_index()
    mrr = mrr.rename(columns={"shape": "shape_mrr", "texture": "texture_mrr"})
    mrr["shape_pref"] = mrr["shape_mrr"] / (mrr["shape_mrr"] + mrr["texture_mrr"])

    erf = pd.read_csv(erf_csv)[["model", "erf_r50_px", "erf_r90_px"]]
    meta = pd.DataFrame.from_dict(MODEL_META, orient="index").reset_index().rename(columns={"index": "model"})
    df = mrr.merge(erf, on="model", how="inner").merge(meta, on="model", how="inner")
    df["log_params"] = np.log10(df["params_M"])
    df["is_modern"] = (df["recipe"] == "modern").astype(int)
    return df


def partial_spearman(df: pd.DataFrame, x_col: str, y_col: str, control_cols: list[str]) -> tuple[float, float]:
    sub = df[[x_col, y_col] + control_cols].dropna()
    n, k = len(sub), len(control_cols)
    rx = rankdata(sub[x_col].to_numpy())
    ry = rankdata(sub[y_col].to_numpy())
    Z = np.column_stack([np.ones(n)] + [rankdata(sub[c].to_numpy()) for c in control_cols])

    res_x = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    res_y = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    r, _ = pearsonr(res_x, res_y)
    dof = n - 2 - k
    if dof <= 0 or abs(r) >= 1.0:
        return float(r), 0.0
    t_stat = r * np.sqrt(dof / max(1.0 - r * r, 1e-12))
    p_val = float(2.0 * student_t.sf(abs(t_stat), df=dof))
    return float(r), p_val


def test_h1_depth_rf_erf(df: pd.DataFrame, out_dir: Path) -> None:
    tv1 = df[df["recipe"] == "tv1"].copy()
    print("\n=== HYPOTHÈSE 1 : Profondeur vs RF théorique vs ERF ===")
    for label, sub in (("Tous les modèles (n=16)", df), ("Recette tv1 homogène (n=14)", tv1)):
        print(f"\n-- {label} --")
        for col in ("depth", "paper_rf", "erf_r50_px", "erf_r90_px", "params_M"):
            valid = sub[[col, "shape_mrr", "texture_mrr"]].dropna()
            if len(valid) < 4:
                continue
            rs, ps = spearmanr(valid[col], valid["shape_mrr"])
            rt, pt = spearmanr(valid[col], valid["texture_mrr"])
            print(f"  Spearman {col:<11} -> Shape: rho={rs:+.3f} (p={ps:.2e}) | Texture: rho={rt:+.3f} (p={pt:.2e})")

    print("\n-- Corrélations partielles sur tv1 (n=14, recette contrôlée) --")
    for col, ctrls in (
        ("paper_rf",   ["depth", "params_M"]),
        ("erf_r90_px", ["depth", "params_M"]),
        ("erf_r50_px", ["depth", "params_M"]),
        ("depth",      ["erf_r90_px", "params_M"]),
        ("params_M",   ["erf_r90_px", "depth"]),
    ):
        rs, ps = partial_spearman(tv1, col, "shape_mrr", ctrls)
        rt, pt = partial_spearman(tv1, col, "texture_mrr", ctrls)
        print(f"  Partial {col:<10} | {','.join(ctrls):<19} -> Shape: rho={rs:+.3f} (p={ps:.2e}) | Texture: rho={rt:+.3f} (p={pt:.2e})")

    # Plot 1: 3 panels (depth, paper_rf, erf_r90_px)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=150)
    specs = [
        ("depth", "Profondeur (couches)", True),
        ("paper_rf", "RF théorique (px, log)", True),
        ("erf_r90_px", "ERF r90 (px)", False),
    ]
    for ax, (col, xlabel, use_log) in zip(axes, specs):
        sub = df.dropna(subset=[col])
        for fam, grp in sub.groupby("family"):
            ax.scatter(grp[col], grp["shape_mrr"], color=FAMILY_COLORS[fam], s=70, label=fam, edgecolors="white", zorder=3)
            ax.scatter(grp[col], grp["texture_mrr"], color=FAMILY_COLORS[fam], s=45, marker="^", alpha=0.55, zorder=2)
        for _, r in sub.iterrows():
            ax.annotate(r["model"], (r[col], r["shape_mrr"]), xytext=(4, 3), textcoords="offset points", fontsize=7)
        if use_log:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("MRR (● Shape | ▲ Texture)")
        ax.set_ylim(0.0, 0.95)
        ax.grid(True, linestyle=":", alpha=0.45)

    # Highlight fixed-depth=50 BagNet -> ResNet-50 trajectory in ERF panel
    d50 = df[df["model"].isin(["bagnet9", "bagnet17", "bagnet33", "resnet50"])].sort_values("erf_r90_px")
    axes[2].plot(d50["erf_r90_px"], d50["shape_mrr"], "--", color="#333333", alpha=0.6, linewidth=1.2)
    axes[0].legend(fontsize=7.5, loc="lower right")
    fig.suptitle("H1 : Impact de la profondeur vs RF théorique vs ERF sur Shape/Texture-Sens", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "h1_depth_vs_rf_vs_erf.png")
    plt.close(fig)


def test_h2_iso_params(df: pd.DataFrame, out_dir: Path) -> None:
    brackets = [
        ("10–35M (légers)", (10, 35)),
        ("40–85M (moyens)", (40, 85)),
        ("130–145M (VGG)",  (130, 150)),
    ]
    print("\n=== HYPOTHÈSE 2 : Comparaison à nombre de paramètres équivalent ===")
    for title, (lo, hi) in brackets:
        sub = df[(df["params_M"] >= lo) & (df["params_M"] <= hi)].sort_values("erf_r90_px")
        print(f"\n-- Tranche {title} --")
        for _, r in sub.iterrows():
            print(
                f"  {r['model']:<14} | params={r['params_M']:6.1f}M | depth={int(r['depth']):3d} "
                f"| r90={r['erf_r90_px']:6.1f}px | Shape={r['shape_mrr']:.4f} | Texture={r['texture_mrr']:.4f} | recipe={r['recipe']}"
            )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    # Left: Shape-Sens vs params_M colored by ERF r90
    sc = ax1.scatter(df["params_M"], df["shape_mrr"], c=df["erf_r90_px"], cmap="plasma", s=95, edgecolors="black", linewidth=0.6, zorder=3)
    for _, r in df.iterrows():
        ax1.annotate(r["model"], (r["params_M"], r["shape_mrr"]), xytext=(4, 4), textcoords="offset points", fontsize=7.5)
    for _, (lo, hi) in brackets:
        ax1.axvspan(lo, hi, color="gray", alpha=0.08)
    ax1.set_xscale("log")
    ax1.set_xlabel("Nombre de paramètres (M, échelle log)")
    ax1.set_ylabel("Shape-Sens (MRR)")
    ax1.set_title("Shape-Sens vs Paramètres (couleur = ERF r90)")
    ax1.grid(True, which="both", linestyle=":", alpha=0.45)
    fig.colorbar(sc, ax=ax1, label="ERF r90 (px)")

    # Right: Iso-param pairs/groups sorted by ERF
    iso_models = ["bagnet9", "bagnet17", "bagnet33", "resnet50", "inception_v3", "unireplknet_t",
                  "alexnet", "resnet152", "replknet31b", "vgg11_bn", "vgg16_bn", "vgg19_bn"]
    sub = df.set_index("model").loc[iso_models].reset_index()
    y = np.arange(len(sub))
    ax2.barh(y - 0.18, sub["shape_mrr"], height=0.35, label="Shape-Sens", color="#1f77b4")
    ax2.barh(y + 0.18, sub["texture_mrr"], height=0.35, label="Texture-Sens", color="#ff7f0e")
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"{r['model']} ({r['params_M']:.0f}M, r90={r['erf_r90_px']:.0f})" for _, r in sub.iterrows()], fontsize=8)
    ax2.axhline(5.5, color="gray", linestyle="--", linewidth=0.9)
    ax2.axhline(8.5, color="gray", linestyle="--", linewidth=0.9)
    ax2.set_xlim(0, 0.95)
    ax2.set_xlabel("MRR")
    ax2.set_title("Comparaisons iso-paramètres (triées par ERF dans chaque tranche)")
    ax2.grid(True, axis="x", linestyle=":", alpha=0.45)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "h2_iso_params_rf.png")
    plt.close(fig)


def plot_partial_summary(df: pd.DataFrame, out_dir: Path) -> None:
    tv1 = df[df["recipe"] == "tv1"].copy()
    items = [
        ("RF théorique\n(brut)", spearmanr(tv1["paper_rf"], tv1["shape_mrr"])[0], spearmanr(tv1["paper_rf"], tv1["texture_mrr"])[0]),
        ("RF théorique\n(| depth, params)", partial_spearman(tv1, "paper_rf", "shape_mrr", ["depth", "params_M"])[0], partial_spearman(tv1, "paper_rf", "texture_mrr", ["depth", "params_M"])[0]),
        ("ERF r90\n(| depth, params)", partial_spearman(tv1, "erf_r90_px", "shape_mrr", ["depth", "params_M"])[0], partial_spearman(tv1, "erf_r90_px", "texture_mrr", ["depth", "params_M"])[0]),
        ("Profondeur\n(| ERF, params)", partial_spearman(tv1, "depth", "shape_mrr", ["erf_r90_px", "params_M"])[0], partial_spearman(tv1, "depth", "texture_mrr", ["erf_r90_px", "params_M"])[0]),
        ("Paramètres\n(| ERF, depth)", partial_spearman(tv1, "params_M", "shape_mrr", ["erf_r90_px", "depth"])[0], partial_spearman(tv1, "params_M", "texture_mrr", ["erf_r90_px", "depth"])[0]),
    ]

    labels = [x[0] for x in items]
    s_vals = [x[1] for x in items]
    t_vals = [x[2] for x in items]

    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=150)
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w / 2, s_vals, width=w, label="Shape-Sens", color="#1f77b4")
    ax.bar(x + w / 2, t_vals, width=w, label="Texture-Sens", color="#ff7f0e")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel("Corrélation de Spearman (ρ)")
    ax.set_title("Corrélations brutes vs partielles sur les 14 CNN à recette tv1 homogène")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "h1_h2_partial_correlations.png")
    plt.close(fig)


def test_h3_recipe_and_rf_vs_erf(df: pd.DataFrame, out_dir: Path) -> None:
    print("\n=== HYPOTHÈSE 3 : Impact de la recette d'entraînement (tv1 vs modern) & RF vs ERF ===")
    tv1 = df[df["is_modern"] == 0]
    mod = df[df["is_modern"] == 1]

    for col, label in (("shape_mrr", "Shape-Sens"), ("texture_mrr", "Texture-Sens"), ("shape_pref", "Shape-Pref")):
        r_p, p_p = pearsonr(df["is_modern"], df[col])
        r_s, p_s = spearmanr(df["is_modern"], df[col])
        _, p_u = mannwhitneyu(mod[col], tv1[col], alternative="two-sided")
        print(
            f"  Recette -> {label:<12}: tv1={tv1[col].mean():.4f} vs modern={mod[col].mean():.4f} "
            f"| Pearson r={r_p:+.3f} (p={p_p:.2e}) | Spearman rho={r_s:+.3f} (p={p_s:.2e}) | MW-U p={p_u:.2e}"
        )

    print("\n-- Corrélations partielles sur TOUS les modèles (n=18, en contrôlant la recette) --")
    for col, ctrls in (
        ("is_modern",  ["erf_r90_px", "depth", "params_M"]),
        ("erf_r90_px", ["is_modern", "depth", "params_M"]),
        ("erf_r50_px", ["is_modern", "depth", "params_M"]),
        ("paper_rf",   ["is_modern", "depth", "params_M"]),
    ):
        rs, ps = partial_spearman(df, col, "shape_mrr", ctrls)
        rt, pt = partial_spearman(df, col, "texture_mrr", ctrls)
        print(f"  Partial {col:<10} | {','.join(ctrls):<28} -> Shape: rho={rs:+.3f} (p={ps:.2e}) | Texture: rho={rt:+.3f} (p={pt:.2e})")

    # Plot: left = recipe vs large-kernel breakdown, right = ERF vs Shape-Sens by recipe
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=150)

    order = ["resnet50", "resnet50.a1_in1k", "replknet31b", "convnext_tiny.fb_in1k", "unireplknet_t"]
    sub = df.set_index("model").loc[order].reset_index()
    x = np.arange(len(sub))
    w = 0.35
    ax1.bar(x - w / 2, sub["shape_mrr"], width=w, label="Shape-Sens", color="#1f77b4")
    ax1.bar(x + w / 2, sub["texture_mrr"], width=w, label="Texture-Sens", color="#ff7f0e")
    ax1.axvline(0.5, color="gray", linestyle="--", linewidth=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["ResNet-50\n(tv1, 3×3)", "ResNet-50\n(A1, 3×3)", "RepLKNet-31B\n(mod, 31×31)", "ConvNeXt-T\n(mod, 7×7)", "UniRepLKNet-T\n(mod, 13×13)"], fontsize=8)
    ax1.set_ylim(0, 0.98)
    ax1.set_ylabel("MRR")
    ax1.set_title("Effet recette (tv1 → A1) vs grands noyaux")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax1.legend(fontsize=8.5)

    for rec, color, marker, lbl in (("tv1", "#1f77b4", "o", "Recette tv1 (n=14)"), ("modern", "#e377c2", "s", "Recette moderne (n=4)")):
        grp = df[df["recipe"] == rec]
        ax2.scatter(grp["erf_r90_px"], grp["shape_mrr"], color=color, marker=marker, s=85, label=lbl, edgecolors="white", zorder=3)
    for _, r in df.iterrows():
        if r["model"] in {"bagnet9", "bagnet33", "vgg11_bn", "vgg19_bn", "resnet50", "resnet152", "inception_v3", "resnet50.a1_in1k", "convnext_tiny.fb_in1k", "replknet31b", "unireplknet_t"}:
            ax2.annotate(r["model"], (r["erf_r90_px"], r["shape_mrr"]), xytext=(4, 3), textcoords="offset points", fontsize=7.5)
    ax2.set_xlabel("ERF r90 (px)")
    ax2.set_ylabel("Shape-Sens (MRR)")
    ax2.set_ylim(0, 0.96)
    ax2.set_title("ERF r90 vs Shape-Sens : séparation par recette")
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(fontsize=8.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_dir / "h3_recipe_and_rf_vs_erf.png")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = load_merged_data()
    test_h1_depth_rf_erf(df, FIG_DIR)
    test_h2_iso_params(df, FIG_DIR)
    test_h3_recipe_and_rf_vs_erf(df, FIG_DIR)
    plot_partial_summary(df, FIG_DIR)
    print(f"\nFigures sauvegardées dans : {FIG_DIR}")


if __name__ == "__main__":
    main()
