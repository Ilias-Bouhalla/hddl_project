from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, rankdata, spearmanr
from scipy.stats import t as student_t

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models_list import ALL_CNN_MODELS

RANKS_CSV = ROOT_DIR / "results" / "ranks.csv"
ERF_CSV = ROOT_DIR / "results" / "erf.csv"
META_CSV = ROOT_DIR / "results" / "meta.csv"
FIG_DIR = ROOT_DIR / "results" / "figures" / "hypotheses"
SUMMARY_CSV = ROOT_DIR / "results" / "models_summary.csv"
SUMMARY_MD = ROOT_DIR / "results" / "models_summary.md"

FAMILY_COLORS = {
    "bagnet": "#d62728",
    "alexnet": "#ff7f0e",
    "vgg": "#2ca02c",
    "resnet": "#1f77b4",
    "inception": "#9467bd",
    "depthwise_3x3": "#17becf",
    "large_k": "#e377c2",
}


def load_merged_data(
    ranks_csv: Path = RANKS_CSV,
    erf_csv: Path = ERF_CSV,
    meta_csv: Path = META_CSV,
) -> pd.DataFrame:
    ranks = pd.read_csv(ranks_csv)
    ranks["rr"] = 1.0 / ranks["rank"].astype(float)
    mrr = ranks.groupby(["model", "cue"])["rr"].mean().unstack("cue").reset_index()
    mrr = mrr.rename(columns={"shape": "shape_mrr", "texture": "texture_mrr"})
    mrr["shape_pref"] = mrr["shape_mrr"] / (mrr["shape_mrr"] + mrr["texture_mrr"])

    erf = pd.read_csv(erf_csv)[["model", "erf_r50_px", "erf_r90_px"]]
    meta = pd.DataFrame.from_dict(ALL_CNN_MODELS, orient="index").reset_index().rename(columns={"index": "model"})
    meta["paper_rf"] = pd.to_numeric(meta["paper_rf"], errors="coerce")

    df = meta.merge(erf, on="model", how="inner").merge(mrr, on="model", how="inner")
    if meta_csv.is_file():
        top1_df = pd.read_csv(meta_csv)[["model", "top1"]]
        df = df.merge(top1_df, on="model", how="left")
    else:
        df["top1"] = np.nan
    df["log_params"] = np.log10(df["params_M"])
    df["texture_pref"] = 1.0 - df["shape_pref"]
    df["is_modern"] = (df["recipe"] == "modern").astype(int)
    df["is_depthwise"] = df["conv_type"].isin(["depthwise_3x3", "depthwise_lk"]).astype(int)
    df["is_large_kernel"] = (df["conv_type"] == "depthwise_lk").astype(int)
    return df


def export_models_summary(df: pd.DataFrame) -> None:
    cols = [
        "model", "family", "source", "recipe", "recipe_detail",
        "conv_type", "kernel_size", "depth", "params_M", "top1", "paper_rf",
        "erf_r50_px", "erf_r90_px", "shape_mrr", "texture_mrr", "shape_pref", "url",
    ]
    out = df[cols].copy()
    out.to_csv(SUMMARY_CSV, index=False)

    lines = [
        "# Récapitulatif des modèles évalués",
        "",
        f"Généré automatiquement depuis `src/models_list.py`, `results/meta.csv`, `results/ranks.csv` et `results/erf.csv` (**{len(out)} modèles** ImageNet-1K, évalués en `224×224` via `NormalizedModel`).",
        "",
        "| Modèle | Source | Recette | Convolution | Noyaux | Prof. | Params (M) | Top-1 | RF théo. | ERF r50 | ERF r90 | Shape-Sens | Texture-Sens | Shape-Pref | Poids / URL |",
        "| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for _, r in out.iterrows():
        rf_str = f"{int(r['paper_rf'])}" if pd.notna(r["paper_rf"]) else "—"
        top1_str = f"{r['top1']*100:.1f}%" if pd.notna(r["top1"]) else "—"
        lines.append(
            f"| `{r['model']}` | {r['source']} | {r['recipe_detail']} | `{r['conv_type']}` | {r['kernel_size']} "
            f"| {int(r['depth'])} | {r['params_M']:.2f} | {top1_str} | {rf_str} | {r['erf_r50_px']:.1f} | {r['erf_r90_px']:.1f} "
            f"| **{r['shape_mrr']:.4f}** | {r['texture_mrr']:.4f} | {r['shape_pref']:.3f} | `{r['url']}` |"
        )
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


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
    for label, sub in ((f"Tous les modèles (n={len(df)})", df), (f"Recette tv1 homogène (n={len(tv1)})", tv1)):
        print(f"\n-- {label} --")
        for col in ("depth", "paper_rf", "erf_r50_px", "erf_r90_px", "params_M"):
            valid = sub[[col, "shape_mrr", "texture_mrr"]].dropna()
            if len(valid) < 4:
                continue
            rs, ps = spearmanr(valid[col], valid["shape_mrr"])
            rt, pt = spearmanr(valid[col], valid["texture_mrr"])
            print(f"  Spearman {col:<11} -> Shape: rho={rs:+.3f} (p={ps:.2e}) | Texture: rho={rt:+.3f} (p={pt:.2e})")

    print(f"\n-- Corrélations partielles sur tv1 (n={len(tv1)}, recette contrôlée) --")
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
            ax.annotate(r["model"], (r[col], r["shape_mrr"]), xytext=(4, 3), textcoords="offset points", fontsize=6.8)
        if use_log:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("MRR (● Shape | ▲ Texture)")
        ax.set_ylim(0.0, 0.95)
        ax.grid(True, linestyle=":", alpha=0.45)

    d50 = df[df["model"].isin(["bagnet9", "bagnet17", "bagnet33", "resnet50"])].sort_values("erf_r90_px")
    axes[2].plot(d50["erf_r90_px"], d50["shape_mrr"], "--", color="#333333", alpha=0.6, linewidth=1.2)
    axes[0].legend(fontsize=7.2, loc="lower right")
    fig.suptitle("H1 : Impact de la profondeur vs RF théorique vs ERF sur Shape/Texture-Sens", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "h1_depth_vs_rf_vs_erf.png")
    plt.close(fig)


def test_h2_iso_params(df: pd.DataFrame, out_dir: Path) -> None:
    brackets = [
        ("3–35M (légers)", (3, 35)),
        ("40–85M (moyens)", (40, 85)),
        ("130–145M (VGG)", (130, 150)),
    ]
    print("\n=== HYPOTHÈSE 2 : Comparaison à nombre de paramètres équivalent ===")
    for title, (lo, hi) in brackets:
        sub = df[(df["params_M"] >= lo) & (df["params_M"] <= hi)].sort_values("erf_r90_px")
        print(f"\n-- Tranche {title} --")
        for _, r in sub.iterrows():
            print(
                f"  {r['model']:<28} | params={r['params_M']:6.1f}M | depth={int(r['depth']):3d} "
                f"| r90={r['erf_r90_px']:6.1f}px | Shape={r['shape_mrr']:.4f} | Texture={r['texture_mrr']:.4f} | recipe={r['recipe']}"
            )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=150)
    sc = ax1.scatter(df["params_M"], df["shape_mrr"], c=df["erf_r90_px"], cmap="plasma", s=90, edgecolors="black", linewidth=0.6, zorder=3)
    for _, r in df.iterrows():
        ax1.annotate(r["model"], (r["params_M"], r["shape_mrr"]), xytext=(4, 4), textcoords="offset points", fontsize=7)
    for _, (lo, hi) in brackets:
        ax1.axvspan(lo, hi, color="gray", alpha=0.08)
    ax1.set_xscale("log")
    ax1.set_xlabel("Nombre de paramètres (M, échelle log)")
    ax1.set_ylabel("Shape-Sens (MRR)")
    ax1.set_title("Shape-Sens vs Paramètres (couleur = ERF r90)")
    ax1.grid(True, which="both", linestyle=":", alpha=0.45)
    fig.colorbar(sc, ax=ax1, label="ERF r90 (px)")

    iso_models = [
        "bagnet9", "bagnet17", "bagnet33", "resnet50", "legacy_xception", "inception_v3", "unireplknet_t",
        "alexnet", "resnet152", "replknet31b", "vgg11_bn", "vgg16_bn", "vgg19_bn",
    ]
    sub = df.set_index("model").loc[iso_models].reset_index()
    y = np.arange(len(sub))
    ax2.barh(y - 0.18, sub["shape_mrr"], height=0.35, label="Shape-Sens", color="#1f77b4")
    ax2.barh(y + 0.18, sub["texture_mrr"], height=0.35, label="Texture-Sens", color="#ff7f0e")
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"{r['model']} ({r['params_M']:.0f}M, r90={r['erf_r90_px']:.0f})" for _, r in sub.iterrows()], fontsize=8)
    ax2.axhline(6.5, color="gray", linestyle="--", linewidth=0.9)
    ax2.axhline(9.5, color="gray", linestyle="--", linewidth=0.9)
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
        ("RF théorique\n(brut)", spearmanr(tv1["paper_rf"].dropna(), tv1.loc[tv1["paper_rf"].notna(), "shape_mrr"])[0], spearmanr(tv1["paper_rf"].dropna(), tv1.loc[tv1["paper_rf"].notna(), "texture_mrr"])[0]),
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
    ax.set_title(f"Corrélations brutes vs partielles sur les {len(tv1)} CNN à recette tv1 homogène")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "h1_h2_partial_correlations.png")
    plt.close(fig)


def test_h3_recipe_and_rf_vs_erf(df: pd.DataFrame, out_dir: Path) -> None:
    print(f"\n=== HYPOTHÈSE 3 : Impact de la recette d'entraînement (tv1 vs modern, n={len(df)}) & RF vs ERF ===")
    tv1 = df[df["is_modern"] == 0]
    mod = df[df["is_modern"] == 1]

    for col, label in (("shape_mrr", "Shape-Sens"), ("texture_mrr", "Texture-Sens"), ("shape_pref", "Shape-Pref")):
        r_p, p_p = pearsonr(df["is_modern"], df[col])
        r_s, p_s = spearmanr(df["is_modern"], df[col])
        _, p_u = mannwhitneyu(mod[col], tv1[col], alternative="two-sided")
        print(
            f"  Recette -> {label:<12}: tv1={tv1[col].mean():.4f} (n={len(tv1)}) vs modern={mod[col].mean():.4f} (n={len(mod)}) "
            f"| Pearson r={r_p:+.3f} (p={p_p:.2e}) | Spearman rho={r_s:+.3f} (p={p_s:.2e}) | MW-U p={p_u:.2e}"
        )

    print(f"\n-- Corrélations partielles sur TOUS les modèles (n={len(df)}, en contrôlant la recette) --")
    for col, ctrls in (
        ("is_modern",  ["erf_r90_px", "depth", "params_M"]),
        ("erf_r90_px", ["is_modern", "depth", "params_M"]),
        ("erf_r50_px", ["is_modern", "depth", "params_M"]),
        ("paper_rf",   ["is_modern", "depth", "params_M"]),
    ):
        rs, ps = partial_spearman(df, col, "shape_mrr", ctrls)
        rt, pt = partial_spearman(df, col, "texture_mrr", ctrls)
        print(f"  Partial {col:<10} | {','.join(ctrls):<28} -> Shape: rho={rs:+.3f} (p={ps:.2e}) | Texture: rho={rt:+.3f} (p={pt:.2e})")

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

    for rec, color, marker, lbl in (("tv1", "#1f77b4", "o", f"Recette tv1 (n={len(tv1)})"), ("modern", "#e377c2", "s", f"Recette moderne (n={len(mod)})")):
        grp = df[df["recipe"] == rec]
        ax2.scatter(grp["erf_r90_px"], grp["shape_mrr"], color=color, marker=marker, s=85, label=lbl, edgecolors="white", zorder=3)
    for _, r in df.iterrows():
        if r["model"] in {"bagnet9", "bagnet33", "vgg11_bn", "vgg19_bn", "resnet50", "inception_v3", "mobilenet_v2", "mobilenetv3_large_100.ra_in1k", "resnet50.a1_in1k", "convnext_tiny.fb_in1k", "unireplknet_t"}:
            ax2.annotate(r["model"], (r["erf_r90_px"], r["shape_mrr"]), xytext=(4, 3), textcoords="offset points", fontsize=7.2)
    ax2.set_xlabel("ERF r90 (px)")
    ax2.set_ylabel("Shape-Sens (MRR)")
    ax2.set_ylim(0, 0.96)
    ax2.set_title("ERF r90 vs Shape-Sens : séparation par recette")
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(fontsize=8.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_dir / "h3_recipe_and_rf_vs_erf.png")
    plt.close(fig)


def test_h4_conv_type(df: pd.DataFrame, out_dir: Path) -> None:
    print(f"\n=== HYPOTHÈSE 4 : Impact du type de convolution (n={len(df)}) ===")
    conv_order = ["pointwise_1x1", "standard_dense", "depthwise_3x3", "factorized_asym", "depthwise_lk"]
    conv_labels = {
        "pointwise_1x1":   "Pointwise 1×1\n(BagNet, n=3)",
        "standard_dense":  "Dense 3×3\n(VGG/ResNet, n=11)",
        "depthwise_3x3":   "Depthwise 3×3\n(MobNet/Xcep, n=3)",
        "factorized_asym": "Factorisée 1×7\n(Incep-v3, n=1)",
        "depthwise_lk":    "DW grands noyaux\n(ConvNeXt/LK, n=3)",
    }

    for ct in conv_order:
        g = df[df["conv_type"] == ct]
        print(
            f"  {ct:<16} (n={len(g):2d}) | Shape={g['shape_mrr'].mean():.4f} "
            f"| Texture={g['texture_mrr'].mean():.4f} | Shape-Pref={g['shape_pref'].mean():.4f} "
            f"| ERF r90={g['erf_r90_px'].mean():5.1f}px"
        )

    print("\n-- Comparaisons contrôlées (ERF ~95-104 px) --")
    idx = df.set_index("model")
    for label, a, b in (
        ("[tv1, ~23-26M] Dense 3x3 (ResNet-50) vs DW 3x3 (Xception)", "resnet50", "legacy_xception"),
        ("[tv1, ~26-27M] Dense 3x3 (ResNet-50) vs Factorisée (Incep-v3)", "resnet50", "inception_v3"),
        ("[modern]       DW 3x3/5x5 (MobNetV3) vs Dense 3x3 (ResNet-50 A1)", "mobilenetv3_large_100.ra_in1k", "resnet50.a1_in1k"),
        ("[modern]       Dense 3x3 (ResNet-50 A1) vs DW 7x7 (ConvNeXt-T)", "resnet50.a1_in1k", "convnext_tiny.fb_in1k"),
        ("[modern]       Dense 3x3 (ResNet-50 A1) vs DW 13x13+dil (UniRepLK)", "resnet50.a1_in1k", "unireplknet_t"),
    ):
        ra, rb = idx.loc[a], idx.loc[b]
        print(
            f"  {label}: Shape {ra['shape_mrr']:.4f} -> {rb['shape_mrr']:.4f} ({rb['shape_mrr'] - ra['shape_mrr']:+.4f}) | "
            f"Texture {ra['texture_mrr']:.4f} -> {rb['texture_mrr']:.4f} ({rb['texture_mrr'] - ra['texture_mrr']:+.4f})"
        )

    print(f"\n-- Corrélations partielles (n={len(df)}, contrôle recette + ERF + depth + params) --")
    for feat in ("is_depthwise", "is_large_kernel"):
        for target, label in (("shape_mrr", "Shape-Sens"), ("texture_mrr", "Texture-Sens"), ("shape_pref", "Shape-Pref")):
            r_raw, p_raw = spearmanr(df[feat], df[target])
            r_part, p_part = partial_spearman(df, feat, target, ["is_modern", "erf_r90_px", "depth", "params_M"])
            print(f"  {feat:<15} -> {label:<12} | brut rho={r_raw:+.3f} (p={p_raw:.2e}) | partiel rho={r_part:+.3f} (p={p_part:.2e})")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.1), dpi=150)

    means = df.groupby("conv_type")[["shape_mrr", "texture_mrr"]].mean().loc[conv_order]
    x = np.arange(len(conv_order))
    w = 0.35
    ax1.bar(x - w / 2, means["shape_mrr"], width=w, label="Shape-Sens", color="#1f77b4")
    ax1.bar(x + w / 2, means["texture_mrr"], width=w, label="Texture-Sens", color="#ff7f0e")
    ax1.set_xticks(x)
    ax1.set_xticklabels([conv_labels[c] for c in conv_order], fontsize=7.6)
    ax1.set_ylim(0, 0.98)
    ax1.set_ylabel("MRR moyen")
    ax1.set_title("Shape-Sens vs Texture-Sens par type de convolution")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax1.legend(fontsize=8.5)

    pair_models = [
        "mobilenet_v2", "resnet50", "legacy_xception", "inception_v3",
        "mobilenetv3_large_100.ra_in1k", "resnet50.a1_in1k", "convnext_tiny.fb_in1k", "unireplknet_t",
    ]
    pair_labels = [
        "MobNetV2\n(tv1, DW 3×3)",
        "ResNet-50\n(tv1, D 3×3)",
        "Xception\n(tv1, DW 3×3)",
        "Incep-v3\n(tv1, 1×7)",
        "MobNetV3\n(mod, DW 3/5)",
        "ResNet-50 A1\n(mod, D 3×3)",
        "ConvNeXt-T\n(mod, DW 7×7)",
        "UniRepLK-T\n(mod, DW 13+dil)",
    ]
    sub = idx.loc[pair_models].reset_index()
    x2 = np.arange(len(sub))
    ax2.bar(x2 - w / 2, sub["shape_mrr"], width=w, label="Shape-Sens", color="#1f77b4")
    ax2.bar(x2 + w / 2, sub["texture_mrr"], width=w, label="Texture-Sens", color="#ff7f0e")
    ax2.axvline(3.5, color="gray", linestyle="--", linewidth=1.0)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(pair_labels, fontsize=7.0)
    ax2.set_ylim(0, 0.98)
    ax2.set_ylabel("MRR")
    ax2.set_title("Comparaisons contrôlées (ERF ~95–104 px) : tv1 vs modern")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_dir / "h4_conv_type_impact.png")
    plt.close(fig)


def test_h5_iso_accuracy(df: pd.DataFrame, out_dir: Path) -> None:
    valid = df.dropna(subset=["top1"]).copy()
    tv1 = valid[valid["recipe"] == "tv1"].copy()
    print(f"\n=== HYPOTHÈSE 5 : À accuracy (Top-1) équivalente, impact du RF / ERF (n={len(valid)}) ===")

    for label, sub in ((f"Tous les modèles (n={len(valid)})", valid), (f"Recette tv1 homogène (n={len(tv1)})", tv1)):
        print(f"\n-- Corrélations brutes avec top1 ({label}) --")
        for col in ("shape_mrr", "texture_mrr", "shape_pref", "erf_r50_px", "erf_r90_px", "paper_rf"):
            s = sub[["top1", col]].dropna()
            r_p, p_p = pearsonr(s["top1"], s[col])
            r_s, p_s = spearmanr(s["top1"], s[col])
            print(f"  top1 vs {col:<11} (n={len(s):2d}) | Pearson r={r_p:+.3f} (p={p_p:.2e}) | Spearman rho={r_s:+.3f} (p={p_s:.2e})")

    print("\n-- Corrélations partielles en contrôlant top1 (tv1, n=16 / RF n=14) --")
    for col, ctrls in (
        ("paper_rf",   ["top1"]),
        ("erf_r50_px", ["top1"]),
        ("erf_r90_px", ["top1"]),
        ("top1",       ["paper_rf"]),
        ("top1",       ["erf_r50_px"]),
        ("top1",       ["erf_r90_px"]),
    ):
        rs, ps = partial_spearman(tv1, col, "shape_mrr", ctrls)
        rt, pt = partial_spearman(tv1, col, "texture_mrr", ctrls)
        rp, pp = partial_spearman(tv1, col, "shape_pref", ctrls)
        print(
            f"  [tv1] Partial {col:<10} | {','.join(ctrls):<10} -> "
            f"Shape: {rs:+.3f} (p={ps:.2e}) | Texture: {rt:+.3f} (p={pt:.2e}) | Pref: {rp:+.3f} (p={pp:.2e})"
        )

    print(f"\n-- Corrélations partielles sur TOUS les modèles (n={len(valid)}, contrôle top1 + recette) --")
    for col, ctrls in (
        ("paper_rf",   ["top1", "is_modern"]),
        ("erf_r50_px", ["top1", "is_modern"]),
        ("erf_r90_px", ["top1", "is_modern"]),
        ("top1",       ["erf_r50_px", "is_modern"]),
        ("top1",       ["erf_r90_px", "is_modern"]),
    ):
        rs, ps = partial_spearman(valid, col, "shape_mrr", ctrls)
        rt, pt = partial_spearman(valid, col, "texture_mrr", ctrls)
        rp, pp = partial_spearman(valid, col, "shape_pref", ctrls)
        print(
            f"  [all] Partial {col:<10} | {','.join(ctrls):<20} -> "
            f"Shape: {rs:+.3f} (p={ps:.2e}) | Texture: {rt:+.3f} (p={pt:.2e}) | Pref: {rp:+.3f} (p={pp:.2e})"
        )

    brackets = [
        ("56–59 % (AlexNet vs BagNet-17)", (0.56, 0.59)),
        ("69.5–72 % (VGG-11/16 vs ResNet-18 vs MobNetV2)", (0.695, 0.72)),
        ("73–74.5 % (VGG-16/19 BN vs ResNet-34)", (0.73, 0.745)),
        ("76–79.5 % (ResNet-50/101/152 vs Incep-v3 vs Xcep)", (0.76, 0.795)),
        ("80–84 % (ResNet-50 A1 vs Grands Noyaux)", (0.80, 0.84)),
    ]
    print("\n-- Comparaisons par tranches d'accuracy (Top-1) équivalente --")
    for title, (lo, hi) in brackets:
        sub = valid[(valid["top1"] >= lo) & (valid["top1"] <= hi)].sort_values("erf_r90_px")
        print(f"\n  Tranche {title}")
        for _, r in sub.iterrows():
            rf_s = f"{int(r['paper_rf']):4d}" if pd.notna(r["paper_rf"]) else "   —"
            print(
                f"    {r['model']:<28} | top1={r['top1']*100:5.2f}% | RF={rf_s} | r50={r['erf_r50_px']:5.1f} "
                f"| r90={r['erf_r90_px']:5.1f} | Shape={r['shape_mrr']:.4f} | Tex={r['texture_mrr']:.4f} | Pref={r['shape_pref']:.3f}"
            )

    # Plot: left = Shape-Pref vs Top-1 colored by ERF r90, right = partial correlations controlling top1
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.1), dpi=150)

    sc = ax1.scatter(
        valid["top1"] * 100.0,
        valid["shape_pref"],
        c=valid["erf_r90_px"],
        cmap="plasma",
        s=95,
        edgecolors="black",
        linewidth=0.6,
        zorder=3,
    )
    ax1.axhline(0.5, color="gray", linestyle="--", linewidth=0.9, label="Équilibre Shape = Texture (0.5)")
    for _, (lo, hi) in brackets[:4]:
        ax1.axvspan(lo * 100.0, hi * 100.0, color="gray", alpha=0.07)

    # Connect key iso-accuracy pairs (same Top-1, different RF/ERF)
    idx = valid.set_index("model")
    for m_a, m_b in (("bagnet17", "alexnet"), ("vgg11_bn", "resnet18"), ("vgg16_bn", "resnet34")):
        ax1.plot(
            [idx.loc[m_a, "top1"] * 100.0, idx.loc[m_b, "top1"] * 100.0],
            [idx.loc[m_a, "shape_pref"], idx.loc[m_b, "shape_pref"]],
            "--",
            color="#444444",
            linewidth=1.1,
            alpha=0.75,
        )

    label_offsets = {
        "bagnet9": (5, 4),
        "bagnet17": (5, -2),
        "bagnet33": (5, 2),
        "alexnet": (5, 2),
        "vgg11_bn": (5, -5),
        "vgg16_bn": (6, -9),
        "mobilenet_v2": (-56, -4),
        "resnet18": (-45, 5),
        "resnet34": (-44, 6),
        "resnet50": (4, -10),
        "inception_v3": (-58, 6),
        "resnet50.a1_in1k": (-12, -13),
        "convnext_tiny.fb_in1k": (-48, -14),
        "unireplknet_t": (-54, 6),
    }
    for _, r in valid.iterrows():
        if r["model"] in label_offsets:
            dx, dy = label_offsets[r["model"]]
            ax1.annotate(r["model"], (r["top1"] * 100.0, r["shape_pref"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.0)

    ax1.set_xlabel("Précision ImageNet-1K Top-1 (%)")
    ax1.set_ylabel("Shape-Pref = Shape / (Shape + Texture)")
    ax1.set_xlim(44, 87)
    ax1.set_ylim(0.02, 0.65)
    ax1.set_title("Biais Forme/Texture vs Top-1 (couleur = ERF r90)")
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(fontsize=8, loc="lower right")
    fig.colorbar(sc, ax=ax1, label="ERF r90 (px)")

    items = [
        ("RF théo.\n| top1 (tv1)", partial_spearman(tv1, "paper_rf", "shape_mrr", ["top1"])[0], partial_spearman(tv1, "paper_rf", "texture_mrr", ["top1"])[0], partial_spearman(tv1, "paper_rf", "shape_pref", ["top1"])[0]),
        ("ERF r50\n| top1 (tv1)", partial_spearman(tv1, "erf_r50_px", "shape_mrr", ["top1"])[0], partial_spearman(tv1, "erf_r50_px", "texture_mrr", ["top1"])[0], partial_spearman(tv1, "erf_r50_px", "shape_pref", ["top1"])[0]),
        ("ERF r90\n| top1 (tv1)", partial_spearman(tv1, "erf_r90_px", "shape_mrr", ["top1"])[0], partial_spearman(tv1, "erf_r90_px", "texture_mrr", ["top1"])[0], partial_spearman(tv1, "erf_r90_px", "shape_pref", ["top1"])[0]),
        ("Top-1\n| RF (tv1)", partial_spearman(tv1, "top1", "shape_mrr", ["paper_rf"])[0], partial_spearman(tv1, "top1", "texture_mrr", ["paper_rf"])[0], partial_spearman(tv1, "top1", "shape_pref", ["paper_rf"])[0]),
        ("Top-1\n| ERF r50 (tv1)", partial_spearman(tv1, "top1", "shape_mrr", ["erf_r50_px"])[0], partial_spearman(tv1, "top1", "texture_mrr", ["erf_r50_px"])[0], partial_spearman(tv1, "top1", "shape_pref", ["erf_r50_px"])[0]),
    ]
    x = np.arange(len(items))
    w = 0.25
    ax2.bar(x - w, [it[1] for it in items], width=w, label="Shape-Sens", color="#1f77b4")
    ax2.bar(x,     [it[2] for it in items], width=w, label="Texture-Sens", color="#ff7f0e")
    ax2.bar(x + w, [it[3] for it in items], width=w, label="Shape-Pref", color="#2ca02c")
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([it[0] for it in items], fontsize=8)
    ax2.set_ylim(-1.05, 1.05)
    ax2.set_ylabel("Corrélation partielle de Spearman (ρ)")
    ax2.set_title("Contrôle de la précision Top-1 : effet propre RF/ERF vs Top-1")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax2.legend(fontsize=8.2)

    fig.tight_layout()
    fig.savefig(out_dir / "h5_iso_accuracy_rf_erf.png")
    plt.close(fig)


def _save_corr_matrix(df: pd.DataFrame, col_specs: list[tuple[str, str]], title: str, out_path: Path) -> None:
    cols = [c for c, _ in col_specs]
    labels = [lbl for _, lbl in col_specs]
    k = len(cols)
    mat = np.ones((k, k), dtype=float)
    pmat = np.zeros((k, k), dtype=float)

    for i in range(k):
        for j in range(i + 1, k):
            sub = df[[cols[i], cols[j]]].dropna()
            if sub[cols[i]].nunique() < 2 or sub[cols[j]].nunique() < 2:
                mat[i, j] = mat[j, i] = np.nan
                pmat[i, j] = pmat[j, i] = np.nan
            else:
                r, p = spearmanr(sub[cols[i]], sub[cols[j]])
                mat[i, j] = mat[j, i] = float(r)
                pmat[i, j] = pmat[j, i] = float(p)

    fig, ax = plt.subplots(figsize=(9.2, 7.6), dpi=150)
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("#eeeeee")
    im = ax.imshow(mat, cmap=cmap, vmin=-1.0, vmax=1.0)
    ax.set_xticks(np.arange(k))
    ax.set_yticks(np.arange(k))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8.5)
    ax.set_yticklabels(labels, fontsize=8.5)

    for i in range(k):
        for j in range(k):
            val = mat[i, j]
            if i == j:
                txt = "1.00"
                color = "white"
                weight = "normal"
            elif np.isnan(val):
                txt = "—"
                color = "#666666"
                weight = "normal"
            else:
                p = pmat[i, j]
                stars = "***" if p < 1e-3 else ("**" if p < 1e-2 else ("*" if p < 0.05 else ""))
                txt = f"{val:+.2f}\n{stars}" if stars else f"{val:+.2f}"
                color = "white" if abs(val) > 0.62 else "black"
                weight = "bold" if p < 0.05 else "normal"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=7.5, fontweight=weight)

    # Highlight the first two target rows/cols (Sens & Bias)
    ax.axhline(1.5, color="black", linewidth=1.4)
    ax.axvline(1.5, color="black", linewidth=1.4)
    ax.set_title(title, fontsize=11, pad=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Corrélation de Spearman (ρ)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_correlation_matrices(df: pd.DataFrame, out_dir: Path) -> None:
    common_factors = [
        ("paper_rf", "RF théorique"),
        ("erf_r50_px", "ERF r50"),
        ("erf_r90_px", "ERF r90"),
        ("top1", "Top-1 Acc"),
        ("is_modern", "Recette mod."),
        ("is_large_kernel", "Grands noyaux"),
        ("is_depthwise", "Depthwise"),
        ("depth", "Profondeur"),
        ("params_M", "Params (M)"),
    ]
    shape_specs = [("shape_mrr", "Shape-Sens"), ("shape_pref", "Shape-Bias")] + common_factors
    tex_specs = [("texture_mrr", "Texture-Sens"), ("texture_pref", "Texture-Bias")] + common_factors

    _save_corr_matrix(
        df,
        shape_specs,
        f"Matrice de corrélation (Spearman ρ) — Shape-Sens & Shape-Bias (n={len(df)}, RF: n={df['paper_rf'].notna().sum()})",
        out_dir / "corr_matrix_shape.png",
    )
    _save_corr_matrix(
        df,
        tex_specs,
        f"Matrice de corrélation (Spearman ρ) — Texture-Sens & Texture-Bias (n={len(df)}, RF: n={df['paper_rf'].notna().sum()})",
        out_dir / "corr_matrix_texture.png",
    )


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = load_merged_data()
    export_models_summary(df)
    test_h1_depth_rf_erf(df, FIG_DIR)
    test_h2_iso_params(df, FIG_DIR)
    test_h3_recipe_and_rf_vs_erf(df, FIG_DIR)
    test_h4_conv_type(df, FIG_DIR)
    test_h5_iso_accuracy(df, FIG_DIR)
    plot_correlation_matrices(df, FIG_DIR)
    plot_partial_summary(df, FIG_DIR)
    print(f"\nRécapitulatif sauvegardé : {SUMMARY_CSV} & {SUMMARY_MD}")
    print(f"Figures sauvegardées dans : {FIG_DIR}")


if __name__ == "__main__":
    main()
