import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr
from scipy.stats import t as student_t

RHO_CONFIRM = 0.60
RHO_PUBLISHED = 0.938
LOO_CONFIRM = 0.40
LOO_REJECT = 0.20
LOO_COLLAPSE = 0.30
MIN_LEVELS = 5


def add_inv_rank(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["inv_rank"] = 1.0 / out["rank"].astype(np.float64)
    return out


def sens(df: pd.DataFrame) -> pd.DataFrame:
    data = add_inv_rank(df)
    by_cue = data.groupby(["model", "cue"])["inv_rank"].mean().unstack()
    correct = (
        data.assign(ok=(data["rank"] == 1).astype(float))
        .groupby(["model", "cue"])["ok"]
        .mean()
        .unstack()
    )
    out = pd.DataFrame(index=by_cue.index)
    out["shape_sens"] = by_cue["shape"]
    out["texture_sens"] = by_cue["texture"]
    out["d_sens"] = out["shape_sens"] - out["texture_sens"]
    out["pref_sens"] = out["shape_sens"] / (out["shape_sens"] + out["texture_sens"])
    out["bias_acc"] = correct["shape"] / (correct["shape"] + correct["texture"])
    return out.reset_index()


def sens_by_grid(df: pd.DataFrame) -> pd.DataFrame:
    data = add_inv_rank(df)
    texture = data[data["cue"] == "texture"]
    return (
        texture.groupby(["model", "grid"])["inv_rank"]
        .mean()
        .rename("texture_sens")
        .reset_index()
    )


def _class_means(data: pd.DataFrame) -> pd.DataFrame:
    return (
        data.groupby(["model", "cls", "cue"])["inv_rank"].mean().reset_index()
    )


def bootstrap_ci(
    df: pd.DataFrame,
    level: str = "image",
    B: int = 1000,
    seed: int = 20261201,
) -> pd.DataFrame:
    if level not in {"image", "class"}:
        raise ValueError("level doit valoir 'image' ou 'class'")

    rng = np.random.default_rng(seed)
    data = add_inv_rank(df)
    rows = []

    for model, model_df in data.groupby("model"):
        if level == "image":
            boot = {}
            for cue, cue_df in model_df.groupby("cue"):
                per_class = []
                for _, class_df in cue_df.groupby("cls"):
                    values = class_df["inv_rank"].to_numpy()
                    idx = rng.integers(0, values.size, size=(B, values.size))
                    per_class.append(values[idx].mean(axis=1))
                boot[cue] = np.mean(np.stack(per_class), axis=0)
        else:
            boot = {}
            for cue, cue_df in model_df.groupby("cue"):
                per_class = cue_df.groupby("cls")["inv_rank"].mean().to_numpy()
                idx = rng.integers(0, per_class.size, size=(B, per_class.size))
                boot[cue] = per_class[idx].mean(axis=1)

        shape_boot, texture_boot = boot["shape"], boot["texture"]
        d_boot = shape_boot - texture_boot
        point = model_df.groupby("cue")["inv_rank"].mean()
        rows.append(
            {
                "model": model,
                "shape_sens": point["shape"],
                "texture_sens": point["texture"],
                "d_sens": point["shape"] - point["texture"],
                "d_lo": float(np.percentile(d_boot, 2.5)),
                "d_hi": float(np.percentile(d_boot, 97.5)),
                "shape_lo": float(np.percentile(shape_boot, 2.5)),
                "shape_hi": float(np.percentile(shape_boot, 97.5)),
                "texture_lo": float(np.percentile(texture_boot, 2.5)),
                "texture_hi": float(np.percentile(texture_boot, 97.5)),
                "p_includes_zero": bool(
                    np.percentile(d_boot, 2.5) <= 0 <= np.percentile(d_boot, 97.5)
                ),
                "level": level,
            }
        )
    return pd.DataFrame(rows)


def spearman(x, y) -> float:
    rho = spearmanr(x, y).statistic
    return float(0.0 if np.isnan(rho) else rho)


def partial_spearman(
    df: pd.DataFrame, x_col: str, y_col: str, control_cols: list[str]
) -> tuple[float, float]:
    """Corrélation partielle de Spearman et sa p-value (ddl n - 2 - k)."""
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


def leave_one_family_out(
    df: pd.DataFrame,
    x: str,
    y: str,
    expected_sign: int = 1,
) -> tuple[float, str]:
    families = df["family"].unique()
    rhos = {}
    for family in families:
        subset = df[df["family"] != family]
        rhos[family] = spearman(subset[x], subset[y])
    selector = max if expected_sign < 0 else min
    worst = selector(rhos, key=rhos.get)
    return rhos[worst], worst


def decision(
    rho: float,
    min_loo: float,
    n_levels: int,
    rho_published: float = RHO_PUBLISHED,
    expected_sign: int = 1,
) -> tuple[str, str]:
    if n_levels < MIN_LEVELS:
        return (
            "B4",
            (
                "L'ampleur publiee n'est pas testable sur des CNN modernes, "
                "faute de variance du predicteur"
            ),
        )

    sign = -1.0 if expected_sign < 0 else 1.0
    s_rho = sign * rho
    s_loo = sign * min_loo
    collapse = s_rho - s_loo
    if s_loo < LOO_REJECT and collapse >= LOO_COLLAPSE:
        return (
            "T3",
            (
                "La correlation apparente ne repose pas sur une relation generale : "
                "elle disparait quand on exclut une famille"
            ),
        )

    if s_rho >= RHO_CONFIRM:
        fragile = s_loo < LOO_CONFIRM
        if s_rho < rho_published:
            title = "Relation reelle, d'ampleur inferieure a la publiee"
            branch = "T1'"
        else:
            title = "Le RF effectif predit-il la sensibilite forme/texture ?"
            branch = "T1"
        if fragile:
            title += " (relation fragile a l'exclusion d'une famille)"
        return branch, title

    return (
        "non concluant",
        "Non concluant : la relation ne se distingue pas du bruit",
    )
