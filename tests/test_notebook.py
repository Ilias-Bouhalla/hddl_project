from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "notebooks" / "analyse_refined_bias.ipynb"
FIGURES = [
    "fig1_erf_vs_sensibilites.png",
    "fig2_texture_sens_par_grille.png",
    "fig3_sensibilites_et_ic.png",
]


def _has_real_results() -> bool:
    res = ROOT / "results"
    return (res / "ranks.csv").exists() and (res / "erf.csv").exists()


def _run_cells() -> list[str]:
    import json

    notebook = json.loads(NOTEBOOK.read_text())
    namespace: dict = {"__name__": "__main__"}
    erreurs: list[str] = []
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        try:
            exec(compile(source, f"cellule_{index}", "exec"), namespace)
        except Exception as exc:
            erreurs.append(f"cellule {index} : {type(exc).__name__}: {exc}")
    return erreurs


@pytest.mark.skipif(not _has_real_results(), reason="ranks.csv / erf.csv absents dans results/")
def test_le_notebook_s_execute_et_produit_les_trois_figures(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HDDL_FIG_DIR", str(tmp_path))
    erreurs = _run_cells()
    assert not erreurs, "\n".join(erreurs)
    for nom in FIGURES:
        chemin = tmp_path / nom
        assert chemin.is_file() and chemin.stat().st_size > 0, f"figure manquante ou vide : {chemin}"


def test_le_notebook_contient_les_regles_pre_enregistrees() -> None:
    import json

    notebook = json.loads(NOTEBOOK.read_text())
    texte = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "markdown"
    )
    for attendu in ("B4", "T3", "T1", "non concluant"):
        assert attendu in texte, f"la branche {attendu} n'est pas ecrite dans le notebook"
    assert "0,938" in texte or "0.938" in texte, "l'ampleur publiee doit etre rappelee"
