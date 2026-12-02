"""Le notebook doit s'exécuter de bout en bout (critère d'acceptation de #8).

C'est le seul test qui prouve que l'issue #8 est réellement terminée : un
notebook qui ne tourne pas ne produit ni figures ni table de décision.

Les cellules sont exécutées **dans le processus du test**, et non dans un
kernel Jupyter : le test tourne alors avec l'interpréteur qui a les
dépendances (pandas, numpy, scipy, matplotlib), sans dépendre de la
résolution du kernel — qui peut pointer vers le Python système chez un
collègue. Pour une exécution dans un vrai kernel :

    jupyter nbconvert --to notebook --execute notebooks/analyse_refined_bias.ipynb
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "notebooks" / "analyse_refined_bias.ipynb"
FIGURES = [
    "fig1_erf_vs_sensibilites.png",
    "fig2_texture_sens_par_grille.png",
    "fig3_sensibilites_et_ic.png",
]


def _run_cells() -> list[str]:
    """Exécute les cellules de code dans l'ordre, dans un espace partagé."""
    import json

    notebook = json.loads(NOTEBOOK.read_text())
    namespace: dict = {"__name__": "__main__"}
    erreurs: list[str] = []
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        try:
            exec(compile(source, f"cellule_{index}", "exec"), namespace)  # noqa: S102
        except Exception as exc:  # noqa: BLE001
            erreurs.append(f"cellule {index} : {type(exc).__name__}: {exc}")
    return erreurs


def test_le_notebook_s_execute_debout_en_bout() -> None:
    erreurs = _run_cells()
    assert not erreurs, "\n".join(erreurs)


def test_le_notebook_produit_les_trois_figures() -> None:
    for nom in FIGURES:
        chemin = ROOT / "results" / "figures" / nom
        assert chemin.exists(), f"figure manquante : {chemin}"
        assert chemin.stat().st_size > 0, f"figure vide : {chemin}"


def test_le_notebook_contient_les_regles_pre_enregistrees() -> None:
    """Les règles doivent être DANS le notebook, pas seulement dans le code."""
    import json

    notebook = json.loads(NOTEBOOK.read_text())
    texte = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "markdown"
    )
    for attendu in ("B4", "T3", "T1", "non concluant"):
        assert attendu in texte, f"la branche {attendu} n'est pas ecrite dans le notebook"
    assert "0,938" in texte or "0.938" in texte, "l'ampleur publiee doit etre rappelee"
