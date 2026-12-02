"""Tests de l'issue #8 : contrats,.fixture de Kim, et règles de décision.

Ce que ces tests protègent :

1. le **validateur** refuse bien un jeu hors contrat (sinon il ne sert à rien) ;
2. les **données publiées** de Kim sont bien reproduites : c'est le seul
   point de comparaison externe dont on dispose, et il doit rester exact ;
3. les **règles de décision** donnent le verdict attendu sur chaque jeu
   factice — c'est le test doré de l'issue #8.

Usage :  python -m pytest tests/ -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from analysis import decision, leave_one_family_out, sens, spearman  # noqa: E402
from make_fake import build_game  # noqa: E402
from validate_contracts import validate  # noqa: E402

GOLD = ROOT / "results" / "expected_fake.json"
FIXTURE = ROOT / "results" / "fixtures" / "kim_tableC.csv"

EXPECTED_BRANCH = {
    "signal_partage": "T1",       # relation générale : confirmée
    "signal_famille": "T3",       # relation portée par une famille
    "grille_inverse": "non concluant",
    "nul": "non concluant",
    "erf_degenere": "B4",         # prédicteur dégénéré : puissance insuffisante
}


def test_le_validateur_refuse_un_jeu_hors_contrat(tmp_path) -> None:
    import pandas as pd

    ranks, erf = build_game("signal_partage")
    directory = tmp_path / "casse"
    directory.mkdir()
    ranks.to_csv(directory / "ranks.csv", index=False)
    erf.to_csv(directory / "erf.csv", index=False)
    pd.read_csv(ROOT / "results" / "meta.csv").to_csv(directory / "meta.csv", index=False)
    assert validate(directory) == []  # le jeu valide passe

    ranks.loc[ranks.index[3], "rank"] = 0
    ranks.to_csv(directory / "ranks.csv", index=False)
    erreurs = validate(directory)
    assert erreurs, "un rang hors intervalle doit etre signale"
    assert any("rank hors de [1, 1000]" in e for e in erreurs)


def test_les_cles_de_modeles_doivent_coincider(tmp_path) -> None:
    import pandas as pd

    ranks, erf = build_game("signal_partage")
    directory = tmp_path / "cles"
    directory.mkdir()
    ranks.to_csv(directory / "ranks.csv", index=False)
    erf.to_csv(directory / "erf.csv", index=False)
    pd.read_csv(ROOT / "results" / "meta.csv").to_csv(directory / "meta.csv", index=False)

    erf.iloc[1:].to_csv(directory / "erf.csv", index=False)  # un modele en moins
    erreurs = validate(directory)
    assert any("cles de modeles differentes" in e for e in erreurs)


def test_fixture_kim_reproduit_les_correlations_publiees() -> None:
    """Les 14 CNN de la Table C de Kim et al. 2026 (arXiv 2603.10834)."""
    import pandas as pd

    table = pd.read_csv(FIXTURE)
    assert len(table) == 14
    rho_shape = spearmanr(table["rf_px"], table["shape_sens"]).statistic
    rho_texture = spearmanr(table["rf_px"], table["texture_sens"]).statistic
    assert rho_shape == pytest.approx(0.938, abs=0.001)
    assert rho_texture == pytest.approx(-0.912, abs=0.001)


def test_les_regles_donnent_le_verdict_attendu_sur_chaque_jeu() -> None:
    """Test doré : le verdict de chaque jeu factice est figé dans expected_fake.json."""
    attendu = json.loads(GOLD.read_text())
    for jeu, attendu_jeu in EXPECTED_BRANCH.items():
        obtenu = attendu[jeu]
        assert obtenu["branch"] == attendu_jeu, f"{jeu} : {obtenu['branch']} != {attendu_jeu}"


def test_le_verdict_recalcule_reproduit_le_test_dore() -> None:
    """Recalcule le verdict depuis les données et compare au test doré."""
    attendu = json.loads(GOLD.read_text())
    for jeu, reference in attendu.items():
        ranks, erf = build_game(jeu)
        import pandas as pd

        meta = pd.read_csv(ROOT / "results" / "meta.csv")
        merged = meta.merge(erf, on="model").merge(sens(ranks), on="model")
        rho = spearman(merged["erf_r50_px"], merged["d_sens"])
        min_loo, pire = leave_one_family_out(merged, "erf_r50_px", "d_sens")
        niveaux = int(merged["erf_r50_px"].nunique())
        branche, _ = decision(rho, min_loo, niveaux)
        assert branche == reference["branch"]
        assert rho == pytest.approx(reference["rho"], abs=1e-4)
        assert min_loo == pytest.approx(reference["min_loo"], abs=1e-4)
        assert pire == reference["worst_family"]


def test_le_registre_et_les_metadonnees_ont_la_meme_longueur() -> None:
    """meta.csv doit couvrir exactement le registre (src/models_list.py)."""
    import pandas as pd

    from models_list import PAPER_CNN_MODELS

    meta = pd.read_csv(ROOT / "results" / "meta.csv")
    assert len(meta) == len(PAPER_CNN_MODELS)
    assert set(meta["model"]) == set(PAPER_CNN_MODELS)
    assert meta["top1"].between(0, 1).all()
    assert meta["depthwise"].isin([0, 1]).all()


def test_meta_csv_passe_le_validateur() -> None:
    erreurs = validate(ROOT / "results")
    # ranks.csv et erf.csv n'existent pas encore (volets A et B) : seuls les
    # fichiers présents sont vérifiés.
    assert all("fichier absent" in e for e in erreurs), erreurs
