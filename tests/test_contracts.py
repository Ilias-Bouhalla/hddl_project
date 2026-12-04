import sys
from pathlib import Path

import pandas as pd
import pytest
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from validate_contracts import validate

FIXTURE = ROOT / "results" / "fixtures" / "kim_tableC.csv"


def test_fixture_kim_reproduit_les_correlations_publiees() -> None:
    table = pd.read_csv(FIXTURE)
    assert len(table) == 14
    rho_shape = spearmanr(table["rf_px"], table["shape_sens"]).statistic
    rho_texture = spearmanr(table["rf_px"], table["texture_sens"]).statistic
    assert rho_shape == pytest.approx(0.938, abs=0.001)
    assert rho_texture == pytest.approx(-0.912, abs=0.001)


def test_le_registre_et_les_metadonnees_ont_la_meme_longueur() -> None:
    from models_list import ALL_CNN_MODELS

    meta = pd.read_csv(ROOT / "results" / "meta.csv")
    assert len(meta) == len(ALL_CNN_MODELS)
    assert set(meta["model"]) == set(ALL_CNN_MODELS)
    assert meta["top1"].between(0, 1).all()
    assert meta["depthwise"].isin([0, 1]).all()


def test_meta_csv_passe_le_validateur() -> None:
    erreurs = validate(ROOT / "results")
    assert all("fichier absent" in e for e in erreurs), erreurs
