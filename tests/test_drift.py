"""Pruebas del cálculo de PSI."""
import numpy as np
import pandas as pd

from src.monitoring.drift import psi_categorica, psi_numerica, reporte_drift

NUM = ["x1", "x2", "flag"]
CAT = ["tramo"]


def _datos(rng, n, desplazamiento=0.0):
    return pd.DataFrame({"x1": rng.normal(desplazamiento, 1, n), "x2": rng.normal(0, 1, n),
                         "flag": rng.integers(0, 2, n), "tramo": rng.choice(["a", "b", "c"], n)})


def test_psi_misma_distribucion_es_baja():
    rng = np.random.default_rng(1)
    assert psi_numerica(pd.Series(rng.normal(0, 1, 5000)), pd.Series(rng.normal(0, 1, 5000))) < 0.02


def test_psi_detecta_desplazamiento():
    rng = np.random.default_rng(2)
    assert psi_numerica(pd.Series(rng.normal(0, 1, 5000)), pd.Series(rng.normal(1, 1, 5000))) > 0.25


def test_psi_categoria_nueva():
    base = pd.Series(["a"] * 50 + ["b"] * 50)
    actual = pd.Series(["a"] * 30 + ["b"] * 30 + ["z"] * 40)
    assert psi_categorica(base, actual) > 0.25


def test_reporte_estado_global():
    rng = np.random.default_rng(3)
    assert reporte_drift(_datos(rng, 3000), _datos(rng, 3000), NUM, CAT)["estado_global"] == "estable"
    assert reporte_drift(_datos(rng, 3000), _datos(rng, 3000, 1.0), NUM, CAT)["estado_global"] == "drift"
