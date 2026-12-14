"""Pruebas unitarias de las reglas de limpieza y features (pandas, usadas por la API)."""
import numpy as np
import pandas as pd

from src.features import reglas as R

BASE = {"uso_credito_rotativo": 0.3, "edad": 40, "atrasos_30_59": 1, "atrasos_60_89": 1, "atrasos_90_mas": 1,
        "ratio_deuda": 0.5, "ingreso_mensual": 4000, "lineas_credito_abiertas": 6,
        "prestamos_inmobiliarios": 1, "dependientes": 3}


def _uno(**cambios):
    return R.construir_features(R.limpiar(pd.DataFrame([{**BASE, **cambios}]))).iloc[0]


def test_features_derivadas():
    f = _uno()
    assert f.total_atrasos == 3 and f.atrasos_ponderados == 1 + 2 + 3
    assert f.ingreso_por_dependiente == 1000 and f.lineas_no_inmobiliarias == 5
    assert f.tramo_edad == "30-44"
    assert np.isclose(f.deuda_monto_log, np.log1p(2000))


def test_codigos_96_98_se_anulan_y_marcan():
    f = _uno(atrasos_30_59=98, atrasos_60_89=98, atrasos_90_mas=98)
    assert f.flag_codigo_atraso == 1 and np.isnan(f.atrasos_90_mas) and np.isnan(f.total_atrasos)


def test_ingreso_cero_equivale_a_faltante():
    f = _uno(ingreso_mensual=0, ratio_deuda=2500)
    assert f.flag_ingreso_faltante == 1 and np.isnan(f.ratio_deuda) and np.isnan(f.ingreso_log)
    assert np.isclose(f.deuda_monto_log, np.log1p(2500))


def test_uso_rotativo_anomalo():
    f = _uno(uso_credito_rotativo=50708)
    assert f.flag_uso_anomalo == 1 and np.isnan(f.uso_credito_rotativo)


def test_columnas_faltantes_no_rompen():
    X = R.preparar_para_modelo(pd.DataFrame([{"edad": 70}]))
    assert list(X.columns) == R.FEATURES_NUM + R.FEATURES_CAT
    assert X.iloc[0].tramo_edad == "60+" and X.iloc[0].flag_ingreso_faltante == 1
