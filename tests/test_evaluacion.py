"""Pruebas de la división, el escalado sin fuga y las métricas."""
import numpy as np
import pandas as pd

from src.datos import FEATURES, generar_empleados
from src.evaluacion import (
    accuracy_clase_mayoritaria,
    dividir_y_escalar,
    impacto_hiperparametros,
    metricas,
)


def test_scaler_se_ajusta_solo_con_train():
    df = generar_empleados(n=300, semilla=1)
    X, y = df[FEATURES], df["renuncia"]
    X_tr, X_te, y_tr, y_te, scaler = dividir_y_escalar(X, y)
    assert len(X_tr) == 240 and len(X_te) == 60
    # La media guardada en el scaler es la del entrenamiento sin escalar.
    np.testing.assert_allclose(scaler.mean_, X.loc[X_tr.index].mean().values)
    np.testing.assert_allclose(X_tr.mean().values, 0, atol=1e-9)
    # Estratificado: la proporción de renuncias se conserva.
    assert abs(y_tr.mean() - y_te.mean()) < 0.03


def test_metricas_caso_perfecto():
    y = np.array([0, 0, 1, 1])
    m = metricas(y, y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert all(np.isclose(v, 1.0) for v in m.values())


def test_accuracy_clase_mayoritaria():
    assert accuracy_clase_mayoritaria([0, 0, 0, 1]) == 0.75


def test_impacto_hiperparametros():
    cv = {
        "param_a": [1, 1, 2, 2],
        "param_b": ["x", "y", "x", "y"],
        "mean_test_score": [0.5, 0.6, 0.7, 0.8],
    }
    imp = impacto_hiperparametros(cv)
    assert isinstance(imp, pd.Series)
    assert imp.index[0] == "a"
    assert np.isclose(imp["a"], 0.2) and np.isclose(imp["b"], 0.1)


def test_impacto_cuenta_none_como_nivel():
    cv = {"param_cw": [None, "balanced"], "mean_test_score": [0.2, 0.6]}
    assert np.isclose(impacto_hiperparametros(cv)["cw"], 0.4)
