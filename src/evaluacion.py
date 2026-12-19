"""Funciones de apoyo para dividir, escalar y evaluar los clasificadores."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def dividir_y_escalar(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, random_state: int = 42):
    """Divide 80/20 estratificado y estandariza.

    El StandardScaler se ajusta SOLO con X_train: la media y la desviación del
    conjunto de prueba nunca se usan para entrenar (evita fuga de información).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    scaler = StandardScaler()
    X_train_esc = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns, index=X_train.index)
    X_test_esc = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)
    return X_train_esc, X_test_esc, y_train, y_test, scaler


def metricas(y_true, y_pred, y_score) -> dict:
    """Accuracy, Precisión, Recall, F1 y AUC-ROC de un clasificador binario."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precisión": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "AUC-ROC": roc_auc_score(y_true, y_score),
    }


def impacto_hiperparametros(cv_results: dict, score: str = "mean_test_score") -> pd.Series:
    """Rango del F1 medio al variar cada hiperparámetro (promediando el resto).

    Cuanto mayor es el rango, más cambia el modelo con ese hiperparámetro.
    """
    res = pd.DataFrame(cv_results)
    impacto = {}
    for col in [c for c in res.columns if c.startswith("param_")]:
        # dropna=False: un valor None (p. ej. class_weight=None) también es un nivel.
        medias = res.groupby(res[col].astype(object).map(str), dropna=False)[score].mean()
        impacto[col.removeprefix("param_")] = float(medias.max() - medias.min())
    return pd.Series(impacto).sort_values(ascending=False)


def accuracy_clase_mayoritaria(y) -> float:
    """Accuracy de un modelo que siempre predice la clase más frecuente."""
    y = np.asarray(y)
    return float(max(y.mean(), 1 - y.mean()))
