"""Pruebas del generador: rangos del enunciado y reglas de coherencia."""
import numpy as np
import pytest

from src.datos import FEATURES, OBJETIVO, generar_empleados


@pytest.fixture(scope="module")
def df():
    return generar_empleados(n=400, semilla=42)


def test_tamano_y_columnas(df):
    assert len(df) >= 300
    for col in FEATURES + [OBJETIVO]:
        assert col in df.columns
    assert df[FEATURES + [OBJETIVO]].isna().sum().sum() == 0


@pytest.mark.parametrize(
    "col, lo, hi",
    [
        ("edad", 22, 60),
        ("años_en_empresa", 0, 20),
        ("horas_extra_semana", 0, 20),
        ("satisfaccion_laboral", 1, 5),
        ("num_proyectos_año", 1, 10),
        ("distancia_casa_trabajo_km", 1, 80),
        ("ultima_evaluacion_desempeño", 0.0, 1.0),
        ("capacitaciones_recibidas", 0, 5),
        ("tiene_ascenso_ultimos_2_años", 0, 1),
        ("renuncia", 0, 1),
    ],
)
def test_rangos(df, col, lo, hi):
    assert df[col].between(lo, hi).all()


def test_antiguedad_coherente_con_edad(df):
    assert (df["años_en_empresa"] <= df["edad"] - 22).all()


def test_salario_sube_con_el_puesto(df):
    medias = df.groupby("puesto")["salario_mensual"].mean()
    orden = ["Asistente", "Analista", "Senior", "Jefe de área", "Gerente"]
    presentes = [p for p in orden if p in medias.index]
    assert list(medias[presentes]) == sorted(medias[presentes])


def test_reglas_de_renuncia(df):
    # R9: la insatisfacción y las horas extra elevan la renuncia; el ascenso la reduce.
    assert df["satisfaccion_laboral"].corr(df["renuncia"]) < -0.2
    assert df["horas_extra_semana"].corr(df["renuncia"]) > 0.1
    tasa_con_ascenso = df.loc[df["tiene_ascenso_ultimos_2_años"] == 1, "renuncia"].mean()
    tasa_sin_ascenso = df.loc[df["tiene_ascenso_ultimos_2_años"] == 0, "renuncia"].mean()
    assert tasa_con_ascenso < tasa_sin_ascenso


def test_no_es_aleatorio_puro(df):
    # Con lógica interna, al menos una variable correlaciona con la renuncia por encima de |0.3|.
    corr = df[FEATURES].corrwith(df["renuncia"]).abs()
    assert corr.max() > 0.3


def test_reproducible():
    a = generar_empleados(n=50, semilla=7)
    b = generar_empleados(n=50, semilla=7)
    assert a.equals(b)


def test_n_invalido():
    with pytest.raises(ValueError):
        generar_empleados(n=0)


def test_desbalance_moderado(df):
    tasa = df["renuncia"].mean()
    assert 0.2 < tasa < 0.45
    assert np.isclose(df["renuncia"].sum() + (df["renuncia"] == 0).sum(), len(df))
