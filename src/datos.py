"""Generación del dataset sintético de empleados para predecir renuncias.

El dataset no es aleatorio puro: cada variable se genera a partir de las anteriores
con reglas que imitan una empresa real. Las reglas están numeradas (R1..R9) para
citarlas en el notebook.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Columnas exigidas por el enunciado, en el orden en que se usan en el modelo.
FEATURES = [
    "edad",
    "años_en_empresa",
    "salario_mensual",
    "horas_extra_semana",
    "satisfaccion_laboral",
    "num_proyectos_año",
    "distancia_casa_trabajo_km",
    "ultima_evaluacion_desempeño",
    "capacitaciones_recibidas",
    "tiene_ascenso_ultimos_2_años",
]
OBJETIVO = "renuncia"

# Puestos ordenados por nivel y su rango salarial base (USD, Ecuador).
PUESTOS = ["Asistente", "Analista", "Senior", "Jefe de área", "Gerente"]
SALARIO_BASE = {
    "Asistente": (520, 760),
    "Analista": (850, 1300),
    "Senior": (1400, 2100),
    "Jefe de área": (2200, 3100),
    "Gerente": (3200, 4600),
}


def _sigmoide(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def generar_empleados(n: int = 400, semilla: int = 42) -> pd.DataFrame:
    """Devuelve un DataFrame con ``n`` empleados coherentes y la variable ``renuncia``."""
    if n < 1:
        raise ValueError("n debe ser positivo")
    rng = np.random.default_rng(semilla)

    # R1. Edad entre 22 y 60, con más empleados jóvenes (pirámide típica de oficina).
    edad = np.clip(np.round(22 + rng.gamma(shape=2.2, scale=6.5, size=n)), 22, 60).astype(int)

    # R2. Antigüedad coherente con la edad: nadie entra antes de los 22 años
    #     y el máximo es 20 años en la empresa.
    max_antig = np.minimum(edad - 22, 20)
    fraccion = rng.beta(1.3, 2.4, size=n)  # la mayoría lleva pocos años
    años = np.floor(fraccion * (max_antig + 1)).astype(int)
    años = np.minimum(años, max_antig)

    # R3. El puesto sube con la experiencia total (edad) y con la antigüedad.
    nivel_lat = 0.06 * (edad - 22) + 0.11 * años + rng.normal(0, 0.55, n)
    nivel = np.clip(np.round(nivel_lat), 0, len(PUESTOS) - 1).astype(int)
    puesto = np.array(PUESTOS)[nivel]

    # R4. Salario según el puesto, con un 2 % extra por año de antigüedad.
    bajo = np.array([SALARIO_BASE[p][0] for p in puesto])
    alto = np.array([SALARIO_BASE[p][1] for p in puesto])
    salario = rng.uniform(bajo, alto) * (1 + 0.02 * años)
    salario = np.round(salario, 2)

    # R5. Proyectos por año: más carga en niveles medios y altos.
    proyectos = np.clip(rng.poisson(2.6 + 0.55 * nivel), 1, 10)

    # R6. Horas extra crecen con el número de proyectos.
    horas_extra = np.clip(np.round(rng.normal(1.6 * proyectos - 1.5, 2.6)), 0, 20).astype(int)

    # Distancia casa-trabajo: la mayoría vive cerca y unos pocos en otros cantones.
    distancia = np.clip(np.round(rng.lognormal(mean=2.4, sigma=0.75, size=n), 1), 1, 80)

    # Capacitaciones por año (0 a 5) y evaluación de desempeño (0 a 1).
    capacitaciones = np.clip(rng.poisson(1.8, n), 0, 5)
    evaluacion = np.clip(rng.beta(5, 2.2, n) + 0.025 * capacitaciones, 0, 1).round(2)

    # R7. Ascenso: más probable con buena evaluación y al menos dos años en la empresa.
    p_ascenso = _sigmoide(-2.3 + 4.0 * (evaluacion - 0.6) + 0.9 * (años >= 2))
    ascenso = (rng.random(n) < p_ascenso).astype(int)

    # Salario relativo a su puesto: -1 si está en el piso del rango, +1 en el techo.
    rel_salario = (salario / (1 + 0.02 * años) - (bajo + alto) / 2) / ((alto - bajo) / 2)

    # R8. Satisfacción (1-5): baja con horas extra y distancia; sube con ascenso,
    #     capacitación y salario relativo alto.
    sat_lat = (
        3.5
        - 0.11 * horas_extra
        - 0.012 * distancia
        + 0.75 * ascenso
        + 0.18 * capacitaciones
        + 0.35 * rel_salario
        + rng.normal(0, 0.75, n)
    )
    satisfaccion = np.clip(np.round(sat_lat), 1, 5).astype(int)

    # R9. Probabilidad de renuncia (modelo logístico oculto):
    #     - insatisfacción y horas extra la elevan, y más aún si coinciden;
    #     - vivir lejos la eleva un poco;
    #     - un ascenso reciente y un buen salario relativo la reducen;
    #     - la antigüedad crea arraigo;
    #     - el talento alto (evaluación > 0.8) sin ascenso busca otra empresa.
    logit = (
        -0.40
        - 1.15 * (satisfaccion - 3)
        + 0.14 * (horas_extra - 6)
        + 1.40 * ((satisfaccion <= 2) & (horas_extra >= 10))
        + 0.025 * (distancia - 12)
        - 1.30 * ascenso
        - 0.60 * rel_salario
        - 0.09 * años
        + 1.05 * ((evaluacion > 0.8) & (ascenso == 0))
        + rng.normal(0, 0.40, n)
    )
    renuncia = (rng.random(n) < _sigmoide(logit)).astype(int)

    df = pd.DataFrame(
        {
            "empleado_id": [f"EMP-{i:04d}" for i in range(1, n + 1)],
            "puesto": puesto,
            "edad": edad,
            "años_en_empresa": años,
            "salario_mensual": salario,
            "horas_extra_semana": horas_extra,
            "satisfaccion_laboral": satisfaccion,
            "num_proyectos_año": proyectos.astype(int),
            "distancia_casa_trabajo_km": distancia,
            "ultima_evaluacion_desempeño": evaluacion,
            "capacitaciones_recibidas": capacitaciones.astype(int),
            "tiene_ascenso_ultimos_2_años": ascenso,
            "renuncia": renuncia,
        }
    )
    return df


def guardar(df: pd.DataFrame, ruta: str | Path) -> Path:
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ruta, index=False, encoding="utf-8")
    return ruta


if __name__ == "__main__":
    destino = guardar(generar_empleados(), Path(__file__).resolve().parents[1] / "datos" / "empleados.csv")
    print(f"Dataset guardado en {destino}")
