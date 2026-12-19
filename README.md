# Tarea 1 · Aprendizaje supervisado: predicción de renuncias

Base de Conocimiento · Ingeniería de Software · 7.º semestre · ESPOCH

Construyo un dataset propio de 400 empleados con reglas de coherencia, lo exploro y comparo tres
clasificadores (Regresión Logística, Random Forest y Gradient Boosting) para predecir si un empleado
renunciará en los próximos 6 meses. El mejor modelo se valida con k-fold (k = 5) y se optimiza con
`GridSearchCV`.

## Estructura

```
tarea1-supervisado/
├─ notebooks/tarea1_supervisado.ipynb   notebook principal, ya ejecutado
├─ src/datos.py                         generador del dataset (reglas R1–R9)
├─ src/evaluacion.py                    división 80/20, StandardScaler solo con train, métricas
├─ datos/empleados.csv                  dataset generado (semilla 42)
├─ resultados/                          figuras (.png) y tablas (.csv)
├─ tests/                               pruebas automáticas (pytest)
└─ requirements.txt
```

## Instalación y ejecución

Requisitos: Python 3.11.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

| Qué | Comando |
|---|---|
| Abrir el notebook | `jupyter notebook notebooks/tarea1_supervisado.ipynb` → *Run All* |
| Ejecutarlo sin abrirlo | `jupyter nbconvert --to notebook --execute --inplace notebooks/tarea1_supervisado.ipynb` |
| Regenerar solo el dataset | `python -m src.datos` |
| Pruebas | `python -m pytest -q` |

## Resultados (conjunto de prueba, 80 empleados)

| Modelo | Accuracy | Precisión | Recall | F1 | AUC-ROC |
|---|---|---|---|---|---|
| Regresión Logística | 0.812 | 0.655 | 0.792 | 0.717 | 0.866 |
| Random Forest | 0.787 | 0.684 | 0.542 | 0.605 | 0.813 |
| Gradient Boosting | 0.762 | 0.647 | 0.458 | 0.537 | 0.804 |
| Regresión Logística optimizada | 0.825 | 0.679 | 0.792 | 0.731 | 0.867 |

Validación cruzada 5-fold del mejor modelo: F1 = 0.614 ± 0.044.
