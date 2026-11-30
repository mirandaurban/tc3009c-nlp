# TC3009C · Sistema de soporte técnico basado en PLN

Sistema que clasifica una solicitud de soporte (acceso, pagos, conectividad, software), recupera documentos de una base de conocimiento de 10 documentos, responde con una oración extractiva citando el documento fuente, o se abstiene cuando la evidencia no es suficiente.

## Instalación

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                      # 54 pruebas
```

Opcional, solo para el clasificador contextual:

```bash
pip install -r requirements-contextual.txt
```

## Orden de ejecución

| Paso | Archivo | Qué produce |
|---|---|---|
| 1 | `notebooks/01_data_exploration.ipynb` | Exploración de datos |
| 2 | `notebooks/02_model_comparison.ipynb` | `models/clasico.joblib`, `results/classification/comparacion.json` |
| 3 | `notebooks/03_retrieval_experiments.ipynb` | `results/retrieval/recuperacion.json` (global vs. condicionada) |
| 4 | `notebooks/04_sistema.ipynb` | `results/sistema/configuracion.json`, evaluación final, figuras de β, umbrales y ablaciones |
| 5 | `notebooks/05_fallos_y_mejora.ipynb` | `results/sistema/diagnostico_fallos.csv`, figuras de resultados y matriz de confusión |

Los notebooks 02 a 05 deben ejecutarse en ese orden desde la raíz del repositorio. El notebook 04 necesita la configuración de validación que escribe; si falta, `src/pipeline.py` lo indica.

## Uso

```python
from src.pipeline import support_system
support_system("¿Cómo activo la VPN?")
```

Regresa `status` (`answered`, `abstained` o `invalid`), `label`, `sources` (id, título, puntaje y origen del documento) y `answer`.

## Estructura

- `src/data`: carga y validación de solicitudes, base de conocimiento y metadatos de categorías.
- `src/classification`: predicción con el modelo clásico y entrenamiento contextual (opcional).
- `src/retrieval`: TF-IDF con similitud coseno; búsqueda global, restringida a candidatos o con bono.
- `src/generation`: respuesta extractiva y regla de abstención con umbrales calibrados en validación.
- `src/evaluation`: consultas etiquetadas y métricas (Recall@k, MRR).
- `src/pipeline.py`: integración de los componentes y validación de entrada.

## Protocolo de evaluación

Las particiones son de validación y prueba, separadas por familia de solicitud (ver `data/`). La selección de modelos, estrategia y umbrales usa solo validación. La prueba se evalúa una vez por configuración final.

## Limitaciones conocidas

- El clasificador contextual no se pudo entrenar ni evaluar en el entorno de desarrollo (sin acceso a Hugging Face); su sección del notebook 02 se omite si no hay pesos locales.
- Las 20 consultas de prueba son pocas; las diferencias de un documento cambian mucho las métricas.
- Las probabilidades del clasificador no están calibradas.
