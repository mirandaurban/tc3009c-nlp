# TC3009C · Sistema de soporte técnico basado en PLN

Recibe una solicitud de soporte en español, la clasifica en una de cuatro categorías (acceso, pagos, conectividad, software), busca documentos en una base de conocimiento de 10 documentos y responde con una oración extraída del documento fuente, citando su identificador, título y origen. Si la evidencia no basta, se abstiene y lo dice.

## Requisitos

- Python 3.12 o 3.13.
- Para el clasificador contextual (el integrado): acceso a Hugging Face una vez, para guardar en caché el encoder `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` con la revisión `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`. Sin esa caché, los notebooks 04 y 05 no se ejecutan.

## Instalación

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q          # debe mostrar 30 passed
```

`requirements.txt` incluye torch, transformers, huggingface-hub, safetensors, tokenizers y accelerate, que son necesarios para el clasificador contextual.

## Verificar el clasificador contextual

```bash
python -c "from src.classification.predictor import load_by_kind as f; c=f('contextual'); print(c.classes_, c.predict_proba(['No puedo entrar']).sum(axis=1))"
```

Debe imprimir las cuatro categorías y sumas de 1.0.

Importante: El aviso MISSING indica que la cabeza de clasificación no está en el encoder base. Se inicializa y luego se reemplaza por los pesos entrenados del checkpoint, cuyas claves se verifican al cargar. La validez del modelo se comprueba con la matriz de confusión de prueba (F1 macro 0.867)

## Orden de ejecución

Desde la raíz del repositorio:

| Paso | Archivo                                    | Qué produce                                                                                                                       |
| ---- | ------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------- |
| 1    | `notebooks/01_data_exploration.ipynb`      | Exploración de datos                                                                                                              |
| 2    | `notebooks/02_model_comparison.ipynb`      | `models/clasico.joblib`, `results/classification/comparacion.json`                                                                |
| 3    | `notebooks/03_retrieval_experiments.ipynb` | `results/retrieval/recuperacion.json` (global vs. condicionada, con clasificador clásico)                                         |
| 4    | `notebooks/04_sistema.ipynb`               | `results/sistema/configuracion.json`, evaluación final, ablaciones, figuras de β y umbrales                                       |
| 5    | `notebooks/05_fallos_y_mejora.ipynb`       | `results/sistema/diagnostico_fallos.csv`, `results/sistema/mejora_antes_despues.csv`, figuras de resultados y matriz de confusión |

El notebook 04 elige el clasificador con el ganador de `results/classification/comparacion.json`, y la bandera `USAR_CONTEXTUAL` (en la celda de configuración) lo controla:

- `USAR_CONTEXTUAL = True` (valor por defecto): usa el contextual. Necesita la caché descrita arriba. Es la configuración de los resultados del reporte.
- `USAR_CONTEXTUAL = False`: usa el clásico, no necesita caché y queda registrado en `configuracion.json`. Los resultados serán los del clásico, no los del reporte.

Para ejecutarlos desde la línea de comandos:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/04_sistema.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/05_fallos_y_mejora.ipynb
```

## Uso

```python
from src.pipeline import support_system
support_system("¿Cómo activo la VPN?")
```

Regresa `status` (`answered`, `abstained` o `invalid`), `label`, `confidence`, `sources` (id, título, puntaje y origen del documento), `answer` y `reason`. Las entradas vacías, no textuales, de más de 500 caracteres o sin letras se rechazan sin buscar.

## Estructura

- `src/data`: carga y validación de solicitudes, base de conocimiento y metadatos de categorías.
- `src/classification`: clasificador clásico (TF-IDF con Naive Bayes) y clasificador contextual.
- `src/retrieval`: TF-IDF con similitud coseno; búsqueda global, restringida a candidatos o con bono.
- `src/generation`: respuesta extractiva y regla de abstención con umbrales calibrados en validación.
- `src/evaluation`: consultas etiquetadas y métricas (Recall@k, MRR).
- `src/pipeline.py`: integración de los componentes y validación de entrada.
- `tests/`: 30 pruebas automatizadas.

## Protocolo de evaluación

Las particiones son de validación y prueba, separadas por familia de solicitud. La elección de modelo, estrategia y umbrales usa solo validación. La prueba se reporta una vez por configuración final. Las ablaciones sobre prueba son informativas y no se usaron para elegir nada.

## Limitaciones conocidas

- La validación del contextual está inflada: la misma validación eligió la época de entrenamiento. La cifra de referencia es la de prueba.
- Las particiones de validación y prueba tienen 15 o 20 consultas cada una; las diferencias de una o dos consultas no son concluyentes.
- Las probabilidades del clasificador no están calibradas.
- Las ablaciones que retiran la clasificación usan los umbrales calibrados para la configuración final.
