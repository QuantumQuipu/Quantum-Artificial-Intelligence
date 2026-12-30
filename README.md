<div align="center">

# Quantum AI Workshop

**Computación cuántica y aprendizaje automático, de la teoría al experimento.**

Nueve laboratorios en español · Tres días · Simulación en CPU

**Ricardo A. Quispe Mendizábal** · QuantumQuipu y AI Playgrounds

[Guía de instalación](INSTALACION.md) · [Inicio rápido](#empezar) · [Laboratorios](#laboratorios) · [Resultados](#resultados)

</div>

![Dos esferas de Bloch conectadas por un canal cuántico y otro clásico](notebooks/headers/01_quantum_playground.png)

Un recorrido desde la medición de estados hasta la optimización combinatoria, la clasificación, la generación de muestras y el control de un agente.

Cada notebook presenta la derivación, el experimento, una comprobación independiente y ejercicios. El código se ejecuta en simuladores de CPU.

## Empezar

**¿Es tu primera vez?** Sigue la [guía de instalación para Windows, macOS y Linux](INSTALACION.md). Te lleva desde la descarga de `uv` hasta la primera tabla del laboratorio 01 e incluye [soluciones a problemas frecuentes](INSTALACION.md#resolver-problemas).

Si ya tienes `uv`, abre una terminal en la carpeta que contiene `pyproject.toml` y `uv.lock`. La primera instalación requiere Internet. Los tres comandos preparan Python 3.12, comprueban los simuladores en un kernel de Jupyter y abren JupyterLab.

~~~sh
uv sync --locked --python 3.12
uv run --locked python -m src.check
uv run --locked python -m jupyterlab
~~~

Abre [01 · Quantum Playground](notebooks/01_quantum_playground.ipynb) en JupyterLab y selecciona **Python 3 (ipykernel)**. Ejecuta las primeras dos celdas de código con **Mayús + Intro**. Compara las probabilidades de los estados |+⟩ y |−⟩ antes de pasar a la tercera celda.

## Laboratorios

Puedes empezar por cualquiera de los nueve laboratorios. Conviene conocer Python, álgebra lineal y probabilidad. Los días 2 y 3 también usan conceptos básicos de aprendizaje automático.

En la primera celda de código elige `MODO = "workshop"` para clase o `MODO = "full"` para la corrida ampliada. Reinicia el kernel y usa **Run → Run All Cells** en ambos casos. En las actividades de predicción, sustituye `None` por tu respuesta para comprobarla.

| Día | Notebook | Qué se comprueba |
| --- | --- | --- |
| 1 | [01 · Quantum Playground](notebooks/01_quantum_playground.ipynb) | Diferencia entre Bell y una mezcla, fidelidad de teletransportación y efecto del ruido de fase con Qiskit Aer. |
| 1 | [02 · Quantum Signal Lab](notebooks/02_quantum_signal_lab.ipynb) | Interferencia, QFT frente a NumPy y resolución de la estimación de fase (QPE). |
| 1 | [03 · Algoritmos variacionales](notebooks/03_variational_algorithms.ipynb) | VQE frente a diagonalización exacta y QAOA para MaxCut, mochila 0–1 y TSP frente a enumeración. |
| 2 | [04 · Quantum Feature Maps](notebooks/04_quantum_feature_maps.ipynb) | De los círculos en 3D a los mapas de base, ángulos, amplitudes y Pauli. Fidelidad, recarga y geometría local. |
| 2 | [05 · Quantum Neural Networks](notebooks/05_hybrid_qnn.ipynb) | De XOR a una red híbrida. Gradientes, mediciones finitas, posición de las capas, CNOT y generalización. |
| 2 | [06 · Quantum Kernel Methods & QSVM](notebooks/06_quantum_kernels.ipynb) | Del margen al kernel de fidelidad. Retorno a cero, prueba SWAP, QSVC, alineación y comparación de siete modelos. |
| 3 | [07 · Quantum Vision Lab](notebooks/07_quantum_vision_lab.ipynb) | Clasificación de estados con una QCNN y un PQC plano, efecto del pooling y canales de quanvolution. |
| 3 | [08 · Quantum Generative Studio](notebooks/08_quantum_generative_studio.ipynb) | Born machine y QGAN sobre barras y franjas, cobertura de modos y distancia de variación total. |
| 3 | [09 · Quantum Agent Arena](notebooks/09_quantum_agent_arena.ipynb) | REINFORCE y actor-crítico en CartPole. Comparación de una MLP con actores híbridos de una y dos cargas. |

### Materiales del día 2

| Laboratorio | Apuntes | Presentación |
| --- | --- | --- |
| 04 | [Apuntes](Materials/D%C3%ADa%202/lecture_notes_04.pdf) | [Diapositivas](Materials/D%C3%ADa%202/presentation_04.pdf) |
| 05 | [Apuntes](Materials/D%C3%ADa%202/lecture_notes_05.pdf) | [Diapositivas](Materials/D%C3%ADa%202/presentation_05.pdf) |
| 06 | [Apuntes](Materials/D%C3%ADa%202/lecture_notes_06.pdf) | [Diapositivas](Materials/D%C3%ADa%202/presentation_06.pdf) |

## Resultados

Cada laboratorio escribe sus propias salidas en [results/](results/). Al repetir una celda, se actualizan los archivos del mismo nombre. Las entradas de referencia se conservan en `src/data/`, por lo que puedes regenerar las salidas desde cero.

| Salida | Ubicación |
| --- | --- |
| Semillas, backend, versiones, gráficas y tablas | `results/lab_01/` a `results/lab_09/` |
| QNN y posición de la capa entrenable | [Animación](results/lab_05/qnn_dos_planos.gif) · [Comparación por semilla](results/lab_05/qnn_posicion.csv) · [Geometría](results/lab_05/qnn_geometria.png) |
| Cierre del día 2 | [Siete fronteras](results/lab_06/dia2_fronteras.png) · [Métricas y tiempos](results/lab_06/dia2_resumen.csv) · [Métricas por semilla](results/lab_06/dia2_metricas.csv) |
| Matrices Gram del benchmark de kernels | [gram_benchmark.npz](results/lab_06/gram_benchmark.npz) |
| Checkpoints de QCBM y QGAN | [Laboratorio 08](results/lab_08/) |
| Checkpoints y repetición de CartPole | [Laboratorio 09](results/lab_09/) · [Ver repetición](results/lab_09/cartpole_replay.gif) |

## Estructura del repositorio

~~~text
notebooks/                   # Nueve notebooks con imágenes incrustadas
  headers/                   # PNG originales de las cabeceras
  illustrations/             # PNG originales de las ilustraciones
src/                         # Archivos .py de circuitos, modelos, datos y métricas
results/                     # Salidas y registro de cada ejecución
output/                      # Carpeta reservada, vacía por defecto
INSTALACION.md               # Instalación, primera prueba y solución de problemas
pyproject.toml               # Paquete y dependencias directas
uv.lock                      # Versiones y artefactos resueltos
~~~

Los notebooks importan las funciones directamente desde `src`, que se instala al sincronizar el entorno. Los archivos `.ipynb` incluyen sus imágenes y pueden compartirse individualmente para lectura. Para ejecutar sus celdas, abre los notebooks desde una copia del repositorio y usa su entorno de Python.

## Modos de ejecución

Cada notebook define los dos presupuestos en la primera celda de código. Ambos ejecutan todas las celdas, incluidos los gráficos, las animaciones y las extensiones. Los ejemplos de referencia mantienen los parámetros que se discuten en el texto. El estudio final recalcula sus réplicas con dos semillas en `workshop` y cinco en `full`. Los notebooks se distribuyen con `full` seleccionado y con sus resultados visibles.

| Laboratorio · presupuesto por réplica del estudio | `workshop` | `full` |
| --- | ---: | ---: |
| 01 · estimaciones por combinación | 80 | 1 000 |
| 02 · lecturas por fase y resolución | 256 | 8 192 |
| 03 · evaluaciones máximas de COBYLA | 80 | 400 |
| 04 · escalas del mapa | 6 | 12 |
| 05 · épocas máximas por arquitectura y profundidad | 12 | 400 |
| 06 · evaluaciones máximas de Powell en el barrido | 20 | 140 |
| 07 · épocas máximas por circuito | 12 | 400 |
| 08 · actualizaciones por generador | 200 | 500 |
| 09 · transiciones por política | 5 000 | 100 000 |

En 05 y 07, a partir de la época 50, cada ajuste se detiene si la mejora del mínimo de pérdida en validación es inferior a 0,001 en 25 épocas. La selección de pesos también usa validación.

En 05, compara XOR con ángulos fijos y aprendidos. Después observa cómo cambia la lectura de una misma entrada al mover la capa entrenable. En 06, vuelve a esa transformación y comprueba si cambia la fidelidad. La comparación final entrena siete modelos desde cero en cada partición. Mantiene las 30 épocas de las redes y el límite de 35 evaluaciones del mapa para reproducir el protocolo de referencia. El número de particiones cambia con el modo.

En 08, el estudio compara la QGAN original, la ajustada, el entrenamiento directo y Bernoulli. La variante ajustada usa tres pasos del discriminador por actualización del generador.

En 09, los dos actores híbridos de PPO ejecutan circuitos de cuatro qubits con PennyLane en `default.qubit`. La fórmula de las lecturas solo se usa para comprobar el circuito y sus gradientes. En `replicas/runs.csv`, `qnode_calls` acumula las llamadas por lote, `qnode_grad_calls` cuenta las que requieren gradientes y `eval_calls` cuenta las de la evaluación de esa fila. Cada actor se evalúa con 10 escenarios por corte en clase y 50 en la corrida ampliada. Se reserva otra batería independiente del mismo tamaño para la prueba final. Ambos estudios guardan el diagnóstico por semilla en `replicas/criterio.csv`. Los ejemplos iniciales conservan sus presupuestos de referencia.

Cada ejecución actualiza `results/lab_NN/ejecucion.json` y las tablas `replicas/runs.csv` y `replicas/summary.csv` dentro de la carpeta del laboratorio. El registro documenta lo que se ejecutó. Para cambiar un presupuesto, edita la primera celda. Las tablas de estabilidad de los laboratorios 03 y 05–09 permiten distinguir una mejora tardía de una meseta. Comprueba también la calidad alcanzada.

## Ejecución desde la terminal

El mismo selector puede cambiarse en memoria desde la raíz del proyecto. El comando actualiza `results/` y conserva intacto el archivo `.ipynb`. Si omites `--mode`, la terminal usa `workshop`.

~~~sh
uv run --locked python -m src.run 04 --mode workshop
uv run --locked python -m src.run 04 --mode full
~~~

## Interpretar los resultados

- Los experimentos pequeños de VQE y QAOA usan diagonalización o enumeración como referencia. En mochila y TSP se reportan por separado energía penalizada, factibilidad y probabilidad de muestrear el óptimo.
- Los clasificadores de los laboratorios 05 y 06 comparten particiones estratificadas de *two moons*. Las transformaciones se ajustan con entrenamiento y se registran semillas para repetir los experimentos. El conjunto de dígitos se carga desde scikit-learn. [Ficha de los datos de dígitos](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html).
- Los experimentos distinguen expectativas exactas del simulador y frecuencias obtenidas con shots. En CartPole, las semillas de evaluación se separan del entrenamiento. Los tiempos y resultados corresponden a las instancias, dispositivos y presupuestos descritos en cada laboratorio.
