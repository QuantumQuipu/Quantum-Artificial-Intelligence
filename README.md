<div align="center">

# Quantum AI Workshop

**De la medición de un qubit al entrenamiento de un agente**

Tres jornadas · Nueve laboratorios · Material en español · Simulación en CPU

[Programa y PDF](#programa-y-materiales) · [Instalación](INSTALACION.md) · [Primera práctica](#empezar) · [Resultados](#resultados) · [Reproducibilidad](#modos-de-ejecución)

</div>

![Dos esferas de Bloch representan los estados de dos qubits conectados por un canal cuántico y uno clásico.](notebooks/headers/01_quantum_playground.png)

**¿Pueden dos estados cuánticos distintos producir el mismo histograma?** Sí. En la primera práctica prepararás dos estados que dan las mismas probabilidades al medir en una base. Al cambiar la base podrás distinguirlos. Elegir qué medir será igual de importante al entrenar una red neuronal, evaluar un generador de imágenes o decidir qué agente controla mejor un sistema.

En este taller aprenderás a construir circuitos, integrarlos en modelos de aprendizaje automático y contrastar sus resultados con cálculos exactos y métodos clásicos. En cada comparación tendrás que responder dos preguntas. **¿Qué evidencia permite atribuir una mejora al modelo? ¿Cuánto cuesta obtenerla?**

**Docente** · Ricardo A. Quispe Mendizábal · QuantumQuipu y AI Playgrounds<br>
**Ayudantes de cátedra** · Pedro Rojas Fernández y Kevin Durán

## Cómo aprovechar el taller

- **Para estudiar la teoría**, empieza por el [seminario de introducción a la computación cuántica de Kevin Durán](Materials/D%C3%ADa%201/Introduccion_a_la_Computacion_Cuantica.pdf). Las diapositivas presentan la pregunta de cada laboratorio y los apuntes desarrollan las derivaciones y ejemplos.
- **Para experimentar**, prepara el [entorno de trabajo](INSTALACION.md) y abre el primer cuaderno. Antes de ejecutar cada bloque, escribe qué esperas observar. Después cambia una sola condición y comprueba si tu explicación sigue siendo válida.
- **Para analizar los experimentos sin entrenar**, consulta las [tablas y figuras publicadas](#resultados). Los cuadernos incluyen las salidas de la ejecución completa. Si GitHub no muestra un cuaderno por su tamaño, ábrelo localmente en JupyterLab.

Se recomienda conocer las operaciones básicas de Python, vectores, matrices y probabilidad. Para las dos últimas jornadas conviene estar familiarizado con funciones de pérdida, gradientes y la separación entre entrenamiento y prueba. El seminario introduce los qubits y los circuitos desde sus fundamentos físicos.

<a name="laboratorios"></a>

## Programa y materiales

Cada fila reúne el **cuaderno ejecutable** y sus **dos PDF**. Puedes seguir las jornadas en orden o abrir un laboratorio independiente. En la [carpeta de materiales](Materials/) encontrarás los 19 PDF organizados por día.

### Día 1 · Medición, interferencia y optimización

El primer día aprenderás a predecir qué información revela una medición. Después usarás la interferencia para estimar una fase y cerrarás la jornada ajustando circuitos para resolver problemas pequeños cuyo óptimo puedes calcular de forma independiente.

| Laboratorio | Pregunta y experimento | Material en PDF |
| --- | --- | --- |
| [01 · Quantum Playground](notebooks/01_quantum_playground.ipynb) | **¿Qué oculta un histograma?** Cambia la base de medida, compara un estado de Bell con una mezcla y estudia cómo el ruido de fase afecta a la teletransportación. | [Apuntes](Materials/D%C3%ADa%201/lecture_notes_01.pdf) · [Diapositivas](Materials/D%C3%ADa%201/presentation_01.pdf) |
| [02 · Quantum Signal Lab](notebooks/02_quantum_signal_lab.ipynb) | **¿Por qué aparecen varios picos al estimar una fase?** Contrasta la transformada cuántica de Fourier con NumPy y varía la resolución del registro de estimación. | [Apuntes](Materials/D%C3%ADa%201/lecture_notes_02.pdf) · [Diapositivas](Materials/D%C3%ADa%201/presentation_02.pdf) |
| [03 · Algoritmos variacionales](notebooks/03_variational_algorithms.ipynb) | **¿Una energía media baja garantiza una solución óptima en un intento?** Comprueba la energía estimada por VQE mediante diagonalización. En MaxCut, mochila y el problema del viajante, compara las soluciones de QAOA con el óptimo exacto. | [Apuntes](Materials/D%C3%ADa%201/lecture_notes_03.pdf) · [Diapositivas](Materials/D%C3%ADa%201/presentation_03.pdf) |

**Para discutir al finalizar.** En la [tabla de correlaciones del laboratorio 01](results/lab_01/bell.csv), el estado de Bell y la mezcla tienen correlación 1 al medir ambos qubits en Z. Al medirlos en X, la correlación es 1 para el estado de Bell y 0 para la mezcla. ¿Qué conclusión habrías extraído si solo hubieras medido en Z?

[Ver la comparación de estados](results/lab_01/bell_frente_a_mezcla.png) · [Explorar la resolución de fase](results/lab_02/resolucion_qpe.gif) · [Observar la distribución de QAOA](results/lab_03/qaoa_distribucion.gif)

### Día 2 · Representación de datos y aprendizaje supervisado

Dos puntos cercanos en el espacio original pueden volverse difíciles de distinguir al codificarlos en un circuito. Para estudiar esta transformación trabajarás con dos clases en forma de media luna. Primero examinarás la geometría de la representación. Después entrenarás una red híbrida y compararás siete clasificadores sobre las mismas particiones de datos.

| Laboratorio | Pregunta y experimento | Material en PDF |
| --- | --- | --- |
| [04 · Quantum Feature Maps](notebooks/04_quantum_feature_maps.ipynb) | **¿Pueden dos entradas distintas producir el mismo estado?** Compara codificaciones de datos y analiza cómo la escala y la carga repetida de las entradas modifican la fidelidad entre estados. | [Apuntes](Materials/D%C3%ADa%202/lecture_notes_04.pdf) · [Diapositivas](Materials/D%C3%ADa%202/presentation_04.pdf) |
| [05 · Quantum Neural Networks](notebooks/05_hybrid_qnn.ipynb) | **¿Hace falta una compuerta CNOT para aprender una frontera curva?** Estudia los gradientes de una red híbrida y compara modelos al cambiar la posición de las capas y las conexiones entre qubits. | [Apuntes](Materials/D%C3%ADa%202/lecture_notes_05.pdf) · [Diapositivas](Materials/D%C3%ADa%202/presentation_05.pdf) |
| [06 · Kernels cuánticos y QSVM](notebooks/06_quantum_kernels.ipynb) | **¿Cuándo ayuda cambiar la medida de similitud?** Estima la fidelidad con dos circuitos, construye una matriz de similitudes y evalúa la clasificación de ejemplos nuevos. | [Apuntes](Materials/D%C3%ADa%202/lecture_notes_06.pdf) · [Diapositivas](Materials/D%C3%ADa%202/presentation_06.pdf) |

**Para discutir al finalizar.** En las [cinco particiones del estudio completo](results/lab_06/dia2_metricas.csv), la máquina de vectores de soporte con kernel gaussiano (RBF) logró un 98,5 % de aciertos de media en prueba y la red neuronal cuántica (QNN), un 92,0 %. ¿Dónde se concentran los errores de cada modelo? Consulta las [predicciones individuales](results/lab_06/dia2_predicciones.csv) antes de generalizar estas cifras a otros datos.

![Fronteras de decisión de los siete clasificadores en el problema de las dos lunas. Las zonas de desacuerdo permiten localizar qué ejemplos cambian de clase.](results/lab_06/dia2_fronteras.png)

[Explorar la escala del mapa](results/lab_04/escala_kernel.gif) · [Seguir el entrenamiento de la red](results/lab_05/entrenamiento_frontera.gif) · [Consultar métricas y tiempos](results/lab_06/dia2_resumen.csv)

### Día 3 · Visión, generación y aprendizaje por refuerzo

La última jornada cambia la tarea y, con ella, la forma de evaluar el aprendizaje. Para clasificar interesa el acierto ante perturbaciones. Para generar imágenes hay que comprobar qué patrones aparecen y con qué frecuencia. Para controlar un sistema importa tanto el resultado final como la experiencia que necesitó el agente para alcanzarlo.

| Laboratorio | Pregunta y experimento | Material en PDF |
| --- | --- | --- |
| [07 · Quantum Vision Lab](notebooks/07_quantum_vision_lab.ipynb) | **¿Cómo distinguir familias de estados con el mismo histograma en Z?** Compara una red convolucional cuántica (QCNN) con un circuito sin jerarquía, evalúa su robustez y aplica filtros cuánticos a parches de imagen. | [Apuntes](Materials/D%C3%ADa%203/lecture_notes_07.pdf) · [Diapositivas](Materials/D%C3%ADa%203/presentation_07.pdf) |
| [08 · Quantum Generative Studio](notebooks/08_quantum_generative_studio.ipynb) | **¿Un generador que produce imágenes válidas aprendió toda la distribución?** Entrena una máquina de Born y dos variantes de una red generativa adversaria. Mide la cobertura de los seis patrones de barras y franjas y el error en sus probabilidades. | [Apuntes](Materials/D%C3%ADa%203/lecture_notes_08.pdf) · [Diapositivas](Materials/D%C3%ADa%203/presentation_08.pdf) |
| [09 · Quantum Agent Arena](notebooks/09_quantum_agent_arena.ipynb) | **¿Cómo elegir entre agentes que empatan?** Entrena políticas con REINFORCE, observa cómo cambia la elección de acciones al limitar las mediciones y compara cuatro políticas con PPO en CartPole. | [Apuntes](Materials/D%C3%ADa%203/lecture_notes_09.pdf) · [Diapositivas](Materials/D%C3%ADa%203/presentation_09.pdf) |

**Para discutir al finalizar.** En [CartPole](results/lab_09/cartpole_replay.gif), el agente desplaza un carro para mantener una vara en equilibrio. En la [prueba final de PPO](results/lab_09/replicas/summary.csv), las cuatro políticas alcanzaron los 500 pasos permitidos con las cinco semillas. ¿Qué política aprendió antes a sostener la vara? Examina el [déficit medio respecto a 500 pasos en cada corte de validación](results/lab_09/deficit_validacion.png).

[Examinar un filtro por parches](results/lab_07/filtro_por_parches.gif) · [Ver cómo aprenden los generadores](results/lab_08/convergencia_generadores.gif) · [Comparar el aprendizaje de los agentes](results/lab_09/convergencia_actores.gif)

<details>
<summary><strong>Glosario de los algoritmos del taller</strong></summary>

| Sigla | Qué hace en el taller |
| --- | --- |
| QFT y QPE | La transformada cuántica de Fourier (QFT) convierte un patrón de fases en amplitudes. La estimación de fase (QPE) usa su inversa para leer una aproximación de la fase de un autovalor. |
| VQE | El método variacional de estimación de autovalores ajusta un circuito para minimizar la energía media de un estado. |
| QAOA | El algoritmo de optimización cuántica aproximada alterna operaciones que codifican el coste y mezclan las soluciones candidatas. |
| QSVM | Una máquina de vectores de soporte utiliza una medida de similitud calculada con circuitos cuánticos. |
| PQC y QCNN | Un circuito cuántico parametrizado (PQC) contiene puertas ajustables. La red convolucional cuántica (QCNN) comparte parámetros entre regiones y reduce progresivamente los qubits que intervienen en la lectura. |
| QCBM y QGAN | Una máquina de Born cuántica (QCBM) genera muestras al medir el circuito. En la red generativa adversaria cuántica (QGAN), el generador aprende a partir de la señal de un discriminador. |
| REINFORCE y PPO | REINFORCE actualiza la política a partir de los retornos observados. La optimización proximal de políticas (PPO) usa un crítico para estimar la ventaja de las acciones y recorta el incentivo para cambios excesivos de probabilidad. |

</details>

## Empezar

Los experimentos usan **Python 3.12 y simuladores en CPU**. Puedes realizarlos sin GPU, cuenta en la nube ni acceso a un procesador cuántico. Qiskit Aer y PennyLane simulan los circuitos. PyTorch y scikit-learn permiten entrenar y comparar modelos. Gymnasium proporciona el entorno de control.

1. [Descarga el repositorio completo en ZIP](https://github.com/QuantumQuipu/Quantum-Artificial-Intelligence/archive/refs/heads/main.zip) y extrae su contenido. Si prefieres Git, ejecuta `git clone https://github.com/QuantumQuipu/Quantum-Artificial-Intelligence.git`.
2. Sigue la [guía de instalación para Windows, macOS y Linux](INSTALACION.md) para instalar `uv` y comprobar la compatibilidad de tu equipo. La primera instalación requiere conexión a Internet.
3. Abre una terminal en la carpeta que contiene `pyproject.toml` y `uv.lock`. Ejecuta estos comandos en orden.

```sh
uv sync --locked --python 3.12
uv run --locked python -m src.check
uv run --locked python -m jupyterlab
```

El primer comando prepara el entorno. El segundo comprueba el kernel de Jupyter y los simuladores sin modificar los resultados. El tercero abre JupyterLab. Si falla alguna comprobación, consulta [cómo resolver problemas de instalación](INSTALACION.md#resolver-problemas).

### Primera práctica

> **Antes de ejecutar.** Si deseas conservar las salidas publicadas, copia la carpeta `results/` en otra ubicación. La primera celda de código ya modifica el registro. Ambos modos escriben en las mismas carpetas.

1. Abre [01 · Quantum Playground](notebooks/01_quantum_playground.ipynb). Selecciona **Python 3 (ipykernel)** o el [kernel del proyecto](INSTALACION.md#comprobar-el-kernel).
2. En la primera celda de código, cambia el selector a `MODO = "workshop"` y pulsa **Mayús + Intro**. Tras el texto explicativo, ejecuta también la segunda celda de código. Espera a que termine aunque veas una tabla guardada.
3. **Comprueba tu predicción.** En la tabla «Mismas probabilidades en Z», los estados |+⟩ y |−⟩ deben dar 0,500 en ambas columnas de probabilidad. Busca el signo que cambia en la columna de amplitudes. ¿Qué ocurrirá cuando midas en la base X?
4. Para completar el laboratorio, reinicia el kernel y elige **Run → Run All Cells**. Al terminar, [comprueba el registro](#resultados).

## Modos de ejecución

En JupyterLab, elige el valor de `MODO` en la primera celda de código. Los cuadernos se distribuyen con `MODO = "full"` y salidas visibles. Al cambiar el modo, reinicia el kernel y ejecuta **todas las celdas en orden**, incluidas las extensiones. Ambos modos cubren el mismo recorrido.

- **`workshop`** reduce el cálculo para la clase. El estudio final usa las semillas 42 y 73.
- **`full`** amplía el presupuesto e incorpora las semillas 101, 137 y 181, para un total de cinco.

Una **semilla** fija el punto de partida del generador de números aleatorios. Repetir el estudio con semillas diferentes permite observar cuánto varía el resultado entre réplicas. Para una primera exploración utiliza `workshop`. Para contrastar tus cifras con las publicadas, elige `full`.

<details>
<summary><strong>Consultar los presupuestos de los nueve estudios y sus actividades</strong></summary>

### Presupuesto del estudio final

Cada cifra corresponde a **una semilla** y a la unidad indicada. Las mediciones repetidas (*shots*) producen muestras del circuito que permiten estimar una probabilidad. Una réplica del estudio puede contener muchas estimaciones, entrenamientos o episodios.

| Laboratorio y unidad por semilla | `workshop` | `full` |
| --- | ---: | ---: |
| 01 · Estimaciones de fidelidad por combinación de ruido y número de mediciones | 80 | 1 000 |
| 02 · Mediciones por fase y resolución en la extensión de QPE | 256 | 8 192 |
| 03 · Máximo de evaluaciones de COBYLA por profundidad de QAOA | 80 | 400 |
| 04 · Escalas evaluadas por mapa | 6 | 12 |
| 05 · Máximo de épocas por arquitectura y profundidad | 12 | 400 |
| 06 · Mayor presupuesto de evaluaciones de Powell en el barrido de alineación | 20 | 140 |
| 07 · Máximo de épocas por circuito | 12 | 400 |
| 08 · Actualizaciones por generador entrenable | 200 | 500 |
| 09 · Transiciones de entrenamiento por actor de PPO | 20 000 | 100 000 |

En el **laboratorio 01** se cruzan siete tamaños de muestra, de 32 a 2 048 mediciones, con tres probabilidades de error de fase (0,05, 0,20 y 0,50). Así, para una combinación concreta, `full` produce 1 000 estimaciones por semilla. Para cada semilla se calcula la raíz del error cuadrático medio (RMSE). El resumen describe la media y la dispersión de esos cinco valores.

### Actividades con presupuesto propio

| Actividad | `workshop` | `full` |
| --- | ---: | ---: |
| 02 · Mediciones por fase, resolución y semilla en el ejemplo de la sección 2 | 1 024 | 1 024 |
| 05 · Pasos de optimización de XOR | 40 | 100 |
| 05 · Inicializaciones por tamaño del circuito en el estudio de gradientes | 16 | 96 |
| 05 · Épocas por ajuste al cambiar la posición de la capa entrenable | 15 | 80 |
| 06 · Mediciones por circuito en retorno a cero, intercambio y QSVM con muestreo | 1 024 | 8 192 |

En el **laboratorio 06**, la comparación de siete modelos al cierre del día 2 mantiene 30 épocas para las redes y un máximo de 35 evaluaciones para alinear el mapa. Se entrenan los modelos desde cero sobre las mismas particiones dentro de cada semilla. El modo determina si se usan dos o cinco particiones.

</details>

## Ejecución desde la terminal

Desde la raíz del proyecto, ejecuta uno de estos comandos. Sustituye `04` por el número del laboratorio que te interese, del `01` al `09`. Si omites `--mode`, `src.run` usa `workshop`, incluso si el cuaderno tiene seleccionado `full`.

~~~sh
uv run --locked python -m src.run 04 --mode workshop
uv run --locked python -m src.run 04 --mode full
~~~

El comando sustituye el valor de `MODO` en memoria, ejecuta el cuaderno completo y actualiza `results/`. El archivo `.ipynb` conserva sus salidas anteriores. Mantén una única asignación directa en la primera celda de código. Se admiten comillas simples o dobles, espacios y un comentario final, por ejemplo `MODO = 'workshop'  # clase`.

Por defecto, `src.check` y `src.run` usan el kernel `python3`. Si [registraste el kernel del proyecto](INSTALACION.md#comprobar-el-kernel), especifica su nombre en ambos comandos.

~~~sh
uv run --locked python -m src.check --kernel quantum-ai
uv run --locked python -m src.run 04 --mode workshop --kernel quantum-ai
~~~

## Resultados

Cada laboratorio escribe en `results/lab_NN/`, donde `NN` va de `01` a `09`. Los modos comparten la carpeta y pueden sobrescribir archivos del mismo nombre. Para comparar dos ejecuciones, conserva una copia de la carpeta completa antes de iniciar la siguiente.

### Cómo leer una tabla de resultados

En el [resumen del laboratorio 01](results/lab_01/replicas/summary.csv), elige la serie `p = 0,2` y compara las filas de 32 y 2 048 mediciones. En la ejecución publicada, la raíz del error cuadrático medio (RMSE) baja de 0,0692 a 0,0089. El estimador de fidelidad gana precisión al repetir la medición. La probabilidad de error de fase del canal sigue siendo 0,2.

Para reconstruir la comparación, abre las [réplicas individuales](results/lab_01/replicas/runs.csv). Cada fila recoge una semilla y una condición experimental. En el resumen, `n = 5` cuenta las semillas, `mean` es la media de sus errores y `sd` mide la dispersión entre ellas.

### Cómo verificar una ejecución

1. **Inicio.** Cada vez que ejecutas la primera celda de código, `ejecucion.json` recibe un nuevo `id_ejecucion`, el estado `en_curso`, el modo y los parámetros. En JupyterLab, anota el identificador de la salida de esa celda. Desde la terminal puedes consultarlo en el registro. Las tablas anteriores conservan su propio registro hasta que empiece a escribirse el nuevo estudio.
2. **Finalización.** Ejecuta todas las celdas, incluidas las extensiones, y comprueba que la última terminó sin errores. El cierre del estudio verifica que `replicas/runs.csv` y `replicas/summary.csv` se generaron en la sesión actual. Después registra el estado `completa` y guarda una copia de los metadatos en `replicas/ejecucion.json`.
3. **Comprobación.** Abre `ejecucion.json` y `replicas/ejecucion.json` dentro de la misma carpeta de laboratorio. Verifica que los dos indiquen `"estado": "completa"`, que sus campos `id_ejecucion` coincidan con el del inicio y que `modo` y `semillas_estudio` correspondan al presupuesto elegido.

Por ejemplo, si inicias el **laboratorio 02** en `workshop` después de una ejecución en `full` y te detienes antes de la extensión, el registro inicial puede indicar 256 mediciones mientras las tablas todavía contienen 8 192. Si falta un registro o un identificador, los identificadores difieren o figura `en_curso`, evita atribuir las tablas al nuevo inicio. Reinicia el kernel y repite el laboratorio completo.

### Qué contiene cada tabla

- En los laboratorios **01–08**, `replicas/runs.csv` contiene una fila por semilla (`seed`), serie (`series`) y valor de la variable estudiada (`x`). En `replicas/summary.csv`, `n` cuenta semillas, `mean` es la media de `value` y `sd` su desviación estándar muestral entre semillas para cada combinación de serie y valor de `x`.
- En el **laboratorio 09**, `replicas/episodes.csv` contiene el retorno por escenario. Cada fila de `replicas/runs.csv` promedia escenarios para un actor, una semilla de entrenamiento, un corte y un conjunto (`split`). En `replicas/summary.csv` se resumen las medias de prueba entre semillas por actor.
- En los **laboratorios 08 y 09**, `replicas/criterio.csv` muestra el diagnóstico por semilla. Las bandas de las figuras de convergencia representan la media más y menos una desviación estándar muestral entre semillas. El dibujo recorta el límite inferior en cero. El superior puede rebasar los 500 pasos de CartPole porque la banda describe dispersión.

| Salida | Ubicación |
| --- | --- |
| Semillas, simuladores, versiones, gráficas y tablas | [Resultados de los nueve laboratorios](results/) |
| QNN y posición de la capa entrenable | [Animación](results/lab_05/qnn_dos_planos.gif) · [Comparación por semilla](results/lab_05/qnn_posicion.csv) · [Geometría](results/lab_05/qnn_geometria.png) |
| Cierre del día 2 | [Siete fronteras](results/lab_06/dia2_fronteras.png) · [Métricas y tiempos](results/lab_06/dia2_resumen.csv) · [Métricas por semilla](results/lab_06/dia2_metricas.csv) · [Predicciones por ejemplo](results/lab_06/dia2_predicciones.csv) |
| Matrices de Gram de la comparación de kernels | [gram_benchmark.npz](results/lab_06/gram_benchmark.npz) |
| Pesos de los generadores del laboratorio 08 | [Máquina de Born](results/lab_08/checkpoints_qcbm.pt) · [Red adversaria](results/lab_08/checkpoints_qgan.pt) · [Criterio por semilla](results/lab_08/replicas/criterio.csv) |
| Pesos de las políticas y repetición de CartPole | [REINFORCE](results/lab_09/checkpoints_politicas.pt) · [Actores PPO](results/lab_09/replicas/checkpoints_ppo.pt) · [Ver repetición](results/lab_09/cartpole_replay.gif) |

### Pruebas de coherencia

Desde la raíz del proyecto, ejecuta las pruebas sobre los resultados distribuidos o después de completar los estudios. Puedes combinar laboratorios completos de ambos modos.

~~~sh
uv run --locked python -m unittest discover -s tests -v
~~~

Las pruebas contrastan los resúmenes con las réplicas, los retornos con los episodios y las predicciones con las matrices de confusión. También comprueban los registros de ejecución y varias identidades matemáticas. Se ejecutan sin volver a entrenar los modelos. Si un registro indica `en_curso`, completa ese laboratorio antes de interpretar sus resultados.

## Interpretar los resultados

Antes de comparar dos modelos, identifica qué se ha mantenido fijo, qué se ha variado y sobre qué observaciones se ha calculado cada media. Un episodio, una semilla de entrenamiento y una medición de un circuito representan fuentes distintas de variación.

<details>
<summary><strong>Coste de cómputo, mediciones y tiempos por laboratorio</strong></summary>

### Qué mide el coste

El presupuesto fija cuánto trabajo se permite. El contador `cost` registra una cantidad específica de cada estudio. Los tiempos en CPU dependen del equipo y de la implementación. Un contador igual a cero puede acompañar a un cálculo clásico que sí consume tiempo.

| Laboratorio | Unidad de `cost` en las réplicas |
| --- | --- |
| 01 | Mediciones totales por combinación, iguales a las mediciones por estimación multiplicadas por el número de estimaciones. |
| 02 | Aplicaciones equivalentes de la operación controlada. Para un registro de b bits se cuentan (2ᵇ − 1) por medición. |
| 03 | Evaluaciones efectivas de la función objetivo hasta el corte de COBYLA. Los cortes comparten una trayectoria. |
| 04 y 06 | Pares de entradas para calcular fidelidades. El laboratorio 06 incluye los pares usados durante la alineación. |
| 05 | Entradas procesadas por el circuito de la red híbrida, incluidas las evaluaciones. |
| 07 | Valores esperados escalares exactos calculados en el ajuste y en una condición de prueba. Se cuenta uno por estado y pasada de la QCNN o del PQC plano, y 24 por estado al extraer las características de la regresión logística. |
| 08 | Evaluaciones del generador hasta ese paso, incluida la distribución inicial. Las actualizaciones del discriminador se contabilizan por separado al comparar protocolos. |

En el **laboratorio 07**, un mismo ajuste se reutiliza en seis condiciones de prueba. Por modelo y semilla, suma `train_seconds` una sola vez y añade los seis valores de `eval_seconds`. Aplica la misma regla a `train_cost` y `eval_cost`. Para la regresión logística, los tiempos de extracción de características (`train_feature_seconds` y `eval_feature_seconds`) ya están incluidos en los respectivos totales. Réstalos para aislar el tiempo del ajuste o de la predicción clásica.

En el **laboratorio 09**, `qnode_calls` acumula llamadas al circuito por lotes y `qnode_grad_calls` cuenta el subconjunto con gradientes habilitados. `eval_calls` corresponde solo a la evaluación de esa fila y ya está incluido en el acumulado. Una llamada puede procesar varios estados. La evaluación se realiza sin gradientes.

</details>

<details>
<summary><strong>Protocolos de comparación, criterios de estabilidad y ablación del agente híbrido</strong></summary>

### Protocolo de comparación

**Medición y optimización (01–03).** Distingue las probabilidades exactas del simulador de las frecuencias estimadas con mediciones repetidas. En VQE y QAOA contrasta los resultados con la diagonalización o la enumeración. En mochila y TSP examina por separado la energía penalizada, la proporción de soluciones factibles y la probabilidad de obtener el óptimo.

**Representación y clasificación (04–07).** En los laboratorios 04–06, cada semilla de *two moons* genera 200 observaciones y una partición estratificada con 120 para entrenamiento, 40 para validación y 40 para prueba. El escalador se ajusta con entrenamiento. El contraste del laboratorio 04 se mide en ese conjunto. Para comparar clasificadores, fija la regla de desempate antes de consultar la prueba, selecciona con validación y calcula diferencias entre modelos para la misma semilla. Reutilizar las particiones de prueba permite una comparación descriptiva y limita la independencia de las conclusiones posteriores.

En los estudios de los **laboratorios 05 y 07**, se conservan los pesos con menor pérdida de validación. A partir de la época 50, el ajuste termina si el mínimo de esa pérdida mejora menos de 0,001 en las últimas 25 épocas. Con las 12 épocas de `workshop` se alcanza el límite antes de poder aplicar esta regla.

Para comparar tiempos del cierre del día 2, consulta `ajuste_s` (segundos) y `prueba_ms` (milisegundos por lote) en [las métricas por semilla](results/lab_06/dia2_metricas.csv). Los ejemplos de dígitos usan el [conjunto de scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html).

**Generación (08).** El estudio compara el entrenamiento directo de la QCBM, la QGAN original, la QGAN ajustada y una referencia de Bernoulli. La referencia inicial estima las marginales con 192 muestras y la del estudio final usa las marginales exactas. Por cada actualización del generador, la QGAN original actualiza el discriminador una vez y la ajustada tres veces. En el ejercicio 5 se iguala primero el número de actualizaciones del generador y después el del discriminador.

Para interpretar `replicas/criterio.csv`, comprueba la distancia de variación total (TVD) final, la cobertura de los seis modos y el rango de la TVD en el último 20 % de los pasos. El criterio exige que se cubran los seis modos y que tanto la TVD final como su rango sean inferiores a 0,01.

**Control (09).** PPO entrena cuatro actores, cada uno con su propio crítico clásico de 4 545 parámetros. Solo el actor interviene en la evaluación. El actor lineal tiene 4 parámetros y el MLP tiene 20. El PQC puro (20) y el híbrido (24) usan cuatro qubits y dos capas con recarga de datos en `default.qubit`. La capa de salida del híbrido recibe las cuatro entradas clásicas junto con las cuatro lecturas del circuito.

| Protocolo de PPO por actor y semilla | `workshop` | `full` |
| --- | ---: | ---: |
| Transiciones entre cortes de validación | 5 000 | 10 000 |
| Escenarios de validación por corte | 10 | 50 |
| Últimos cortes considerados para evaluar la estabilidad | 2 | 3 |
| Escenarios independientes de prueba en el corte final | 10 | 50 |

El criterio por semilla exige superar 475 pasos de media en cada uno de los últimos cortes indicados y en la prueba final. Si varios actores alcanzan el máximo de 500 pasos, el retorno final por sí solo no permite ordenarlos.

**Ablación del híbrido.** En un kernel nuevo, ejecuta directamente la [celda 32 del laboratorio 09](notebooks/09_quantum_agent_arena.ipynb#cell-id=lab09-codigo-32). Se reconoce por el comentario inicial `# 32 · Repetir la prueba`. El número entre corchetes de Jupyter indica el orden de ejecución y puede ser distinto. Los pesos finales de PPO se distribuyen por actor y semilla, junto con las escalas y el presupuesto. La celda reproduce los retornos de prueba del híbrido, anula en una copia las cuatro columnas de entrada clásica de la capa de salida y vuelve a evaluar con los mismos escenarios y sorteos. Compara los resultados por escenario. El PQC puro se entrenó por separado y sirve como referencia adicional. La celda 33 cierra el registro de una ejecución completa y solo se usa cuando se ha ejecutado el estudio en ese kernel.

</details>

## Estructura del repositorio

~~~text
Materials/                   # Seminario, apuntes y diapositivas organizados por día
notebooks/                   # Nueve cuadernos con imágenes incrustadas
  headers/                   # PNG originales de las cabeceras
  illustrations/             # Ilustraciones y animaciones de los laboratorios
src/                         # Archivos .py de circuitos, modelos, datos y métricas
tests/                       # Verificaciones de métodos, ejecución y resultados
results/                     # Salidas y registros por laboratorio
INSTALACION.md               # Instalación, primera prueba y solución de problemas
pyproject.toml               # Paquete y dependencias directas
uv.lock                      # Versiones y artefactos resueltos
~~~

Los archivos `.ipynb` incluyen las imágenes para su lectura individual. Para ejecutar las celdas, conserva el proyecto completo y usa el entorno sincronizado con `uv`. Las entradas de referencia se encuentran en `src/data/`.

[Volver al inicio](#quantum-ai-workshop) · [Programa y PDF](#programa-y-materiales) · [Resolver problemas](INSTALACION.md#resolver-problemas)
