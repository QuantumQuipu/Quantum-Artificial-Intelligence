# Instalar Quantum AI Workshop

[Volver al taller](README.md) · [Resolver problemas](#resolver-problemas)

Al terminar tendrás JupyterLab en tu equipo y podrás ejecutar los nueve laboratorios. Los simuladores usan la CPU. No necesitas GPU, cuenta en la nube ni acceso a un computador cuántico.

## 1. Prepara la carpeta

Si recibiste un ZIP, **extrae todo su contenido** en una carpeta donde puedas guardar archivos. Si ya tienes una copia del repositorio, usa esa misma carpeta. Conserva juntos `notebooks/`, `src/`, `results/`, `pyproject.toml` y `uv.lock`.

- **Sistema recomendado** — Windows x64, Linux x86-64 con glibc 2.28 o posterior, o macOS 13 o posterior con Apple Silicon. La versión de PyTorch fijada en [uv.lock](uv.lock) carece de paquete para Mac con Intel.
- **Espacio y conexión** — Reserva varios GB para el entorno y las descargas. En Linux x86-64, el entorno recién instalado ocupó unos 1,3 GB. Haz la primera instalación con Internet antes de la clase.
- **Python** — El taller usa Python 3.12. La herramienta `uv` puede descargarlo y crear un entorno aislado para el proyecto.

## 2. Instala uv

Si `uv --version` ya muestra un número de versión, pasa al paso 3. En caso contrario, ejecuta solo el comando que corresponda a tu sistema.

**Windows · PowerShell con WinGet**

```powershell
winget install --id=astral-sh.uv -e
```

**macOS o Linux · Terminal**

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Cierra la terminal y abre una nueva. Comprueba la instalación con `uv --version`. La [guía oficial de uv](https://docs.astral.sh/uv/getting-started/installation/) incluye otros métodos y explica cómo inspeccionar el instalador.

## 3. Crea el entorno y compruébalo

Abre una terminal en la carpeta que contiene `pyproject.toml` y `uv.lock`. Si estás en la carpeta superior, ejecuta `cd Quantum-Artificial-Intelligence`. Usa `dir` en PowerShell o `ls` en macOS y Linux para confirmar que ves ambos archivos.

Ejecuta estos comandos en orden. Espera a que termine cada uno antes de continuar.

```sh
uv sync --locked --python 3.12
uv run --locked python -m src.check
```

El primero crea `.venv/` e instala las [versiones fijadas](https://docs.astral.sh/uv/concepts/projects/sync/) en el proyecto. Con `uv run` puedes usar ese entorno sin activarlo manualmente.

El segundo inicia el kernel de Jupyter `python3` en `notebooks/`. El kernel es el proceso de Python que ejecuta las celdas. El comando verifica que el kernel usa el entorno del proyecto. También compara la teletransportación del laboratorio 01 y las probabilidades del modelo generativo del 08 con sus respectivas soluciones de referencia. Los cuadernos y `results/` permanecen intactos.

Busca este mensaje al final de la prueba.

```text
Instalación verificada. Jupyter, Qiskit Aer, PennyLane y PyTorch funcionan.
```

## 4. Abre tu primer laboratorio

**Antes de ejecutar la primera celda de código**, guarda una copia de `results/` si quieres conservar los resultados originales. Cada vez que ejecutas esa celda, el laboratorio 01 escribe un nuevo `id_ejecucion` y el estado `en_curso` en `results/lab_01/ejecucion.json`. Las tablas de una ejecución anterior pueden seguir visibles.

```sh
uv run --locked python -m jupyterlab
```

1. Mantén abierta la terminal. Si el navegador no se abre, copia en él la dirección local completa que imprime JupyterLab. El enlace puede incluir un token de acceso privado.
2. En el panel izquierdo abre [notebooks/01_quantum_playground.ipynb](notebooks/01_quantum_playground.ipynb). Selecciona **Python 3 (ipykernel)** o el [kernel del proyecto](#comprobar-el-kernel) si lo registraste con nombre propio.
3. Selecciona la primera celda de código, marcada `# 01`. Para la primera prueba elige `MODO = "workshop"` y pulsa **Mayús + Intro**. Espera a que termine sin errores. Comprueba el modo, la ruta de resultados y las versiones que imprime.
4. Hay una celda de texto intermedia. Haz clic expresamente en la **segunda celda de código**, marcada `# 02`, y pulsa **Mayús + Intro**. La tabla ya puede estar guardada en el cuaderno. Comprueba que el indicador de ejecución a la izquierda de la celda pasa de `[*]` a un número y que no aparece ningún error.
5. En «Mismas probabilidades en Z», verifica que tanto |+⟩ como |−⟩ dan P(0) = P(1) = 0,5. Observa el signo de la segunda amplitud en cada fila. La celda **03** muestra cómo distinguir los estados al cambiar la base de medición.

## 5. Completa y verifica el laboratorio

La prueba de dos celdas confirma que puedes trabajar en JupyterLab. Para reproducir el estudio, sigue estos pasos en cada cuaderno.

1. Elige el [presupuesto](README.md#modos-de-ejecución) en la primera celda de código. Usa `MODO = "workshop"` para la clase o `MODO = "full"` para el estudio ampliado.
2. Reinicia el kernel y selecciona **Run → Run All Cells**. En ambos modos deben ejecutarse **todas las celdas en orden**, incluidas las extensiones. La primera celda de código vuelve a crear el registro. Anota el nuevo `id_ejecucion` que aparece en su salida.
3. Espera a que termine la última celda sin errores. Desde el panel de archivos abre `results/lab_01/ejecucion.json` y `results/lab_01/replicas/ejecucion.json`. Comprueba que ambos indican `"estado": "completa"`, contienen el mismo `id_ejecucion` del paso 2 y muestran el modo elegido. Para los demás laboratorios cambia `lab_01` por la carpeta correspondiente.

Si falta un registro o un identificador, figura `en_curso` o difieren los identificadores, las tablas pueden pertenecer a otra ejecución. Corrige los errores que aparezcan y repite el procedimiento. Consulta la [guía de resultados](README.md#resultados) para interpretar las réplicas o la [ejecución desde la terminal](README.md#ejecución-desde-la-terminal) para reproducir el estudio sin modificar el cuaderno.

## Al terminar y al volver

Guarda los cambios en JupyterLab con **Ctrl + S** o **⌘ + S**. Para detener el servidor, vuelve a la terminal, pulsa **Ctrl + C** y confirma el cierre. La próxima vez, desde la misma carpeta, basta con ejecutar `uv run --locked python -m jupyterlab`. Si actualizas la copia del taller, repite el paso 3.

## Resolver problemas

| Síntoma | Qué hacer |
| --- | --- |
| La terminal no reconoce `uv` | Abre una terminal nueva. Si sigue fallando, revisa el método de instalación de tu sistema en el paso 2. |
| Falta `pyproject.toml`, `src` o un archivo de datos | Comprueba que extrajiste el ZIP completo y que la terminal está en la raíz del proyecto. Evita abrir un cuaderno suelto desde Descargas. |
| La descarga de PyTorch se interrumpe | Revisa la conexión y el espacio libre. En Windows y Linux comprueba que la red permita acceder a `download.pytorch.org` y `download-r2.pytorch.org`. Repite el paso 3. |
| `uv` indica que no hay un paquete compatible | Revisa la arquitectura y el sistema del paso 1. En un Mac con Apple Silicon usa una terminal nativa ARM64. |
| `--locked` indica que el archivo de bloqueo necesita cambios | Recupera `pyproject.toml` y `uv.lock` de la misma versión del taller y repite el paso 3. |
| Jupyter usa otro entorno o aparece `ModuleNotFoundError` | Sigue la comprobación del kernel que figura debajo de la tabla. |
| El lab 06 muestra `ImportError` al importar `least_squares_system` o `hhl_example` | El cuaderno con la extensión HHL corresponde a otra edición. Guarda tus cambios y abre [el lab 06](notebooks/06_quantum_kernels.ipynb) de la misma descarga que `src/`. En esta edición la primera celda define `MODO` e importa `overlap_records` y `sample_gram`. Reinicia el kernel y ejecuta todas las celdas. |
| Las animaciones tardan demasiado | Si la primera celda de código incluye esa opción, quita el `#` de `set_animations(False)` y repite el paso 5. Las animaciones que usan esta opción mostrarán solo el último fotograma. |

### Comprobar el kernel

Abre una consola de JupyterLab con el mismo kernel del cuaderno y ejecuta lo siguiente.

```python
import sys
print(sys.executable)
```

La ruta debe terminar en `.venv\Scripts\python.exe` en Windows o `.venv/bin/python` en macOS y Linux, dentro de la carpeta del taller. Si apunta a otro entorno, cierra el servidor y repite el paso 3. Si tienes varios kernels con el mismo nombre, puedes [registrar uno con nombre propio](https://docs.astral.sh/uv/guides/integration/jupyter/) para este proyecto.

```sh
uv run --locked python -m ipykernel install --sys-prefix --name quantum-ai --display-name "Python 3.12 (Quantum AI)"
uv run --locked python -m src.check --kernel quantum-ai
uv run --locked python -m jupyterlab
```

En JupyterLab selecciona **Kernel → Change Kernel → Python 3.12 (Quantum AI)**. Repite la comprobación de la ruta y ejecuta el cuaderno según el paso 5.

La selección de JupyterLab solo se aplica a la sesión interactiva. En la terminal, tanto `src.check` como `src.run` usan `python3` por defecto. Para usar el kernel registrado, pasa su nombre interno `--kernel quantum-ai` a cada comando. Por ejemplo, para ejecutar el laboratorio 01 completo con el presupuesto de clase, usa el siguiente comando desde la raíz del proyecto.

```sh
uv run --locked python -m src.run 01 --mode workshop --kernel quantum-ai
```
