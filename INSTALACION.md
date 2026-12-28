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

El segundo abre un kernel de Jupyter en `notebooks/` y comprueba dos experimentos en memoria. Compara la teletransportación del laboratorio 01 y las probabilidades del modelo generativo del 08 con sus soluciones de referencia. Deja intactos los notebooks y `results/`.

Busca este mensaje al final de la prueba.

```text
Instalación verificada. Jupyter, Qiskit Aer, PennyLane y PyTorch funcionan.
```

## 4. Abre tu primer laboratorio

Si quieres conservar los resultados originales, guarda una copia de `results/` antes de ejecutar las celdas. La primera ya actualiza el registro de la ejecución.

```sh
uv run --locked python -m jupyterlab
```

1. Mantén abierta la terminal. Si el navegador no se abre, copia en él la dirección local completa que imprime JupyterLab. El enlace puede incluir un token de acceso privado.
2. En el panel izquierdo abre [notebooks/01_quantum_playground.ipynb](notebooks/01_quantum_playground.ipynb). Si Jupyter te pide elegir un kernel, selecciona **Python 3 (ipykernel)**.
3. Haz clic en la primera celda de código, marcada **01**, y pulsa **Mayús + Intro**. Verás la ruta `results/lab_01`, la semilla y las versiones del entorno.
4. Ejecuta la celda **02**. La tabla «Mismas probabilidades en Z» debe mostrar una probabilidad de 0,5 para cada resultado en ambos estados. En la celda **03** verás cómo distinguirlos al cambiar la base de medición.

En la primera celda de código selecciona `MODO = "workshop"` para reducir el cálculo o `MODO = "full"` para ampliarlo. En ambos casos reinicia el kernel y ejecuta **Run → Run All Cells**, incluidas las extensiones. Si prefieres trabajar desde la terminal, consulta los [modos de ejecución](README.md#ejecución-desde-la-terminal).

## Al terminar y al volver

Guarda los cambios en JupyterLab con **Ctrl + S** o **⌘ + S**. Para detener el servidor, vuelve a la terminal, pulsa **Ctrl + C** y confirma el cierre. La próxima vez, desde la misma carpeta, basta con ejecutar `uv run --locked python -m jupyterlab`. Si actualizas la copia del taller, repite el paso 3.

## Resolver problemas

| Síntoma | Qué hacer |
| --- | --- |
| La terminal no reconoce `uv` | Abre una terminal nueva. Si sigue fallando, revisa el método de instalación de tu sistema en el paso 2. |
| Falta `pyproject.toml`, `src` o un archivo de datos | Comprueba que extrajiste el ZIP completo y que la terminal está en la raíz del proyecto. Evita abrir un notebook suelto desde Descargas. |
| La descarga de PyTorch se interrumpe | Revisa la conexión y el espacio libre. En Windows y Linux comprueba que la red permita acceder a `download.pytorch.org` y `download-r2.pytorch.org`. Repite el paso 3. |
| `uv` indica que no hay un paquete compatible | Revisa la arquitectura y el sistema del paso 1. En un Mac con Apple Silicon usa una terminal nativa ARM64. |
| `--locked` indica que el archivo de bloqueo necesita cambios | Recupera `pyproject.toml` y `uv.lock` de la misma versión del taller y repite el paso 3. |
| Jupyter usa otro entorno o aparece `ModuleNotFoundError` | Sigue la comprobación del kernel que figura debajo de la tabla. |
| Las animaciones tardan demasiado | Si la primera celda de código incluye esa opción, quita el `#` de `set_animations(False)` y vuelve a ejecutarla. Las animaciones que usan esta opción mostrarán solo el último fotograma. |

### Comprobar el kernel

En una celda de Jupyter ejecuta lo siguiente.

```python
import sys
print(sys.executable)
```

La ruta debe terminar en `.venv\Scripts\python.exe` en Windows o `.venv/bin/python` en macOS y Linux, dentro de la carpeta del taller. Si apunta a otro entorno, cierra el servidor y repite el paso 3. Si tienes varios kernels con el mismo nombre, puedes [registrar uno con nombre propio](https://docs.astral.sh/uv/guides/integration/jupyter/) para este proyecto.

```sh
uv run --locked python -m ipykernel install --sys-prefix --name quantum-ai --display-name "Python 3.12 (Quantum AI)"
uv run --locked python -m jupyterlab
```

En **Kernel → Change Kernel** selecciona **Python 3.12 (Quantum AI)** y vuelve a ejecutar la primera celda.
