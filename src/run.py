"""Ejecutar desde la raíz con uv run --locked python -m src.run 05 --mode workshop."""
import argparse
import ast
import os
import re
from textwrap import dedent
from time import perf_counter

from .sessions import project_root


class NotebookSelectionError(ValueError):
    """No se pudo identificar el notebook del laboratorio."""


def add_kernel_argument(parser):
    def kernel_name(value):
        if not re.fullmatch(r"[a-zA-Z0-9._-]+", value):
            raise argparse.ArgumentTypeError("Usa letras ASCII, números, puntos, guiones o guiones bajos.")
        return value

    parser.add_argument(
        "--kernel", metavar="NOMBRE", type=kernel_name, default="python3",
        help="Kernel de Jupyter (por defecto: python3). Ejemplo: --kernel quantum-ai.",
    )


def execute_notebook(client, **kwargs):
    from jupyter_client.kernelspec import NoSuchKernel

    try:
        return client.execute(**kwargs)
    except NoSuchKernel as exc:
        raise FileNotFoundError(
            f"No se encontró el kernel de Jupyter {exc.name!r}. "
            "Consulta los disponibles con 'uv run --locked jupyter kernelspec list' "
            "y selecciona uno con --kernel."
        ) from exc


def set_mode(source, mode, filename):
    """Cambiar solo el valor del selector, sin tocar ejemplos dentro de cadenas."""
    if mode not in ("workshop", "full"):
        raise ValueError("Elige workshop o full.")
    error = f"Revisa el selector MODO de la primera celda de {filename}."
    try:
        statements = ast.parse(dedent(source)).body
    except SyntaxError as exc:
        raise NotebookSelectionError(error) from exc
    # Solo una asignación directa a nivel de módulo, nunca un argumento o una variable local.
    rows = [
        node.lineno - 1 for node in statements
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "MODO" for target in node.targets)
    ]
    if len(rows) != 1:
        raise NotebookSelectionError(error)
    lines = source.split("\n")
    row = rows[0]
    line = lines[row]
    match = re.fullmatch(r"""[ \t]*MODO[ \t]*=[ \t]*(['"])(full|workshop)\1[ \t]*(?:#.*)?\r?""", line)
    if not match:
        raise NotebookSelectionError(error)
    lines[row] = line[:match.start(2)] + mode + line[match.end(2):]
    return "\n".join(lines)


def execute(root, lab, mode, kernel="python3"):
    pattern = f"{lab:02}_*.ipynb"
    matches = list((root / "notebooks").glob(pattern))
    if len(matches) != 1:
        raise NotebookSelectionError(
            f"Se esperaba un solo archivo notebooks/{pattern}. Se encontraron {len(matches)}."
        )

    import nbformat
    from nbclient import NotebookClient

    source = matches[0]
    nb = nbformat.read(source, as_version=4)
    nb.metadata.pop("widgets", None)
    code = [cell for cell in nb.cells if cell.cell_type == "code"]
    if not code:
        raise NotebookSelectionError(f"No hay celdas de código en {source.name}.")
    code[0].source = set_mode(code[0].source, mode, source.name)
    for cell in code:
        cell.outputs = []
        cell.execution_count = None
        cell.metadata.pop("execution", None)
    indexes = {cell.id: number for number, cell in enumerate(code, 1)}
    out = root / "results" / f"lab_{lab:02}"
    print(f"Lab {lab:02} · {mode.upper()} · {out}", flush=True)
    completed = []
    start = perf_counter()

    def before(cell, cell_index):
        nonlocal tick
        if cell.id in indexes:
            tick = perf_counter()

    def after(cell, cell_index, execute_reply):
        if cell.id in indexes:
            number = indexes[cell.id]
            elapsed = round(perf_counter() - tick, 4)
            completed.append(number)
            print(f"  celda {number:02}   {elapsed:7.3f} s", flush=True)

    tick = start
    client = NotebookClient(nb, kernel_name=kernel, timeout=1800, force_raise_errors=True,
                            on_cell_start=before, on_cell_executed=after, record_timing=False)
    # Limitar el paralelismo de las bibliotecas de CPU durante la clase.
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    execute_notebook(client, cwd=str(source.parent), env=env)
    if completed != list(range(1, len(code) + 1)):
        raise RuntimeError("La ejecución no cubrió todas las celdas de código.")
    print(f"Total {perf_counter() - start:.3f} s")
    return out


def run(lab, mode, kernel="python3"):
    return execute(project_root(), lab, mode, kernel)


def lab_number(value):
    try:
        lab = int(value)
    except ValueError:
        lab = None
    if lab not in range(1, 10):
        raise argparse.ArgumentTypeError("Elige un laboratorio del 01 al 09.")
    return lab


def lab_mode(value):
    mode = value.lower()
    if mode not in {"workshop", "full"}:
        raise argparse.ArgumentTypeError("Elige workshop o full.")
    return mode


def main():
    parser = argparse.ArgumentParser(
        prog="uv run --locked python -m src.run",
        description="Reproduce un laboratorio de Quantum AI desde la raíz del proyecto.",
        epilog="Ejemplo: %(prog)s 01 --mode workshop",
        formatter_class=argparse.RawTextHelpFormatter,
        add_help=False,
    )
    group = parser.add_argument_group("Argumentos")
    group.add_argument("lab", metavar="LAB", type=lab_number, help="Número del laboratorio (01 a 09).")
    group.add_argument(
        "--mode", metavar="MODO", type=lab_mode, default="workshop",
        help="workshop  Ejecuta todo con presupuesto reducido (por defecto).\n"
             "full      Ejecuta todo con presupuesto ampliado.\n"
             "Ambos modos actualizan results/.",
    )
    add_kernel_argument(group)
    group.add_argument("-h", "--help", action="help", help="Muestra esta ayuda y termina.")
    args = parser.parse_args()
    try:
        run(args.lab, args.mode, args.kernel)
    except NotebookSelectionError as exc:
        parser.exit(1, f"{exc}\n")
    except FileNotFoundError as exc:
        if exc.filename:
            parser.exit(1, f"No se encontró el archivo {exc.filename}.\n")
        parser.exit(1, f"{exc}\n")
    except ModuleNotFoundError as exc:
        if exc.name not in {"nbformat", "nbclient", "torch"}:
            raise
        parser.exit(1, f"Falta {exc.name}. Ejecuta estos comandos desde la raíz del proyecto:\n"
                    f"  uv sync --locked --python 3.12\n"
                    f"  {parser.prog} {args.lab:02} --mode {args.mode} --kernel {args.kernel}\n")


if __name__ == "__main__":
    main()
