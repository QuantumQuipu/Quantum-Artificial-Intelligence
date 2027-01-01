"""Probar el entorno del taller sin ejecutar ni guardar los notebooks."""
import argparse
import sys
from textwrap import dedent

from .run import add_kernel_argument, execute_notebook
from .sessions import project_root


def check_simulators():
    """Contrastar dos circuitos de los laboratorios con sus referencias exactas."""
    import numpy as np

    from .foundations import teleport_exact, teleport_sample
    from .generative import BornMachine, tree_probability_reference

    angles = (np.pi / 3, np.pi / 4)
    bob, _ = teleport_sample(*angles, shots=16)
    np.testing.assert_allclose(bob.data, teleport_exact(*angles).data, atol=1e-10)

    model = BornMachine(seed=42)
    reference = tree_probability_reference(model.angles.detach().numpy())
    np.testing.assert_allclose(model().detach().numpy(), reference, atol=1e-10)


def main():
    parser = argparse.ArgumentParser(
        prog="uv run --locked python -m src.check",
        description="Comprueba el kernel de Jupyter y los simuladores del taller.",
    )
    add_kernel_argument(parser)
    args = parser.parse_args()

    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError
    from nbformat.v4 import new_code_cell, new_notebook

    # Usar el mismo kernel y directorio de trabajo que src.run, sin llamar a start_lab.
    folder = project_root() / "notebooks"
    cell = new_code_cell(dedent(f"""\
        import sys
        from pathlib import Path

        if Path(sys.prefix).resolve() != Path({sys.prefix!r}).resolve():
            raise RuntimeError("El kernel usa otro entorno: " + sys.executable)

        # El kernel se abre en notebooks/. Usar el código de esta copia del taller.
        sys.path.insert(0, str(Path.cwd().parent))
        from src.check import check_simulators
        check_simulators()
    """))
    notebook = new_notebook(cells=[cell])
    print(f"Probando el kernel de Jupyter {args.kernel!r} y los simuladores en CPU…", flush=True)
    try:
        client = NotebookClient(notebook, kernel_name=args.kernel, timeout=120)
        execute_notebook(client, cwd=str(folder))
    except FileNotFoundError as exc:
        parser.exit(1, f"{exc}\n")
    except CellExecutionError as exc:
        raise SystemExit(
            f"{exc.ename}: {exc.evalue}\nConsulta INSTALACION.md para revisar el entorno."
        ) from exc
    print("Instalación verificada. Jupyter, Qiskit Aer, PennyLane y PyTorch funcionan.")


if __name__ == "__main__":
    main()
