"""Rutas del repositorio y de las salidas de cada laboratorio."""
from pathlib import Path


def project_root():
    for root in (Path.cwd(), *Path.cwd().parents):
        if (root / "pyproject.toml").is_file() and (root / "notebooks").is_dir():
            return root
    raise FileNotFoundError("Abre el notebook desde la carpeta del repositorio.")


def output_path(lab):
    path = project_root() / "results" / f"lab_{lab:02}"
    path.mkdir(parents=True, exist_ok=True)
    return path


