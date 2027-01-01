"""Rutas y procedencia de los resultados de cada laboratorio."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4


# El kernel conserva el identificador incluso si otro proceso inicia el mismo laboratorio.
_active = {}


def project_root():
    for root in (Path.cwd(), *Path.cwd().parents):
        if (root / "pyproject.toml").is_file() and (root / "notebooks").is_dir():
            return root
    raise FileNotFoundError("Abre el notebook desde la carpeta del repositorio.")


def output_path(lab):
    path = project_root() / "results" / f"lab_{lab:02}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _save_record(folder, record):
    target = folder / "ejecucion.json"
    pending = folder / f".{record['id_ejecucion']}.json"
    pending.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(target)


def begin_lab(out, config):
    """Conservar el registro anterior de las réplicas hasta que se vuelvan a calcular."""
    record = dict(config, id_ejecucion=uuid4().hex, estado="en_curso")
    _save_record(out, record)
    _active[out] = record
    return record.copy()


def _current(out):
    record = _active.get(out)
    saved = json.loads((out / "ejecucion.json").read_text(encoding="utf-8"))
    if not record or saved["id_ejecucion"] != record["id_ejecucion"]:
        raise RuntimeError("Otra sesión inició el laboratorio. Reinicia el kernel y ejecuta todas las celdas.")
    return record


def begin_replicas(folder):
    """Invalidar el resumen anterior antes de sustituir las filas del estudio."""
    out = folder.parent
    if folder.name != "replicas" or out not in _active:
        return
    record = _current(out)
    record["estado"] = "en_curso"
    record["tablas"] = {}
    _save_record(out, record)
    _save_record(folder, record)


def record_table(folder, name):
    """Vincular al estudio la versión exacta de cada tabla recién escrita."""
    if folder.name == "replicas" and folder.parent in _active:
        record = _current(folder.parent)
        record["tablas"][name] = sha256((folder / f"{name}.csv").read_bytes()).hexdigest()


def finish_lab(out):
    """Cerrar el estudio solo si ambas tablas se generaron en esta sesión."""
    record = _current(out)
    folder = out / "replicas"
    marker = folder / "ejecucion.json"
    run_id = json.loads(marker.read_text(encoding="utf-8")).get("id_ejecucion") if marker.exists() else None
    if run_id != record["id_ejecucion"]:
        raise RuntimeError("Faltan las réplicas de esta ejecución. Ejecuta el estudio completo.")
    for name in ("runs", "summary"):
        table = folder / f"{name}.csv"
        if not table.exists() or record["tablas"].get(name) != sha256(table.read_bytes()).hexdigest():
            raise RuntimeError(f"Falta la versión actual de {table.name}. Repite el estudio.")
    with (folder / "runs.csv").open(encoding="utf-8") as stream:
        seeds = {int(row["seed"]) for row in csv.DictReader(stream)}
    with (folder / "summary.csv").open(encoding="utf-8") as stream:
        summary = list(csv.DictReader(stream))
    if seeds != set(record["semillas_estudio"]) or not summary:
        raise ValueError("Las tablas del estudio están incompletas.")
    record["estado"] = "completa"
    _save_record(folder, record)
    _save_record(out, record)
    print("Estudio completo ·", record["modo"], "·", record["id_ejecucion"])


