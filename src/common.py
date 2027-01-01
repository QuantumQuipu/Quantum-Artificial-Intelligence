"""Configuración compartida, datos y exportación de resultados."""
import csv
import json
from importlib.metadata import version
import os
from pathlib import Path
import platform

from .sessions import begin_lab, begin_replicas, output_path, project_root, record_table
from .visuals import display_figure

import matplotlib.pyplot as plt
import numpy as np

SEED = 42
REPEAT_SEEDS = (42, 73, 101)
# Azul para la clase 0 y naranja para la clase 1, como en las ecuaciones de los notebooks.
COLORS = ("#0072B2", "#D55E00")


def start_lab(number, libraries, **settings):
    """Registrar la ejecución y devolver el directorio de salida."""
    out = output_path(number)
    # La ruta relativa evita exponer carpetas personales en las salidas guardadas.
    print("Resultados de esta ejecución:", Path(os.path.relpath(out, project_root())).as_posix())
    info = {"python": platform.python_version(),
            "seed": SEED, "packages": {name: version(name) for name in libraries},
            **settings}
    print(json.dumps(begin_lab(out, info), ensure_ascii=False, indent=2))
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False,
                         "axes.spines.right": False})
    return out


def save_figure(fig, out, name):
    """Guardar antes de mostrar y liberar la figura para ejecuciones largas."""
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    display_figure(fig, name)
    plt.close(fig)


def write_table(out, name, rows):
    if not rows:
        raise ValueError("La tabla requiere al menos una fila.")
    if name == "runs":
        begin_replicas(out)
    # newline vacío permite que csv controle los finales de línea también en Windows.
    with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    if name in ("runs", "summary"):
        record_table(out, name)


def moons_split(seed=SEED):
    """Devuelve tuplas (características, etiquetas, ids) para train, val y test."""
    from sklearn.datasets import make_moons
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    features, labels = make_moons(n_samples=200, noise=0.12, random_state=seed)
    # Dividir identificadores conserva la procedencia de los puntos para auditoría.
    train, rest = train_test_split(np.arange(len(labels)), test_size=0.4,
                                   stratify=labels, random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=labels[rest],
                                 random_state=seed)
    # La escala se aprende solo con train y se aplica a todas las particiones.
    scaler = StandardScaler().fit(features[train])
    scaled = scaler.transform(features)
    return tuple((scaled[index], labels[index], index) for index in (train, val, test))


def atlas_subset(features, labels, seed=SEED):
    from sklearn.model_selection import train_test_split

    index, _ = train_test_split(np.arange(len(labels)), train_size=16,
                                stratify=labels, random_state=seed)
    # Ordenar por clase ayuda a leer bloques de Gram sin alterar la muestra elegida.
    return index[np.argsort(labels[index], kind="stable")]


def decision_grid(features, size=45):
    x, y = np.meshgrid(*(np.linspace(col.min() - 0.35, col.max() + 0.35, size)
                         for col in features.T))
    # Aplanar para predecir por lotes y conservar la rejilla para dibujar.
    return x, y, np.column_stack((x.ravel(), y.ravel()))


def plot_boundary(ax, x, y, score, features, labels, title, threshold=0):
    # La superficie continua y su versión umbralizada comparten coordenadas.
    score = np.asarray(score).reshape(x.shape)
    ax.contourf(x, y, score >= threshold, levels=[-0.5, 0.5, 1.5],
                colors=COLORS, alpha=0.16)
    if score.min() < threshold < score.max():
        ax.contour(x, y, score, levels=[threshold], colors="black", linewidths=1)
    for label, (color, marker) in enumerate(zip(COLORS, ("o", "^"))):
        ax.scatter(*features[labels == label].T, c=color, marker=marker, s=16,
                   label=str(label))
    ax.set(title=title, xlabel="Característica 1", ylabel="Característica 2")


def classification_row(name, y, prediction, **metadata):
    from sklearn.metrics import accuracy_score, f1_score

    return {"modelo": name, "accuracy": accuracy_score(y, prediction),
            "f1_clase_1": f1_score(y, prediction, zero_division=0), **metadata}
