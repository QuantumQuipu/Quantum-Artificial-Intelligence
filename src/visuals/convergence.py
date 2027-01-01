"""Comparación de trayectorias emparejadas de los laboratorios 08 y 09."""
import matplotlib.pyplot as plt
import numpy as np
from . import AZUL, MORADO, NARANJA, VERDE, panel, soft_grid


def diagnostics(rows, names, metrics, xlabel, goal):
    """Media y desviación muestral entre semillas, con el límite inferior de la banda truncado en cero."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(14, 4.4), layout="constrained")
    seeds = sorted({r["seed"] for r in rows})
    levels = sorted({r["x"] for r in rows})
    lookup = {(r["series"], r["seed"], r["x"]): r for r in rows}
    index = np.unique(np.linspace(0, len(levels)-1, min(45, len(levels))).astype(int))
    cursors = []
    for ax, letter, (key, title) in zip(axes, "abcd", metrics):
        panel(ax, letter, title)
        for name, color, style in zip(names, (AZUL, NARANJA, MORADO, VERDE), ("-", "--", "-.", ":")):
            y = np.array([[float(lookup[name, seed, t][key]) for t in levels] for seed in seeds])
            mean, sd = y.mean(0), y.std(0, ddof=1)
            ribbon = ax.fill_between(levels, np.maximum(0, mean-sd), mean+sd, color=color, alpha=.13)
            line, = ax.plot(levels, mean, color=color, ls=style, lw=1.8, label=name)
            point, = ax.plot([], [], "o", color=color, mec="white", ms=7)
            cursors.append((point, mean, line, ribbon, sd))
        ax.set_xlabel(xlabel)
        ax.set_ylim(bottom=0)
        soft_grid(ax)
    axes[0].axhline(goal, color=VERDE, ls="--", lw=1.3)
    # Conservar las claves de los datos para que las figuras compartan la misma paleta.
    handles, labels = axes[0].get_legend_handles_labels()
    labels = ["QGAN ajustada" if label == "QGAN" else label for label in labels]
    axes[0].legend(handles, labels, loc="best", frameon=True, fontsize=8)
    fig.supxlabel("La banda muestra la media ± una desviación estándar entre semillas. "
                  "Se recorta solo por debajo de cero y puede superar el máximo de la métrica.",
                  fontsize=9, fontweight="normal")
    # Marcar el mismo instante en los tres paneles.
    def update(i):
        for dot, mean, line, ribbon, sd in cursors:
            # Revelar el historial completo hasta el punto actual.
            section = slice(0, i+1)
            line.set_data(levels[section], mean[section])
            ribbon.set_data(levels[section], np.maximum(0, mean-sd)[section], (mean+sd)[section])
            dot.set_data([levels[i]], [mean[i]])
    update(index[-1])
    return fig, update, index
