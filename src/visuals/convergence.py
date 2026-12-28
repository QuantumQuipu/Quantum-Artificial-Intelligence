"""Comparación de trayectorias emparejadas de los laboratorios 08 y 09."""
import matplotlib.pyplot as plt
import numpy as np
from . import AZUL, MORADO, NARANJA, VERDE, panel, soft_grid


def diagnostics(rows, names, metrics, xlabel, goal):
    """Media y desviación muestral por semilla. Mismos límites en toda la animación."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(14, 4.4), layout="constrained")
    seeds = sorted({r["seed"] for r in rows})
    levels = sorted({r["x"] for r in rows})
    lookup = {(r["series"], r["seed"], r["x"]): r for r in rows}
    index = np.unique(np.linspace(0, len(levels)-1, min(45, len(levels))).astype(int))
    cursors = []
    for ax, letter, (key, title) in zip(axes, "abcd", metrics):
        panel(ax, letter, title)
        for name, color in zip(names, (AZUL, NARANJA, MORADO, VERDE)):
            y = np.array([[float(lookup[name, seed, t][key]) for t in levels] for seed in seeds])
            mean, sd = y.mean(0), y.std(0, ddof=1)
            ribbon = ax.fill_between(levels, np.maximum(0, mean-sd), mean+sd, color=color, alpha=.13)
            line, = ax.plot(levels, mean, color=color, lw=1.8, label=name)
            point, = ax.plot([], [], "o", color=color, mec="white", ms=7)
            cursors.append((point, mean, line, ribbon, sd))
        ax.set_xlabel(xlabel)
        ax.set_ylim(bottom=0)
        soft_grid(ax)
    axes[0].axhline(goal, color=VERDE, ls="--", lw=1.3)
    axes[0].legend(loc="best", frameon=True, fontsize=8)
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
