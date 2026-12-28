"""Lecturas, aprendizaje y geometría de la red variacional."""
import matplotlib.pyplot as plt
import numpy as np

from . import AZUL, NARANJA, MORADO, TINTA, VERDE, panel, soft_grid


def puntos(ax, x, y, query):
    for label, color, symbol in [(0, AZUL, "o"), (1, NARANJA, "^")]:
        ax.scatter(*x[y == label].T, s=24, c=color, marker=symbol, ec="white", lw=.45)
    ax.scatter(*query, marker="*", s=155, c=TINTA, ec="white", lw=.8, zorder=5)


def aprendizaje(x, y, query, gx, gy, maps, memory, history, best):
    """Cada fotograma usa pesos y lecturas de la misma época."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.55), layout="constrained")
    length = len(history)
    steps = np.arange(1, length+1)
    levels = np.linspace(-1, 1, 81)
    u, v = np.meshgrid(levels, levels)

    def update(epoch):
        a, b, c = axes
        for ax in axes:
            ax.clear()
        m, weights, bias = memory[epoch-1]
        panel(a, "a", "Entrada · dos lunas")
        panel(b, "b", "Lecturas · recta aprendida")
        panel(c, "c", f"Pérdida · época {epoch:02d}")
        for ax, xx, yy, z in ((a, gx, gy, maps[epoch].reshape(gx.shape)),
                              (b, u, v, weights[0]*u + weights[1]*v + bias)):
            ax.contourf(xx, yy, z, levels=[-np.inf, 0, np.inf], colors=[AZUL, NARANJA], alpha=.1)
            if z.min() < 0 < z.max():
                ax.contour(xx, yy, z, levels=[0], colors=TINTA, linewidths=1.6)
        puntos(a, x, y, query)
        puntos(b, m[:-1], y, m[-1])
        a.set(xlabel="x₀", ylabel="x₁")
        b.set(xlabel="⟨Z₀⟩", ylabel="⟨Z₁⟩", xlim=(-1.05, 1.05), ylim=(-1.05, 1.05))
        for key, name, color in [('loss_train', 'Entrenamiento', AZUL), ('loss_val', 'Validación', NARANJA)]:
            curve = [r[key] for r in history]
            c.plot(steps, curve, color=color, alpha=.18)
            c.plot(steps[:epoch], curve[:epoch], color=color, label=name)
            c.scatter(epoch, curve[epoch-1], color=color)
        c.axvline(best, color=VERDE, ls="--", label=f"Elegida · {best}")
        c.set(xlabel="Época", ylabel="Entropía cruzada", ylim=(0, 1.25*max(max(r['loss_val'], r['loss_train']) for r in history)))
        soft_grid(c)
        c.legend(fontsize=8, loc="upper right")

    frames = np.unique(np.linspace(1, length, min(36, length)).astype(int)).tolist()
    return fig, update, frames + [best]


def cambios(fixed, moved, table):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 4.6), layout="constrained")
    bound = max(.001, np.abs(moved).max())
    for ax, title, delta in [(a, "a · Bloque final", fixed), (b, "b · Bloque intermedio", moved)]:
        img = ax.imshow(delta, cmap="RdBu_r", vmin=-bound, vmax=bound)
        ax.set_title(title, loc="left")
        ax.set(xlabel="Posición en el atlas", ylabel="Posición en el atlas")
        ax.axvline(7.5, color=TINTA, lw=.7)
        ax.axhline(7.5, color=TINTA, lw=.7)
    fig.colorbar(img, ax=[a, b], shrink=.76, label="Cambio de fidelidad")
    panel(c, "c", "Prueba · semillas emparejadas")
    names = ["Congelada", "Final", "Intermedia"]
    for seed in sorted({r["Semilla"] for r in table}):
        scores = [next(r["Prueba"] for r in table if r["Semilla"] == seed and r["Capa"] == name)
                  for name in names]
        c.plot(range(3), scores, "o-", lw=1.6, ms=5, label=str(seed))
    c.set(xticks=range(3), xticklabels=names, ylabel="Exactitud", ylim=(0, 1.04))
    c.tick_params(axis="x", labelsize=9)
    c.legend(ncol=3, fontsize=8, loc="lower center")
    soft_grid(c)
    return fig
