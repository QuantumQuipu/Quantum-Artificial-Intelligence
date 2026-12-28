"""Figuras para interpretar los experimentos de Fourier, VQE y MaxCut."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

INK, BLUE, TEAL, RED = "#14213D", "#5147AA", "#096F73", "#B83F32"
SURFACE = LinearSegmentedColormap.from_list("energia", ["#261d6d", BLUE, "#65a2c2", "#afe2ce", "#ffeeb3"])


def _panels(height=3.9, rows=1):
    fig, axes = plt.subplots(rows, 2, figsize=(11, height), layout="constrained")
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce2ea")
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=INK)
    return fig, axes


def spectrum(pairs):
    """El ángulo de cada flecha usa el mismo origen que el plano complejo."""
    fig, axes = _panels(5.4, 2)
    for row, (name, initial, final) in enumerate(pairs):
        for ax, values, title in zip(axes[row], [initial, final], ["Entrada", "QFT"]):
            ax.bar(range(8), abs(values), width=.54, color=BLUE if ax is axes[row, 0] else TEAL)
            for j, z in enumerate(values):
                if abs(z) < 1e-9:
                    continue
                d = np.angle(z)
                ax.annotate("", xy=(j+.35*np.cos(d), abs(z)+.13+.096*np.sin(d)),
                            xytext=(j, abs(z)+.13),
                            arrowprops=dict(arrowstyle="-|>", color=RED, lw=2, shrinkA=0, shrinkB=0))
            ax.set(xticks=range(8), ylim=(0, .98), yticks=[0, .25, .5, .75], ylabel="Módulo")
            ax.set_title(f"{name}   /   {title}", color=INK, weight="bold", loc="left")
    return fig


def phase_grid(cases):
    fig, axes = _panels(5.1, 2)
    for ax, (phase, bits, p) in zip(axes.flat, cases):
        grid = np.arange(len(p)) / len(p)
        ax.bar(grid, p, width=.7/len(p), color=TEAL if bits == 5 else BLUE)
        ax.axvline(phase, color=RED, ls="--", lw=1.7)
        k = np.argmax(p)
        ax.set(xlim=(-.07, 1), ylim=(0, 1.08), xticks=[0, .25, .5, .75, 1],
               xlabel="Fase estimada en vueltas", ylabel="Probabilidad")
        ax.set_title(f"φ = {phase:g}    /    {bits} bits    /    pico en {grid[k]:g}", loc="left",
                     color=INK, weight="bold")
    return fig


def landscape_view(theta, surface, runs, e0):
    fig, axes = _panels(4.1)
    axes[0].grid(False)
    field = axes[0].contourf(theta, theta, surface, levels=30, cmap=SURFACE)
    fig.colorbar(field, ax=axes[0], label="Energía")
    for (result, trace), label, color, marker in zip(runs, "AB", [BLUE, TEAL], ["o", "^"]):
        points, values = zip(*trace)
        wrapped = (np.asarray(points)+np.pi) % (2*np.pi)-np.pi
        axes[0].scatter(*wrapped.T, marker=marker, s=25, c="white", edgecolor=INK, lw=.6)
        axes[0].annotate(label, wrapped[0], xytext=(8, 5), textcoords="offset points",
                         color=INK, weight="bold", bbox=dict(fc="white", ec="none", pad=1.2))
        x = np.arange(1, len(values)+1)
        axes[1].plot(x, values, ".", color=color, alpha=.38, ms=5)
        axes[1].step(x, np.minimum.accumulate(values), where="post", lw=2,
                     label=f"{label}  ·  {result.fun:.4f}", color=color)
    axes[0].scatter(np.arctan(.25), 0, marker="*", color="#ffe598", s=105)
    axes[0].set(xlabel="θ₁  [rad]", ylabel="θ₂  [rad]", title="Propuestas en el paisaje")
    axes[1].axhline(e0, color=RED, ls="--", label="Mínimo exacto")
    axes[1].set(xlabel="Evaluación", ylabel="Energía", title="Propuesta y mínimo acumulado")
    axes[1].legend(frameon=False)
    return fig


def shots_view(repeated, e0, estimate):
    fig, axes = _panels(3.6)
    vals = repeated[:, 0]
    axes[0].scatter(np.arange(1, len(vals)+1), vals, s=17, color=np.where(vals < e0, TEAL, BLUE))
    axes[0].axhline(e0, color=RED, ls="--")
    axes[0].set(xlabel="Réplica", ylabel="Energía estimada", title=f"{sum(vals < e0)} de {len(vals)} por debajo del mínimo")
    axes[1].hist(vals, color=TEAL, bins=14, edgecolor="white")
    axes[1].axvline(e0, color=RED, ls="--", label="Mínimo exacto")
    axes[1].axvline(estimate, color=INK, label="Primera medición")
    axes[1].set(xlabel="Energía estimada", ylabel="Frecuencia", title="Dispersión entre réplicas")
    axes[1].legend(frameon=False, fontsize=9)
    return fig


def partitions(edges, labels):
    fig, axes = _panels(3.3)
    pos = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    for ax, z in zip(axes, labels):
        bits = list(map(int, z[::-1]))
        count = 0
        for a, b in edges:
            diff = bits[a] != bits[b]
            count += diff
            ax.plot(*pos[[a,b]].T, color=RED if diff else "#9096aa", lw=3, ls="-" if diff else "--")
        for j, (x,y) in enumerate(pos):
            ax.scatter(x, y, s=870, color=[BLUE, TEAL][bits[j]], zorder=3)
            ax.text(x,y,str(bits[j]),ha="center",va="center",color="white",weight="bold",fontsize=13)
            ax.text(x+(.2 if x else -.2),y,f"q{j}",ha="center",va="center",color=INK)
        ax.set(aspect="equal", xlim=(-.35,1.35), ylim=(-.18,1.18))
        ax.set_title(f"{z}    /    corte {count}", weight="bold",color=INK)
        ax.axis("off")
    return fig


def compare_cuts(dist, cuts):
    fig, axes = _panels(4.1)
    p = dist[1]
    axes[0].bar(np.arange(16), p, color=np.where(cuts == 4, RED, BLUE))
    axes[0].set_xticks(range(16), [f"{i:04b}" for i in range(16)], rotation=60)
    axes[0].set(ylabel="Probabilidad", title="Una capa · las dos soluciones óptimas")
    for i, v in enumerate(p):
        if cuts[i] == 4:
            axes[0].text(i, v+.007, f"{v:.1%}", ha="center", color=RED, weight="bold")
    axes[0].set_ylim(0,.33)
    bottom = np.zeros(3)
    for c, color in zip([4, 2, 0], [RED, TEAL, "#c8c3e5"]):
        mass = np.array([v[cuts==c].sum() for v in dist])
        axes[1].bar(range(3), mass, bottom=bottom, color=color, width=.6, label=f"Corte {c}")
        for i, v in enumerate(mass):
            if v>.08:
                axes[1].text(i, bottom[i]+v/2, f"{v:.1%}", ha="center", va="center",
                             color=INK if c==0 else "white", weight="bold")
        bottom += mass
    axes[1].set_xticks(range(3), ["Uniforme", "Una capa", "Dos capas"])
    axes[1].set(ylim=(0,1.16), ylabel="Probabilidad", title="¿Dónde se concentra cada distribución?")
    axes[1].legend(ncol=3, frameon=False, fontsize=9, loc="upper center")
    return fig
