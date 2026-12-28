"""Figuras del Lab 01. Los cálculos se muestran en las celdas del notebook."""
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, Arc
import numpy as np
from qiskit.quantum_info import Statevector

from .foundations import bloch, measurement_distribution

INK, BLUE, TEAL, RED = "#14213D", "#5147AA", "#096F73", "#B83F32"
GRID, MUTED = "#DDE2EB", "#485673"
BITS = ["00", "01", "10", "11"]


def _canvas(title, height):
    fig = plt.figure(figsize=(11, height), facecolor="white")
    fig.text(.04, 1 - .39/height, title, fontsize=19, color=INK, weight="bold",
             family=["P052", "DejaVu Serif"])
    return fig


def _axes(ax, title):
    ax.set_title(title, color=INK, loc="left", fontsize=13, weight="bold", pad=12)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.tick_params(length=0, pad=7, colors=INK, labelsize=12)


def _sphere(ax, vector):
    # Proyección ortográfica. Los segmentos posteriores se dibujan discontinuos.
    ex = np.array([-.8, .6, 0])
    ey = np.array([-.3, -.4, np.sqrt(.75)])
    view = np.array([.6*np.sqrt(.75), .8*np.sqrt(.75), .5])
    projection = np.vstack((ex, ey))
    ax.set_aspect("equal")
    ax.set(xlim=(-1.32, 1.32), ylim=(-1.32, 1.32))
    ax.axis("off")
    ax.add_patch(Circle((0, 0), 1, fc="#F3F0FC", ec="#A9A1D4"))
    t = np.linspace(0, 2*np.pi, 241)
    for i in range(3):
        circle = np.roll([np.cos(t), np.sin(t), np.zeros_like(t)], i, axis=0)
        x, y = projection @ circle
        for front, style in [(False, "--"), (True, "-")]:
            ax.plot(x, np.where((view @ circle >= 0) == front, y, np.nan),
                    style, color="#9B92C6", lw=.9 if front else .65)
        u, v = projection[:, i]
        ax.plot([-u, 1.19*u], [-v, 1.19*v], color=MUTED, lw=1)
        ax.text(1.36*u, 1.36*v, "XYZ"[i], color=INK, ha="center", va="center", weight="bold")
    tip = projection @ vector
    ax.plot(0, 0, "o", color=INK, ms=4)
    ax.annotate("", xy=tip, xytext=(0, 0),
                arrowprops=dict(arrowstyle="-|>", lw=2.8, color=RED, mutation_scale=16))
    ax.plot(*tip, "o", ms=5, color=RED)


def _number(x):
    return f"{0 if abs(x) < .0005 else x:.3f}"


def qubit_view(amplitudes):
    """Un único vector alimenta las tres vistas del experimento."""
    state = Statevector(amplitudes)
    vector = bloch(state)
    fig = _canvas("Un estado, tres formas de leerlo", 4.5)
    sphere = fig.add_axes([.015, .18, .31, .63])
    _sphere(sphere, vector)
    fig.text(.17, .08, "r = (" + ", ".join(map(_number, vector)) + ")",
             ha="center", color=INK, size=10.5)
    amp = fig.add_axes([.37, .25, .205, .5])
    amp.set_aspect("equal")
    amp.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1))
    amp.axis("off")
    amp.set_title("Amplitudes", color=INK, fontsize=13, weight="bold")
    amp.add_patch(Circle((0, 0), 1, fc="#F5F8FC", ec=GRID))
    amp.axvline(0, color=MUTED, lw=1)
    amp.axhline(0, color=MUTED, lw=1)
    amp.text(.95, -.22, "Re", color=MUTED)
    amp.text(.08, .94, "Im", color=MUTED)
    # Un anillo y un punto permiten ver dos amplitudes coincidentes.
    for i, (z, color) in enumerate(zip(state.data, (BLUE, TEAL))):
        amp.plot([0, z.real], [0, z.imag], color=color, lw=2, ls="--" if i else "-")
        amp.plot(z.real, z.imag, "o", ms=7 if i else 14, color=color,
                 mfc=color if i else "none", mew=2)
        sign = "−" if z.imag < -.0005 else "+"
        fig.text(.47, .126 - .056*i, f"{'αβ'[i]} = {_number(z.real)} {sign} {_number(abs(z.imag))}i",
                 ha="center", color=color, size=11.5, weight="bold")
    ax = fig.add_axes([.665, .235, .29, .49])
    _axes(ax, "Probabilidad de +1")
    values = [measurement_distribution(state, basis)[0] for basis in "XYZ"]
    bars = ax.bar(list("XYZ"), values, color=[BLUE, TEAL, RED], width=.58)
    ax.set(ylim=(0, 1.19), yticks=[0, .5, 1])
    ax.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=4, color=INK, size=11)
    fig.text(.805, .075, "Base de medición", ha="center", color=MUTED, size=11)
    return fig


def bell_steps(states):
    """Instantáneas en el orden de bits q1 q0."""
    fig = _canvas("Preparación del par de Bell", 4.2)
    labels = ["1   Inicio", "2   H en q₀", "3   CNOT de q₀ a q₁"]
    for i, state in enumerate(states):
        ax = fig.add_axes([.06 + i*.325, .23, .255, .49])
        _axes(ax, labels[i])
        bars = ax.bar(BITS, state.probabilities(), color=BLUE, width=.69)
        ax.set(ylim=(0, 1.2), yticks=[0, .5, 1])
        ax.bar_label(bars, fmt="%.2g", padding=3, color=INK, size=12)
    fig.text(.06, .065, "Probabilidad al medir en Z en cada etapa   /   Bits en orden q₁ q₀",
             color=MUTED, size=11.5)
    return fig


def compare_bases(bell, mixture, bases=("ZZ", "XX")):
    fig = _canvas("Bell y mezcla clásica", 4.55)
    for index, basis in enumerate(bases):
        width = .83 if len(bases) == 1 else .39
        ax = fig.add_axes([.075 + index*.49, .19, width, .51])
        _axes(ax, f"Medición {basis}")
        for j, (name, state, color) in enumerate([("Bell", bell, BLUE), ("Mezcla", mixture, TEAL)]):
            p = measurement_distribution(state, basis)
            bars = ax.bar(np.arange(4)+(j-.5)*.36, p, .35, color=color,
                          hatch="///" if j else None, edgecolor="white", label=name)
            ax.bar_label(bars, labels=[f"{v:.2g}" if v > 1e-10 else "0" for v in p],
                         padding=3, color=color, weight="bold")
        ax.set(ylim=(0, .59), yticks=[0, .25, .5], xticks=range(4), xticklabels=BITS)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper right", ncol=2,
               frameon=False, fontsize=12, bbox_to_anchor=(.97, .975))
    fig.text(.075, .045, "Probabilidades exactas   /   Resultados iguales en 00 y 11",
             color=MUTED, size=11.5)
    return fig


def teleport_steps():
    """Circuito ideal, con dos líneas clásicas de control diferenciadas."""
    fig = _canvas("De la entrada de Alice al qubit de Bob", 4.35)
    ax = fig.add_axes([.02, .05, .96, .78])
    ax.set(xlim=(-1.5, 13), ylim=(-1.1, 4.4))
    ax.axis("off")
    for x, label in [(1.15, "1   Compartir"), (4.4, "2   Transformar"),
                     (7.56, "3   Medir"), (10.83, "4   Corregir")]:
        ax.text(x, 4, label, color=INK, weight="bold", ha="center", size=12)
    for x in (2.65, 6.05, 8.95):
        ax.plot([x, x], [-.25, 3.55], lw=1.2, color=GRID, ls="--")
    for i, name in enumerate(("q₀   |ψ⟩", "q₁   |0⟩", "q₂   |0⟩")):
        y = 3 - 1.4*i
        ax.text(-.23, y, name, ha="right", va="center", color=INK, size=13)
        ax.plot([0, [7.9, 6.9, 12.5][i]], [y]*2, lw=1.5, color=INK)
    for x, y in [(1.85, 1.6), (3.6, 3)]:
        ax.plot([x, x], [y, y-1.4], color=BLUE, lw=2)
        ax.plot(x, y, "o", ms=8, color=BLUE)
        ax.plot(x, y-1.4, "o", ms=19, mew=2, mec=BLUE, mfc="white")
        ax.plot(x, y-1.4, "+", ms=18, mew=1.8, color=BLUE)
    for x, y, dest, label in [(7.9, 3, 11.55, "a"), (6.9, 1.6, 10, "b")]:
        ax.plot([x, dest, dest], [y, y, .2], ls="--", lw=1.8, color=RED)
        ax.text(x+.57, y+.14, label, color=RED, size=14, weight="bold")
        ax.add_patch(Rectangle((x-.37, y-.39), .74, .78, ec=INK, fc="white", zorder=3))
        ax.add_patch(Arc((x, y-.14), .52, .48, theta1=0, theta2=180, color=INK, zorder=4))
        ax.plot([x, x+.16], [y-.14, y+.22], color=INK, zorder=4)
    for x, y, label, color in [(.55, 1.6, "H", BLUE), (5, 3, "H", BLUE),
                               (10, .2, "X", TEAL), (11.55, .2, "Z", TEAL)]:
        ax.text(x, y, label, size=15, ha="center", va="center", color=color,
                weight="bold", bbox=dict(boxstyle="square,pad=.37", ec=color, fc="white", lw=1.6))
    ax.text(0, -.8, "Alice mide q₀ y q₁ en Z. Bob recibe dos bits.", color=MUTED, size=11.5)
    ax.text(10.8, -.8, "X si b = 1     ·     Z si a = 1", color=TEAL, ha="center", size=11.5)
    return fig


def noise_view(rows):
    fig = _canvas("Ruido de fase en la entrada |+⟩", 4.65)
    ax, coherence = (fig.add_axes([left, .245, .37, .45]) for left in (.09, .58))
    _axes(ax, "Fidelidad de Bob")
    _axes(coherence, "Coherencia |ρ₀₁|")
    exact = {r["error_fase"]: r for r in rows}
    p = np.array(sorted(exact))
    ax.plot(p, [exact[x]["F_exacta"] for x in p], color=INK, lw=2.2, label="Exacta")
    ax.scatter(p, [exact[x]["F_aer"] for x in p], s=60, facecolor="none",
               edgecolor=INK, label="Aer")
    for i, (n, color, marker) in enumerate([(128, RED, "o"), (512, BLUE, "s"), (2048, TEAL, "^")]):
        subset = [r for r in rows if r["shots"] == n]
        ax.errorbar([r["error_fase"] + (i-1)*.005 for r in subset],
                    [r["F_estimada"] for r in subset], [r["error_estandar"] for r in subset],
                    fmt=marker, capsize=3, color=color, markersize=5, label=str(n))
    ax.set(ylim=(.35, 1.04), yticks=[.4, .6, .8, 1])
    coherence.plot(p, [exact[x]["coherencia"] for x in p], "o-", color=BLUE, lw=2.4)
    coherence.set(ylim=(-.03, .55), yticks=[0, .25, .5])
    for panel in (ax, coherence):
        panel.set_xlabel("Probabilidad de aplicar Z", color=INK, size=11)
    fig.legend(*ax.get_legend_handles_labels(), ncol=5, loc="lower center", frameon=False)
    return fig
