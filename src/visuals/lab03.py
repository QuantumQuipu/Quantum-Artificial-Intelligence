"""Figuras y animaciones del Laboratorio 03 · Algoritmos variacionales.

Cada función recibe resultados ya calculados en el notebook y devuelve una figura, o los
tres argumentos que espera show_animation (figura, función de actualización y fotogramas).
Ninguna repite cálculos cuánticos: el notebook conserva a la vista las llamadas que producen
cada número y este módulo solo decide cómo se dibujan.

Código de color, igual que en las ecuaciones del notebook: azul para lo exacto y de
referencia, naranja para lo estimado con shots, las penalizaciones y las cadenas óptimas,
verde para fases y acoplamientos (aristas cortadas) y morado para los parámetros
variacionales (trayectorias del optimizador).
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from . import (AZUL, CMAP_AZUL, CMAP_NARANJA, MORADO, NARANJA, PIZARRA, TINTA, VERDE,
               label_bars, panel, reference_line, soft_grid, tint)

# Segunda trayectoria del optimizador: el mismo matiz morado, más oscuro, y otro marcador.
MORADO_OSCURO = "#5E2750"
TRAZOS, MARCAS = (MORADO, MORADO_OSCURO), ("o", "^")
# Gris del original para los bitstrings que violan una restricción.
GRIS = "#B5BFCC"
PI_TICKS = [-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi]
PI_LABELS = ["−π", "−π/2", "0", "π/2", "π"]
# Bandas de energía de 0.25: la más baja reúne los estados con E < −2.
NIVELES_ENERGIA = np.linspace(-2.25, 2.25, 19)
# Vértices del cuadrado en el orden 0, 1, 2, 3 alrededor del borde.
CUADRADO = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])


# --------------------------------------------------------------------------- utilidades
def _wrap(points):
    """Replegar ángulos a [−π, π): el ansatz es periódico y la energía no cambia."""
    return (np.asarray(points, float) + np.pi) % (2 * np.pi) - np.pi


def _num(value, digits=4, sign=False):
    """Número con punto decimal y signo menos tipográfico (−), como en el texto del notebook."""
    return f"{value:{'+' if sign else ''}.{digits}f}".replace("-", "−")


def _pct(value, digits=1):
    """Porcentaje con espacio antes del símbolo, como se escribe en español."""
    return f"{100 * value:.{digits}f} %"


def _tag(ax, text, xy, offset, color=TINTA, size=8.5, **more):
    """Rótulo corto con fondo blanco para que se lea encima de un mapa de color."""
    return ax.annotate(text, xy, xytext=offset, textcoords="offset points", ha="center", va="center",
                       fontsize=size, color=color, zorder=6,
                       bbox=dict(boxstyle="round,pad=.22", fc="white", ec=color, lw=.7, alpha=.93), **more)


def _energy_map(ax, theta, energies):
    """Paisaje de energía en bandas: el azul más intenso marca la energía más baja."""
    image = ax.contourf(theta, theta, energies, levels=NIVELES_ENERGIA, cmap=CMAP_AZUL.reversed())
    ax.contour(theta, theta, energies, levels=NIVELES_ENERGIA[1::2], colors="white", linewidths=.45, alpha=.6)
    ax.set(xlabel="θ₁ [rad]", ylabel="θ₂ [rad]", aspect="equal")
    ax.set_xticks(PI_TICKS, PI_LABELS)
    ax.set_yticks(PI_TICKS, PI_LABELS)
    return image


def _bitstrings(ax, size, fontsize=7.5):
    """Rotular el eje horizontal con las cadenas binarias en el orden de Qiskit."""
    width = int(np.log2(size))
    ax.set_xticks(range(size), [f"{index:0{width}b}" for index in range(size)],
                  rotation=90, fontsize=fontsize, family="monospace")


# --------------------------------------------------------------------------- 1 · VQE
def landscape(theta, energies, runs, e0, names="AB", excited=-.5):
    """Figura «vqe_paisaje»: todas las propuestas sobre el paisaje y el mejor valor acumulado.

    runs es la lista [(resultado, traza), ...] de optimize_trace; excited es el nivel del
    espectro en el que puede quedar atrapada una búsqueda local.
    """
    fig, (ax_map, ax_best) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained",
                                          width_ratios=[1, 1.12])
    image = _energy_map(ax_map, theta, energies)
    fig.colorbar(image, ax=ax_map, label="Energía exacta", ticks=[-2, -1, 0, 1, 2], shrink=.9, pad=.02)
    longest = max(len(trace) for _, trace in runs)
    for (result, trace), name, color, marker in zip(runs, names, TRAZOS, MARCAS):
        points, values = (np.array(column) for column in zip(*trace))
        wrapped, end = _wrap(points), _wrap(result.x)
        # Panel a: cada propuesta es un marcador; el cuadrado indica el inicio y el grande, el final.
        ax_map.plot(*wrapped.T, marker, ms=4.4, color=color, mec="white", mew=.45, ls="none", clip_on=False)
        ax_map.plot(*wrapped[0], "s", ms=9, color=color, mec="white", mew=1.3)
        ax_map.plot(*end, marker, ms=11, color=color, mec="white", mew=1.5, clip_on=False, zorder=5)
        _tag(ax_map, f"Inicio {name}", wrapped[0], (0, 15), color)
        _tag(ax_map, f"{name} termina en {_num(result.fun)}", end, (0, -17), color)
        # Panel b: puntos tenues para cada evaluación y escalón para el récord acumulado.
        steps = np.arange(1, len(values) + 1)
        ax_best.plot(steps, values, marker, ms=3.8, color=color, alpha=.38, ls="none")
        ax_best.step(steps, np.minimum.accumulate(values), where="post", color=color, lw=2.3)
        ax_best.annotate(f"{name} · mínimo {_num(values.min())} en la evaluación {values.argmin() + 1}",
                         (len(values), values.min()),
                         xytext=(0, 9), textcoords="offset points", ha="right", fontsize=9, color=color)
    # La estrella marca el mínimo de la Ec. (6); queda debajo del marcador final de la búsqueda que llega.
    ax_map.plot(np.arctan(.25), 0, "*", ms=21, color="white", mec=TINTA, mew=1, zorder=4)
    # Recta θ₂ = 0: la sección que resuelve la Ec. (6).
    ax_map.axhline(0, color=TINTA, ls=":", lw=.9, alpha=.7)
    ax_map.annotate("sección de la Ec. (6)", (np.pi, 0), xytext=(-4, 4), textcoords="offset points",
                    ha="right", fontsize=8, color=TINTA)
    # Referencias del espectro exacto: el nivel fundamental y el primer nivel excitado.
    for level, text in [(e0, f"E₀ = {_num(e0)} (diagonalización)"),
                        (excited, f"otro nivel del espectro: {_num(excited, 1)}")]:
        ax_best.axhline(level, color=AZUL, ls="--" if level == e0 else ":", lw=1.2)
        ax_best.annotate(text, (.015, level), xycoords=("axes fraction", "data"), xytext=(0, -11),
                         textcoords="offset points", fontsize=8.5, color=AZUL)
    ax_best.set(xlabel="Evaluación de energía", ylabel="Energía", xlim=(0, longest + 3), ylim=(e0 - .4, 1.3))
    soft_grid(ax_best)
    panel(ax_map, "a", "Dos inicios, dos destinos distintos")
    panel(ax_best, "b", "El mejor valor acumulado solo puede bajar")
    return fig


def trajectory_animation(theta, energies, runs, e0, names="AB"):
    """Animación «vqe_trayectorias»: las búsquedas avanzan evaluación por evaluación.

    Devuelve (figura, update, fotogramas) para show_animation. El fondo se dibuja una vez y
    en cada fotograma solo cambian los marcadores y las curvas.
    """
    fig, (ax_map, ax_best) = plt.subplots(1, 2, figsize=(9, 4.1), layout="constrained", width_ratios=[1, 1.1])
    _energy_map(ax_map, theta, energies)
    ax_map.plot(np.arctan(.25), 0, "*", ms=17, color="white", mec=TINTA, mew=1, zorder=4)
    longest = max(len(trace) for _, trace in runs)
    artists = []
    for (result, trace), name, color, marker in zip(runs, names, TRAZOS, MARCAS):
        points, values = (np.array(column) for column in zip(*trace))
        wrapped = _wrap(points)
        ax_map.plot(*wrapped[0], "s", ms=8, color=color, mec="white", mew=1.2)
        _tag(ax_map, name, wrapped[0], (0, 13), color)
        # Artistas vacíos que update irá rellenando.
        trail, = ax_map.plot([], [], marker, ms=4, color=color, mec="white", mew=.4, ls="none", clip_on=False)
        head, = ax_map.plot([], [], marker, ms=11, color=color, mec="white", mew=1.5, clip_on=False, zorder=5)
        dots, = ax_best.plot([], [], marker, ms=3.8, color=color, alpha=.4, ls="none")
        best, = ax_best.step([], [], where="post", color=color, lw=2.3, label=f"Mejor valor de {name}")
        artists.append((name, wrapped, values, trail, head, dots, best))
    ax_best.axhline(e0, color=AZUL, ls="--", lw=1.2)
    ax_best.annotate("E₀ exacto", (.015, e0), xycoords=("axes fraction", "data"), xytext=(0, -11),
                     textcoords="offset points", fontsize=8.5, color=AZUL)
    ax_best.set(xlabel="Evaluación de energía", ylabel="Energía", xlim=(0, longest + 3), ylim=(e0 - .4, 1.3))
    ax_best.legend(loc="upper right")
    soft_grid(ax_best)

    def update(step):
        """Mostrar las primeras «step» evaluaciones de cada búsqueda."""
        records = []
        for name, wrapped, values, trail, head, dots, best in artists:
            # Una búsqueda que ya terminó se queda quieta en su último punto.
            count = min(step, len(values))
            steps = np.arange(1, count + 1)
            trail.set_data(wrapped[:count].T)
            head.set_data(wrapped[count - 1:count].T)
            dots.set_data(steps, values[:count])
            best.set_data(steps, np.minimum.accumulate(values[:count]))
            records.append(f"{name} {_num(values[:count].min(), 3)}")
        panel(ax_map, "a", f"Evaluación {step} de {longest}")
        panel(ax_best, "b", "Mejor valor · " + " · ".join(records))

    return fig, update, np.linspace(1, longest, min(longest, 60), dtype=int).tolist()


def families(theta, entangled, product, e0, run_entangled, run_product):
    """Figura «vqe_familias»: el mismo hamiltoniano visto por dos familias de estados.

    entangled y product son los paisajes exactos con y sin CNOT; cada run es la pareja
    (resultado, traza) de la búsqueda que partió del mismo inicio.
    """
    fig, (ax_ent, ax_pro, ax_gap) = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained",
                                                 width_ratios=[1, 1, 1.12])
    for ax, energies, (result, _) in [(ax_ent, entangled, run_entangled), (ax_pro, product, run_product)]:
        image = _energy_map(ax, theta, energies)
        ax.plot(*_wrap(result.x), "*", ms=17, color="white", mec=TINTA, mew=1, zorder=4)
        _tag(ax, f"final {_num(result.fun)}", _wrap(result.x), (0, -19))
    # Curva E = −2: dentro de ella solo hay estados que ningún producto puede igualar.
    ax_ent.contour(theta, theta, entangled, levels=[-2], colors="white", linewidths=1.6)
    _tag(ax_ent, "dentro: E < −2", _wrap(run_entangled[0].x), (0, 24))
    fig.colorbar(image, ax=[ax_ent, ax_pro], label="Energía exacta", ticks=[-2, -1, 0, 1, 2], shrink=.85, pad=.02)
    # Panel c: brecha del mejor valor acumulado respecto a E₀, en escala logarítmica.
    floor = 1e-12
    for (result, trace), label, color in [(run_entangled, "entrelazante", MORADO), (run_product, "producto", PIZARRA)]:
        values = np.array([value for _, value in trace])
        gap = np.maximum(np.minimum.accumulate(values) - e0, floor)
        ax_gap.step(np.arange(1, len(gap) + 1), gap, where="post", color=color, lw=2.2, label=label)
    ansatz_gap = -2 - e0  # Mínimo analítico del producto, Ec. (9).
    reference_line(ax_gap, ansatz_gap, f"brecha del ansatz {ansatz_gap:.4f}", color=AZUL)
    ax_gap.set(yscale="log", ylim=(floor / 3, 8), xlabel="Evaluación de energía", ylabel="Mejor energía − E₀")
    ax_gap.legend(loc="lower left")
    soft_grid(ax_gap)
    panel(ax_ent, "a", "Con CNOT el valle baja de −2")
    panel(ax_pro, "b", "Sin CNOT el suelo es −2")
    panel(ax_gap, "c", "Optimizar más no cierra la brecha")
    return fig


# --------------------------------------------------------------------------- 2 · shots
def shots(repeated, e0, estimate, means, coefficients, shots_per_term, labels=("Z₀", "Z₁", "X₀X₁")):
    """Figura «mediciones_vqe»: réplicas del estimador, su histograma y el reparto de la varianza.

    repeated tiene una fila (energía, error estándar) por réplica; means y coefficients son
    las medias exactas y los coeficientes de los términos de Pauli.
    """
    energies, errors = np.asarray(repeated)[:, 0], np.asarray(repeated)[:, 1]
    means, coefficients = np.asarray(means, float), np.asarray(coefficients, float)
    # Varianza exacta de cada término y error estándar teórico de la suma, Ec. (7).
    variances = coefficients**2 * (1 - means**2) / shots_per_term
    theory = np.sqrt(variances.sum())
    fig, (ax_run, ax_hist, ax_var) = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained",
                                                  width_ratios=[1.55, .85, .8])
    index, below = np.arange(1, len(energies) + 1), energies < e0
    # Panel a: cada réplica con su propia barra de error; las huecas cayeron bajo la cota.
    ax_run.axhspan(e0 - theory, e0 + theory, color=AZUL, alpha=.12, lw=0)
    ax_run.errorbar(index, energies, yerr=errors, fmt="none", ecolor=tint(NARANJA, .6), elinewidth=.8)
    ax_run.plot(index[~below], energies[~below], "o", ms=4.2, color=NARANJA, ls="none", label="réplica sobre E₀")
    ax_run.plot(index[below], energies[below], "o", ms=4.2, mfc="white", mec=NARANJA, ls="none", label="réplica bajo E₀")
    ax_run.plot(0, estimate, "D", ms=7.5, color=NARANJA, mec=TINTA, mew=1, label="primera estimación")
    ax_run.axhline(e0, color=AZUL, lw=1.6, label="E₀ exacto y banda de ±1 EE")
    ax_run.set(xlabel="Réplica", ylabel="Energía estimada", xlim=(-3, len(energies) + 2))
    ax_run.legend(loc="upper center", ncols=2, fontsize=8.5, bbox_to_anchor=(.5, -.2))
    # Panel b: el histograma de las réplicas frente a la gaussiana que predice la Ec. (7).
    grid = np.linspace(energies.min() - theory, energies.max() + theory, 200)
    ax_hist.hist(energies, bins=14, orientation="horizontal", density=True, color=tint(NARANJA, .45),
                 edgecolor="white", linewidth=.6)
    ax_hist.plot(np.exp(-.5 * ((grid - e0) / theory)**2) / (theory * np.sqrt(2 * np.pi)), grid, color=AZUL)
    ax_hist.axhline(e0, color=AZUL, lw=1.6)
    ax_hist.set(xlabel="Densidad", ylim=ax_run.get_ylim())
    ax_hist.text(.97, .03, f"DE de las réplicas {energies.std(ddof=1):.4f}\nEE teórico {theory:.4f}",
                 transform=ax_hist.transAxes, ha="right", va="bottom", fontsize=8.5, color=TINTA)
    # Panel c: qué fracción de la varianza aporta cada término de Pauli.
    share = variances / variances.sum()
    bars = ax_var.bar(labels, share, color=AZUL, width=.62)
    for bar, part, mean in zip(bars, share, means):
        # Sobre cada barra: su parte de la varianza y la media exacta del término.
        ax_var.text(bar.get_x() + bar.get_width() / 2, part + .02, f"{_pct(part, 0)}\nμ = {_num(mean, 3)}",
                    ha="center", va="bottom", fontsize=8.5, color=TINTA)
    ax_var.set(ylabel="Fracción de la varianza", ylim=(0, 1))
    soft_grid(ax_var)
    panel(ax_run, "a", f"{below.sum()} de {len(energies)} réplicas caen bajo E₀")
    panel(ax_hist, "b", "La dispersión es la prevista")
    panel(ax_var, "c", f"{labels[int(share.argmax())]} domina la varianza")
    return fig


def shots_animation(means, coefficients, e0, floor, outcomes, frames=46):
    """Animación «shots_embudo»: las estimaciones se estrechan como 1/√S alrededor de E₀.

    Recibe signos de Aer (réplica, término, shot) y muestra su media acumulada al crecer el
    número de shots por término. floor es la mejor energía sin entrelazamiento.
    """
    means, coefficients = np.asarray(means, float), np.asarray(coefficients, float)
    replicas, _, largest = outcomes.shape
    running = np.cumsum(outcomes, axis=2) / np.arange(1, largest + 1)
    estimates = np.einsum("j,rjs->rs", coefficients, running)
    unit = np.sqrt(np.sum(coefficients**2 * (1 - means**2)))
    sizes = np.unique(np.geomspace(16, largest, frames).astype(int))
    dense = np.unique(np.geomspace(16, largest, 240).astype(int))
    span = max(.33, np.max(np.abs(estimates[:, dense - 1] - e0)) + .02)
    fig, (ax_run, ax_hist) = plt.subplots(1, 2, figsize=(9, 4.1), layout="constrained", width_ratios=[1.75, 1],
                                          sharey=True)
    # Fondo fijo: la banda teórica E₀ ± EE(S), la cota exacta y el suelo de los estados producto.
    ax_run.fill_between(dense, e0 - unit / np.sqrt(dense), e0 + unit / np.sqrt(dense), color=AZUL, alpha=.16, lw=0)
    for ax in (ax_run, ax_hist):
        ax.axhline(e0, color=AZUL, lw=1.5)
        ax.axhline(floor, color=PIZARRA, ls="--", lw=1.1)
    ax_run.text(.985, .965, "banda azul: E₀ ± 1 EE (teoría)", transform=ax_run.transAxes, ha="right", va="top",
                fontsize=8.5, color=AZUL)
    ax_run.annotate(f"mejor estado producto: {_num(floor, 0)}", (largest, floor), xytext=(-4, 4),
                    textcoords="offset points", ha="right", fontsize=8.5, color=PIZARRA)
    # El error estándar iguala la brecha del ansatz cuando S = (unidad / brecha)².
    crossing = (unit / (floor - e0))**2
    ax_run.axvline(crossing, color=PIZARRA, ls=":", lw=1)
    ax_run.annotate(f"EE = brecha\nS ≈ {crossing:.0f}", (crossing, e0 - span), xytext=(5, 6),
                    textcoords="offset points", fontsize=8.5, color=PIZARRA)
    lines = [ax_run.plot([], [], color=NARANJA, lw=.8, alpha=.55)[0] for _ in range(replicas)]
    heads, = ax_run.plot([], [], "o", ms=3.5, color=NARANJA, ls="none")
    ax_run.set(xscale="log", xlim=(14, largest * 1.12), ylim=(e0 - span, e0 + span),
               xlabel="Shots por término, S", ylabel="Energía estimada")
    # Histograma horizontal con cajas fijas: en cada fotograma solo cambia su anchura.
    edges = np.linspace(e0 - span, e0 + span, 2 * int(span / .02) + 2)
    bars = ax_hist.barh(edges[:-1], np.zeros(len(edges) - 1), height=np.diff(edges), align="edge",
                        color=tint(NARANJA, .35), edgecolor="white", linewidth=.4)
    curve, = ax_hist.plot([], [], color=AZUL, lw=1.6)
    levels = np.linspace(e0 - span, e0 + span, 240)
    ax_hist.set(xlim=(0, 1), xlabel="Fracción de réplicas")

    def update(size):
        """Mostrar las estimaciones acumuladas con «size» shots por término."""
        shown = dense[dense <= size]
        for line, replica in zip(lines, estimates):
            line.set_data(shown, replica[shown - 1])
        current = estimates[:, size - 1]
        heads.set_data(np.full(replicas, size), current)
        counts, _ = np.histogram(current, bins=edges)
        for bar, count in zip(bars, counts):
            bar.set_width(count / replicas)
        # Gaussiana de anchura EE(S), escalada a la fracción de réplicas por caja.
        error = unit / np.sqrt(size)
        curve.set_data((edges[1] - edges[0]) * np.exp(-.5 * ((levels - e0) / error)**2)
                       / (error * np.sqrt(2 * np.pi)), levels)
        panel(ax_run, "a", f"S = {size} shots por término · EE = {error:.4f}")
        panel(ax_hist, "b", f"{int((current < e0).sum())} de {replicas} bajo E₀")

    return fig, update, list(sizes)


# --------------------------------------------------------------------------- 3 · MaxCut
def _draw_partition(ax, edges, bits, size=330, labels=True):
    """Dibujar el cuadrado coloreado: nodos por grupo y aristas según crucen la partición."""
    for a, b in edges:
        cut = bits[a] != bits[b]
        # Arista cortada: verde continuo (aporta 1); arista sin cortar: gris discontinuo.
        ax.plot(*CUADRADO[[a, b]].T, color=VERDE if cut else GRIS, lw=3.4 if cut else 1.6,
                ls="-" if cut else (0, (3, 2.5)), solid_capstyle="round", zorder=1)
    ax.scatter(*CUADRADO.T, c=[NARANJA if bit else AZUL for bit in bits], s=size, zorder=3,
               edgecolors="white", linewidths=1.5)
    if labels:
        for vertex, (x, y) in enumerate(CUADRADO):
            ax.text(x, y, str(vertex), color="white", ha="center", va="center", fontsize=9.5,
                    fontweight="bold", zorder=4)
    ax.set(xlim=(-.4, 1.4), ylim=(-.4, 1.4), aspect="equal")
    ax.axis("off")


def _partition_legend(fig, **place):
    """Leyenda común de los dibujos de particiones."""
    handles = [Line2D([], [], marker="o", ls="none", ms=9, color=AZUL, label="grupo 0"),
               Line2D([], [], marker="o", ls="none", ms=9, color=NARANJA, label="grupo 1"),
               Line2D([], [], color=VERDE, lw=3.2, label="arista cortada: suma 1"),
               Line2D([], [], color=GRIS, lw=1.6, ls=(0, (3, 2.5)), label="arista sin cortar: suma 0")]
    fig.legend(handles=handles, ncols=4, fontsize=9, **place)


def partitions(edges, strings, cuts):
    """Figura «cortes»: varias cadenas dibujadas como particiones del cuadrado.

    Cada cadena se lee como q3 q2 q1 q0: el carácter de la derecha colorea el vértice 0.
    """
    fig, axes = plt.subplots(1, len(strings), figsize=(2.75 * len(strings), 3.3), layout="constrained")
    for ax, string in zip(np.atleast_1d(axes), strings):
        assignment = int(string, 2)
        _draw_partition(ax, edges, (assignment >> np.arange(len(string))) & 1)
        ax.set_title(f"{string} · corte {cuts[assignment]}", loc="center")
    _partition_legend(fig, loc="outside lower center")
    return fig


def partition_gallery(edges, cuts, probs):
    """Figura «particiones»: las 16 cadenas ordenadas por corte, cada una sobre su complemento.

    probs es la distribución de QAOA que se rotula bajo cada dibujo.
    """
    size, qubits = len(cuts), int(np.log2(len(cuts)))
    # Una columna por pareja (cadena, complemento), con los cortes mayores a la izquierda.
    pairs = sorted({(min(i, size - 1 - i), max(i, size - 1 - i)) for i in range(size)},
                   key=lambda pair: (-cuts[pair[0]], pair[0]))
    fig, axes = plt.subplots(2, len(pairs), figsize=(1.45 * len(pairs), 3.9), layout="constrained")
    for column, pair in enumerate(pairs):
        for row, assignment in enumerate(pair):
            ax = axes[row, column]
            _draw_partition(ax, edges, (assignment >> np.arange(qubits)) & 1, size=130, labels=False)
            optimal = cuts[assignment] == cuts.max()
            ax.set_title(f"{assignment:0{qubits}b}", loc="center", fontsize=10, family="monospace",
                         color=NARANJA if optimal else TINTA, pad=3)
            ax.text(.5, -.3, f"corte {cuts[assignment]} · p = {probs[assignment]:.3f}", ha="center", va="top",
                    fontsize=8, color=NARANJA if optimal else PIZARRA)
    _partition_legend(fig, loc="outside lower center")
    return fig


def compare_cuts(distributions, cuts, names=("uniforme", "p = 1", "p = 2")):
    """Figura «comparacion_cortes»: de las 16 cadenas a las tres medidas de calidad.

    distributions contiene las probabilidades exactas de cada modelo, en el orden de names.
    """
    cuts, size = np.asarray(cuts), len(cuts)
    best = cuts == cuts.max()
    fig, (ax_bits, ax_cut, ax_three) = plt.subplots(1, 3, figsize=(12, 4.1), layout="constrained",
                                                    width_ratios=[1.25, 1, 1])
    # Panel a: probabilidad de cada cadena con una capa; en naranja, las dos óptimas.
    bars = ax_bits.bar(range(size), distributions[1], color=np.where(best, NARANJA, AZUL))
    label_bars(ax_bits, [bar for bar, flag in zip(bars, best) if flag], fmt="{:.3f}")
    ax_bits.axhline(1 / size, color=PIZARRA, ls="--", lw=1.2, label=f"uniforme: 1/{size}")
    ax_bits.legend(loc="upper right", fontsize=8.5)
    _bitstrings(ax_bits, size)
    ax_bits.set(xlabel="Cadena q₃q₂q₁q₀", ylabel=f"Probabilidad con {names[1]}",
                ylim=(0, 1.2 * max(distributions[1])))
    soft_grid(ax_bits)
    # Panel b: la misma probabilidad agrupada por el valor del corte.
    values = np.unique(cuts)
    shades = [GRIS, tint(AZUL, .5), NARANJA][-len(values):]
    left = np.zeros(len(distributions))
    for value, shade in zip(values, shades):
        mass = np.array([p[cuts == value].sum() for p in distributions])
        ax_cut.barh(names, mass, left=left, color=shade, label=f"corte {value}", height=.6)
        for row, (start, width) in enumerate(zip(left, mass)):
            if width > .075:
                ax_cut.text(start + width / 2, row, _pct(width).replace(' %', '%'), ha="center", va="center", fontsize=8,
                            color="white" if value == cuts.max() else TINTA)
        left += mass
    ax_cut.invert_yaxis()
    ax_cut.set(xlim=(0, 1), xlabel="Probabilidad acumulada")
    ax_cut.legend(loc="upper center", ncols=len(values), bbox_to_anchor=(.5, -.2), fontsize=8.5)
    # Panel c: razón (azul) frente a probabilidad de óptimo (naranja) y el intervalo de la Ec. (14a).
    ratio = np.array([p @ cuts for p in distributions]) / cuts.max()
    success = np.array([p[best].sum() for p in distributions])
    second = values[-2]
    lower = np.clip(1 - (cuts.max() - ratio * cuts.max()) / (cuts.max() - second), 0, 1)
    x = np.arange(len(names))
    label_bars(ax_three, ax_three.bar(x - .2, ratio, width=.38, color=AZUL, label="razón ⟨C⟩/C_max"), fmt="{:.3f}", size=8)
    label_bars(ax_three, ax_three.bar(x + .2, success, width=.38, color=NARANJA, label="P(C = C_max)"), fmt="{:.3f}", size=8)
    ax_three.errorbar(x + .46, (lower + ratio) / 2, yerr=(ratio - lower) / 2, fmt="none", ecolor=TINTA,
                      elinewidth=1.3, capsize=3.5, label="intervalo que permite ⟨C⟩")
    ax_three.set_xticks(x, names)
    ax_three.set(ylim=(0, 1.3), ylabel="Valor exacto")
    ax_three.legend(loc="upper left", fontsize=8.5)
    soft_grid(ax_three)
    panel(ax_bits, "a", f"Las dos óptimas suman {_pct(success[1])}")
    panel(ax_cut, "b", "Cada capa mueve masa al corte 4")
    panel(ax_three, "c", "La razón no es la probabilidad")
    return fig


def qaoa_animation(history, cuts, split, limit=58):
    """Animación «qaoa_distribucion»: la distribución se concentra mientras COBYLA ajusta los ángulos.

    history tiene una fila de probabilidades por evaluación (primero una capa y luego dos);
    split es el número de evaluaciones de la primera capa.
    """
    history, cuts = np.asarray(history), np.asarray(cuts)
    total, size, best = len(history), len(cuts), cuts == cuts.max()
    ratio, success = history @ cuts / cuts.max(), history[:, best].sum(axis=1)
    # La mitad de los fotogramas para cada fase del ajuste.
    frames = np.unique(np.r_[np.linspace(0, split - 1, limit // 2 - 1).round(),
                             np.linspace(split, total - 1, limit // 2).round()].astype(int))
    fig, (ax_bits, ax_run) = plt.subplots(1, 2, figsize=(9, 4.1), layout="constrained", width_ratios=[1.2, 1])
    bars = ax_bits.bar(range(size), history[0], color=np.where(best, NARANJA, AZUL))
    ax_bits.axhline(1 / size, color=PIZARRA, ls="--", lw=1.2, label=f"uniforme: 1/{size}")
    ax_bits.legend(loc="upper right", fontsize=8.5)
    _bitstrings(ax_bits, size)
    ax_bits.set(ylim=(0, .56), xlabel="Cadena q₃q₂q₁q₀", ylabel="Probabilidad")
    soft_grid(ax_bits)
    line_ratio, = ax_run.plot([], [], color=AZUL, lw=1.8, label="razón ⟨C⟩/4")
    line_success, = ax_run.plot([], [], color=NARANJA, lw=1.8, label="P(C = 4)")
    # La línea vertical separa el ajuste de una capa del ajuste con dos.
    ax_run.axvline(split + .5, color=PIZARRA, ls=":", lw=1.1)
    for x, text in [(split / 2, "1 capa"), ((split + total) / 2, "2 capas")]:
        ax_run.text(x, 1.07, text, ha="center", va="bottom", fontsize=8.5, color=PIZARRA)
    ax_run.set(xlim=(-3, total + 3), ylim=(0, 1.16), xlabel="Evaluación acumulada", ylabel="Valor exacto")
    ax_run.legend(loc="lower right", fontsize=8.5)
    soft_grid(ax_run)

    def update(step):
        """Dibujar la distribución que propone COBYLA en la evaluación «step» (desde cero)."""
        for bar, height in zip(bars, history[step]):
            bar.set_height(height)
        steps = np.arange(1, step + 2)
        line_ratio.set_data(steps, ratio[:step + 1])
        for line in (line_ratio, line_success):
            line.set_marker('o')
            line.set_markevery([-1])
            line.set_markersize(4)
        line_success.set_data(steps, success[:step + 1])
        layers = "una capa" if step < split else "dos capas"
        panel(ax_bits, "a", f"Evaluación {step + 1} de {total} · {layers}")
        panel(ax_run, "b", f"razón {ratio[step]:.2f} · P(óptimo) {success[step]:.2f}")

    return fig, update, list(frames)


def qaoa_surface(gamma, beta, surface, formula, fine, point, probs, cuts, path=None):
    """Figura «qaoa_superficie»: corte esperado, probabilidad de óptimo e histograma con p = 1.

    surface es la rejilla simulada y formula la de la Ec. (14) en los mismos ángulos;
    fine = (gammas, betas, P(C = C_max)) es una rejilla más fina de la probabilidad de óptimo;
    point son los ángulos elegidos por el optimizador y path, sus propuestas.
    """
    cuts, size = np.asarray(cuts), len(cuts)
    best = cuts == cuts.max()
    fold = lambda angles: (np.asarray(angles)[..., 0] % np.pi, np.asarray(angles)[..., 1] % (np.pi / 2))
    fig, (ax_cut, ax_hit, ax_bits) = plt.subplots(1, 3, figsize=(12, 4), layout="constrained",
                                                  width_ratios=[1, 1, 1.1])
    # Panel a: bandas de la simulación y, encima, curvas de nivel de la fórmula analítica.
    levels = np.linspace(1, 3, 17)
    image = ax_cut.contourf(gamma, beta, surface, levels=levels, cmap=CMAP_AZUL)
    lines = ax_cut.contour(gamma, beta, formula, levels=levels[2:-1:2], colors=TINTA, linewidths=.7, linestyles="--")
    ax_cut.clabel(lines, levels=[1.5, 2.5], fmt="%.1f", fontsize=7.5)
    if path is not None:
        ax_cut.plot(*fold(path), "o", ms=3.6, color=MORADO, mec="white", mew=.4, ls="none")
    ax_cut.plot(*fold(point), "*", ms=17, color="white", mec=TINTA, mew=1)
    _tag(ax_cut, f"⟨C⟩ = {probs @ cuts:.3f}", fold(point), (0, 19))
    fig.colorbar(image, ax=ax_cut, label="Corte esperado ⟨C⟩", ticks=[1, 1.5, 2, 2.5, 3], shrink=.85, pad=.02)
    # Panel b: probabilidad de óptimo en los mismos ángulos; su máximo no cae en el mismo punto.
    fine_gamma, fine_beta, success = fine
    image = ax_hit.contourf(fine_gamma, fine_beta, success, levels=np.linspace(0, .56, 15), cmap=CMAP_NARANJA)
    rows, columns = np.nonzero(success >= success.max() - 1e-9)
    # Por simetría hay máximos equivalentes; se rotula el más alejado de los ángulos elegidos.
    peaks = np.column_stack([fine_gamma[columns], fine_beta[rows]])
    ax_hit.plot(*peaks.T, "*", ms=15, color="white", mec=TINTA, mew=1, ls="none")
    far = peaks[np.linalg.norm(peaks - np.array(fold(point)), axis=1).argmax()]
    _tag(ax_hit, f"máximo {success.max():.3f}", far, (0, 19))
    ax_hit.plot(*fold(point), "o", ms=5, color=MORADO, mec="white", mew=.9)
    _tag(ax_hit, f"ángulos elegidos: {probs[best].sum():.3f}", fold(point), (13, -19), MORADO)
    fig.colorbar(image, ax=ax_hit, label="P(C = 4)", ticks=[0, .1, .2, .3, .4, .5], shrink=.85, pad=.02)
    for ax, ylabel in ((ax_cut, "β [rad]"), (ax_hit, "")):
        ax.set(xlabel="γ [rad]", ylabel=ylabel)
        ax.set_xticks([0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi], ["0", "π/4", "π/2", "3π/4", "π"])
        ax.set_yticks([0, np.pi / 8, np.pi / 4, 3 * np.pi / 8, np.pi / 2], ["0", "π/8", "π/4", "3π/8", "π/2"])
    # Panel c: histograma exacto en los ángulos elegidos; en naranja, las dos particiones óptimas.
    bars = ax_bits.bar(range(size), probs, color=np.where(best, NARANJA, AZUL))
    label_bars(ax_bits, [bar for bar, flag in zip(bars, best) if flag], fmt="{:.3f}")
    ax_bits.axhline(1 / size, color=PIZARRA, ls="--", lw=1.2, label=f"uniforme: 1/{size}")
    ax_bits.legend(loc="upper right", fontsize=8.5)
    _bitstrings(ax_bits, size)
    ax_bits.set(xlabel="Bitstring · naranja indica corte óptimo", ylabel="Probabilidad", ylim=(0, 1.2 * probs.max()))
    soft_grid(ax_bits)
    panel(ax_cut, "a", "La simulación sigue la Ec. (14)")
    panel(ax_hit, "b", f"Máximo en la rejilla: {success.max():.2f}")
    panel(ax_bits, "c", f"El {_pct(1 - probs[best].sum(), 0)} queda fuera del óptimo")
    return fig


# --------------------------------------------------------------------------- 4 y 5 · QUBO
def constrained(bag_rows, tour_rows, coordinates, distances, reference_cycle, best_route):
    """Figura «qaoa_mochila_tsp»: probabilidad por clase de solución y mejor ciclo observado.

    Cada lista de filas procede de run_qubo_experiment (uniforme, p = 1 y p = 2); distances
    es la matriz de distancias con la que se rotula cada tramo del ciclo óptimo.
    """
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained", width_ratios=[1, 1, 1.05])
    classes = (("Inválida", GRIS), ("Factible subóptima", AZUL), ("Óptima", NARANJA))
    for ax, rows, letter, title in zip(axes[:2], (bag_rows, tour_rows), "ab", ("Mochila 0–1", "TSP")):
        labels = [row["modelo"] for row in rows]
        feasible = np.array([row["p_factible"] for row in rows])
        optimal = np.array([row["p_optimo"] for row in rows])
        bottom = np.zeros(len(rows))
        # Las tres clases suman uno: inválida, factible subóptima y óptima.
        for (category, color), mass in zip(classes, (1 - feasible, feasible - optimal, optimal)):
            ax.bar(labels, mass, bottom=bottom, label=category, color=color, width=.62)
            bottom += mass
        for x, (p_feasible, p_optimal) in enumerate(zip(feasible, optimal)):
            ax.text(x, 1.03, f"P(F) = {_pct(p_feasible)}\nP(O) = {_pct(p_optimal)}", ha="center", va="bottom",
                    fontsize=8.5, color=TINTA)
        ax.set(ylabel="Probabilidad exacta", ylim=(0, 1.24), yticks=[0, .25, .5, .75, 1])
        soft_grid(ax)
        panel(ax, letter, f"{title}: P(F) sube a {_pct(feasible[1], 0)}")
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.08, -.1), ncols=3, fontsize=8.5)
    # Panel c: ciclo óptimo clásico y mejor ruta que apareció en las muestras de QAOA.
    ax = axes[2]
    cost = lambda route: int(distances[route[:-1], route[1:]].sum())
    ax.plot(*coordinates[reference_cycle].T, "-", color=AZUL, lw=2.6,
            label=f"Óptimo clásico: {cost(reference_cycle)}")
    for a, b in zip(reference_cycle[:-1], reference_cycle[1:]):
        # Cada tramo lleva su distancia Manhattan; la recta solo indica el orden de visita.
        ax.text(*coordinates[[a, b]].mean(axis=0), str(distances[a, b]), ha="center", va="center", fontsize=8.5,
                color=AZUL, bbox=dict(boxstyle="round,pad=.18", fc="white", ec=AZUL, lw=.6), zorder=5)
    if best_route is not None:
        ax.plot(*coordinates[best_route].T, "--", color=NARANJA, lw=1.8,
                label=f"Mejor muestra de QAOA: {cost(best_route)}")
    ax.scatter(*coordinates.T, s=230, color="white", edgecolors=TINTA, linewidths=1.2, zorder=3)
    # Doble borde para la ciudad de salida y regreso, como en la ilustración.
    ax.scatter(*coordinates[0], s=420, facecolors="none", edgecolors=TINTA, linewidths=1.2, zorder=3)
    for label, (x, y) in enumerate(coordinates):
        ax.text(x, y, str(label), ha="center", va="center", fontsize=9.5, fontweight="bold", zorder=4)
    margin = .8
    ax.set(aspect="equal", xlabel="x", ylabel="y",
           xlim=(coordinates[:, 0].min() - margin, coordinates[:, 0].max() + margin),
           ylim=(coordinates[:, 1].min() - margin, coordinates[:, 1].max() + margin + .9))
    ax.legend(loc="upper center", fontsize=8.5, ncols=1)
    soft_grid(ax, axis="both")
    found = best_route is not None and cost(best_route) == cost(reference_cycle)
    panel(ax, "c", "El óptimo aparece entre las muestras" if found else "Las muestras no traen el óptimo")
    return fig


def depth_study(limits, scores):
    """Contrastar éxito por profundidad y diferencias emparejadas a igual presupuesto."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained",
                                      width_ratios=(1.5, 1))
    # La dispersión se calcula entre semillas. Los límites son puntos del mismo ajuste.
    for depth, (series, color, marker) in enumerate(zip(scores, (AZUL, MORADO, VERDE), ("o", "s", "^")), 1):
        mean, sd = series.mean(axis=0), series.std(axis=0, ddof=1)
        left.fill_between(limits, mean - sd, mean + sd, color=color, alpha=.14, lw=0)
        left.plot(limits, mean, marker=marker, color=color, ms=5, label=f"p = {depth}")
    left.axhline(2 / 16, ls=":", color=PIZARRA, label="uniforme 2/16")
    left.set(xlabel="Límite de evaluaciones", ylabel="P(C = 4)", ylim=(0, 1.11), xticks=limits)
    # En la escala de 400 evaluaciones, separar las etiquetas de 10 y 20.
    if max(limits) >= 400:
        left.get_xticklabels()[0].set_ha("right")
    left.legend(ncols=2, loc="center right", bbox_to_anchor=(1, .31), fontsize=8.5)
    panel(left, "a", "Una capa se estabiliza cerca de 0.53")
    # Una línea por semilla permite distinguir la media de cada réplica.
    indices = [list(limits).index(n) for n in (20, 40)]
    delta = (scores[2] - scores[1])[:, indices]
    right.axhline(0, ls=":", color=PIZARRA)
    for pair in delta:
        right.plot([0, 1], pair, "o-", color=tint(MORADO, .45), lw=1.2, ms=5)
    right.plot([0, 1], delta.mean(axis=0), "D-", color=TINTA, lw=2.7, ms=7)
    for x, val in enumerate(delta.mean(axis=0)):
        right.annotate(_num(val, 3, True), (x, val), xytext=(-9 if not x else 9, 0),
                       textcoords="offset points", va="center", ha="right" if not x else "left",
                       color=TINTA, fontweight="bold", fontsize=9)
    right.set(xticks=[0, 1], xticklabels=["20", "40"], xlim=(-.45, 1.45),
              xlabel="Límite de evaluaciones", ylabel="P₃(óptimo) − P₂(óptimo)")
    panel(right, "b", "Diferencia media entre tres y dos capas")
    for ax in (left, right):
        soft_grid(ax)
    return fig


def penalty_thresholds(records):
    """Dibujar la envolvente de energías inválidas y su cruce con el óptimo factible."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, letter, (name, weights, invalid, optimum, threshold, samples) in zip(axes, "ab", records):
        # En azul, el mejor costo sin violaciones. En naranja, el competidor inválido más barato.
        ax.axhline(optimum, color=AZUL, lw=2, label="Óptimo factible")
        ax.plot(weights, invalid, color=NARANJA, lw=2.3, label="Menor energía inválida")
        # Los círculos huecos evalúan los QUBO construidos de forma independiente.
        ax.scatter(*np.asarray(samples).T, facecolors="white", edgecolors=NARANJA, s=45, lw=1.7,
                   zorder=4, label="Enumeración del QUBO")
        ax.axvline(threshold, color=PIZARRA, ls=":", lw=1.2)
        ax.plot(threshold, optimum, "D", color=TINTA, ms=6, zorder=5)
        ax.annotate(f"empate en A = {threshold:g}", (threshold, optimum), xytext=(10, -18),
                    textcoords="offset points", fontsize=9, color=TINTA)
        ax.set(xlabel="Penalización A", ylabel="Energía mínima", xlim=(-.2, weights[-1] + .5))
        ax.legend(loc="lower right", fontsize=8.5)
        soft_grid(ax)
        panel(ax, letter, f"{name} · mínimo factible para A > {threshold:g}")
    return fig
