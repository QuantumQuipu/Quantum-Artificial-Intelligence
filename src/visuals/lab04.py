"""Figuras del laboratorio 04 · Quantum Feature Maps."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from ..encoding import basis_state, amplitude_state, amplitude_states, angle_states, product_xz
from . import (AZUL, CMAP_MORADO, MORADO, NARANJA, PIZARRA, REJILLA, TINTA, VERDE,
               label_bars, panel, soft_grid, tint)

CLASS_COLORS, CLASS_MARKERS = (AZUL, NARANJA), ("o", "^")
KETS2 = ("|00⟩", "|01⟩", "|10⟩", "|11⟩")
# Diez bandas de fidelidad: las curvas de nivel se leen mejor que un degradado continuo.
LEVELS = np.linspace(0, 1, 11)


# --------------------------------------------------------------------------- piezas comunes
def _scatter_classes(ax, points, labels, size=26, alpha=1.0, legend=True, zorder=3):
    """Dibujar puntos de las dos lunas con el color y el marcador de su clase."""
    for cls in (0, 1):
        ax.scatter(*points[labels == cls].T, s=size, c=CLASS_COLORS[cls], marker=CLASS_MARKERS[cls],
                   edgecolors="white", linewidths=.5, alpha=alpha, zorder=zorder,
                   label=f"Clase {cls}" if legend else None)


def _ring(ax, point, text, offset=(10, 8), color=TINTA, size=9):
    """Rodear un punto con un anillo y escribir su identificador al lado."""
    ax.scatter(*point, s=170, facecolors="none", edgecolors=color, linewidths=1.6, zorder=5)
    ax.annotate(text, point, xytext=offset, textcoords="offset points", fontsize=size, color=color,
                fontweight="bold", zorder=6,
                bbox=dict(boxstyle="round,pad=.15", facecolor="white", edgecolor="none", alpha=.85))


def _plane(ax, limit=2.7, labels=True):
    """Encuadre común del plano de datos estandarizados."""
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal")
    if labels:
        ax.set(xlabel="x₁ estandarizada", ylabel="x₂ estandarizada")


def _arrow(ax, start, end, color=TINTA, width=2.0, alpha=1.0, zorder=4, scale=11):
    """Flecha recta entre dos puntos en coordenadas de datos."""
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=scale, color=color,
                                 lw=width, alpha=alpha, zorder=zorder, shrinkA=0, shrinkB=0))


def _dial_base(ax, labels=True):
    """Fondo del corte XZ de la esfera de Bloch: |0⟩ arriba, |1⟩ abajo y |±⟩ a los lados."""
    ax.add_patch(Circle((0, 0), 1, fill=False, color=PIZARRA, lw=1))
    ax.plot([-1, 1], [0, 0], color=REJILLA, lw=.8, zorder=1)
    ax.plot([0, 0], [-1, 1], color=REJILLA, lw=.8, zorder=1)
    if labels:
        for text, xy in (("|0⟩", (0, 1.22)), ("|1⟩", (0, -1.24)), ("|+⟩", (1.27, 0)), ("|−⟩", (-1.27, 0))):
            ax.text(*xy, text, ha="center", va="center", fontsize=8.5, color=PIZARRA)
    ax.set(xlim=(-1.5, 1.5), ylim=(-1.5, 1.5), aspect="equal")
    ax.axis("off")


def _dial_arrows(ax, tip, ghost=None, color=MORADO):
    """R_Y(α)|0⟩ apunta a un ángulo α medido desde |0⟩ hacia |+⟩; ghost es el estado de comparación."""
    if ghost is not None:
        _arrow(ax, (0, 0), ghost, color=PIZARRA, width=1.4, alpha=.45, zorder=2)
    _arrow(ax, (0, 0), tip, color=color, width=2.3)


def _small(value):
    """Escribir una fidelidad con tres decimales, o con cinco si es menor que una centésima."""
    return f"{value:.3f}" if value >= .01 else f"{value:.5f}"


def _mark(ax):
    """Recordar cuántos artistas tiene un eje: lo dibujado después forma la capa de un fotograma."""
    return len(ax.lines), len(ax.collections), len(ax.patches), len(ax.texts)


def _reset(ax, mark):
    """Borrar la capa del fotograma anterior sin tocar ejes, marcas ni fondo (más rápido que ax.clear)."""
    for group, keep in zip((ax.lines, ax.collections, ax.patches, ax.texts), mark):
        for artist in list(group)[keep:]:
            artist.remove()


# --------------------------------------------------------------------------- Sección 1
def moons_figure(train, val, lines=()):
    """Comparar las mismas rectas en entrenamiento y validación con idénticos límites.

    Cada elemento de lines aporta pendiente, ordenada, rótulo, color y estilo.
    La figura solo recibe los dos conjuntos que intervienen en el diseño.
    """
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.2), sharey=True, layout="constrained")
    titles = (f"Entrenamiento · {len(train[0])} para ajustar", f"Validación · {len(val[0])} para elegir")
    span = np.array([-2.7, 2.7])
    for ax, letter, title, (points, labels, _) in zip(axes, "ab", titles, (train, val)):
        _scatter_classes(ax, points, labels, size=36, legend=letter == "a")
        for slope, intercept, text, color, style in lines:
            ax.plot(span, slope * span + intercept, color=color, ls=style, lw=1.8, zorder=4,
                    label=text if letter == "a" else None)
        _plane(ax)
        ax.set_ylabel("x₂ estandarizada" if letter == "a" else "")
        soft_grid(ax, axis="both")
        panel(ax, letter, title)
    # Una sola leyenda bajo los paneles: clases y rectas comparten significado en a y b.
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, fontsize=9.5,
               handletextpad=.4, columnspacing=1.8)
    return fig


def _sign_bits(points):
    """Un bit por coordenada, de izquierda a derecha. A cada coordenada nula le corresponde un 1."""
    return (np.asarray(points) >= 0).astype(int)


def encodings_figure(basis, angle, amplitude, point, vector, factor=5):
    """Tres codificaciones (arriba) y lo que olvida cada una (abajo).

    basis, angle y amplitude son los tres vectores de estado de cuatro amplitudes;
    point es el dato de la codificación angular y vector el de la codificación de amplitudes.
    factor es el múltiplo con el que se compara el vector para mostrar que la norma se pierde.
    """
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.5), layout="constrained",
                             gridspec_kw={"height_ratios": [1, 1.12]})
    index = np.arange(4)
    # Fila superior: las cuatro amplitudes (reales en los tres casos) de cada estado.
    names = ("Base: 01 enciende el índice 1", "Ángulos: dos giros R_Y", "Amplitudes: v dividido por √30")
    for ax, letter, title, state in zip(axes[0], "abc", names, (basis, angle, amplitude)):
        bars = ax.bar(index, np.real(state), color=MORADO, width=.62)
        label_bars(ax, bars, fmt="{:.3f}", size=8.5)
        ax.axhline(0, color=PIZARRA, lw=.8)
        ax.set(xticks=index, xticklabels=KETS2, ylim=(-.8, 1.2))
        ax.set_ylabel("Amplitud" if letter == "a" else "")
        soft_grid(ax)
        panel(ax, letter, title)
    # En c, las rayas oscuras son las amplitudes del múltiplo: caen exactamente sobre las barras.
    axes[0, 2].scatter(index, amplitude_state(factor * np.asarray(vector)).real, marker="_", s=1500, linewidths=2.6, color=TINTA,
                       zorder=4, label=f"{factor}·v normalizado")
    axes[0, 2].legend(loc="upper left", fontsize=8.5, markerscale=.35)

    # d · Base: un bit de signo por coordenada reparte el plano en cuatro celdas con un mismo estado.
    ax = axes[1, 0]
    point_bits = _sign_bits(point)
    for x0, y0 in ((0, 0), (0, -2.7), (-2.7, 0), (-2.7, -2.7)):
        bits = _sign_bits((x0 + 1.35, y0 + 1.35))
        chosen = np.array_equal(bits, point_bits)
        ax.add_patch(Rectangle((x0, y0), 2.7, 2.7, color=tint(MORADO, .55 if chosen else .9), zorder=0))
        ax.text(x0 + 1.35, y0 + (2.25 if y0 == 0 else .4), f"|{bits[0]}{bits[1]}⟩", ha="center", fontsize=11,
                color=TINTA, fontweight="bold" if chosen else "normal")
    ax.axhline(0, color=PIZARRA, lw=1)
    ax.axvline(0, color=PIZARRA, lw=1)
    twin = np.array([1.9, -.45])
    ax.scatter(*point, s=60, color=MORADO, edgecolors=TINTA, zorder=4)
    ax.scatter(*twin, s=60, color="white", edgecolors=TINTA, zorder=4)
    ax.annotate(f"({point[0]:g}, {point[1]:g})", point, xytext=(2, -15), textcoords="offset points",
                fontsize=9, ha="center")
    ax.annotate(f"({twin[0]:g}, {twin[1]:g})", twin, xytext=(0, -15), textcoords="offset points",
                fontsize=9, ha="center")
    _plane(ax, labels=False)
    ax.set(xlabel="x₁", ylabel="x₂", xticks=[-2, 0, 2], yticks=[-2, 0, 2])
    panel(ax, "d", "Bits de signo · 1 si xⱼ ≥ 0")

    # e · Ángulos: cada coordenada es el ángulo de un qubit en el corte XZ de la esfera de Bloch.
    ax = axes[1, 1]
    ax.add_patch(Circle((0, 0), 1, fill=False, color=PIZARRA, lw=1.1))
    ax.plot([-1, 1], [0, 0], color=REJILLA, lw=.8)
    ax.plot([0, 0], [-1, 1], color=REJILLA, lw=.8)
    tips = np.asarray(product_xz(point)).reshape(2, 2)
    for qubit, (value, tip) in enumerate(zip(point, tips)):
        _arrow(ax, (0, 0), tip, color=MORADO, width=2.4)
        # El rótulo se centra sobre la punta, fuera del círculo; in_layout=False evita que lo encoja.
        text = f"qubit {qubit} · {value:g} rad".replace("-", "−")
        ax.text(tip[0] * 1.14, tip[1] + .27, text, fontsize=9, color=TINTA, ha="center", in_layout=False,
                bbox=dict(fc="white", ec="none", alpha=.94, pad=.6))
    # Una vuelta completa devuelve el mismo vector de Bloch: el arco verde es ese giro de 2π.
    turn = np.linspace(point[0], point[0] + 2 * np.pi, 200)
    radius = .30 + .16 * (turn - turn[0]) / (2 * np.pi)
    ax.plot(radius * np.sin(turn), radius * np.cos(turn), color=VERDE, lw=1.6)
    _arrow(ax, (radius[-6] * np.sin(turn[-6]), radius[-6] * np.cos(turn[-6])),
           (radius[-1] * np.sin(turn[-1]), radius[-1] * np.cos(turn[-1])), color=VERDE, width=1.6, scale=9)
    ax.text(.1, -.62, "+2π: mismo estado\n(fase global −1)", fontsize=8.5, color=VERDE, ha="left",
            bbox=dict(fc="white", ec="none", alpha=.94, pad=.6))
    for text, xy in (("|0⟩", (0, 1.13)), ("|1⟩", (0, -1.15)), ("|+⟩", (1.17, 0)), ("|−⟩", (-1.17, 0))):
        ax.text(*xy, text, ha="center", va="center", fontsize=9.5, color=PIZARRA)
    ax.set(xlim=(-1.5, 1.5), ylim=(-1.3, 1.3), aspect="equal")
    ax.axis("off")
    panel(ax, "e", "Se pierden los múltiplos de 2π")

    # f · Amplitudes: las componentes sin normalizar distinguen v de su múltiplo; el estado no.
    ax = axes[1, 2]
    ax.bar(index - .2, vector, width=.38, color=tint(MORADO, .15), label=f"v · norma {np.linalg.norm(vector):.2f}")
    ax.bar(index + .2, factor * np.asarray(vector), width=.38, color=tint(MORADO, .62),
           label=f"{factor}·v · norma {factor * np.linalg.norm(vector):.2f}")
    ax.axhline(0, color=PIZARRA, lw=.8)
    ax.set(xticks=index, xticklabels=[f"x{chr(8320 + k)}" for k in index], ylabel="Componente sin normalizar")
    ax.legend(loc="upper left", fontsize=8.5)
    soft_grid(ax)
    panel(ax, "f", "Se pierden la norma y el signo global")
    return fig


def forgetting_animation(background=None, scale=3.0, steps=15, pause=3):
    """Un dato recorre el plano mientras sus tres codificaciones se mueven en paralelo.

    El recorrido tiene tres tramos de ``steps`` pasos: alejarse del origen por un rayo,
    dar media vuelta hasta el punto opuesto y desplazarse un período 2π/scale en x₁.
    background = (características, etiquetas) dibuja las dos lunas como referencia tenue.
    scale es la escala s de la codificación angular y pause el número de fotogramas que se
    detiene el final de cada tramo. Devuelve (fig, update, frames).
    """
    period = 2 * np.pi / scale
    turn = np.radians(150)
    u = np.linspace(0, 1, steps + 1)
    # Tramo 1: el radio crece con la dirección fija. Tramo 2: el radio queda fijo y gira media vuelta.
    ray = np.outer(.4 + .95 * u, [np.cos(turn), np.sin(turn)])
    arc = 1.35 * np.column_stack([np.cos(turn + np.pi * u), np.sin(turn + np.pi * u)])
    # Tramo 3: desplazamiento horizontal de exactamente un período de la codificación angular.
    shift = arc[-1] + np.outer(u, [-period, 0])
    path = np.vstack([ray, arc[1:], shift[1:]])
    leg = np.repeat([0, 1, 2], [steps + 1, steps, steps])
    start = np.array([0, steps, 2 * steps])[leg]
    names = ("1 · alejarse por un rayo", "2 · media vuelta, de x a −x", "3 · un período, 2π/s en x₁")
    # Mensaje en verde al cerrar cada tramo: en los tres casos solo cambia, como mucho, una fase global.
    endings = {steps: "amplitudes: el estado no se movió", 2 * steps: "amplitudes: mismo estado, fase global −1",
               3 * steps: "ángulos: mismo estado, fase global −1"}

    # Una ejecución por lote y lectura, antes de generar los fotogramas.
    # El primer bit corresponde a x₁. Preparamos una sola vez cada cadena distinta.
    bits, ix = np.unique(_sign_bits(path), axis=0, return_inverse=True)
    basis = np.array([basis_state(b) for b in bits])[ix]
    k_base = abs(np.sum(basis[start].conj() * basis, axis=1)) ** 2
    amp = amplitude_states(path)
    ang = angle_states(path, scale=scale)
    tips = np.stack(product_xz(scale * path), axis=-1).reshape(-1, 2, 2)
    k_amp = abs(np.sum(amp[start].conj() * amp, axis=1)) ** 2
    k_ang = abs(np.sum(ang[start].conj() * ang, axis=1)) ** 2
    # En cada tramo se resalta la codificación protagonista y se atenúa la otra.
    emphasis = ((1, 1, .8), (1, .3, .8), (.3, 1, .8))
    offsets = period * np.array([(a, b) for a in range(-2, 3) for b in range(-2, 3) if (a, b) != (0, 0)])

    fig = plt.figure(figsize=(9, 4.7), layout="constrained")
    grid = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1.02, 1.02], height_ratios=[1.12, 1])
    ax_plane = fig.add_subplot(grid[:, :2])
    # El panel b es un marco sin ejes que aloja dos cortes de la esfera de Bloch, uno por qubit.
    ax_b = fig.add_subplot(grid[0, 2:])
    ax_b.axis("off")
    ax_b.set_title(f"b · Ángulos: giro s·x por qubit (s = {scale:g})", loc="left", fontsize=10.5)
    ax_q0, ax_q1 = ax_b.inset_axes([.03, .1, .44, .9]), ax_b.inset_axes([.53, .1, .44, .9])
    ax_k = fig.add_subplot(grid[1, 2:])

    # Fondo fijo del panel a: las dos lunas atenuadas, el círculo unidad y la clave de lectura.
    if background is not None:
        _scatter_classes(ax_plane, *background, size=10, alpha=.28, legend=False, zorder=1)
    ax_plane.axhline(0, ls=":", color=VERDE, lw=1)
    ax_plane.axvline(0, ls=":", color=VERDE, lw=1)
    ax_plane.add_patch(Circle((0, 0), 1, fill=False, color=PIZARRA, lw=1, zorder=2))
    ax_plane.text(.02, .03, "recta discontinua: mismo estado de amplitudes\ncírculos huecos: mismo estado angular",
                  transform=ax_plane.transAxes, fontsize=7.8, color=PIZARRA, va="bottom", zorder=8,
                  bbox=dict(fc="white", ec="none", alpha=.92, pad=1))
    _plane(ax_plane, limit=2.6)
    # Fondo fijo del panel b: un corte de la esfera de Bloch por qubit.
    for ax in (ax_q0, ax_q1):
        _dial_base(ax)
    # Fondo fijo del panel c: separadores de tramo, ejes y leyenda.
    for edge in (steps, 2 * steps):
        ax_k.axvline(edge, color=REJILLA, lw=1)
    # Los rótulos de las dos curvas se escriben en el tramo 1, donde no las pisan.
    ax_k.text(steps - .6, .89, "amplitudes", color=TINTA, fontsize=8.5, ha="right", fontweight="bold")
    ax_k.text(.6, .05, "ángulos", color=MORADO, fontsize=8.5, ha="left", fontweight="bold")
    ax_k.set(xlim=(0, len(path) - .4), ylim=(-.05, 1.12), xticks=[steps / 2, 1.5 * steps, 2.5 * steps],
             xticklabels=["tramo 1", "tramo 2", "tramo 3"], yticks=[0, .5, 1])
    ax_k.tick_params(axis="x", length=0)
    ax_k.text(steps + .6, .08, "base", color=VERDE, fontsize=8.5, fontweight="bold")
    marks = {ax: _mark(ax) for ax in (ax_plane, ax_q0, ax_q1, ax_k)}

    def update(i):
        """Redibuja el dato, sus tres estados y las fidelidades para el paso i del recorrido."""
        for ax, mark in marks.items():
            _reset(ax, mark)
        x, origin = path[i], path[start[i]]
        direction, first = amp[i].real, amp[start[i]].real
        # Panel a: todos los puntos de la recta discontinua comparten estado de amplitudes.
        ax_plane.plot(*np.outer([-4, 4], direction).T, color=TINTA, lw=1.2, ls="--", zorder=2)
        # La flecha oscura es el estado de amplitudes (el dato proyectado sobre el círculo unidad).
        _arrow(ax_plane, (0, 0), first, color=PIZARRA, width=1.4, alpha=.45, zorder=3)
        _arrow(ax_plane, (0, 0), direction, color=TINTA, width=2.2)
        # Los círculos huecos son los alias angulares: puntos a múltiplos enteros del período.
        ax_plane.scatter(*(x + offsets).T, s=44, facecolors="none", edgecolors=MORADO, linewidths=1.1, zorder=3)
        ax_plane.plot(*path[start[i]:i + 1].T, color=MORADO, lw=1.6, alpha=.6, zorder=3)
        ax_plane.scatter(*origin, s=70, facecolors="white", edgecolors=MORADO, linewidths=1.8, zorder=4)
        ax_plane.scatter(*x, s=95, color=MORADO, edgecolors=TINTA, linewidths=1, zorder=5)
        ax_plane.set_title(f"a · Tramo {names[leg[i]]}", loc="left", fontsize=10.5)
        if i in endings:
            ax_plane.text(.98, .96, endings[i], transform=ax_plane.transAxes, fontsize=9, color=VERDE,
                          fontweight="bold", ha="right", va="top",
                          bbox=dict(boxstyle="round,pad=.25", facecolor="white", edgecolor=VERDE, lw=.8))
        # Panel b: cada coordenada gira un qubit un ángulo s·x_j; la flecha tenue es el inicio del tramo.
        for ax, j in ((ax_q0, 0), (ax_q1, 1)):
            _dial_arrows(ax, tips[i, j], ghost=tips[start[i], j])
            ax.text(0, -1.62, f"qubit {j} · s·x{chr(8321 + j)} = {scale * x[j]:+.2f} rad", fontsize=9,
                    ha="center", va="top", color=TINTA)
        # Panel c: fidelidad con el inicio del tramo; cada tramo se traza aparte porque cambia la referencia.
        for curve, color, column in ((k_amp, TINTA, 0), (k_ang, MORADO, 1), (k_base, VERDE, 2)):
            for part in range(leg[i] + 1):
                inside = np.arange(part * steps, min(i, (part + 1) * steps) + 1)
                ax_k.plot(inside, np.where(inside == part * steps, 1, curve[inside]), color=color, lw=2,
                          alpha=emphasis[part][column], ls="--" if column==2 else "-",
                          drawstyle="steps-post" if column==2 else "default")
        ax_k.scatter([i, i], [k_amp[i], k_ang[i]], color=[TINTA, MORADO], s=32, zorder=4)
        ax_k.set_title(f"c · Base |{bits[ix[i],0]}{bits[ix[i],1]}⟩ · K = {k_base[i]:.0f}   /   amp. {k_amp[i]:.2f}   /   áng. {k_ang[i]:.2f}", loc="left", fontsize=10.5)

    # El final de cada tramo se repite para que dé tiempo a leer el mensaje.
    frames = [i for i in range(len(path)) for _ in range(pause if i in endings else 1)]
    return fig, update, frames


# --------------------------------------------------------------------------- Sección 2
def _kernel_panel(ax, gx, gy, values, train, reference, partner, overlay=None):
    """Mapa de similitud con un punto de referencia, en diez bandas, sobre el plano de datos."""
    image = ax.contourf(gx, gy, values, levels=LEVELS, cmap=CMAP_MORADO, zorder=0)
    if overlay is not None:
        # Curva de nivel K = 1/2 de la fórmula analítica, superpuesta al mapa simulado.
        ax.contour(gx, gy, overlay, levels=[.5], colors=[AZUL], linewidths=1.3, linestyles="--", zorder=2)
    if train is not None:
        _scatter_classes(ax, train[0], train[1], size=9, alpha=.85, legend=False, zorder=3)
    # La estrella es el punto de referencia; el anillo, su pareja en el atlas.
    ax.scatter(*reference, marker="*", s=190, color="white", edgecolors=TINTA, linewidths=1.2, zorder=6)
    ax.scatter(*partner, s=95, facecolors="none", edgecolors=TINTA, linewidths=1.6, zorder=6)
    return image


def kernel_gallery_figure(gx, gy, maps, train, reference, partner, pair=("A", "B")):
    """Galería de paisajes de similitud alrededor de un mismo punto de referencia.

    gx, gy es la rejilla del plano. maps es una lista de tuplas (título, K sobre la rejilla,
    K del par, fórmula analítica o None): la fórmula, si se da, se superpone como curva de nivel
    K = 1/2. train = (características, etiquetas). reference y partner son las coordenadas del
    punto de referencia (estrella) y de su pareja (anillo); pair son sus identificadores.
    """
    fig, axes = plt.subplots(2, 4, figsize=(10.6, 5.75), sharex=True, sharey=True, layout="constrained")
    for ax, letter, (title, values, pair_value, overlay) in zip(axes.flat, "abcdefgh", maps):
        image = _kernel_panel(ax, gx, gy, values, train, reference, partner, overlay)
        ax.set(xlim=(gx.min(), gx.max()), ylim=(gy.min(), gy.max()), aspect="equal", xticks=[-2, 0, 2],
               yticks=[-2, 0, 2])
        ax.text(.03, .04, f"K({pair[0]}, {pair[1]}) = {_small(pair_value)}", transform=ax.transAxes, fontsize=8.3,
                color=TINTA, bbox=dict(boxstyle="round,pad=.2", facecolor="white", edgecolor="none", alpha=.85))
        panel(ax, letter, title)
    for ax in axes[1]:
        ax.set_xlabel("x₁ estandarizada")
    for ax in axes[:, 0]:
        ax.set_ylabel("x₂ estandarizada")
    fig.colorbar(image, ax=axes, label=f"Fidelidad con {pair[0]} (estrella)", ticks=LEVELS[::2],
                 shrink=.82, pad=.015)
    return fig


def kernel_scale_animation(gx, gy, kernel, scales, pair_curve, contrast_curve, train, reference, partner,
                           pair=("A", "B"), marked=(1, 3)):
    """El vecindario de un punto se encoge y se repite al aumentar la escala de la codificación.

    kernel(s) devuelve la fidelidad con el punto de referencia sobre la rejilla gx, gy.
    scales son las escalas de los fotogramas; pair_curve y contrast_curve dan, para cada una,
    la fidelidad del par sintético y el contraste entre clases (intra − inter) del entrenamiento.
    marked son las escalas que se señalan en la curva del par. Devuelve (fig, update, frames).
    """
    fig = plt.figure(figsize=(9, 4.7), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.02, 1])
    ax_map, ax_pair, ax_gap = fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])
    # Fondo fijo del mapa: los 120 puntos de entrenamiento, la referencia y su pareja.
    _scatter_classes(ax_map, train[0], train[1], size=11, alpha=.9, legend=False, zorder=3)
    ax_map.scatter(*reference, marker="*", s=230, color="white", edgecolors=TINTA, linewidths=1.2, zorder=6)
    ax_map.scatter(*partner, s=110, facecolors="none", edgecolors=TINTA, linewidths=1.7, zorder=6)
    ax_map.annotate(f"{pair[0]}", reference, xytext=(-9, 7), textcoords="offset points", fontsize=8.5,
                    fontweight="bold", ha="right", zorder=7)
    ax_map.annotate(f"{pair[1]}", partner, xytext=(-8, -15), textcoords="offset points", fontsize=8.5,
                    fontweight="bold", ha="right", zorder=7)
    ax_map.set(xlim=(gx.min(), gx.max()), ylim=(gy.min(), gy.max()), aspect="equal",
               xlabel="x₁ estandarizada", ylabel="x₂ estandarizada")
    # Fondo fijo de las dos curvas: el barrido completo en azul; el fotograma añade el punto naranja.
    ax_pair.plot(scales, pair_curve, color=AZUL, lw=2)
    for value in marked:
        height = np.interp(value, scales, pair_curve)
        ax_pair.scatter(value, height, s=34, facecolors="white", edgecolors=AZUL, linewidths=1.5, zorder=4)
        ax_pair.annotate(f"s = {value:g}: {_small(height)}", (value, height), xytext=((-64 if value == 3 else 8), 17 if value == 3 else 12),
                         textcoords="offset points", fontsize=8, color=AZUL)
    ax_pair.set(xlim=(0, scales[-1] + .1), ylim=(-.06, 1.08), yticks=[0, .5, 1])
    ax_pair.tick_params(labelbottom=False)
    soft_grid(ax_pair)
    ax_gap.plot(scales, contrast_curve, color=AZUL, lw=2)
    ax_gap.axhline(0, color=PIZARRA, lw=.8)
    ax_gap.set(xlim=(0, scales[-1] + .1), ylim=(-.03, max(contrast_curve) * 1.25), xlabel="Escala s de la codificación")
    soft_grid(ax_gap)
    marks = {ax: _mark(ax) for ax in (ax_map, ax_pair, ax_gap)}

    def update(k):
        """Redibuja el mapa de similitud y los dos cursores para la escala del fotograma k."""
        for ax, mark in marks.items():
            _reset(ax, mark)
        s = scales[k]
        # Panel a: diez bandas de fidelidad con el punto de referencia (circuito producto).
        ax_map.contourf(gx, gy, kernel(s), levels=LEVELS, cmap=CMAP_MORADO, zorder=0)
        period = 2 * np.pi / s
        if period < gx.max() - reference[0]:
            # Cuando el período cabe en el plano, una flecha verde lo mide desde la referencia.
            _arrow(ax_map, reference, reference + np.array([period, 0]), color=VERDE, width=1.6, zorder=5, scale=9)
            ax_map.text(reference[0] + period / 2, reference[1] + .13, f"2π/s = {period:.2f}", color=VERDE,
                        fontsize=8.5, ha="center", fontweight="bold", zorder=7)
        ax_map.set_title(f"a · Similitud con {pair[0]} · s = {s:.2f}", loc="left", fontsize=10.5)
        # Panel b: fidelidad del par sintético; panel c: contraste entre clases en entrenamiento.
        ax_pair.scatter(s, pair_curve[k], s=60, color=NARANJA, edgecolors="white", zorder=5)
        ax_pair.set_title(f"b · K({pair[0]}, {pair[1]}) = {_small(pair_curve[k])}", loc="left", fontsize=10.5)
        ax_gap.scatter(s, contrast_curve[k], s=60, color=NARANJA, edgecolors="white", zorder=5)
        ax_gap.set_title(f"c · Contraste intra − inter = {contrast_curve[k]:.3f}", loc="left", fontsize=10.5)

    return fig, update, len(scales)


def atlas_figure(points, labels, grams, contrasts):
    """El atlas: los 16 puntos y una matriz de Gram por mapa, ordenada por clase.

    points y labels son los 16 puntos y sus etiquetas, ya ordenados por clase. grams es un
    diccionario {nombre del mapa: matriz 16 × 16}; contrasts da, con las mismas claves, la
    similitud media intraclase menos la interclase.
    """
    fig, axes = plt.subplots(2, 3, figsize=(10.6, 7.1), layout="constrained")
    # a · Los puntos del atlas por clase.
    ax = axes[0, 0]
    _scatter_classes(ax, points, labels, size=58)
    ax.set(xlim=(-2.25, 1.45), ylim=(-2.15, 2.55), xlabel="x₁ estandarizada", ylabel="x₂ estandarizada")
    ax.legend(loc="lower left", fontsize=8.5, handletextpad=.2)
    soft_grid(ax, axis="both")
    panel(ax, "a", "Ocho puntos por clase")
    for ax in (axes[0, 1], axes[1, 0]):
        ax.set_ylabel("Posición en el atlas")
    # b–f · Una matriz por mapa, con la misma escala de color y el mismo orden de puntos.
    first = int(np.sum(labels == 0))
    for ax, letter, (name, gram) in zip(axes.flat[1:], "bcdef", grams.items()):
        image = ax.imshow(gram, vmin=0, vmax=1, cmap=CMAP_MORADO)
        # La cruz blanca separa las clases; las franjas de color recuerdan cuál es cada bloque.
        ax.axhline(first - .5, color="white", lw=1.6)
        ax.axvline(first - .5, color="white", lw=1.6)
        for cls, (begin, size) in enumerate(((0, first), (first, len(labels) - first))):
            ax.add_patch(Rectangle((begin - .5, -1.25), size, .55, color=CLASS_COLORS[cls], clip_on=False))
            ax.add_patch(Rectangle((-1.25, begin - .5), .55, size, color=CLASS_COLORS[cls], clip_on=False))
        ax.set(xticks=[0, 4, 8, 12, 15], yticks=[0, 4, 8, 12, 15])
        ax.tick_params(length=0, pad=3)
        ax.tick_params(axis="y", pad=13)
        gap = f"{contrasts[name]:+.3f}".replace("-", "−")
        ax.set_xlabel(f"Δ = {gap}", fontsize=9.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        # El título se separa un poco más para dejar sitio a la franja de clases.
        ax.set_title(f"{letter} · {name}", loc="left", pad=15)
    fig.colorbar(image, ax=axes[:, 1:], label="Fidelidad K entre dos puntos del atlas", shrink=.7, pad=.02)
    return fig


# --------------------------------------------------------------------------- Sección 3


def phase_animation(angles, states, probabilities, x_readout, fidelity, concurrence):
    """Sincronizar fases, poblaciones y observables en un barrido de IsingZZ."""
    fig, (dial, bars, ax) = plt.subplots(1, 3, figsize=(13, 4), layout="constrained",
                                        gridspec_kw={"width_ratios": [1, 1, 1.55]})
    panel(dial, "a", "Fase de la amplitud")
    dial.set(xlim=(-.66, .66), ylim=(-.66, .66), aspect="equal")
    dial.add_patch(Circle((0, 0), .5, ec=PIZARRA, fc="none", lw=1.2))
    dial.axhline(0, color=REJILLA)
    dial.axvline(0, color=REJILLA)
    dial.set(xticks=[-.5, 0, .5], yticks=[-.5, 0, .5], xlabel="Real", ylabel="Imaginaria")
    arrows = []
    for color, label in [(VERDE, "00, 11"), (NARANJA, "01, 10")]:
        arrow = FancyArrowPatch((0, 0), (.5, 0), arrowstyle="-|>", mutation_scale=17,
                                lw=2.6, color=color, label=label)
        dial.add_patch(arrow)
        arrows.append(arrow)
    dial.legend(loc="lower center", ncol=2, fontsize=8, frameon=False)
    panel(bars, "b", "Medir en Z")
    rects = bars.bar(KETS2, probabilities[0], color=[VERDE, NARANJA, NARANJA, VERDE], width=.62)
    bars.set(ylim=(0, .38), ylabel="Probabilidad", xlabel="Resultado")
    label_bars(bars, rects)
    soft_grid(bars)
    panel(ax, "c", "Cambiar la lectura")
    dots = []
    series = (x_readout, fidelity, concurrence)
    for values, color, name in zip(series, (AZUL, MORADO, NARANJA), ("⟨X₀⟩", "Retorno", "Concurrencia")):
        ax.plot(angles, values, lw=2, color=color, label=name)
        dots.append(ax.plot([], [], "o", color=color, mec="white", ms=8, zorder=5)[0])
    cursor = ax.axvline(0, ls="--", color=TINTA, alpha=.7)
    ax.set(ylim=(-1.12, 1.4), xlim=(-.05, 2*np.pi+.05), xlabel="Ángulo de interacción φ")
    ax.set_xticks(np.arange(5)*np.pi/2, ["0", "π/2", "π", "3π/2", "2π"])
    ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=8, columnspacing=1)
    soft_grid(ax)
    reading = bars.text(1.5, .33, "", ha="center", color=TINTA, weight="bold")

    def update(i):
        for arrow, z in zip(arrows, states[i, :2]):
            arrow.set_positions((0, 0), (z.real, z.imag))
        for rect, value in zip(rects, probabilities[i]):
            rect.set_height(value)
        cursor.set_xdata([angles[i]] * 2)
        for dot, values in zip(dots, series):
            dot.set_data([angles[i]], [values[i]])
        reading.set_text(f"φ = {angles[i]/np.pi:.2f} π")

    return fig, update, len(angles)


def harmonics_figure(t, curves, spectra, double, center):
    """Comparar la señal y sus frecuencias en el mismo orden de colores."""
    fig, (ax, freq) = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    panel(ax, "a", "Un corte horizontal")
    panel(freq, "b", "Armónicos de la fidelidad")
    ax.axvline(center % (2*np.pi), color=PIZARRA, lw=1, ls=":")
    ax.plot(np.r_[t, 2*np.pi], np.r_[double, double[0]], "--", color=PIZARRA, label="Escala doble")
    k = np.arange(1, 5)
    for i, (depth, color) in enumerate(zip(curves, (AZUL, NARANJA, MORADO, VERDE))):
        label = f"L = {depth}"
        values = curves[depth]
        ax.plot(np.r_[t, 2*np.pi], np.r_[values, values[0]], color=color, label=label, lw=2)
        stride = .24 if len(curves) <= 3 else .21
        offset = stride * (i - (len(curves)-1)/2)
        rects = freq.bar(k + offset, spectra[depth][k], width=stride-.02, color=color, label=label)
        label_bars(freq, rects, fmt="{:.3f}", min_height=.0005, size=8)
    ax.set_xticks(np.arange(5)*np.pi/2, ["0", "π/2", "π", "3π/2", "2π"])
    ax.set(xlabel="Primera coordenada t", ylabel="Fidelidad", ylim=(-.03, 1.24))
    freq.set(xticks=k, xlabel="Frecuencia k", ylabel="Módulo |cₖ|", ylim=(0, .335))
    for a in (ax, freq):
        soft_grid(a)
        a.legend(loc="upper center", ncol=4, frameon=False, fontsize=8, columnspacing=1.2)
    return fig


def geometry_figure(dx, dy, losses, metrics, epsilon):
    """Contorno de pérdida exacta y elipse de la métrica en la misma escala."""
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.7), layout="constrained")
    for ax, key, letter in zip(axes, losses, "abc"):
        g = metrics[key]
        local = g[0, 0]*dx**2 + 2*g[0, 1]*dx*dy + g[1, 1]*dy**2
        image = ax.contourf(dx, dy, losses[key], levels=np.linspace(0, .08, 17),
                            cmap=CMAP_MORADO, extend="max")
        ax.contour(dx, dy, losses[key], levels=[epsilon], colors=[TINTA], linewidths=2.7)
        ax.contour(dx, dy, local, levels=[epsilon], colors=[NARANJA], linewidths=2, linestyles="--")
        ax.plot(0, 0, "*", color=TINTA, ms=10)
        panel(ax, letter, key)
        ax.set(aspect="equal", xlabel="Desplazamiento δ₁", ylabel="Desplazamiento δ₂")
        eig = np.linalg.eigvalsh(g)
        ax.text(.04, .04, f"λ máx / λ mín = {eig[1]/eig[0]:.2f}", transform=ax.transAxes,
                color=TINTA, fontsize=9, bbox=dict(fc="white", ec="none", alpha=.9))
    fig.colorbar(image, ax=axes, shrink=.76, label="Pérdida de fidelidad  1 − K")
    return fig


def metric_path_animation(train, path, ellipses, ratios, amount, product_contours=None):
    """Seguir un centro móvil y su contorno de pérdida local en el mapa ZZ."""
    fig, (plane, zoom, curve) = plt.subplots(1, 3, figsize=(13.2, 4.35), layout="constrained")
    panel(plane, "a", "Trayecto en las dos lunas")
    _scatter_classes(plane, *train, size=17, alpha=.45, legend=False)
    _plane(plane)
    plane.plot(*path.T, color=TINTA, ls="--", lw=1.4)
    _ring(plane, path[0], "A", (10, 5))
    _ring(plane, path[-1], "B", (10, -12))
    marker, = plane.plot([], [], "*", ms=15, color=MORADO, mec="white", zorder=6)
    panel(zoom, "b", "Contorno local · K ≈ 0.99")
    zoom.set(xlim=(-.24, .24), ylim=(-.24, .24), aspect="equal",
             xlabel="Desplazamiento δ₁", ylabel="Desplazamiento δ₂")
    if product_contours is None:
        zoom.add_patch(Circle((0, 0), .2, edgecolor=AZUL, fill=False, ls="--", lw=2))
    else:
        product_line, = zoom.plot([], [], color=AZUL, ls="--", lw=2)
    zoom.plot(0, 0, "*", color=TINTA, ms=9)
    outline, = zoom.plot([], [], color=NARANJA, lw=2.7)
    zoom.axhline(0, color=REJILLA, zorder=0)
    zoom.axvline(0, color=REJILLA, zorder=0)
    panel(curve, "c", "Anisotropía del mapa ZZ")
    curve.plot(amount, ratios, color=MORADO, lw=2.2)
    curve.axhline(1., color=AZUL, ls="--", lw=1.5)
    curve.set(ylim=(.8, max(ratios)*1.17), xticks=[0, .25, .5, .75, 1],
              xlabel="Fracción recorrida", ylabel="λ máx / λ mín")
    soft_grid(curve)
    cursor = curve.axvline(0, ls=":", color=TINTA)
    current, = curve.plot([], [], "o", color=NARANJA, ms=9, mec="white", zorder=4)
    value = curve.text(.96, .90, "", transform=curve.transAxes, ha="right", color=MORADO, weight="bold")

    def update(i):
        marker.set_data([path[i, 0]], [path[i, 1]])
        if product_contours is not None:
            product_line.set_data(*product_contours[i])
        outline.set_data(*ellipses[i])
        current.set_data([amount[i]], [ratios[i]])
        cursor.set_xdata([amount[i]]*2)
        value.set_text(f"Razón = {ratios[i]:.2f}")

    return fig, update, len(path)


def lift_circles(data, labels, threshold, heights):
    """Levantar cada punto al paraboloide sin cambiar los colores ni la frontera en el plano."""
    fig = plt.figure(figsize=(9.8, 4.4))
    left = fig.add_axes([.075, .17, .33, .72])
    right = fig.add_axes([.46, .08, .51, .88], projection="3d")
    _scatter_classes(left, data, labels, size=23)
    left.add_patch(Circle((0, 0), np.sqrt(threshold), fill=False, lw=1.8, ls="--", color=VERDE))
    left.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2), xlabel="x₁", ylabel="x₂", aspect="equal")
    panel(left, "a", "Dos anillos en el plano")
    soft_grid(left)
    right.view_init(elev=17, azim=-52)
    right.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), zlim=(0, 1.3), xlabel="x₁", ylabel="x₂")
    right.tick_params(labelsize=8, pad=0)
    right.set_box_aspect((1, 1, .8))
    xx, yy = np.meshgrid([-1.08, 1.08], [-1.08, 1.08])
    right.plot_surface(xx, yy, np.full_like(xx, threshold), alpha=.18, color=VERDE, shade=False)
    title = fig.text(.72, .94, "", color=TINTA, ha="center", weight="bold")
    fig.text(.72, .04, f"Plano verde  ·  z = {threshold:.2f}", ha="center", color=VERDE)
    moving = []

    def update(t):
        while moving:
            moving.pop().remove()
        for group in (0, 1):
            mask = labels == group
            moving.append(right.scatter(*data[mask].T, t * heights[mask], color=CLASS_COLORS[group],
                                        marker=CLASS_MARKERS[group], s=17, edgecolor="white", lw=.3,
                                        depthshade=False))
        title.set_text(f"b  ·  Altura z = {t:.2f} × (x₁² + x₂²)")

    return fig, update, np.linspace(0, 1, 31)


def bloch_map(vectors, fidelities, angles):
    """Trayectorias reconstruidas a partir de las tres lecturas de Pauli."""
    fig = plt.figure(figsize=(10.4, 4.1))
    ax = fig.add_axes([.01, .02, .4, .94], projection="3d")
    ax.view_init(elev=23, azim=42)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    u, v = np.mgrid[:2*np.pi:27j, :np.pi:15j]
    ax.plot_wireframe(np.cos(u)*np.sin(v), np.sin(u)*np.sin(v), np.cos(v),
                      color=PIZARRA, linewidth=.35, alpha=.23)
    for axis, name in zip(np.eye(3), "XYZ"):
        ax.plot(*np.outer([-1.04, 1.04], axis).T, color=PIZARRA, lw=.85)
        ax.text(*(1.17*axis), name, color=TINTA, weight="bold")
    ax.set_title("a · Trayectorias en la esfera de Bloch", fontsize=10, pad=-3)
    ax2 = fig.add_axes([.49, .33, .48, .53])
    panel(ax2, "b", "¿A qué distancia del inicio?")
    for name, color, ls in zip(vectors, [AZUL, NARANJA, TINTA, VERDE], ["-", "--", ":", "-."]):
        trace = vectors[name]
        ax.plot(*trace.T, color=color, ls=ls, lw=2)
        ax.scatter(*trace[len(trace)//3], color=color, s=37)
        ax2.plot(angles/np.pi, np.arccos(np.sqrt(fidelities[name].clip(0, 1))),
                 color=color, ls=ls, lw=2.4, label=name)
    ax2.set(xlim=(0, 2), ylim=(-.08, 1.72), xticks=[0, .5, 1, 1.5, 2],
            xlabel="Ángulo de giro / π", ylabel="Distancia (rad)",
            yticks=[0, np.pi/4, np.pi/2], yticklabels=["0", "π/4", "π/2"])
    ax2.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, -.23), fontsize=8, framealpha=.95)
    soft_grid(ax2)
    return fig


def surfaces(gx, gy, gallery, anchor):
    """Cada superficie reutiliza los valores de la rejilla del panel bidimensional."""
    fig = plt.figure(figsize=(10.8, 3.7))
    for j, i in enumerate((1, 3, 4)):
        ax = fig.add_axes([j/3, .07, .33, .87], projection="3d", computed_zorder=False)
        name, z, *_ = gallery[i]
        ax.plot_surface(gx, gy, z, cmap=CMAP_MORADO, vmin=0, vmax=1, rcount=90, ccount=90)
        ax.scatter(*anchor, 1.0, marker="*", s=100, color=NARANJA, edgecolor=TINTA, zorder=5)
        ax.set(xlabel="x₁", ylabel="x₂", zlim=(0, 1.04), zticks=[0, .5, 1])
        ax.tick_params(labelsize=8, pad=0)
        ax.view_init(elev=32, azim=-62)
        ax.set_title(name, fontsize=11, color=TINTA, pad=-4)
    return fig
