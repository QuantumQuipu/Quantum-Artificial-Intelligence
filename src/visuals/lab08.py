"""Figuras y animaciones del Lab 08 · Quantum Generative Studio.

El color significa lo mismo que en las ecuaciones del notebook:

- azul: la distribución objetivo q y cualquier valor exacto o teórico;
- naranja: la distribución generada y las muestras; también la Born machine entrenada con el
  objetivo a la vista (QCBM);
- morado: los ángulos del circuito y todo lo que depende del discriminador D_phi (la QGAN original);
- verde: los gradientes y, en las galerías, el marco de una muestra válida.

Cada función dibuja una figura completa y la devuelve sin guardarla: el notebook decide el nombre
con save_figure. Las tres funciones *_film devuelven (figura, update, fotogramas) para show_animation.
"""
from fractions import Fraction

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyBboxPatch, Patch, PathPatch, Rectangle
from matplotlib.path import Path

from . import (AZUL, CMAP_MORADO, CMAP_SIGNO, MORADO, NARANJA, PIZARRA, REJILLA, TINTA, VERDE,
               panel, soft_grid, tint)
from ..generative import BITS

# Un 1 es un píxel oscuro: el mapa va de blanco a la tinta del taller.
INK = LinearSegmentedColormap.from_list("tinta", ["white", TINTA])
LABELS = [f"{z:04b}" for z in range(16)]
HALO = [patheffects.withStroke(linewidth=2.4, foreground="white")]
UNICODE_FRACTIONS = {(0, 1): "0", (1, 1): "1", (1, 2): "½", (1, 3): "⅓", (2, 3): "⅔", (1, 6): "⅙",
                     (5, 6): "⅚", (1, 4): "¼", (3, 4): "¾"}


# ----------------------------------------------------------------------------- piezas comunes
def draw_tile(ax, bits, x, y, size=1.0, edge=PIZARRA, lw=1.0, alpha=1.0):
    """Dibujar una imagen de 2 × 2 con la esquina inferior izquierda en (x, y).

    bits son los cuatro píxeles leídos por filas y un 1 es un píxel oscuro. Devuelve los cuatro
    parches de píxel y el marco, para poder cambiarlos en cada fotograma de una animación.
    """
    half = size / 2
    pixels = []
    for k, bit in enumerate(np.asarray(bits).ravel()):
        row, col = divmod(k, 2)
        # La fila 0 de la imagen se dibuja arriba, igual que se lee el bitstring.
        patch = Rectangle((x + col * half, y + (1 - row) * half), half, half, linewidth=.6,
                          facecolor=TINTA if bit else "white", edgecolor=REJILLA, alpha=alpha)
        ax.add_patch(patch)
        pixels.append(patch)
    frame = Rectangle((x, y), size, size, fill=False, edgecolor=edge, linewidth=lw)
    ax.add_patch(frame)
    return pixels, frame


def set_tile(tile, bits, edge):
    """Actualizar una imagen ya dibujada con draw_tile: nuevos píxeles y nuevo color de marco."""
    pixels, frame = tile
    for patch, bit in zip(pixels, np.asarray(bits).ravel()):
        patch.set_facecolor(TINTA if bit else "white")
    frame.set_edgecolor(edge)


def stamp_tile(ax, bits, xy, zoom=6.0, edge=PIZARRA, lw=.8):
    """Estampar una imagen de 2 × 2 de tamaño fijo en pantalla en el punto xy (coordenadas de datos).

    Sirve en ejes cuya escala horizontal y vertical no coincide, como el árbol o un mapa de calor.
    """
    image = OffsetImage(np.asarray(bits).reshape(2, 2), zoom=zoom, cmap=INK, norm=plt.Normalize(0, 1),
                        interpolation="nearest")
    box = AnnotationBbox(image, xy, frameon=True, pad=.1, annotation_clip=False,
                         bboxprops=dict(edgecolor=edge, linewidth=lw, facecolor="white"))
    ax.add_artist(box)
    return box


def support_ticks(ax, valid, size=8.5, rotation=90):
    """Rotular los 16 patrones en el eje x y resaltar en azul los seis del soporte objetivo."""
    ax.set_xticks(range(16), LABELS, rotation=rotation, fontsize=size, family="monospace")
    for tick, ok in zip(ax.get_xticklabels(), valid):
        tick.set_color(AZUL if ok else PIZARRA)
        tick.set_fontweight("bold" if ok else "normal")


def probability_bars(ax, p, target, color=NARANJA, width=.74):
    """Barras de una distribución sobre los 16 patrones y el objetivo como marcas azules.

    La masa que cae fuera del soporte se dibuja con el mismo color aclarado: es masa desperdiciada.
    """
    valid = np.asarray(target) > 0
    x = np.arange(16)
    bars = ax.bar(x, p, width=width, color=[color if ok else tint(color, .62) for ok in valid])
    marks = ax.hlines(target, x - .46, x + .46, color=AZUL, linewidth=2.2, zorder=3)
    return bars, marks


def fraction_text(value):
    """Escribir una probabilidad como fracción sencilla si lo es (½, ⅔, 1/12) o con dos decimales."""
    fraction = Fraction(float(value)).limit_denominator(12)
    if abs(float(fraction) - value) > 1e-9:
        return f"{value:.2f}".replace("0.", ".")
    key = (fraction.numerator, fraction.denominator)
    return UNICODE_FRACTIONS.get(key, f"{fraction.numerator}/{fraction.denominator}")


def prefix_masses(p):
    """Masa de cada prefijo: el nivel j tiene 2**j entradas y el nivel 4 es la propia distribución."""
    p = np.asarray(p, dtype=float)
    return [p.reshape(2 ** level, -1).sum(axis=1) for level in range(5)]


def jensen_shannon(p, q):
    """Divergencia de Jensen-Shannon en nats; vale 0 si p = q y log 2 si no comparten soporte."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    mixture = (p + q) / 2

    def kl(a):
        mask = a > 0
        return float((a[mask] * np.log(a[mask] / mixture[mask])).sum())

    return (kl(p) + kl(q)) / 2


# ----------------------------------------------------------------------------- Sección 1
def target_gallery(valid, target):
    """Figura 1: las 16 imágenes en orden binario y el conteo sin duplicar de las seis válidas.

    valid es la máscara de los patrones del soporte y target su masa objetivo.
    """
    fig, (ax, ax_sets) = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained", width_ratios=[2.15, 1])
    # Panel a: dos filas de ocho imágenes. El marco azul y la masa 1/6 señalan el soporte objetivo.
    for z in range(16):
        row, col = divmod(z, 8)
        x, y = col * 1.5, -row * 2.3
        ok = bool(valid[z])
        draw_tile(ax, BITS[z], x, y, edge=AZUL if ok else PIZARRA, lw=2.8 if ok else .8, alpha=1 if ok else .4)
        ax.text(x + .5, y + 1.12, LABELS[z] + (" ✓" if ok else ""), ha="center", va="bottom", fontsize=10.5,
                family="monospace", color=TINTA if ok else PIZARRA, fontweight="bold" if ok else "normal")
        ax.text(x + .5, y - .12, f"q = {fraction_text(target[z]) if not ok else '1/6'}", ha="center", va="top",
                fontsize=9.5, color=AZUL if ok else PIZARRA, fontweight="bold" if ok else "normal")
    ax.set(xlim=(-.25, 11.75), ylim=(-2.95, 1.6))
    ax.set_aspect("equal")
    ax.axis("off")
    panel(ax, "a", "Las 16 imágenes en orden binario: solo seis cumplen la regla")

    # Panel b: los dos conjuntos de cuatro imágenes y su intersección, que se contaría dos veces.
    for x0, text in ((0, "Filas iguales: 4"), (2.55, "Columnas iguales: 4")):
        ax_sets.add_patch(FancyBboxPatch((x0, -.45), 4.1, 3.5, boxstyle="round,pad=0.02,rounding_size=0.35",
                                         facecolor=tint(AZUL, .86), edgecolor=AZUL, linewidth=1.3, alpha=.75))
        ax_sets.text(x0 + (1.1 if x0 == 0 else 3.0), 3.25, text, ha="center", va="bottom", fontsize=10,
                     color=AZUL, fontweight="bold")
    groups = {.25: (5, 10), 2.83: (0, 15), 5.4: (3, 12)}   # solo filas · ambas · solo columnas
    for x0, members in groups.items():
        for k, z in enumerate(members):
            y0 = 1.55 - 1.65 * k
            draw_tile(ax_sets, BITS[z], x0, y0, edge=AZUL, lw=2.0)
            ax_sets.text(x0 + .5, y0 - .08, LABELS[z], ha="center", va="top", fontsize=8.5, family="monospace")
    ax_sets.text(3.33, -.75, "contadas dos veces: 2", ha="center", va="top", fontsize=9.5, color=TINTA)
    ax_sets.text(3.33, -1.35, "4 + 4 − 2 = 6 patrones válidos", ha="center", va="top", fontsize=11,
                 color=AZUL, fontweight="bold")
    ax_sets.set(xlim=(-.3, 6.95), ylim=(-1.95, 3.9))
    ax_sets.set_aspect("equal")
    ax_sets.axis("off")
    panel(ax_sets, "b", "Contar sin duplicar")
    return fig


def reference_label(name):
    """En las secciones 1 y 3, las marginales se estiman con 192 muestras del objetivo."""
    return "Bernoulli (192 muestras)" if name == "Bernoulli" else name


def generator_scorecard(models, metrics, target, clip=.3):
    """Figura 2: tres generadores y las tres métricas, una fila por generador.

    models es un diccionario nombre -> distribución de 16 entradas; metrics tiene, con el mismo orden,
    las filas de distribution_metrics. clip recorta el eje de probabilidad para que el generador
    colapsado (una sola barra de altura 1) no aplaste a los demás.
    """
    valid = np.asarray(target) > 0
    names = list(models)
    fig = plt.figure(figsize=(11, 4.9), layout="constrained")
    grid = fig.add_gridspec(len(names), 4, width_ratios=[2.5, 1, 1, 1])
    # Columna izquierda: la distribución exacta de cada generador frente al objetivo (marcas azules).
    for row, name in enumerate(names):
        ax = fig.add_subplot(grid[row, 0])
        p = np.asarray(models[name])
        probability_bars(ax, np.minimum(p, clip), target)
        for z in np.flatnonzero(p > clip):
            # Una barra recortada lleva su altura real escrita encima.
            ax.annotate(f"↑ {p[z]:.2f}", (z + .5, clip * .9), fontsize=9, color=NARANJA, fontweight="bold")
        ax.set(ylim=(0, clip * 1.08), xlim=(-.7, 15.7), ylabel="Probabilidad")
        ax.set_yticks([0, 1 / 6], ["0", "1/6"])
        soft_grid(ax)
        ax.text(.99, .9, reference_label(name), transform=ax.transAxes, ha="right", va="top", fontsize=10.5, fontweight="bold",
                path_effects=HALO)
        if row == len(names) - 1:
            support_ticks(ax, valid, size=8)
            ax.set_xlabel("Patrón (en azul, los seis válidos)")
        else:
            ax.set_xticks(range(16), [])
        if row == 0:
            panel(ax, "a", "Cada generador frente al objetivo")
    # Columnas derechas: una métrica por panel. En azul el valor ideal y en naranja pleno el mejor.
    specs = [("fraccion_valida", "b", "Validez", 1.0, "max"), ("cobertura", "c", "Cobertura", 1.0, "max"),
             ("tvd", "d", "TVD", 0.0, "min")]
    heights = np.arange(len(names))[::-1]
    for column, (key, letter, title, ideal, rule) in enumerate(specs, start=1):
        ax = fig.add_subplot(grid[:, column])
        values = np.array([row[key] for row in metrics])
        best = np.isclose(values, values.max() if rule == "max" else values.min())
        bars = ax.barh(heights, values, height=.5, color=[NARANJA if b else tint(NARANJA, .62) for b in best])
        for bar, value, is_best in zip(bars, values, best):
            ax.text(value + .03, bar.get_y() + bar.get_height() / 2, f"{value:.3f}", va="center", fontsize=9.5,
                    fontweight="bold" if is_best else "normal", color=TINTA)
        ax.axvline(ideal, color=AZUL, linewidth=1.6, linestyle="--")
        ax.text(ideal, len(names) - .42, "ideal", color=AZUL, fontsize=9, ha="right" if ideal else "left",
                va="bottom")
        ax.set(xlim=(0, 1.3), ylim=(-.6, len(names) - .2), xticks=[0, .5, 1])
        ax.set_yticks(heights, [])
        direction = "menor" if rule == "min" else "mayor"
        panel(ax, letter, f"{title}\nMejor si es {direction}")
    return fig


def collapse_dial(target, alpha, threshold=.025):
    """Figura 3: efecto de mezclar el objetivo con el generador colapsado.

    alpha es el peso de la componente concentrada en 0000. La masa neta añadida es 5·alpha/6.
    Un modo cuenta como cubierto si su masa supera threshold.
    """
    target = np.asarray(target)
    valid = target > 0
    mix = (1 - alpha) * target + alpha * np.eye(16)[0]
    fig, (ax_p, ax_m) = plt.subplots(1, 2, figsize=(10.5, 3.6), layout="constrained", width_ratios=[1.1, 1])
    # Panel a: la mezcla para el valor elegido de alpha.
    probability_bars(ax_p, mix, target)
    ax_p.axhline(threshold, color=PIZARRA, linewidth=1, linestyle=":")
    ax_p.set(ylim=(0, 1.05), xlim=(-.7, 15.7), ylabel="Probabilidad", xlabel="Patrón")
    support_ticks(ax_p, valid, size=8)
    soft_grid(ax_p)
    panel(ax_p, "a", f"α = {alpha:.2f} · masa neta añadida a 0000 = {5 * alpha / 6:.3f}")
    # Panel b: las fórmulas exactas de cada métrica en función de alpha (Ec. 2b).
    grid = np.linspace(0, 1, 401)
    covered = np.where(grid < 1 - 6 * threshold, 1.0, 1 / 6)
    ax_m.plot(grid, np.ones_like(grid), color=PIZARRA, label="Validez = 1")
    ax_m.plot(grid, np.where(grid < 1, 1.0, 1 / 6), color=PIZARRA, linestyle="--", linewidth=1.5,
              label="Cobertura (masa > 0)")
    ax_m.plot(grid, covered, color=TINTA, linestyle="-.", linewidth=1.5, label=f"Cobertura (masa > {threshold})")
    ax_m.plot(grid, 5 * grid / 6, color=NARANJA, label="TVD = 5α/6")
    # El punto marca el valor de la TVD para el alpha del panel a.
    ax_m.axvline(alpha, color=REJILLA, linewidth=1.2)
    ax_m.plot([alpha], [5 * alpha / 6], "o", color=NARANJA, markeredgecolor="white", markersize=8)
    ax_m.annotate(f"TVD = {5 * alpha / 6:.3f}", (alpha, 5 * alpha / 6), xytext=(-8 if alpha > .6 else 8, 8 if alpha < .2 else -14),
                  ha="right" if alpha > .6 else "left", textcoords="offset points",
                  fontsize=9.5, color=NARANJA, fontweight="bold")
    ax_m.set(xlim=(0, 1.02), ylim=(0, 1.08), xlabel="Peso α de la componente concentrada en 0000", ylabel="Valor de la métrica")
    soft_grid(ax_m)
    ax_m.legend(loc="center left", fontsize=8.5, bbox_to_anchor=(.02, .5))
    panel(ax_m, "b", "Solo la TVD crece con el colapso parcial")
    return fig


def independence_panels(target_cov, model_cov, product_tvd, floor, marks):
    """Figura 4: qué pierde un modelo de píxeles independientes.

    target_cov y model_cov son las covarianzas 4 × 4 del objetivo y del modelo de Bernoulli estimado;
    product_tvd reúne la TVD de una rejilla de modelos producto, floor es la menor TVD encontrada y
    marks un diccionario rótulo -> TVD de los generadores de referencia.
    """
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.5), layout="constrained", width_ratios=[.82, 1, 1, 1.45])
    ax_pix, ax_q, ax_p, ax_h = axes
    names = ["x₀₀", "x₀₁", "x₁₀", "x₁₁"]
    # Panel a: los cuatro píxeles en su sitio y la covarianza de cada pareja como un enlace de color.
    spots = [(0, 1), (1, 1), (0, 0), (1, 0)]
    for i in range(4):
        for j in range(i + 1, 4):
            value = target_cov[i, j]
            (x0, y0), (x1, y1) = spots[i], spots[j]
            ax_pix.plot([x0, x1], [y0, y1], color=AZUL if value > 0 else NARANJA, linewidth=3.2,
                        solid_capstyle="round", zorder=1)
    for (x, y), name in zip(spots, names):
        ax_pix.add_patch(Rectangle((x - .2, y - .2), .4, .4, facecolor="white", edgecolor=TINTA, linewidth=1.3,
                                   zorder=2))
        ax_pix.text(x, y, name, ha="center", va="center", fontsize=9.5, zorder=3)
    ax_pix.text(.5, 1.3, "fila o columna: +1/12", ha="center", fontsize=8.8, color=AZUL, fontweight="bold")
    ax_pix.text(.5, -.42, "diagonal: −1/12", ha="center", fontsize=8.8, color=NARANJA, fontweight="bold")
    ax_pix.set(xlim=(-.45, 1.45), ylim=(-.6, 1.55))
    ax_pix.set_aspect("equal")
    ax_pix.axis("off")
    panel(ax_pix, "a", "Parejas de píxeles")
    # Paneles b y c: la misma escala de color para el objetivo y para el modelo de Bernoulli estimado.
    for ax, matrix, letter, title, exact in ((ax_q, target_cov, "b", "Objetivo", True),
                                             (ax_p, model_cov, "c", "Bernoulli\n(192 muestras)", False)):
        ax.imshow(matrix, cmap=CMAP_SIGNO, vmin=-.25, vmax=.25)
        for i in range(4):
            for j in range(4):
                value = matrix[i, j]
                text = fraction_text(abs(value)) if exact else f"{abs(value):.3f}"
                sign = "−" if value < -1e-12 else ("+" if value > 1e-12 and i != j else "")
                ax.text(j, i, sign + text, ha="center", va="center", fontsize=9,
                        color="white" if abs(value) > .2 else TINTA)
        ax.set_xticks(range(4), names)
        ax.set_yticks(range(4), names)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        panel(ax, letter, title)
    # Panel d: la línea azul marca el mejor ajuste encontrado al refinar la rejilla.
    ax_h.hist(product_tvd, bins=np.linspace(.5, 1, 41), color=tint(NARANJA, .35), edgecolor="white", linewidth=.4)
    ax_h.axvline(floor, color=AZUL, linewidth=1.8)
    top = 1.54 * ax_h.get_ylim()[1]
    ax_h.text(floor - .012, top * .97, f"local\n{floor:.3f}", color=AZUL, ha="right", va="top", fontsize=9,
              fontweight="bold")
    for k, (name, value) in enumerate(marks.items()):
        ax_h.axvline(value, color=TINTA, linewidth=1.1, linestyle="--")
        ax_h.text(value + .008, top * (.97 - .15 * (k % 2)), f"{reference_label(name)}\n{value:.3f}",
                  color=TINTA, ha="left", va="top", fontsize=8.8, path_effects=HALO)
    ax_h.set(xlim=(.36, 1.02), xlabel="TVD del modelo producto", ylabel="Modelos de la rejilla", ylim=(0, top))
    soft_grid(ax_h)
    panel(ax_h, "d", "Mejor TVD encontrada\nen la búsqueda local")
    return fig


# ----------------------------------------------------------------------------- Sección 2
def leaf_height(level, prefix):
    """Altura de un nodo del árbol: las hojas van de 0000 (arriba) a 1111 (abajo)."""
    span = 2 ** (4 - level)
    return 15 - (prefix * span + (span - 1) / 2)


def conditional_tree(ax, p, color, path=None, exact=False):
    """Dibujar el árbol de condicionales de una distribución sobre cuatro bits.

    El grosor de cada rama es proporcional a la masa que la recorre y su rótulo es la probabilidad
    condicional del bit dado el prefijo. path resalta un camino (por ejemplo "0011"). exact escribe
    las probabilidades como fracciones.
    """
    masses = prefix_masses(p)
    for level in range(4):
        for prefix in range(2 ** level):
            x0, y0 = level, leaf_height(level, prefix)
            for bit in (0, 1):
                child = 2 * prefix + bit
                mass, parent = masses[level + 1][child], masses[level][prefix]
                x1, y1 = level + 1, leaf_height(level + 1, child)
                # Curva suave entre el nodo y su hijo, como en la ilustración del laboratorio.
                curve = Path([(x0, y0), (x0 + .5, y0), (x1 - .5, y1), (x1, y1)],
                             [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
                on_path = path is not None and path.startswith(f"{child:0{level + 1}b}")
                if mass < 1e-9:
                    # Una rama sin masa nunca se recorre: se deja punteada y en gris.
                    style = dict(edgecolor=REJILLA, linewidth=1.0, linestyle=(0, (2, 2)))
                else:
                    style = dict(edgecolor=color, linewidth=.8 + 13 * mass, capstyle="round",
                                 alpha=1 if on_path or path is None else .42)
                branch = PathPatch(curve, fill=False, zorder=2 if on_path else 1, **style)
                if on_path and mass >= 1e-9:
                    branch.set_path_effects([patheffects.Stroke(linewidth=style["linewidth"] + 2.6, foreground=TINTA),
                                             patheffects.Normal()])
                ax.add_patch(branch)
                # Rótulo: P(bit | prefijo). Un prefijo sin masa deja el ángulo libre: lo marcamos con «?».
                text = "?" if parent < 1e-9 else (fraction_text(mass / parent) if exact
                                                  else f"{mass / parent:.2f}".replace("0.", "."))
                t = .7
                xm = (1 - t) ** 3 * x0 + 3 * (1 - t) ** 2 * t * (x0 + .5) + 3 * (1 - t) * t ** 2 * (x1 - .5) + t ** 3 * x1
                ym = (1 - t) ** 3 * y0 + 3 * (1 - t) ** 2 * t * y0 + 3 * (1 - t) * t ** 2 * y1 + t ** 3 * y1
                ax.text(xm, ym, text, ha="center", va="center", fontsize=8.2 if level < 3 else 7.6, zorder=4,
                        color=TINTA if on_path or path is None else PIZARRA, path_effects=HALO,
                        fontweight="bold" if on_path else "normal")
    # Cada nodo interno es una rotación RY con su propio ángulo: 15 puntos morados.
    nodes = [(level, leaf_height(level, prefix)) for level in range(4) for prefix in range(2 ** level)]
    ax.scatter(*zip(*nodes), s=34, color=MORADO, edgecolor="white", linewidth=.8, zorder=5)
    # Hojas: la imagen, su bitstring y la probabilidad del camino completo.
    valid = np.array([z in (0, 3, 5, 10, 12, 15) for z in range(16)])
    for z in range(16):
        y = 15 - z
        chosen = path == LABELS[z]
        stamp_tile(ax, BITS[z], (4.3, y), zoom=5.2, edge=TINTA if chosen else PIZARRA, lw=1.6 if chosen else .7)
        ax.text(4.52, y, LABELS[z], va="center", fontsize=8.2, family="monospace",
                color=AZUL if valid[z] else PIZARRA, fontweight="bold" if valid[z] else "normal")
        value = masses[4][z]
        ax.text(5.72, y, fraction_text(value) if exact else f"{value:.3f}", va="center", ha="right", fontsize=8.6,
                color=color if value > 1e-9 else PIZARRA, fontweight="bold" if chosen else "normal")
    for level in range(4):
        ax.text(level + .5, 16.35, f"bit z{'₀₁₂₃'[level]}", ha="center", fontsize=9, color=PIZARRA)
    ax.text(4.42, 16.35, "imagen", ha="center", fontsize=9, color=PIZARRA)
    ax.text(5.72, 16.35, "prob.", ha="right", fontsize=9, color=PIZARRA)
    ax.set(xlim=(-.2, 5.85), ylim=(-.75, 17.0))
    ax.axis("off")


def tree_figure(initial, target, path="0011"):
    """Figura 5: el árbol del circuito recién inicializado junto al árbol que representa el objetivo.

    initial y target son distribuciones de 16 entradas; path es el camino que se resalta en ambos.
    """
    fig, (ax_p, ax_q) = plt.subplots(1, 2, figsize=(11, 6.3), layout="constrained")
    conditional_tree(ax_p, initial, NARANJA, path=path)
    conditional_tree(ax_q, target, AZUL, path=path, exact=True)
    z = int(path, 2)
    panel(ax_p, "a", f"Circuito inicial: ramas casi al 50 %, p({path}) = {initial[z]:.3f}")
    factors = []
    masses = prefix_masses(target)
    for level in range(4):
        child = int(path[:level + 1], 2)
        factors.append(fraction_text(masses[level + 1][child] / masses[level][child // 2]))
    panel(ax_q, "b", f"Objetivo: q({path}) = {' · '.join(factors)} = {fraction_text(target[z])}")
    return fig


def gradient_routes(autograd, central, analytic):
    """Figura 6: el gradiente de la pérdida respecto de los 15 ángulos por tres rutas.

    autograd viene de retropropagación sobre el circuito, central de diferencias centrales sobre el
    producto clásico y analytic de la fórmula cerrada (Ec. 9a).
    """
    fig, (ax, ax_err) = plt.subplots(1, 2, figsize=(11, 3.5), layout="constrained", width_ratios=[1.9, 1])
    x = np.arange(15)
    prefixes = ["∅"] + [f"{prefix:0{level}b}" for level in range(1, 4) for prefix in range(2 ** level)]
    # Panel a: barras verdes para retropropagación; los marcadores de las otras dos rutas caen encima.
    ax.bar(x, autograd, color=VERDE, width=.7, label="Retropropagación (circuito)")
    ax.plot(x, central, "x", color=TINTA, markersize=7, markeredgewidth=1.6, label="Diferencia central (árbol clásico)")
    ax.plot(x, analytic, "o", markerfacecolor="none", markeredgecolor=AZUL, markersize=10, markeredgewidth=1.4,
            label="Fórmula cerrada, Ec. (9a)")
    ax.axhline(0, color=PIZARRA, linewidth=.8)
    low, high = ax.get_ylim()
    for level, start in enumerate((0, 1, 3, 7)):
        # Las bandas separan los niveles del árbol: 1, 2, 4 y 8 ángulos.
        if level % 2:
            ax.axvspan(start - .5, start + 2 ** level - .5, color=REJILLA, alpha=.45, linewidth=0)
        ax.text(start + (2 ** level - 1) / 2, high * 1.18, f"bit {level}", ha="center", va="top", fontsize=9, color=PIZARRA)
    ax.set(ylim=(low, high * 1.25), xlim=(-.6, 14.6), xlabel="Prefijo u del ángulo θ(j, u)", ylabel="∂L / ∂θ")
    ax.set_xticks(x, prefixes, fontsize=8.5, family="monospace")
    soft_grid(ax)
    ax.legend(loc="lower left", fontsize=8.5)
    panel(ax, "a", "Tres rutas, un mismo gradiente")
    # Panel b: la discrepancia entre rutas, en escala logarítmica.
    floor = 1e-17
    ax_err.semilogy(x, np.maximum(np.abs(autograd - central), floor), "x", color=TINTA, markeredgewidth=1.6,
                    label="|retropropagación − central|")
    ax_err.semilogy(x, np.maximum(np.abs(autograd - analytic), floor), "o", markerfacecolor="none", markeredgecolor=AZUL,
                    markeredgewidth=1.4, label="|retropropagación − Ec. (9a)|")
    ax_err.set(xlabel="Índice del ángulo", ylabel="Diferencia absoluta", ylim=(1e-18, 1e-6), xticks=[0, 3, 7, 14])
    soft_grid(ax_err)
    ax_err.legend(loc="upper right", fontsize=8.5)
    panel(ax_err, "b", "Coinciden hasta el redondeo")
    return fig


def training_film(path, history, target, draws, highlight=(3, 5)):
    """Figura 7 (animación): la Born machine aprende el objetivo paso a paso.

    path es la matriz pasos × 16 con la distribución exacta de cada paso, history las filas que
    devuelve train_generator y draws un diccionario paso -> ocho índices muestreados en ese paso
    (sus claves son los fotogramas). highlight marca las barras que se pide seguir.
    """
    path = np.asarray(path)
    target = np.asarray(target)
    valid = target > 0
    steps = np.arange(len(path))
    tvd = np.array([row["tvd"] for row in history])
    mass = np.array([row["fraccion_valida"] for row in history])
    fig = plt.figure(figsize=(9, 5), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.62, 1], height_ratios=[1.5, 1])
    ax_bars, ax_tvd = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    ax_gallery, ax_mass = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])

    # Panel a: las 16 probabilidades (naranja) y el objetivo (marcas azules). La escala no cambia.
    bars, _ = probability_bars(ax_bars, path[0], target)
    for z in highlight:
        bars[z].set_edgecolor(TINTA)
        bars[z].set_linewidth(1.6)
    ax_bars.set(ylim=(0, 1.16 * max(path.max(), target.max())), xlim=(-.7, 15.7), ylabel="Probabilidad")
    support_ticks(ax_bars, valid, size=8)
    soft_grid(ax_bars)
    title = ax_bars.set_title("", loc="left")

    # Panel b: la TVD exacta en escala logarítmica; el tramo recorrido se pinta en naranja.
    ax_tvd.semilogy(steps, tvd, color=tint(NARANJA, .7), linewidth=1.5)
    tvd_line, = ax_tvd.semilogy([], [], color=NARANJA)
    tvd_dot, = ax_tvd.semilogy([], [], "o", color=NARANJA, markeredgecolor="white", markersize=8)
    ax_tvd.set(xlim=(-2, len(path) + 1), ylim=(.002, 1.2), xlabel="Paso", ylabel="TVD exacta")
    soft_grid(ax_tvd)
    panel(ax_tvd, "b", "Distancia al objetivo")

    # Panel c: ocho muestras del paso; marco verde si la imagen es válida y naranja si no lo es.
    tiles, tags = [], []
    for k in range(8):
        tiles.append(draw_tile(ax_gallery, BITS[0], k * 1.3, 0, edge=VERDE, lw=2.2))
        tags.append(ax_gallery.text(k * 1.3 + .5, -.12, "", ha="center", va="top", fontsize=8.5, family="monospace"))
    ax_gallery.set(xlim=(-.15, 8 * 1.3 - .15), ylim=(-.62, 1.12))
    ax_gallery.set_aspect("equal")
    ax_gallery.axis("off")
    gallery_title = ax_gallery.set_title("", loc="left")

    # Panel d: la masa válida, es decir, la probabilidad total de los seis patrones del soporte.
    ax_mass.plot(steps, mass, color=tint(NARANJA, .7), linewidth=1.5)
    mass_line, = ax_mass.plot([], [], color=NARANJA)
    mass_dot, = ax_mass.plot([], [], "o", color=NARANJA, markeredgecolor="white", markersize=8)
    ax_mass.axhline(1, color=AZUL, linewidth=1.2, linestyle="--")
    ax_mass.set(xlim=(-2, len(path) + 1), ylim=(.3, 1.06), xlabel="Paso", ylabel="Masa válida")
    soft_grid(ax_mass)
    panel(ax_mass, "d", "Masa en el soporte")

    def update(step):
        """Mover barras, curvas y galería al paso indicado."""
        p = path[step]
        for bar, height in zip(bars, p):
            bar.set_height(height)
        modes = int((p[valid] > .025).sum())
        title.set_text(f"a · QCBM · paso {step:2d} · TVD = {tvd[step]:.3f} · {modes}/6 modos")
        tvd_line.set_data(steps[:step + 1], tvd[:step + 1])
        tvd_dot.set_data([step], [tvd[step]])
        mass_line.set_data(steps[:step + 1], mass[:step + 1])
        mass_dot.set_data([step], [mass[step]])
        sample = np.asarray(draws[step])
        for tile, tag, z in zip(tiles, tags, sample):
            set_tile(tile, BITS[z], VERDE if valid[z] else NARANJA)
            tag.set_text(LABELS[z])
            tag.set_color(TINTA if valid[z] else NARANJA)
        gallery_title.set_text(f"c · Ocho muestras de este paso: {int(valid[sample].sum())} válidas")

    return fig, update, list(draws)


def probability_panels(snapshots, target, color=NARANJA, highlight=(), threshold=.025):
    """Figuras 8 y 16: probabilidades exactas en cuatro etapas, con la misma escala vertical.

    snapshots es un diccionario paso -> distribución; color distingue QCBM (naranja) de QGAN original (morado);
    highlight recuadra las barras que se quieren seguir y threshold dibuja el umbral de cobertura.
    """
    target = np.asarray(target)
    valid = target > 0
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained", sharex=True, sharey=True)
    # La misma altura máxima en los cuatro paneles permite comparar etapas de un vistazo.
    high = 1.16 * max(target.max(), max(np.max(p) for p in snapshots.values()))
    for letter, ax, (step, p) in zip("abcd", axes.flat, snapshots.items()):
        bars, _ = probability_bars(ax, p, target, color=color)
        ax.axhline(threshold, color=PIZARRA, linewidth=1, linestyle=":")
        for z in highlight:
            bars[z].set_edgecolor(TINTA)
            bars[z].set_linewidth(1.6)
            ax.annotate(str(z), (z, p[z]), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5,
                        fontweight="bold")
        modes = int((p[valid] > threshold).sum())
        panel(ax, letter, f"Paso {step}: TVD = {np.abs(p - target).sum() / 2:.3f} · masa válida {p[valid].sum():.2f}"
                          f" · {modes}/6 modos")
        ax.set(ylim=(0, high), xlim=(-.7, 15.7))
        soft_grid(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("Probabilidad")
    for ax in axes[1]:
        support_ticks(ax, valid, size=8)
        ax.set_xlabel("Patrón")
    handles = [Patch(color=color, label="Generador, patrón válido"),
               Patch(color=tint(color, .62), label="Generador, patrón inválido"),
               Line2D([], [], color=AZUL, linewidth=2.2, label="Objetivo"),
               Line2D([], [], color=PIZARRA, linewidth=1, linestyle=":", label=f"Umbral {threshold}")]
    axes[0, 0].legend(handles=handles, fontsize=8.5, loc="upper center", ncols=2)
    return fig


def sample_gallery(draws, snapshots, target, threshold=.025):
    """Figuras 9 y 17: ocho muestras por etapa y, al lado, lo que dicen las probabilidades exactas.

    draws y snapshots son diccionarios paso -> índices muestreados y paso -> distribución exacta.
    """
    target = np.asarray(target)
    valid = target > 0
    rows = len(draws)
    fig, ax = plt.subplots(figsize=(11, 1.42 * rows + .5), layout="constrained")
    for row, (step, sample) in enumerate(draws.items()):
        y = -(row * 1.75)
        for col, z in enumerate(sample):
            draw_tile(ax, BITS[z], col * 1.3, y, edge=VERDE if valid[z] else NARANJA, lw=2.4)
            ax.text(col * 1.3 + .5, y + 1.08, LABELS[z], ha="center", va="bottom", fontsize=9, family="monospace",
                    color=TINTA if valid[z] else NARANJA)
        ax.text(-.35, y + .5, f"Paso {step}", ha="right", va="center", fontsize=10.5, fontweight="bold")
        # A la derecha: lo que se ve en ocho muestras frente a lo que afirma la distribución exacta.
        sample = np.asarray(sample)
        p = np.asarray(snapshots[step])
        seen = len(set(sample[valid[sample]].tolist()))
        ax.text(8 * 1.3 + .15, y + .74, f"Muestra · válidas {int(valid[sample].sum())}/8 · modos distintos {seen}/6",
                va="center", fontsize=9.5, color=NARANJA)
        ax.text(8 * 1.3 + .15, y + .26, f"Exacto: masa válida {p[valid].sum():.3f}, "
                                        f"{int((p[valid] > threshold).sum())}/6 modos sobre {threshold}",
                va="center", fontsize=9.5, color=AZUL)
    ax.set(xlim=(-1.75, 17.4), ylim=(-(rows - 1) * 1.75 - .15, 1.5))
    ax.set_aspect("equal")
    ax.axis("off")
    return fig


# ----------------------------------------------------------------------------- Sección 3
def mean_floor(shots, modes=6):
    """TVD media esperada al muestrear un objetivo uniforme sobre `modes` patrones (Ec. 12a)."""
    return np.sqrt((modes - 1) / (2 * np.pi * np.asarray(shots, float)))


def mean_bound(shots, modes=6):
    """Cota de Cauchy-Schwarz y Jensen para esa misma media (Ec. 12)."""
    return .5 * np.sqrt((modes - 1) / np.asarray(shots, float))


def sampling_floor(distances, history):
    """Figura 10: cuánta TVD mide un generador exacto y qué parte del entrenamiento queda oculta.

    distances es un diccionario muestras -> TVD de cada réplica al muestrear el propio objetivo;
    history son las filas del entrenamiento de la QCBM (para el panel c).
    """
    fig, (ax_h, ax_s, ax_t) = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained")
    shades = {size: tone for size, tone in zip(distances, (tint(NARANJA, .5), NARANJA))}
    # Panel a: histograma de la TVD medida; línea azul continua = Ec. (12a), discontinua = cota (12).
    bins = np.linspace(0, .145, 59)
    for size, values in distances.items():
        ax_h.hist(values, bins=bins, color=shades[size], alpha=.85, label=f"{size} muestras", edgecolor="white",
                  linewidth=.3)
        ax_h.axvline(mean_floor(size), color=AZUL, linewidth=1.6)
        ax_h.axvline(mean_bound(size), color=AZUL, linewidth=1.3, linestyle="--")
    ax_h.set(xlabel="TVD medida frente al objetivo", ylabel="Réplicas", xlim=(0, .145))
    handles = [Patch(color=shades[size], label=f"{size} muestras") for size in distances]
    handles += [Line2D([], [], color=AZUL, linewidth=1.6, label="Media teórica (12a)"),
                Line2D([], [], color=AZUL, linewidth=1.3, linestyle="--", label="Cota (12)")]
    ax_h.legend(handles=handles, fontsize=8.2, handlelength=1.4, loc="upper right")
    soft_grid(ax_h)
    panel(ax_h, "a", "Un generador exacto\nno mide TVD = 0")
    # Panel b: ley de escala. Los puntos son la media de las réplicas y las barras su desviación estándar.
    sizes = np.array(list(distances))
    curve = np.geomspace(sizes.min() / 3, sizes.max() * 3, 60)
    ax_s.loglog(curve, mean_floor(curve), color=AZUL, label="√((d−1)/(2πS))")
    ax_s.loglog(curve, mean_bound(curve), color=AZUL, linestyle="--", linewidth=1.3, label="Cota (12)")
    means = np.array([np.mean(v) for v in distances.values()])
    spread = np.array([np.std(v, ddof=1) for v in distances.values()])
    ax_s.errorbar(sizes, means, yerr=spread, fmt="o", color=NARANJA, markeredgecolor="white", markersize=8,
                  capsize=3, label="Media ± desviación estándar", zorder=3)
    ax_s.annotate(f"× 4 muestras\n÷ {means[0] / means[-1]:.2f} en TVD", (sizes[-1], means[-1]), xytext=(-78, -34),
                  textcoords="offset points", fontsize=9, color=NARANJA,
                  arrowprops=dict(arrowstyle="-|>", color=NARANJA, lw=1))
    ax_s.set(xlabel="Muestras S", ylabel="TVD media")
    ax_s.set_xlim(curve[0] * .9, curve[-1] * 1.1)
    ax_s.set_xticks(sizes, [str(size) for size in sizes])
    ax_s.set_yticks([.02, .03, .05, .1], ["0.02", "0.03", "0.05", "0.1"])
    ax_s.minorticks_off()
    soft_grid(ax_s, axis="both")
    ax_s.legend(fontsize=8, loc="upper right", handlelength=1.3)
    panel(ax_s, "b", "La TVD media cae\ncomo 1/√S")
    # Panel c: la TVD exacta de la QCBM cruza el suelo de cada presupuesto durante el entrenamiento.
    steps = np.array([row["paso"] for row in history])
    tvd = np.array([row["tvd"] for row in history])
    ax_t.semilogy(steps, tvd, color=NARANJA, label="TVD exacta de la QCBM")
    for size in distances:
        level = mean_floor(size)
        ax_t.axhline(level, color=AZUL, linewidth=1.2, linestyle="--")
        crossing = int(np.argmax(tvd < level))
        ax_t.plot([crossing], [tvd[crossing]], "o", color=AZUL, markeredgecolor="white", markersize=7, zorder=3)
        ax_t.text(steps[-1], level * 1.12, f"suelo con {size}", ha="right", va="bottom", fontsize=8.8, color=AZUL)
        ax_t.annotate(f"paso {crossing}", (crossing, tvd[crossing]), xytext=(7, 5), textcoords="offset points",
                      fontsize=8.8, color=AZUL)
    ax_t.set(xlabel="Paso de entrenamiento", ylabel="TVD", ylim=(.002, 1.2))
    soft_grid(ax_t)
    ax_t.legend(fontsize=8.5, loc="upper right")
    panel(ax_t, "c", "La TVD exacta cae por debajo\nde la fluctuación por muestreo")
    return fig


def sampling_film(sizes, examples, distances, target):
    """Figura 11 (animación): el suelo de muestreo al crecer el número de muestras.

    sizes son los presupuestos S (un fotograma por valor), examples[S] las frecuencias de una réplica
    y distances[S] la TVD de todas las réplicas, siempre muestreando el propio objetivo.
    """
    target = np.asarray(target)
    valid = np.flatnonzero(target > 0)
    sizes = [int(size) for size in sizes]
    means = np.array([np.mean(distances[size]) for size in sizes])
    spread = np.array([np.std(distances[size], ddof=1) for size in sizes])
    fig, (ax_f, ax_h, ax_s) = plt.subplots(1, 3, figsize=(9, 5), layout="constrained", width_ratios=[1, 1.05, 1.05])
    # Las escalas abarcan todas las réplicas y permanecen fijas durante la animación.
    limits = (.0008, .7)
    edges = np.geomspace(*limits, 53)
    counts = np.array([np.histogram(distances[size], bins=edges)[0] for size in sizes])
    curve = np.geomspace(sizes[0] / 1.4, sizes[-1] * 1.4, 60)

    # Panel a: frecuencias de una sola réplica y banda azul de un error estándar (Ec. 10).
    band = ax_f.axhspan(0, 0, color=AZUL, alpha=.16, linewidth=0)
    ax_f.axhline(1 / 6, color=AZUL, linewidth=1.6, zorder=3)
    bars = ax_f.bar(range(6), np.zeros(6), color=NARANJA, width=.7)
    ax_f.set(ylim=(0, .45), xlim=(-.6, 5.6), ylabel="Frecuencia observada", xlabel="Modo válido")
    ax_f.set_xticks(range(6), [LABELS[z] for z in valid], rotation=90, fontsize=8, family="monospace")
    soft_grid(ax_f)

    # Panel b: las réplicas se desplazan hacia la izquierda al aumentar el presupuesto.
    hist = ax_h.stairs(counts[0], edges, fill=True, color=NARANJA)
    prediction = ax_h.axvline(1, color=AZUL, linewidth=1.8)
    bound = ax_h.axvline(1, color=AZUL, linewidth=1.3, linestyle="--")
    ax_h.set(xscale="log", xlim=limits, ylim=(0, counts.max() * 1.12), xlabel="TVD medida", ylabel="Réplicas")
    ax_h.set_xticks([.002, .01, .05, .3], ["0.002", "0.01", "0.05", "0.3"])
    ax_h.minorticks_off()
    soft_grid(ax_h)

    # Panel c: la media y la dispersión entre réplicas avanzan sobre dos curvas fijas.
    ax_s.loglog(curve, mean_floor(curve), color=AZUL, label="Predicción (12a)")
    ax_s.loglog(curve, mean_bound(curve), color=AZUL, ls="--", lw=1.3, label="Cota (12)")
    points, = ax_s.plot([], [], "o", color=NARANJA, ms=4.5, mec="white", mew=.4, zorder=3)
    current, = ax_s.plot([], [], "o", color=NARANJA, mec=TINTA, ms=9, zorder=4)
    errors = ax_s.vlines(sizes, means - spread, means + spread, color=NARANJA, lw=.8)
    segments = errors.get_segments()
    ax_s.set(xlim=(curve[0], curve[-1]), ylim=(.003, .5), xlabel="Muestras S", ylabel="TVD media")
    ax_s.set_xticks([16, 64, 256, 1024, 4096], ["16", "64", "256", "1024", "4096"], fontsize=8.5)
    ax_s.set_yticks([.005, .01, .03, .1, .3], ["0.005", "0.01", "0.03", "0.1", "0.3"])
    ax_s.minorticks_off()
    soft_grid(ax_s, axis="both")
    ax_s.legend(fontsize=8, loc="upper right")
    panel(ax_s, "c", "Ley de escala\n1/√S")

    def update(size):
        """Actualizar solo los elementos que dependen del número de muestras."""
        k = sizes.index(size)
        error = np.sqrt((1 / 6) * (5 / 6) / size)
        band.set_y(1 / 6 - error)
        band.set_height(2 * error)
        for bar, value in zip(bars, examples[size][valid]):
            bar.set_height(value)
        panel(ax_f, "a", f"Una réplica\nde S = {size}")

        # El histograma resume el presupuesto actual. El último panel acumula los anteriores.
        hist.set_data(values=counts[k])
        prediction.set_xdata([mean_floor(size)] * 2)
        bound.set_xdata([mean_bound(size)] * 2)
        panel(ax_h, "b", f"TVD de {len(distances[size])} réplicas\nmedia = {means[k]:.3f}")
        errors.set_segments(segments[:k + 1])
        points.set_data(sizes[:k + 1], means[:k + 1])
        current.set_data([size], [means[k]])

    return fig, update, sizes


def frequency_panels(mode_rows, rows, floors, shots_options):
    """Figura 12: frecuencias por modo con dos presupuestos y TVD exacta frente a la medida.

    mode_rows y rows son las tablas frecuencias_por_modo y evaluacion_muestras; floors es un
    diccionario muestras -> (media, desviación estándar muestral) de la TVD al muestrear el propio objetivo.
    """
    styles = {"QCBM": dict(color=NARANJA, marker="o"), "Objetivo": dict(color=AZUL, marker="D"),
              "Bernoulli": dict(color=PIZARRA, marker="s"), "Uniforme": dict(color=tint(PIZARRA, .45), marker="v"),
              "Colapsado": dict(color=TINTA, marker="^")}
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.9), layout="constrained", width_ratios=[1, 1, 1.25])
    x = np.arange(6)
    # Paneles a y b: frecuencia de cada modo válido. La banda azul es 1/6 ± 2 errores estándar (Ec. 10).
    for ax, letter, shots in zip(axes, "ab", shots_options):
        group = [row for row in mode_rows if row["shots"] == shots and row["valido"]]
        error = np.sqrt((1 / 6) * (5 / 6) / shots)
        ax.axhspan(1 / 6 - 2 * error, 1 / 6 + 2 * error, color=AZUL, alpha=.15, linewidth=0)
        ax.axhline(1 / 6, color=AZUL, linewidth=1.4, linestyle="--")
        for name in ("QCBM", "Objetivo", "Bernoulli", "Colapsado"):
            values = np.array([row["frecuencia"] for row in group if row["modelo"] == name])
            ax.plot(x, np.minimum(values, .33), linestyle="-", linewidth=1.1, markersize=6.5,
                    label=reference_label(name), markeredgecolor="white", markeredgewidth=.6, **styles[name])
            for k in np.flatnonzero(values > .33):
                # El generador colapsado se sale de la escala en 0000: lo indicamos con su valor.
                ax.annotate(f"↑ {values[k]:.2f}", (k + .12, .318), fontsize=9, color=TINTA, fontweight="bold")
        ax.set(ylim=(0, .345), ylabel="Frecuencia", xlim=(-.4, 5.4))
        ax.set_xticks(x, [row["bitstring"] for row in group if row["modelo"] == "QCBM"], fontsize=8.5,
                      family="monospace")
        soft_grid(ax)
        panel(ax, letter, f"{shots} muestras: banda de ±{2 * error:.3f}")
    axes[0].legend(fontsize=8, loc="upper right", bbox_to_anchor=(1, .86), ncols=2,
                   columnspacing=.7, handlelength=1.2, frameon=True, framealpha=1, edgecolor="none")
    # Panel c: TVD exacta (rombo azul) y TVD medida con cada presupuesto, en eje logarítmico.
    ax = axes[2]
    order = ["QCBM", "Objetivo", "Bernoulli", "Uniforme", "Colapsado"]
    tones = dict(zip(shots_options, (tint(NARANJA, .5), NARANJA)))
    for shots in shots_options:
        mean, sd = floors[shots]
        ax.axvspan(mean - sd, mean + sd, color=tones[shots], alpha=.3, linewidth=0)
    for k, name in enumerate(order):
        y = len(order) - 1 - k
        exact = next(row["tvd_exacta_modelo"] for row in rows if row["modelo"] == name)
        if exact > 0:
            ax.plot([exact], [y], "D", color=AZUL, markersize=8, zorder=3)
        else:
            # El cero no cabe en un eje logarítmico: una flecha lo señala fuera del borde izquierdo.
            ax.annotate("exacta = 0", (.0022, y), xytext=(.0042, y), fontsize=8.5, color=AZUL, va="center",
                        arrowprops=dict(arrowstyle="-|>", color=AZUL, lw=1.1))
        for shots in shots_options:
            measured = next(row["tvd"] for row in rows if row["modelo"] == name and row["shots"] == shots)
            ax.plot([measured], [y + (.16 if shots == shots_options[0] else -.16)], "o", color=tones[shots],
                    markeredgecolor=TINTA, markeredgewidth=.6, markersize=7.5, zorder=4)
    ax.set(xscale="log", xlim=(.002, 1.3), ylim=(-.6, len(order) - .4), xlabel="TVD frente al objetivo")
    ax.set_yticks(range(len(order)), [reference_label(name).replace(" (", "\n(") for name in order[::-1]])
    ax.set_xticks([.003, .01, .03, .1, .3, 1], ["0.003", "0.01", "0.03", "0.1", "0.3", "1"])
    ax.minorticks_off()
    soft_grid(ax, axis="x")
    handles = [Line2D([], [], marker="D", color=AZUL, linestyle="", markersize=8, label="TVD exacta")]
    handles += [Line2D([], [], marker="o", color=tones[shots], markeredgecolor=TINTA, linestyle="", markersize=7.5,
                       label=f"Medida con {shots}") for shots in shots_options]
    handles += [Patch(color=tones[shots_options[-1]], alpha=.3, label="Control ± desviación estándar")]
    ax.legend(handles=handles, fontsize=8.2, loc="lower left")
    panel(ax, "c", "TVD exacta y medida\nen los cinco generadores")
    return fig


# ----------------------------------------------------------------------------- Sección 4
def mode_counts(path, target, threshold=.025):
    """Número de modos válidos cuya masa supera el umbral en cada paso de una trayectoria."""
    valid = np.asarray(target) > 0
    return (np.asarray(path)[:, valid] > threshold).sum(axis=1)


def relay_rows(path, target):
    """Filas del mapa de relevo: los seis modos válidos y, al final, la masa total fuera del soporte."""
    valid = np.asarray(target) > 0
    path = np.asarray(path)
    return np.vstack([path[:, valid].T, 1 - path[:, valid].sum(axis=1)])


def collapse_film(qgan_path, born_path, target, threshold=.025, stride=2):
    """Figura 13 (animación): la QGAN original gana masa válida mientras pierde modos.

    qgan_path y born_path son matrices pasos × 16 con las distribuciones exactas de cada generador;
    threshold es la masa mínima para contar un modo y stride el número de pasos entre fotogramas.
    """
    qgan_path, born_path, target = np.asarray(qgan_path), np.asarray(born_path), np.asarray(target)
    valid = target > 0
    steps = np.arange(len(qgan_path))
    relay = relay_rows(qgan_path, target)
    mass, modes = qgan_path[:, valid].sum(axis=1), mode_counts(qgan_path, target, threshold)
    born_mass, born_modes = born_path[:, valid].sum(axis=1), mode_counts(born_path, target, threshold)
    born_steps = np.arange(len(born_path))
    fig = plt.figure(figsize=(9, 5), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.62, 1], height_ratios=[1.25, 1])
    ax_bars, ax_mass = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    ax_relay, ax_modes = fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])

    # Panel a: distribución de la QGAN original (morado), objetivo (marcas azules) y umbral de cobertura.
    bars, _ = probability_bars(ax_bars, qgan_path[0], target, color=MORADO)
    ax_bars.axhline(threshold, color=PIZARRA, linewidth=1, linestyle=":")
    ax_bars.set(ylim=(0, 1.1 * qgan_path.max()), xlim=(-.7, 15.7), ylabel="Probabilidad")
    support_ticks(ax_bars, valid, size=8)
    soft_grid(ax_bars)
    title = ax_bars.set_title("", loc="left")

    # Panel c: mapa de relevo. Cada fila es un modo válido; la última suma la masa fuera del soporte.
    shown = np.full_like(relay, np.nan)
    image = ax_relay.imshow(shown, aspect="auto", cmap=CMAP_MORADO, vmin=0, vmax=.8, interpolation="nearest",
                            extent=(-.5, len(steps) - .5, 6.5, -.5))
    ax_relay.axhline(5.5, color=TINTA, linewidth=.9)
    cursor = ax_relay.axvline(0, color=TINTA, linewidth=1.1)
    ax_relay.set_yticks(range(7), [LABELS[z] for z in np.flatnonzero(valid)] + ["inválidos"], fontsize=8)
    ax_relay.set(xlabel="Paso", xlim=(-.5, len(steps) - .5))
    panel(ax_relay, "c", "Relevo: qué patrón concentra la masa")

    # Paneles b y d: masa válida y número de modos de la QGAN original (morado) frente a la QCBM (naranja).
    ax_mass.plot(born_steps, born_mass, color=NARANJA, linewidth=1.6, label="QCBM")
    ax_mass.plot(steps, mass, color=tint(MORADO, .7), linewidth=1.5)
    mass_line, = ax_mass.plot([], [], color=MORADO, label="QGAN original")
    mass_dot, = ax_mass.plot([], [], "o", color=MORADO, markeredgecolor="white", markersize=8)
    ax_mass.set(xlim=(-3, len(steps) + 2), ylim=(0, 1.06), ylabel="Masa válida", xlabel="Paso")
    soft_grid(ax_mass)
    ax_mass.legend(fontsize=8.5, loc="lower right")
    mass_title = ax_mass.set_title("", loc="left")
    ax_modes.step(born_steps, born_modes, where="post", color=NARANJA, linewidth=1.6)
    ax_modes.step(steps, modes, where="post", color=tint(MORADO, .7), linewidth=1.5)
    modes_line, = ax_modes.step([], [], where="post", color=MORADO)
    modes_dot, = ax_modes.plot([], [], "o", color=MORADO, markeredgecolor="white", markersize=8)
    ax_modes.set(xlim=(-3, len(steps) + 2), ylim=(-.3, 6.6), ylabel="Modos sobre el umbral", xlabel="Paso",
                 yticks=range(0, 7, 2))
    soft_grid(ax_modes)
    panel(ax_modes, "d", "Diversidad")

    def update(step):
        """Avanzar barras, mapa de relevo y curvas hasta el paso indicado."""
        for bar, height in zip(bars, qgan_path[step]):
            bar.set_height(height)
        title.set_text(f"a · QGAN original · paso {step:3d} · {modes[step]}/6 modos")
        mass_title.set_text(f"b · Masa válida = {mass[step]:.3f}")
        shown[:, :step + 1] = relay[:, :step + 1]
        image.set_data(shown)
        cursor.set_xdata([step, step])
        mass_line.set_data(steps[:step + 1], mass[:step + 1])
        mass_dot.set_data([step], [mass[step]])
        modes_line.set_data(steps[:step + 1], modes[:step + 1])
        modes_dot.set_data([step], [modes[step]])

    frames = list(range(0, len(steps) - 1, stride)) + [len(steps) - 1]
    return fig, update, frames


def trajectory_panels(qgan_path, born_history, adversarial, target, marks=(40, 80), threshold=.025):
    """Figura 14: las dos trayectorias guardadas y los instantes en que la QGAN original pierde diversidad.

    qgan_path es la matriz pasos × 16 de la QGAN original, born_history y adversarial las filas de métricas de
    QCBM y QGAN original, y marks los pasos que se señalan con una línea vertical.
    """
    target = np.asarray(target)
    valid = target > 0
    relay = relay_rows(qgan_path, target)
    fig = plt.figure(figsize=(11, 6.3), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1.05, 1])
    ax_relay = fig.add_subplot(grid[0, :])
    # Panel a: mapa de relevo completo, con el número de modos sobre el umbral en los pasos marcados.
    image = ax_relay.imshow(relay, aspect="auto", cmap=CMAP_MORADO, vmin=0, vmax=.8, interpolation="nearest")
    ax_relay.axhline(5.5, color=TINTA, linewidth=.9)
    ax_relay.set_yticks(range(7), [LABELS[z] for z in np.flatnonzero(valid)] + ["inválidos"], fontsize=8.5)
    ax_relay.set(xlabel="Actualizaciones del generador")
    fig.colorbar(image, ax=ax_relay, pad=.01, label="Masa")
    counts = mode_counts(qgan_path, target, threshold)
    for step in (0, *marks, len(qgan_path) - 1):
        ax_relay.axvline(step, color=TINTA, linewidth=1, linestyle="--")
        ax_relay.text(step + (1 if step < len(qgan_path) - 1 else -1), -.72, f"paso {step}: {counts[step]}/6 modos",
                      fontsize=9, color=TINTA, fontweight="bold",
                      ha="left" if step < len(qgan_path) - 1 else "right", va="bottom")
    ax_relay.set_title("a · QGAN original · El patrón dominante cambia durante el entrenamiento",
                       loc="left", pad=20)
    # Paneles b, c y d: TVD, masa válida y modos sobre el umbral de ambos generadores.
    specs = [("tvd", "b", "TVD de la QCBM y\nde la QGAN original", "TVD"),
             ("fraccion_valida", "c", "La masa válida sube", "Masa válida"),
             ("cobertura", "d", "La diversidad cae", "Modos sobre el umbral")]
    for column, (key, letter, title, ylabel) in enumerate(specs):
        ax = fig.add_subplot(grid[1, column])
        scale = 6 if key == "cobertura" else 1
        for name, history, color in (("QCBM", born_history, NARANJA), ("QGAN original", adversarial, MORADO)):
            x = [row["paso"] for row in history]
            y = [row[key] * scale for row in history]
            if key == "cobertura":
                ax.step(x, y, where="post", color=color, label=name)
            else:
                ax.plot(x, y, color=color, label=name)
        for step in marks:
            ax.axvline(step, color=TINTA, linewidth=1, linestyle="--")
            value = adversarial[step][key] * scale
            ax.plot([step], [value], "o", color=MORADO, markeredgecolor="white", markersize=8, zorder=3)
            ax.annotate(f"{value:.0f}" if key == "cobertura" else f"{value:.2f}", (step, value),
                        xytext=(-29, 14) if key == "fraccion_valida" and step == 80 else (6, 16 if key == "tvd" else 8),
                        textcoords="offset points", fontsize=9, color=MORADO, fontweight="bold")
        ax.set(xlabel="Actualizaciones del generador", ylabel=ylabel,
               ylim=(-.25, 6.6) if key == "cobertura" else (-.03, 1.05))
        soft_grid(ax)
        if key == "tvd":
            ax.legend(fontsize=8.5, loc="center right", bbox_to_anchor=(1, .3),
                      frameon=True, framealpha=1, edgecolor="none")
        panel(ax, letter, title)
    return fig


def seed_panels(saved, target, threshold=.025):
    """Figura 15: el mismo contraste repetido con cinco semillas.

    saved es el contenido de src/data/lab_08/frames.json: semilla -> modelo -> pasos × 16.
    """
    target = np.asarray(target)
    seeds = list(saved)
    tvd = {name: np.array([[np.abs(np.asarray(p) - target).sum() / 2 for p in saved[seed][name]] for seed in seeds])
           for name in ("QCBM", "QGAN")}
    counts = np.array([mode_counts(saved[seed]["QGAN"], target, threshold) for seed in seeds])
    steps = np.arange(tvd["QCBM"].shape[1])
    fig, (ax_t, ax_m, ax_f) = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained", width_ratios=[1.25, 1.25, .8])
    # El archivo de referencia guarda la QGAN original bajo la clave "QGAN".
    series = (("QCBM", "QCBM", NARANJA), ("QGAN", "QGAN original", MORADO))
    # Media ± una desviación estándar muestral entre semillas, con límite inferior en cero.
    for name, label, color in series:
        mean, sd = tvd[name].mean(axis=0), tvd[name].std(axis=0, ddof=1)
        ax_t.plot(steps, tvd[name].T, color=color, linewidth=.7, alpha=.45)
        ax_t.fill_between(steps, np.maximum(0, mean - sd), mean + sd, color=color, alpha=.16, linewidth=0)
        ax_t.plot(steps, mean, color=color, label=f"{label} (media de {len(seeds)})")
    ax_t.axhline(.625, color=PIZARRA, ls="--", lw=1.2, label="Uniforme (0.625)")
    ax_t.set(xlabel="Actualizaciones del generador", ylabel="TVD exacta", ylim=(-.03, 1.0))
    soft_grid(ax_t)
    ax_t.legend(fontsize=8.5, loc="center right", bbox_to_anchor=(1, .36))
    panel(ax_t, "a", "Cinco semillas, dos\ntrayectorias distintas")
    # Panel b: modos sobre el umbral de la QGAN original, una fila por semilla (más oscuro = más modos).
    palette = ListedColormap([tint(MORADO, 1 - k / 6) for k in range(7)])
    image = ax_m.imshow(counts, aspect="auto", cmap=palette, norm=BoundaryNorm(np.arange(-.5, 7), 7),
                        interpolation="nearest")
    ax_m.set_yticks(range(len(seeds)), [f"semilla {seed}" for seed in seeds], fontsize=8.5)
    ax_m.set(xlabel="Actualizaciones del generador")
    fig.colorbar(image, ax=ax_m, ticks=range(7), pad=.02, label="Modos sobre el umbral")
    panel(ax_m, "b", "La QGAN original pierde\nmodos en las cinco semillas")
    # Panel c: TVD final de cada semilla (puntos) y su media (raya).
    for k, (name, _, color) in enumerate(series):
        final = tvd[name][:, -1]
        ax_f.plot(np.full(len(final), k) + np.linspace(-.12, .12, len(final)), final, "o", color=color,
                  markeredgecolor="white", markersize=8)
        ax_f.hlines(final.mean(), k - .3, k + .3, color=color, linewidth=2.4)
        ax_f.text(k, final.max() + .06, f"{final.mean():.4f}", ha="center", fontsize=9.5, color=color,
                  fontweight="bold")
    ax_f.axhline(.625, color=PIZARRA, linewidth=1.2, linestyle="--")
    ax_f.set(xlim=(-.6, 1.6), ylim=(-.03, 1.0), ylabel=f"TVD en el paso {steps[-1]}")
    ax_f.set_xticks([0, 1], [label for _, label, _ in series], fontsize=8.5)
    soft_grid(ax_f)
    panel(ax_f, "c", "TVD final\npor semilla")
    return fig


def adversary_comparison(born_history, gan_history):
    """Figura 18: TVD, masa válida y cobertura de ambos generadores, y qué dice su pérdida.

    born_history y gan_history son las filas de train_generator para la QCBM y para la QGAN original.
    """
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.6), layout="constrained")
    series = (("QCBM", born_history, NARANJA), ("QGAN original", gan_history, MORADO))
    # Paneles a, b y c: las tres métricas del laboratorio a lo largo del ajuste.
    specs = (("tvd", "a", "TVD", "TVD"), ("fraccion_valida", "b", "Masa válida", "Masa válida"),
             ("cobertura", "c", "Cobertura", "Cobertura sobre umbral"))
    for ax, (key, letter, title, ylabel) in zip(axes, specs):
        for name, history, color in series:
            draw = ax.step if key == "cobertura" else ax.plot
            draw([row["paso"] for row in history], [row[key] for row in history], color=color, label=name,
                 **({"where": "post"} if key == "cobertura" else {}))
        ax.set(xlabel="Actualizaciones del generador", ylabel=ylabel, ylim=(-.03, 1.05))
        soft_grid(ax)
        panel(ax, letter, title)
    axes[0].legend(fontsize=8.5, loc="center right", bbox_to_anchor=(1, .3))
    # Panel d: pérdida del generador frente a TVD. La banda azul es la relación exacta de la Ec. (7a).
    ax = axes[3]
    losses = np.geomspace(2e-6, 2, 80)
    ax.fill_between(losses, np.sqrt(losses) / 2, np.minimum(2 * np.sqrt(losses), 1), color=AZUL, alpha=.15,
                    linewidth=0, label="½√L ≤ TVD ≤ 2√L")
    for name, history, color in series:
        ax.loglog([row["loss_g"] for row in history], [row["tvd"] for row in history], "o", color=color,
                  markersize=3.6, alpha=.8, label=name)
    ax.set(xlabel="Pérdida del generador", ylabel="TVD", xlim=(2e-6, 3), ylim=(.002, 1.4))
    soft_grid(ax, axis="both")
    ax.legend(fontsize=8, loc="upper left")
    panel(ax, "d", "La cota de la Ec. (7a)\nse aplica a la QCBM")
    return fig


def optimal_discriminator_loss(path, target):
    """Pérdida del discriminador óptimo para cada distribución generada: log 4 − 2·JS(q, p)."""
    return np.array([np.log(4) - 2 * jensen_shannon(target, p) for p in path])


def discriminator_panels(scores, path, target, losses, steps=(0, 40, 80, 120)):
    """Figura 19: el discriminador entrenado frente al óptimo de la Ec. (15).

    scores[paso] son las 16 salidas D(z) de la red tras su actualización, path la matriz pasos × 16
    del generador, losses la pérdida del discriminador en cada paso y steps las etapas que se muestran.
    """
    target = np.asarray(target)
    valid = target > 0
    path = np.asarray(path)
    fig = plt.figure(figsize=(11, 6.2), layout="constrained")
    fig.suptitle("QGAN original · Discriminador entrenado y óptimo teórico")
    grid = fig.add_gridspec(2, len(steps), height_ratios=[1, .9])
    x = np.arange(16)
    # Fila superior: D de la red (barras moradas) y D* exacto (rombos azules) para cada patrón.
    for column, step in enumerate(steps):
        ax = fig.add_subplot(grid[0, column])
        optimum = target / (target + path[step])
        ax.bar(x, scores[step], color=[MORADO if ok else tint(MORADO, .62) for ok in valid], width=.74)
        ax.plot(x, optimum, "D", color=AZUL, markersize=5.5, markeredgecolor="white", markeredgewidth=.5, zorder=3)
        ax.axhline(.5, color=PIZARRA, linewidth=1, linestyle="--")
        ax.set(ylim=(0, 1.08), xlim=(-.7, 15.7))
        support_ticks(ax, valid, size=7)
        soft_grid(ax)
        if column == 0:
            ax.set_ylabel("Probabilidad de «real»")
            ax.legend(handles=[Patch(color=MORADO, label="Red D (patrón válido)"),
                               Patch(color=tint(MORADO, .62), label="Red D (patrón inválido)"),
                               Line2D([], [], marker="D", color=AZUL, linestyle="", label="Óptimo D* (15)")],
                      fontsize=7.6, loc="upper center", ncols=1)
        else:
            ax.set_yticklabels([])
        ax.set_title(f"{'abcd'[column]} · Paso {step}", loc="left")
    # Fila inferior: pérdida de la red frente a la del discriminador óptimo; la distancia es lo que falta por aprender.
    ax = fig.add_subplot(grid[1, :])
    count = np.arange(len(losses))
    best = optimal_discriminator_loss(path, target)
    ax.fill_between(count, best, losses, color=MORADO, alpha=.13, linewidth=0)
    ax.plot(count, losses, color=MORADO, label="Pérdida de la red, Ec. (13)")
    ax.plot(count, best, color=AZUL, label="Pérdida del discriminador óptimo, Ec. (16a)")
    ax.axhline(np.log(4), color=PIZARRA, ls="--", lw=1.2, label="D = ½ (log 4)")
    ax.set(xlabel="Actualizaciones del generador", ylabel="Pérdida del discriminador", ylim=(0, 1.75),
           xlim=(0, len(losses) - 1))
    soft_grid(ax)
    ax.legend(fontsize=9, loc="lower left", ncols=3)
    panel(ax, "e", "La pérdida de la red supera el mínimo teórico durante todo el entrenamiento")
    return fig


def ideal_adversary_panels(histories):
    """Figura 20: el mismo generador guiado por la red y por el discriminador óptimo.

    histories es un diccionario rótulo -> (filas con paso, tvd, loss_g y cobertura, color, estilo de línea).
    """
    fig, (ax_t, ax_m, ax_l) = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    for name, (rows, color, style) in histories.items():
        x = [row["paso"] for row in rows]
        ax_t.semilogy(x, [row["tvd"] for row in rows], color=color, linestyle=style, label=name)
        ax_m.step(x, [6 * row["cobertura"] for row in rows], where="post", color=color, linestyle=style, label=name)
        if "QCBM" not in name:
            ax_l.plot(x, [row["loss_g"] for row in rows], color=color, linestyle=style, label=name)
    # Panel a: TVD en escala logarítmica. Panel b: modos sobre el umbral. Panel c: pérdida del generador.
    ax_t.set(xlabel="Actualizaciones del generador", ylabel="TVD exacta", ylim=(.002, 1.3))
    soft_grid(ax_t)
    ax_m.legend(*ax_t.get_legend_handles_labels(), fontsize=8.3, loc="upper center",
                bbox_to_anchor=(.5, -.24), ncols=4)
    panel(ax_t, "a", "Con D* el mismo generador\nsí se acerca al objetivo")
    ax_m.set(xlabel="Actualizaciones del generador", ylabel="Modos sobre el umbral", ylim=(-.3, 6.6))
    soft_grid(ax_m)
    panel(ax_m, "b", "Con suelo 0.01 recupera\nel sexto modo")
    ax_l.axhline(np.log(2), color=PIZARRA, ls="--", lw=1.1, label="Equilibrio (log 2)")
    ax_l.set(xlabel="Actualizaciones del generador", ylabel="Pérdida del generador, Ec. (14)", ylim=(.4, 5.2))
    soft_grid(ax_l)
    ax_l.legend(handles=[ax_l.lines[-1]], fontsize=8.3, loc="upper right")
    panel(ax_l, "c", "Con suelo 0.01 la pérdida\nse acerca a log 2")
    return fig
