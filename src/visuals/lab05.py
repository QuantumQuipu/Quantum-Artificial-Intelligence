"""Figuras y animaciones del Laboratorio 05 · Quantum Classifier Studio.

Cada función recibe resultados ya calculados en el notebook y solo se ocupa de dibujarlos.
El color sigue el código del laboratorio: azul para expectativas, valores exactos y la clase 0;
naranja para etiquetas, predicciones, estimaciones con shots y la clase 1; verde para gradientes;
morado para parámetros entrenables y para la familia de circuitos que los contiene.

Las funciones terminadas en ``_figure`` devuelven una figura estática. Las terminadas en
``_animation`` devuelven ``(fig, update, frames)``, listos para ``show_animation``.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, FancyBboxPatch

from . import (AZUL, CMAP_AZUL, CMAP_CLASES, CMAP_MORADO, CMAP_SIGNO, CMAP_VERDE, MARFIL, MORADO, NARANJA, PIZARRA,
               REJILLA, TINTA, VERDE, panel, soft_grid, tint)

CLASS_COLORS, CLASS_MARKERS = (AZUL, NARANJA), ("o", "^")
# Bandas de probabilidad de la clase 1: estrechas cerca de 1/2, donde se decide la clase.
PROB_LEVELS = np.array([0, .1, .25, .4, .5, .6, .75, .9, 1])
PLANE_LABELS = ("Característica 1 · x₁", "Característica 2 · x₂")
READ_LABELS = ("Expectativa m₀ = ⟨Z₀⟩", "Expectativa m₁ = ⟨Z₁⟩")


def sigmoid(u):
    """Función logística σ(u) = 1 / (1 + e^(−u)), que convierte un logit en probabilidad."""
    return 1 / (1 + np.exp(-np.asarray(u, float)))


# --------------------------------------------------------------------------- piezas comunes
def scatter_classes(ax, points, labels, size=24, alpha=1.0, legend=False, zorder=3):
    """Dibujar puntos con el color y el marcador de su clase: círculo azul (0) y triángulo naranja (1)."""
    for cls in (0, 1):
        ax.scatter(*points[labels == cls].T, s=size, c=CLASS_COLORS[cls], marker=CLASS_MARKERS[cls],
                   edgecolors="white", linewidths=.5, alpha=alpha, zorder=zorder,
                   label=f"Clase {cls}" if legend else None)


def ring(ax, point, text=None, offset=(9, 8), color=TINTA, size=9, radius=150, zorder=6):
    """Rodear un punto con un anillo y, si se pide, escribir su identificador al lado.

    offset es el desplazamiento del rótulo en puntos; si es negativo en x, el texto se alinea a la derecha.
    """
    ax.scatter(*point, s=radius, facecolors="none", edgecolors=color, linewidths=1.7, zorder=zorder)
    if text:
        ax.annotate(text, point, xytext=offset, textcoords="offset points", fontsize=size, color=color,
                    fontweight="bold", zorder=zorder + 1, ha="right" if offset[0] < 0 else "left")


def signed(value, digits=3, plus=False):
    """Escribir un número con el signo menos tipográfico (−); plus=True muestra también el signo +."""
    return f"{value:{'+' if plus else ''}.{digits}f}".replace("-", "−")


def class_legend(ax, loc="lower left", **options):
    """Leyenda con el marcador de cada clase: círculo azul (0) y triángulo naranja (1)."""
    handles = [Line2D([], [], ls="", marker=CLASS_MARKERS[cls], color=CLASS_COLORS[cls], markeredgecolor="white",
                      markersize=6.5, label=f"Clase {cls}") for cls in (0, 1)]
    return ax.legend(handles=handles, loc=loc, handletextpad=.2, borderaxespad=.2, **options)


def decision_map(ax, gx, gy, score, points=None, labels=None, size=24, alpha=.42, boundary=True):
    """Mapa de decisión de un clasificador binario sobre la malla (gx, gy).

    score son los logits u de cada nodo. El fondo muestra σ(u) en bandas (azul: clase 0,
    naranja: clase 1), la curva oscura es la frontera u = 0 y encima van los puntos.
    Devuelve las bandas para poder añadir una barra de color.
    """
    score = np.asarray(score, float).reshape(gx.shape)
    bands = ax.contourf(gx, gy, sigmoid(score), levels=PROB_LEVELS, cmap=CMAP_CLASES, alpha=alpha)
    if boundary and score.min() < 0 < score.max():
        ax.contour(gx, gy, score, levels=[0], colors=[TINTA], linewidths=1.7)
    if points is not None:
        scatter_classes(ax, points, labels, size=size)
    ax.set(xlim=(gx.min(), gx.max()), ylim=(gy.min(), gy.max()), xlabel=PLANE_LABELS[0], ylabel=PLANE_LABELS[1])
    return bands


def probability_bar(fig, bands, axes, **options):
    """Barra de color común para los mapas de decisión de una figura."""
    style = dict(label="P̂(clase 1) = σ(u)", ticks=[0, .25, .5, .75, 1], shrink=.86, pad=.02) | options
    bar = fig.colorbar(bands, ax=axes, **style)
    bar.outline.set_visible(False)
    return bar


def reads_plane(ax, reads, labels, weights, bias, size=24, alpha=.42, points_alpha=1.0):
    """Plano de las dos expectativas (m₀, m₁) con la recta w·m + b = 0 de la cabeza clásica.

    reads son las expectativas de cada ejemplo (n, 2). Las bandas de probabilidad son franjas
    paralelas a la recta: en este plano el modelo es lineal. El recuadro marca el intervalo [−1, 1]
    que una expectativa de Z no puede abandonar.
    """
    side = np.linspace(-1.08, 1.08, 50)
    mx, my = np.meshgrid(side, side)
    logit = weights[0] * mx + weights[1] * my + bias
    bands = ax.contourf(mx, my, sigmoid(logit), levels=PROB_LEVELS, cmap=CMAP_CLASES, alpha=alpha)
    if logit.min() < 0 < logit.max():
        ax.contour(mx, my, logit, levels=[0], colors=[TINTA], linewidths=1.7)
    ax.plot([-1, 1, 1, -1, -1], [-1, -1, 1, 1, -1], color=PIZARRA, lw=.8, ls=":", zorder=2)
    scatter_classes(ax, reads, labels, size=size, alpha=points_alpha)
    ax.set(xlim=(-1.08, 1.08), ylim=(-1.08, 1.08), aspect="equal", xlabel=READ_LABELS[0], ylabel=READ_LABELS[1],
           xticks=[-1, -.5, 0, .5, 1], yticks=[-1, -.5, 0, .5, 1])
    return bands


# --------------------------------------------------------------------------- Sección 1
def partitions_figure(train, validation, test, sample=0, name="ID 33"):
    """Las tres particiones con el mismo encuadre y la procedencia de cada identificador.

    train, validation y test son las tuplas (características, etiquetas, ids) de ``moons_split``.
    El panel de test no dibuja sus puntos: quedan reservados hasta la evaluación final.
    La franja inferior colorea cada identificador según la partición a la que pertenece.
    """
    fig = plt.figure(figsize=(10.4, 4.7), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1, .09])
    axes = [fig.add_subplot(grid[0, k]) for k in range(3)]
    limits = [(column.min() - .35, column.max() + .35) for column in train[0].T]
    # Paneles a y b: los puntos que el modelo puede usar para ajustar pesos o elegir una época.
    for ax, letter, (points, labels, _), title, role in zip(
            axes, "ab", (train, validation), ("Entrenamiento · 120 ejemplos", "Validación · 40 ejemplos"),
            ("ajusta los pesos\ny el escalador", "elige la época\nque se conserva")):
        scatter_classes(ax, points, labels, legend=(letter == "a"))
        ax.text(.97, .97, role, transform=ax.transAxes, ha="right", va="top", fontsize=9, color=PIZARRA)
        panel(ax, letter, title)
    ring(axes[0], train[0][sample], name, offset=(9, -17))
    axes[0].legend(loc="lower left", handletextpad=.2, borderaxespad=.2)
    # Panel c: el test existe, pero su contenido no se mira hasta fijar todas las decisiones.
    axes[2].set_facecolor(MARFIL)
    counts = np.bincount(test[1])
    axes[2].text(.5, .5, f"{len(test[1])} ejemplos reservados\n{counts[0]} de clase 0 · {counts[1]} de clase 1\n\n"
                 "Se abren en la Sección 4,\ncon el modelo ya elegido.", transform=axes[2].transAxes,
                 ha="center", va="center", fontsize=10.5, color=PIZARRA, linespacing=1.5)
    panel(axes[2], "c", "Test · 40 ejemplos sellados")
    for ax in axes:
        ax.set(xlim=limits[0], ylim=limits[1], xlabel=PLANE_LABELS[0])
    axes[0].set_ylabel(PLANE_LABELS[1])
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    # Franja d: una celda por identificador; el tono indica su partición.
    strip = fig.add_subplot(grid[1, :])
    owner = np.empty(sum(len(part[2]) for part in (train, validation, test)), int)
    for code, part in enumerate((train, validation, test)):
        owner[part[2]] = code
    tones = ListedColormap([tint(TINTA, .2), tint(PIZARRA, .5), MARFIL])
    strip.imshow(owner[None, :], aspect="auto", cmap=tones, extent=(-.5, len(owner) - .5, 0, 1),
                 interpolation="nearest")
    strip.set(yticks=[], xlabel="Identificador del ejemplo (0–199) · oscuro: entrenamiento · gris: validación · marfil: test")
    strip.axvline(train[2][sample], color=NARANJA, lw=1.6)
    strip.set_title(f"d · Cada identificador pertenece a una sola partición · {name} en naranja", loc="left", fontsize=10.5)
    return fig


def _flow_box(ax, center, head, value, detail, color, width=.9, height=.74):
    """Caja del diagrama de flujo: etapa, valor real y fórmula que lo produce."""
    ax.add_patch(FancyBboxPatch((center - width / 2, .5 - height / 2), width, height,
                                boxstyle="round,pad=0.0,rounding_size=0.06", linewidth=1.5,
                                edgecolor=color, facecolor=tint(color, .93), zorder=2))
    ax.text(center, .5 + height * .30, head, ha="center", va="center", fontsize=7.4, color=color,
            fontweight="bold", zorder=3)
    ax.text(center, .5, value, ha="center", va="center", fontsize=8.7, color=TINTA, fontweight="bold", zorder=3)
    ax.text(center, .5 - height * .30, detail, ha="center", va="center", fontsize=7.8, color=PIZARRA, zorder=3)


def journey_figure(sample, label, reads, weights, bias, points, labels, reads_all, gx, gy, score, name="ID 33"):
    """Recorrido de un ejemplo por el modelo híbrido, con sus valores reales.

    sample son las dos coordenadas del ejemplo y label su etiqueta; reads, sus expectativas;
    weights y bias, la cabeza clásica. points, labels y reads_all son el conjunto de entrenamiento
    y sus expectativas; (gx, gy, score), la malla con los logits del mismo modelo.
    Arriba, la cadena entrada → ángulos → circuito → expectativas → logit → probabilidad → pérdida.
    Abajo, cuatro vistas del mismo ejemplo: plano de entrada, plano de expectativas, sigmoide y pérdida.
    """
    logit = float(np.dot(weights, reads) + bias)
    prob = float(sigmoid(logit))
    loss = -np.log(prob if label == 1 else 1 - prob)
    other = -np.log(1 - prob if label == 1 else prob)
    fig = plt.figure(figsize=(11, 4.75), layout="constrained")
    grid = fig.add_gridspec(2, 4, height_ratios=[1, 2.35])
    # --- Franja superior: siete etapas con el valor que toma el ejemplo en cada una.
    flow = fig.add_subplot(grid[0, :])
    flow.set(xlim=(0, 7), ylim=(-.14, 1.0))
    flow.axis("off")
    degrees = np.degrees(sample)
    stages = [
        ("ENTRADA", f"({signed(sample[0])}, {signed(sample[1])})", f"{name} · etiqueta y = {label}", PIZARRA),
        ("ÁNGULOS", f"{signed(degrees[0], 1)}° y {signed(degrees[1], 1)}°", "giros RY(x₁) y RY(x₂)", PIZARRA),
        ("CIRCUITO", "2 capas", "12 ángulos θ y 2 CNOT", MORADO),
        ("EXPECTATIVAS", f"({signed(reads[0])}, {signed(reads[1])})", "m₀ = ⟨Z₀⟩,  m₁ = ⟨Z₁⟩", AZUL),
        ("LOGIT", f"u = {signed(logit, 4)}", "w₀m₀ + w₁m₁ + b", MORADO),
        ("PROBABILIDAD", f"p̂ = {signed(prob, 4)}", "σ(u) = 1/(1 + e⁻ᵘ)", NARANJA),
        ("PÉRDIDA", f"ℓ = {signed(loss, 4)}", "−ln(1 − p̂)" if label == 0 else "−ln p̂", TINTA),
    ]
    for k, (head, value, detail, color) in enumerate(stages):
        _flow_box(flow, k + .5, head, value, detail, color)
        if k:
            flow.add_patch(FancyArrowPatch((k + .5 - .55, .5), (k + .5 - .45, .5), arrowstyle="-|>",
                                           mutation_scale=11, color=PIZARRA, lw=1.2, zorder=3))
    # La flecha de regreso es el gradiente: de la pérdida a los ángulos del circuito.
    flow.add_patch(FancyArrowPatch((6.5, .12), (2.5, .12), arrowstyle="-|>", mutation_scale=11, color=VERDE,
                                   lw=1.3, ls=(0, (4, 3)), connectionstyle="arc3,rad=-0.05", zorder=1))
    flow.text(4.5, -.09, "∂ℓ/∂θ · el gradiente regresa de la pérdida a los ángulos (Sección 2)", ha="center",
              va="center", fontsize=8.5, color=VERDE)
    axes = [fig.add_subplot(grid[1, k]) for k in range(4)]
    for ax in axes:
        ax.set_box_aspect(1)
    # --- Panel a: dónde está el ejemplo entre los datos de entrenamiento.
    decision_map(axes[0], gx, gy, score, points, labels, size=12)
    ring(axes[0], sample, name, offset=(6, -13), size=8)
    panel(axes[0], "a", "Dos coordenadas")
    # --- Panel b: el circuito lo traslada al plano de las expectativas, donde u = 0 es una recta.
    reads_plane(axes[1], reads_all, labels, weights, bias, size=12)
    ring(axes[1], reads, name, offset=(-9, 9))
    panel(axes[1], "b", "Dos expectativas")
    # --- Panel c: la sigmoide transforma el logit en la probabilidad de la clase 1.
    span = np.linspace(-4.5, 4.5, 200)
    axes[2].axvspan(-4.5, 0, color=tint(AZUL, .9), lw=0)
    axes[2].axvspan(0, 4.5, color=tint(NARANJA, .9), lw=0)
    axes[2].plot(span, sigmoid(span), color=NARANJA)
    axes[2].plot([logit, logit, -4.5], [0, prob, prob], color=PIZARRA, lw=1, ls=":")
    axes[2].scatter([logit], [prob], s=42, color=TINTA, zorder=5)
    axes[2].axhline(.5, color=PIZARRA, lw=.8, ls="--")
    axes[2].text(-4.2, .95, "u < 0\nclase 0", fontsize=8.5, color=AZUL, va="top")
    axes[2].text(4.2, .05, "u ≥ 0\nclase 1", fontsize=8.5, color=NARANJA, ha="right", va="bottom")
    axes[2].annotate(f"{name}\np̂ = {signed(prob)}", (logit, prob), xytext=(.9, .26), fontsize=8.5, color=TINTA,
                     arrowprops=dict(arrowstyle="-", color=TINTA, lw=.8))
    axes[2].set(xlim=(-4.5, 4.5), ylim=(0, 1), xlabel="Logit u", ylabel="p̂(clase 1) = σ(u)")
    panel(axes[2], "c", "Una probabilidad")
    # --- Panel d: la entropía cruzada de ese p̂ según cuál sea la etiqueta verdadera.
    p = np.linspace(.005, .995, 300)
    axes[3].plot(p, -np.log(1 - p), color=AZUL, label="y = 0:  −ln(1 − p̂)")
    axes[3].plot(p, -np.log(p), color=NARANJA, label="y = 1:  −ln p̂")
    axes[3].plot([prob, prob], [0, max(loss, other)], color=PIZARRA, lw=1, ls=":")
    axes[3].scatter([prob], [loss], s=42, color=TINTA, zorder=6, label=f"{name}: ℓ = {signed(loss)}")
    axes[3].scatter([prob], [other], s=42, facecolors="white", edgecolors=PIZARRA, linewidths=1.4, zorder=5,
                    label=f"Si y = {1 - label}: ℓ = {signed(other)}")
    axes[3].set(xlim=(0, 1), ylim=(0, 3.4), xlabel="p̂(clase 1)", ylabel="Pérdida ℓ")
    axes[3].legend(loc="upper center", fontsize=7.6, handlelength=1, borderaxespad=.2)
    panel(axes[3], "d", "Una pérdida")
    return fig


# --------------------------------------------------------------------------- Sección 2
def _reset_frame(ax):
    """Retirar solo los datos del fotograma anterior, conservando ejes y marcas."""
    # Las bandas de probabilidad y las nubes de ejemplos son colecciones.
    # Reutilizar los ejes evita recalcular el formato de todas las escalas en cada paso.
    for artist in [*ax.collections, *ax.lines, *ax.texts]:
        artist.remove()


def shift_animation(thetas, span, curve, center, minus, plus, finite, step):
    """Regla de desplazamiento sobre f(θ) = cos θ mientras el parámetro recorre ``thetas``.

    Panel a: la expectativa, las dos evaluaciones desplazadas ±π/2 (azul) y la recta tangente
    (verde), cuya pendiente es la semidiferencia de la Ec. (3). Panel b: la derivada obtenida con
    la Ec. (3) frente a la diferencia finita central de paso ``step`` (Ec. 4) y a −sen θ.
    """
    thetas = np.asarray(thetas, float)
    fig, (ax_f, ax_d) = plt.subplots(1, 2, figsize=(9, 4.1), layout="constrained")
    shifted = (plus - minus) / 2
    ticks = np.arange(np.ceil(span[0] / np.pi), np.floor(span[-1] / np.pi) + 1)
    names = {0: "0", 1: "π"}

    def update(k):
        """Redibujar los dos paneles para el ángulo del fotograma k."""
        theta = thetas[k]
        left, right = theta - np.pi / 2, theta + np.pi / 2
        # Panel a: curva exacta, tres verticales como en la ilustración y la tangente en θ.
        _reset_frame(ax_f)
        ax_f.axhline(0, color=REJILLA, lw=.8)
        ax_f.plot(span, curve, color=AZUL, zorder=2)
        for x in (left, theta, right):
            ax_f.plot([x, x], [-1.5, 1.32], color=PIZARRA, lw=.8, ls=":", zorder=1)
        reach = np.array([-1.05, 1.05])
        ax_f.plot(theta + reach, center[k] + shifted[k] * reach, color=VERDE, lw=2.6, zorder=3)
        # La flecha vertical mide f(θ + π/2) − f(θ − π/2): su mitad es la pendiente de la tangente.
        ax_f.plot([left, right], [minus[k]] * 2, color=PIZARRA, lw=.9, ls="--", zorder=2)
        ax_f.annotate("", (right, plus[k]), (right, minus[k]), zorder=4,
                      arrowprops=dict(arrowstyle="-|>", color=VERDE, lw=1.6, shrinkA=0, shrinkB=4))
        ax_f.scatter([left, right], [minus[k], plus[k]], s=62, color=AZUL, edgecolors="white",
                     linewidths=1, zorder=5)
        ax_f.scatter([theta], [center[k]], s=62, color=MORADO, edgecolors="white", linewidths=1, zorder=6)
        # Lectura numérica del fotograma: las dos alturas azules y su semidiferencia.
        ax_f.text(.03, .97, f"f(θ + π/2) = {signed(plus[k], plus=True)}\n"
                  f"f(θ − π/2) = {signed(minus[k], plus=True)}\n"
                  f"semidiferencia = {signed(shifted[k], plus=True)}", transform=ax_f.transAxes, fontsize=8.6,
                  color=TINTA, va="top", family="monospace")
        ax_f.set(xlim=(span[0], span[-1]), ylim=(-1.5, 2.3), xlabel="Ángulo θ (rad)", ylabel="f(θ) = ⟨Z⟩ = cos θ",
                 yticks=[-1, -.5, 0, .5, 1],
                 xticks=ticks * np.pi, xticklabels=[names.get(int(t), f"{int(t)}π") for t in ticks])
        panel(ax_f, "a", f"θ = {theta:4.2f} rad · pendiente {signed(shifted[k], plus=True)}")
        # Panel b: la derivada completa en azul y, encima, lo que cada regla ha estimado hasta ahora.
        _reset_frame(ax_d)
        ax_d.axhline(0, color=REJILLA, lw=.8)
        ax_d.plot(thetas, -np.sin(thetas), color=AZUL, lw=1.6, label="−sen θ (analítica)")
        ax_d.plot(thetas[:k + 1], finite[:k + 1], color=NARANJA, lw=1.4, marker="s", ms=3.6,
                  label=f"diferencia finita, h = {step:g}")
        ax_d.plot(thetas[:k + 1], shifted[:k + 1], color=VERDE, lw=0, marker="o", ms=4.6,
                  label="desplazamiento ±π/2")
        ax_d.axvline(theta, color=MORADO, lw=1, ls=":")
        ax_d.set(xlim=(thetas[0] - .15, thetas[-1] + .15), ylim=(-1.3, 1.75), xlabel="Ángulo θ (rad)",
                 ylabel="Derivada f′(θ)", xticks=np.pi * np.array([.5, 1, 1.5, 2]),
                 xticklabels=["π/2", "π", "3π/2", "2π"])
        ax_d.legend(loc="upper left", ncols=1, fontsize=8.6, handlelength=1.4)
        panel(ax_d, "b", "La Ec. (3) es exacta; la Ec. (4) no")

    return fig, update, len(thetas)


def shots_figure(samples, budgets, theta):
    """Réplicas del gradiente con shots finitos frente a la desviación que predice la Ec. (5).

    samples es una lista con las réplicas de cada presupuesto de ``budgets`` (shots por evaluación
    desplazada) y theta, el ángulo en que se deriva f(θ) = cos θ.
    Panel a: cada réplica (naranja), su media y la franja exacta ± desviación teórica (azul).
    Panel b: desviación muestral frente a la ley 1/√S en ejes logarítmicos.
    """
    exact = -np.sin(theta)
    f_plus, f_minus = np.cos(theta + np.pi / 2), np.cos(theta - np.pi / 2)
    deviation = lambda shots: np.sqrt((2 - f_plus**2 - f_minus**2) / (4 * np.asarray(shots, float)))
    fig, (ax_draws, ax_law) = plt.subplots(1, 2, figsize=(10.2, 3.9), layout="constrained")
    jitter = np.random.default_rng(0).uniform(-.17, .17, len(samples[0]))
    # Panel a: una columna por presupuesto; la franja azul es lo que predice la teoría.
    for k, (draws, shots) in enumerate(zip(samples, budgets)):
        ax_draws.fill_between([k - .32, k + .32], exact - deviation(shots), exact + deviation(shots),
                              color=AZUL, alpha=.16, lw=0)
        ax_draws.scatter(k + jitter, draws, s=20, color=NARANJA, alpha=.75, edgecolors="white", linewidths=.4,
                         zorder=3, label="Réplica (32 por presupuesto)" if k == 0 else None)
        ax_draws.plot([k - .32, k + .32], [np.mean(draws)] * 2, color=TINTA, lw=1.6, zorder=4,
                      label="Media de las réplicas" if k == 0 else None)
        ax_draws.text(k, exact + deviation(budgets[0]) * 3.7, f"sd = {np.std(draws, ddof=1):.4f}\nteoría {deviation(shots):.4f}",
                      ha="center", va="top", fontsize=8.6, color=PIZARRA)
    ax_draws.axhline(exact, color=AZUL, lw=1.4, zorder=2, label=f"Derivada exacta −sen θ = {signed(exact, 4)}")
    ax_draws.set(xticks=range(len(budgets)), xticklabels=budgets, xlim=(-.6, len(budgets) - .4),
                 ylim=(exact - deviation(budgets[0]) * 3.6, exact + deviation(budgets[0]) * 4),
                 xlabel="Shots por evaluación desplazada · S", ylabel="Gradiente estimado ĝ")
    ax_draws.legend(loc="lower right", fontsize=8.6)
    soft_grid(ax_draws)
    panel(ax_draws, "a", "Más shots, menos dispersión")
    # Panel b: en ejes logarítmicos, 1/√S es una recta de pendiente −1/2.
    span = np.geomspace(budgets[0] / 2, budgets[-1] * 2, 50)
    measured = np.array([np.std(draws, ddof=1) for draws in samples])
    # La desviación muestral de n réplicas tiene un error relativo cercano a 1/√(2(n − 1)).
    uncertainty = measured / np.sqrt(2 * (len(samples[0]) - 1))
    ax_law.loglog(span, deviation(span), color=AZUL, label="Ec. (5b): |cos θ| / √(2S)")
    ax_law.errorbar(budgets, measured, yerr=uncertainty, fmt="o", color=NARANJA, capsize=3, zorder=3,
                    label="Desviación de 32 réplicas ± su error")
    ax_law.annotate("", (budgets[-1], deviation(budgets[-1]) * 1.9), (budgets[0], deviation(budgets[0]) * 1.9),
                    arrowprops=dict(arrowstyle="-|>", color=PIZARRA, lw=1.1))
    ax_law.text(np.sqrt(budgets[0] * budgets[-1]), deviation(np.sqrt(budgets[0] * budgets[-1])) * 4.3,
                f"{budgets[-1] // budgets[0]} veces más shots\n→ desviación ÷ {np.sqrt(budgets[-1] / budgets[0]):.0f}",
                ha="center", va="bottom", fontsize=8.8, color=PIZARRA)
    ax_law.set(xlabel="Shots por evaluación desplazada · S", ylabel="Desviación estándar de ĝ",
               xticks=budgets, xticklabels=budgets, ylim=(deviation(span[-1]) * .7, deviation(span[0]) * 3.4))
    ax_law.minorticks_off()
    ax_law.legend(loc="lower left", fontsize=8.6)
    soft_grid(ax_law, "both")
    panel(ax_law, "b", "La dispersión cae como 1/√S")
    return fig


def finite_difference_figure(steps, errors, shift_error, theta, noisy_steps, noisy_finite, noisy_shift, shots):
    """Los tres errores de la diferencia finita y su comparación con la regla de desplazamiento.

    steps y errors: barrido exacto del paso h y error absoluto de la Ec. (4); shift_error, el error de
    la Ec. (3) en el mismo simulador. noisy_steps, noisy_finite y noisy_shift: raíz del error cuadrático medio
    con ``shots`` shots por evaluación al dividir la diferencia por 2h (Ec. 4) o por 2 sen h (Ec. 7b).
    Panel a: truncamiento (h²) y cancelación (1/h) sin ruido. Panel b: el ruido de shots.
    """
    eps = np.finfo(float).eps
    value, slope, third = np.cos(theta), -np.sin(theta), np.sin(theta)
    fig, (ax_exact, ax_noisy) = plt.subplots(1, 2, figsize=(10.4, 4.1), layout="constrained")
    # Panel a: dos rectas en ejes logarítmicos; su cruce fija el paso óptimo.
    span = np.geomspace(steps.min(), steps.max(), 200)
    truncation, rounding = np.abs(third) * span**2 / 6, eps * np.abs(value) / span
    best = (3 * eps * np.abs(value) / np.abs(third)) ** (1 / 3)
    ax_exact.loglog(span, truncation, color=AZUL, lw=1.6, label="Truncamiento · h²|f‴|/6, Ec. (8)")
    ax_exact.loglog(span, rounding, color=PIZARRA, lw=1.6, ls="--", label="Cancelación · ε|f|/h")
    ax_exact.loglog(steps, np.maximum(errors, 1e-17), "o", color=NARANJA, ms=5, zorder=3,
                    label="Error medido de la Ec. (4)")
    ax_exact.axhline(max(shift_error, 1e-17), color=VERDE, lw=1.6,
                     label=f"Regla de desplazamiento, Ec. (3): {max(shift_error, 1e-17):.0e}")
    ax_exact.axvline(best, color=PIZARRA, lw=.9, ls=":")
    ax_exact.text(best * 1.6, 2e-14, f"paso óptimo\nh* ≈ {best:.0e}", fontsize=8.6, color=PIZARRA, va="center")
    ax_exact.set(xlabel="Paso de diferencia finita · h (rad)", ylabel="Error absoluto de la derivada",
                 ylim=(1e-17, 3e1), xlim=(steps.min() / 2, steps.max() * 2))
    ax_exact.legend(loc="upper left", fontsize=8.3)
    soft_grid(ax_exact, "both")
    panel(ax_exact, "a", "Sin ruido: dos errores opuestos")
    # Panel b: con shots, el ruido de la diferencia se divide por 2h (Ec. 4) o por 2 sen h (Ec. 7b).
    span = np.geomspace(noisy_steps.min(), noisy_steps.max(), 200)
    spread = np.sqrt((2 - np.cos(theta + span)**2 - np.cos(theta - span)**2) / shots)
    bias = np.abs(slope) * (1 - np.sin(span) / span)
    ax_noisy.loglog(span, np.hypot(bias, spread / (2 * span)), color=NARANJA, lw=1.6,
                    label="Ec. (4): dividir por 2h (teoría)")
    ax_noisy.loglog(noisy_steps, noisy_finite, "s", color=NARANJA, ms=4.5, label="Ec. (4): simulación")
    ax_noisy.loglog(span, spread / (2 * np.sin(span)), color=VERDE, lw=1.6,
                    label="Ec. (7b): dividir por 2 sen h (teoría)")
    ax_noisy.loglog(noisy_steps, noisy_shift, "o", color=VERDE, ms=4.5, label="Ec. (7b): simulación")
    # La estrella marca el RMSE medido a π/2. La curva continua es el control teórico.
    quarter = noisy_shift[-1]
    ax_noisy.scatter([np.pi / 2], [quarter], marker="*", s=170, color=VERDE, edgecolors=TINTA, linewidths=.8, zorder=5)
    ax_noisy.annotate(f"h = π/2: Ec. (3)\nerror {quarter:.4f}", (np.pi / 2, quarter), xytext=(-120, 2),
                      textcoords="offset points", ha="center", va="center", fontsize=8.6, color=TINTA,
                      arrowprops=dict(arrowstyle="-", color=TINTA, lw=.8, shrinkB=7))
    ax_noisy.set(xlabel="Desplazamiento · h (rad)", ylabel=f"RMSE del gradiente · S = {shots}",
                 xlim=(noisy_steps.min() / 1.4, 2.2))
    ax_noisy.legend(loc="upper right", fontsize=8.3)
    soft_grid(ax_noisy, "both")
    panel(ax_noisy, "b", "Con shots: el ruido se divide por h")
    return fig


def _angle_names(depth):
    """Rótulos de los ángulos de Rot(φ, θ, ω) por capa y qubit, en el orden del tensor de pesos."""
    return [f"c{layer}·q{wire}·{name}" for layer in range(1, depth + 1) for wire in (0, 1) for name in "φθω"]


def jacobian_figure(jacobians, names=("Con CNOT", "Sin CNOT"), titles=None):
    """Sensibilidad de cada expectativa a cada ángulo y rango local del modelo cuántico.

    jacobians contiene, para cada circuito, ∂m_j/∂θ_k con forma (2, ejemplos, capas, 2, 3).
    Paneles a y b: media sobre los ejemplos de |∂m_j/∂θ_k|; una columna blanca es un ángulo que no
    cambia esa lectura. Panel c: valores singulares de la matriz (2·ejemplos) × (ángulos); los que
    caen a cero indican direcciones del espacio de parámetros que no cambian las lecturas a primer orden en esos pesos.
    """
    depth = jacobians[0].shape[2]
    labels = _angle_names(depth)
    fig = plt.figure(figsize=(10.6, 4.3), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.75, 1])
    top = max(np.abs(jacobian).mean(axis=1).max() for jacobian in jacobians)
    ax_rank = fig.add_subplot(grid[:, 1])
    for row, (jacobian, name, letter, marker) in enumerate(zip(jacobians, names, "ab", ("o", "s"))):
        strength = np.abs(jacobian).mean(axis=1).reshape(2, -1)
        ax = fig.add_subplot(grid[row, 0])
        image = ax.imshow(strength, cmap=CMAP_VERDE, vmin=0, vmax=top, aspect="auto")
        # Cada casilla lleva su valor; las que valen exactamente cero quedan en blanco y con un guion.
        for (j, k), entry in np.ndenumerate(strength):
            ax.text(k, j, "–" if entry < 1e-12 else f"{entry:.2f}", ha="center", va="center", fontsize=7.6,
                    color="white" if entry > .6 * top else TINTA)
        ax.set(yticks=[0, 1], yticklabels=["m₀", "m₁"], xticks=range(len(labels)))
        ax.set_xticklabels(labels if row else [], rotation=45, ha="right", fontsize=8)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        silent = int((strength.max(axis=0) < 1e-12).sum())
        panel(ax, letter, titles[row] if titles else f"{name}: {silent} ángulos no cambian ninguna lectura")
        # Panel c: los valores singulares ordenados; el rango local cuenta los que no son cero.
        singular = np.linalg.svd(jacobian.reshape(-1, len(labels)), compute_uv=False)
        rank = int((singular > 1e-8).sum())
        ax_rank.semilogy(range(1, len(singular) + 1), np.maximum(singular, 1e-17), marker=marker, color=MORADO,
                         mfc=MORADO if row == 0 else "white", ls="-" if row == 0 else "--", lw=1.4,
                         label=f"{name} · rango local {rank}")
    fig.colorbar(image, ax=fig.axes[1:], label="Media de |∂m/∂θ|", shrink=.85, pad=.015).outline.set_visible(False)
    ax_rank.axhspan(1e-18, 1e-8, color=MARFIL, lw=0)
    ax_rank.text(1.2, 2e-14, "cero numérico", fontsize=8.6, color=PIZARRA)
    ax_rank.set(xlabel="Dirección en el espacio de los 12 ángulos", ylabel="Valor singular del jacobiano",
                xticks=range(1, len(labels) + 1, 1), ylim=(1e-18, 1e3))
    ax_rank.tick_params(axis="x", labelsize=8)
    ax_rank.legend(loc="lower left", fontsize=8.6)
    panel(ax_rank, "c", "No todos los ángulos cuentan")
    return fig


# --------------------------------------------------------------------------- Sección 3
def decision_panels(gx, gy, scores, titles, points, labels, mark=None, name="ID 33", size=20, offset=(9, -17)):
    """Varios mapas de decisión con el mismo encuadre, los mismos puntos y una barra común.

    scores es una lista de logits sobre la malla y titles, el título de cada panel. mark es el
    punto que se rodea con un anillo en todos los paneles. Devuelve la figura y sus ejes.
    """
    count = len(scores)
    fig, axes = plt.subplots(1, count, figsize=(min(11, 3.45 * count + 1), 3.95), layout="constrained",
                             sharex=True, sharey=True)
    for ax, letter, score, title in zip(axes, "abcdef", scores, titles):
        bands = decision_map(ax, gx, gy, score, points, labels, size=size)
        if mark is not None:
            ring(ax, mark, name, offset=offset)
        panel(ax, letter, title)
    for ax in axes[1:]:
        ax.set_ylabel("")
    if count == 2:
        class_legend(axes[0])
    probability_bar(fig, bands, axes)
    return fig, axes


def training_figure(history, mlp_history, best_epoch, mlp_epoch):
    """Curvas de entrenamiento de la QNN y del MLP, selección del checkpoint y gradiente cuántico.

    history y mlp_history son las listas que devuelve ``fit_classifier``; best_epoch y mlp_epoch,
    las épocas elegidas por mínima pérdida de validación.
    Panel a: pérdidas (azul: entrenamiento, naranja: validación; trazo continuo: QNN, discontinuo: MLP).
    Panel b: ampliación de las últimas épocas de validación. Panel c: norma del gradiente cuántico.
    """
    epochs = np.array([row["epoca"] for row in history])
    column = lambda rows, key: np.array([row[key] for row in rows])
    fig, (ax_loss, ax_zoom, ax_grad) = plt.subplots(1, 3, figsize=(11, 3.75), layout="constrained",
                                                    width_ratios=[1.35, 1, 1])
    # Panel a: la brecha entre la curva azul y la naranja mide la generalización.
    for rows, name, style in ((history, "QNN", dict(lw=2.2)), (mlp_history, "MLP", dict(lw=1.3, ls="--"))):
        ax_loss.plot(epochs, column(rows, "loss_train"), color=AZUL, label=f"{name} · entrenamiento", **style)
        ax_loss.plot(epochs, column(rows, "loss_val"), color=NARANJA, label=f"{name} · validación", **style)
    for rows, epoch, name in ((history, best_epoch, "QNN"), (mlp_history, mlp_epoch, "MLP")):
        ax_loss.scatter([epoch], [rows[epoch - 1]["loss_val"]], marker="*", s=130, color=NARANJA, edgecolors=TINTA,
                        linewidths=.8, zorder=5)
        ax_loss.annotate(f"{epoch}", (epoch, rows[epoch - 1]["loss_val"]), xytext=(0, -15), textcoords="offset points",
                         ha="center", fontsize=8.8, color=TINTA, fontweight="bold")
    ax_loss.set(xlabel="Época", ylabel="Entropía cruzada media", xlim=(.5, len(epochs) + .5), ylim=(0, None))
    ax_loss.legend(loc="upper right", fontsize=8.4)
    soft_grid(ax_loss)
    panel(ax_loss, "a", "Pérdidas · ★ época elegida en validación")
    # Panel b: el mínimo de validación decide qué pesos se conservan.
    tail = slice(len(epochs) - 11, None)
    val = column(history, "loss_val")
    ax_zoom.plot(epochs[tail], val[tail], color=NARANJA, marker="o", ms=5)
    ax_zoom.scatter([best_epoch], [val[best_epoch - 1]], marker="*", s=170, color=NARANJA, edgecolors=TINTA,
                    linewidths=.8, zorder=5)
    low, high = val[tail].min(), val[tail].max()
    ax_zoom.annotate(f"mínimo: época {best_epoch}\n{val[best_epoch - 1]:.4f}", (best_epoch, val[best_epoch - 1]),
                     xytext=(-86, 4), textcoords="offset points", ha="center", fontsize=8.6, color=TINTA,
                     arrowprops=dict(arrowstyle="-", color=TINTA, lw=.8))
    ax_zoom.set(xlabel="Época", ylabel="Pérdida de validación · QNN", ylim=(low - .12 * (high - low), high + .08 * (high - low)),
                xticks=epochs[tail][::2])
    soft_grid(ax_zoom)
    panel(ax_zoom, "b", "La última no es la mejor")
    # Panel c: norma del gradiente respecto de los 12 ángulos, en el primer lote de cada época.
    ax_grad.plot(epochs, column(history, "norma_grad_cuantico"), color=VERDE, marker="o", ms=3.8, lw=1.5)
    ax_grad.axvline(best_epoch, color=PIZARRA, lw=1, ls=":")
    ax_grad.set(xlabel="Época", ylabel="Norma del gradiente cuántico · primer lote", ylim=(0, None),
                xlim=(.5, len(epochs) + .5))
    soft_grid(ax_grad)
    panel(ax_grad, "c", "El gradiente no se anula")
    return fig


def training_animation(gx, gy, snapshots, history, points, labels, mark=None, name="ID 33"):
    """Frontera de decisión época a época, junto con las curvas que deciden el checkpoint.

    snapshots es el diccionario {época: logits sobre la malla} de ``fit_classifier`` y history, su
    historial. Panel a: mapa de decisión de la época. Panel b: pérdidas hasta esa época; la estrella
    marca el mejor valor de validación visto hasta entonces (los pesos que se guardarían).
    Panel c: exactitud de entrenamiento y de validación.
    """
    epochs = np.array([row["epoca"] for row in history])
    series = {key: np.array([row[key] for row in history])
              for key in ("loss_train", "loss_val", "accuracy_train", "accuracy_val")}
    fig = plt.figure(figsize=(9, 4.4), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.12, 1])
    ax_map, ax_loss, ax_acc = fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])

    def update(k):
        """Redibujar los tres paneles para la época k + 1."""
        epoch = int(epochs[k])
        # El checkpoint vigente es la época con menor pérdida de validación hasta este instante.
        kept = int(np.argmin(series["loss_val"][:k + 1]))
        _reset_frame(ax_map)
        decision_map(ax_map, gx, gy, snapshots[epoch], points, labels, size=15)
        if mark is not None:
            ring(ax_map, mark, name, offset=(9, -17))
        panel(ax_map, "a", f"Época {epoch:2d} de {len(epochs)} · frontera u = 0")
        for ax, keys, letter, title, limits, ylabel in (
                (ax_loss, ("loss_train", "loss_val"), "b", f"Pérdida · checkpoint: época {kept + 1}", (0, .78), "Entropía cruzada"),
                (ax_acc, ("accuracy_train", "accuracy_val"), "c",
                 f"Exactitud · validación {round(40 * series['accuracy_val'][k])}/40", (.6, 1.03), "Exactitud")):
            _reset_frame(ax)
            for key, color, label in zip(keys, (AZUL, NARANJA), ("Entrenamiento", "Validación")):
                # La curva completa queda tenue al fondo; el tramo ya recorrido se dibuja con su color.
                ax.plot(epochs, series[key], color=tint(color, .75), lw=1.2)
                ax.plot(epochs[:k + 1], series[key][:k + 1], color=color, lw=2, label=label)
                ax.scatter([epoch], [series[key][k]], s=34, color=color, edgecolors="white", linewidths=.8, zorder=4)
            ax.axvline(epoch, color=PIZARRA, lw=.8, ls=":")
            ax.set(xlim=(.5, len(epochs) + .5), ylim=limits, ylabel=ylabel)
            soft_grid(ax)
            panel(ax, letter, title)
        ax_loss.scatter([kept + 1], [series["loss_val"][kept]], marker="*", s=150, color=NARANJA, edgecolors=TINTA,
                        linewidths=.8, zorder=6)
        ax_loss.legend(loc="upper right", fontsize=8.4)
        ax_loss.tick_params(labelbottom=False)
        ax_acc.set_xlabel("Época")

    return fig, update, len(epochs)


def _mesh(ax, nodes, step, colors=(PIZARRA, MORADO)):
    """Dibujar una malla como dos familias de líneas: x₂ constante y x₁ constante."""
    for index in np.unique(np.r_[0:nodes.shape[0]:step, nodes.shape[0] - 1]):
        ax.plot(*nodes[index, :].T, color=tint(colors[0], .35), lw=.8, zorder=1)
        ax.plot(*nodes[:, index].T, color=tint(colors[1], .35), lw=.8, zorder=1)


def two_planes_figure(gx, gy, score, grid_reads, points, labels, reads, weights, bias, sample=0, name="ID 33", step=6):
    """Respuesta visual a la pregunta de apertura: la misma frontera en dos sistemas de coordenadas.

    (gx, gy, score): malla del plano de entrada y logits del modelo; grid_reads, las expectativas
    (m₀, m₁) de cada nodo de la malla; points, labels y reads, los ejemplos y sus expectativas;
    weights y bias, la cabeza clásica.
    Panel a: plano de entrada, con una malla recta (gris: x₂ constante; morado: x₁ constante).
    Panel b: plano de expectativas; el circuito ha plegado la malla y la frontera es la recta w·m + b = 0.
    La flecha une las dos posiciones del ejemplo seguido.
    """
    fig, (ax_in, ax_out) = plt.subplots(1, 2, figsize=(10.6, 4.95), layout="constrained")
    nodes_in = np.dstack([gx, gy])
    nodes_out = np.asarray(grid_reads).reshape(*gx.shape, 2)
    # Panel a: la frontera u = 0 se curva entre las dos lunas.
    bands = decision_map(ax_in, gx, gy, score, points, labels, size=22)
    _mesh(ax_in, nodes_in, step)
    ax_in.set_box_aspect(1)
    ring(ax_in, points[sample], name, offset=(9, -17))
    panel(ax_in, "a", "Entrada: la frontera es curva")
    # Panel b: los mismos puntos después del circuito; la frontera es una recta.
    reads_plane(ax_out, reads, labels, weights, bias, size=22)
    _mesh(ax_out, nodes_out, step)
    ring(ax_out, reads[sample], name, offset=(9, -14))
    normal = np.asarray(weights) / np.linalg.norm(weights)
    foot = -bias / np.linalg.norm(weights) * normal
    # El vector w es perpendicular a la recta y apunta hacia la clase 1.
    ax_out.annotate("", foot + .4 * normal, xytext=foot, arrowprops=dict(arrowstyle="-|>", color=MORADO, lw=1.8, shrinkA=0))
    ax_out.text(*(foot + .2 * normal + np.array([-.07, 0])), "w", fontsize=11, color=MORADO, fontweight="bold",
                ha="right", va="center")
    panel(ax_out, "b", "Expectativas: la misma frontera es recta")
    # El circuito traslada cada punto del panel a al panel b.
    fig.add_artist(ConnectionPatch(points[sample], reads[sample], "data", "data", axesA=ax_in, axesB=ax_out,
                                   arrowstyle="-|>", color=TINTA, lw=1.1, ls=(0, (4, 3)), shrinkA=7, shrinkB=7,
                                   connectionstyle="arc3,rad=-0.18", zorder=10))
    class_legend(ax_in, loc="lower left")
    probability_bar(fig, bands, [ax_in, ax_out], location="bottom", shrink=.42, pad=.03, aspect=34)
    return fig


def planes_animation(gx, gy, snapshots, reads, weights, biases, points, labels, history, sample=0, name="ID 33"):
    """Entrenamiento visto a la vez en el plano de entrada y en el plano de las expectativas.

    snapshots: {época: logits sobre la malla}; reads (épocas, ejemplos, 2), weights (épocas, 2) y
    biases (épocas,) proceden de ``ExpectationTrace``; history es el historial del entrenamiento.
    Panel a: frontera curva en las coordenadas de entrada. Panel b: la nube de expectativas se
    reordena y la recta w·m + b = 0 gira; las franjas se estrechan cuando crece ‖w‖.
    """
    fig, (ax_in, ax_out) = plt.subplots(1, 2, figsize=(9, 4.55), layout="constrained")
    scale = ScalarMappable(norm=BoundaryNorm(PROB_LEVELS, CMAP_CLASES.N), cmap=CMAP_CLASES)
    bar = fig.colorbar(scale, ax=[ax_in, ax_out], location="bottom", shrink=.42, pad=.03, aspect=34, alpha=.42,
                       label="P̂(clase 1) = σ(u)", ticks=[0, .25, .5, .75, 1])
    bar.outline.set_visible(False)

    def update(k):
        """Redibujar los dos planos con los pesos de la época k + 1."""
        epoch = k + 1
        _reset_frame(ax_in)
        decision_map(ax_in, gx, gy, snapshots[epoch], points, labels, size=15)
        ax_in.set_box_aspect(1)
        ring(ax_in, points[sample], name, offset=(9, -17))
        panel(ax_in, "a", f"Época {epoch:2d} · entrada · pérdida val. {history[k]['loss_val']:.3f}")
        _reset_frame(ax_out)
        reads_plane(ax_out, reads[k], labels, weights[k], biases[k], size=15)
        # La estela gris recuerda por dónde ha pasado el ejemplo seguido.
        ax_out.plot(*reads[:k + 1, sample].T, color=TINTA, lw=1, zorder=5, label=f"Recorrido del {name}")
        ring(ax_out, reads[k, sample])
        panel(ax_out, "b", f"Trayectoria del {name} · ‖w‖ = {np.linalg.norm(weights[k]):4.2f}")

    return fig, update, len(reads)


def ablation_figure(gx, gy, scores, titles, points, labels, margins, val_labels, val_ids):
    """Ablación de la CNOT: dos fronteras y la confianza de cada modelo en los casos de validación.

    scores y titles: logits sobre la malla y título de cada variante. margins: par de vectores con
    el margen (2y − 1)·u de cada ejemplo de validación, con y sin CNOT; positivo significa acierto
    y, cuanto mayor, más confianza. val_labels y val_ids: etiqueta e identificador de cada ejemplo.
    """
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.95), layout="constrained")
    for ax, letter, score, title in zip(axes, "ab", scores, titles):
        bands = decision_map(ax, gx, gy, score, points, labels, size=18)
        ax.set_box_aspect(1)
        panel(ax, letter, title)
    axes[1].set_ylabel("")
    class_legend(axes[0])
    # Panel c: un punto por ejemplo de validación. Por debajo o a la izquierda de cero, el modelo falla.
    ax = axes[2]
    with_cnot, without = (np.asarray(m, float) for m in margins)
    low, high = min(with_cnot.min(), without.min()) - .6, max(with_cnot.max(), without.max()) + .6
    ax.axvspan(low, 0, color=MARFIL, lw=0)
    ax.axhspan(low, 0, color=MARFIL, lw=0)
    ax.plot([low, high], [low, high], color=PIZARRA, lw=1, ls="--")
    scatter_classes(ax, np.column_stack([with_cnot, without]), np.asarray(val_labels), size=30)
    for x, y, identifier in zip(with_cnot, without, val_ids):
        if x < 0 or y < 0:
            ax.annotate(f"ID {identifier}", (x, y), xytext=(0, 8), textcoords="offset points", fontsize=8.4,
                        color=TINTA)
    above = int((without > with_cnot).sum())
    ax.text(.04, .96, f"{above} de {len(without)} casos\ncon más margen\nsin CNOT", transform=ax.transAxes,
            fontsize=8.6, color=PIZARRA, va="top")
    ax.set(xlim=(low, high), ylim=(low, high), xlabel="Margen con CNOT · (2y − 1)·u", ylabel="Margen sin CNOT · (2y − 1)·u")
    ax.set_box_aspect(1)
    panel(ax, "c", "Mismos fallos, otra confianza")
    probability_bar(fig, bands, axes[:2], location="bottom", shrink=.5, pad=.03, aspect=30)
    return fig


def accuracy_figure(history, best_epoch, sizes=(120, 40)):
    """Exactitud por época y relación entre exactitud y pérdida en validación.

    Panel a: exactitud de entrenamiento y validación; la banda es ±1 error estándar binomial de la
    validación. Panel b: cada época como un punto (aciertos, pérdida): los tramos verticales son
    épocas en que la pérdida cambia sin que ninguna predicción cruce el umbral.
    """
    epochs = np.array([row["epoca"] for row in history])
    column = lambda key: np.array([row[key] for row in history])
    train, val, loss = column("accuracy_train"), column("accuracy_val"), column("loss_val")
    fig, (ax_acc, ax_path) = plt.subplots(1, 2, figsize=(10.2, 3.8), layout="constrained")
    # Panel a: con 40 casos, cada escalón de validación vale 1/40 = 0.025.
    spread = np.sqrt(val * (1 - val) / sizes[1])
    ax_acc.fill_between(epochs, val - spread, val + spread, step="mid", color=NARANJA, alpha=.16, lw=0)
    ax_acc.step(epochs, train, where="mid", color=AZUL, label=f"Entrenamiento ({sizes[0]} casos)")
    ax_acc.step(epochs, val, where="mid", color=NARANJA, label=f"Validación ({sizes[1]} casos) ± error estándar")
    ax_acc.axvline(best_epoch, color=PIZARRA, ls="--", lw=1, ymin=.24)
    ax_acc.text(best_epoch - .5, 1.005, f"Época elegida: {best_epoch}", ha="right", fontsize=8.5, color=PIZARRA)
    ax_acc.set(xlabel="Época", ylabel="Exactitud con umbral u = 0", ylim=(.6, 1.03), xlim=(.5, len(epochs) + .5))
    ax_acc.legend(loc="lower right", fontsize=8.8)
    soft_grid(ax_acc)
    panel(ax_acc, "a", "La validación avanza a saltos de 1/40")
    # Panel b: trayectoria en el plano (aciertos, pérdida), coloreada por época.
    hits = np.round(val * sizes[1]).astype(int)
    ax_path.plot(hits, loss, color=tint(PIZARRA, .5), lw=1, zorder=1)
    dots = ax_path.scatter(hits, loss, c=epochs, cmap=CMAP_MORADO, s=42, edgecolors=TINTA, linewidths=.5, zorder=3)
    ax_path.scatter([hits[best_epoch - 1]], [loss[best_epoch - 1]], marker="*", s=220, color=NARANJA, edgecolors=TINTA,
                    linewidths=.8, zorder=4)
    ax_path.annotate(f"época {best_epoch}", (hits[best_epoch - 1], loss[best_epoch - 1]), xytext=(-60, 3),
                     textcoords="offset points", ha="right", va="center", fontsize=8.6, color=TINTA)
    fig.colorbar(dots, ax=ax_path, label="Época", pad=.02).outline.set_visible(False)
    ax_path.set(xlabel=f"Aciertos en validación (de {sizes[1]})", ylabel="Pérdida de validación",
                xticks=range(hits.min(), hits.max() + 1))
    soft_grid(ax_path)
    panel(ax_path, "b", "Misma exactitud, distinta pérdida")
    return fig


def spectrum_figure(samples, names, line, pieces):
    """Contenido en frecuencias del logit, con y sin CNOT.

    samples: para cada modelo, logits sobre una malla periódica K × K de [0, 2π)²; su transformada
    de Fourier discreta da los coeficientes c(k₁, k₂). line y pieces: un barrido de una coordenada y
    las dos expectativas del modelo sin CNOT, m₀(x₁) y m₁(x₂).
    Paneles a y b: |c(k₁, k₂)|. Panel c: las dos funciones de una variable que suma el modelo sin CNOT.
    """
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.0), layout="constrained", width_ratios=[1.12, 1.12, 1.2])
    size = samples[0].shape[0]
    order = np.fft.fftshift(np.fft.fftfreq(size, 1 / size)).astype(int)
    keep = np.abs(order) <= 3
    spectra = [np.abs(np.fft.fftshift(np.fft.fft2(sample)) / size**2)[np.ix_(keep, keep)] for sample in samples]
    top = max(spectrum.max() for spectrum in spectra)
    for ax, letter, spectrum, name in zip(axes, "ab", spectra, names):
        image = ax.imshow(spectrum.T, cmap=CMAP_MORADO, vmin=0, vmax=top, origin="lower",
                          extent=(order[keep][0] - .5, order[keep][-1] + .5) * 2)
        for (i, j), entry in np.ndenumerate(spectrum):
            if entry > 5e-4:
                ax.text(order[keep][i], order[keep][j], f"{entry:.2f}", ha="center", va="center", fontsize=7.4,
                        color="white" if entry > .55 * top else TINTA)
        # El recuadro marca el límite teórico: una frecuencia por cada capa que recarga el dato.
        ax.plot([-2.5, 2.5, 2.5, -2.5, -2.5], [-2.5, -2.5, 2.5, 2.5, -2.5], color=PIZARRA, lw=1, ls=":")
        ax.set(xlabel="Frecuencia en x₁ · k₁", ylabel="Frecuencia en x₂ · k₂", xticks=order[keep], yticks=order[keep])
        ax.tick_params(length=0)
        mixed = spectrum[np.ix_(order[keep] != 0, order[keep] != 0)].max()
        panel(ax, letter, f"{name}: {'frecuencias mixtas' if mixed > 1e-6 else 'solo los dos ejes'}")
    axes[1].set_ylabel("")
    fig.colorbar(image, ax=axes[:2], label="|c(k₁, k₂)| del logit", location="bottom", shrink=.5, pad=.03,
                 aspect=30).outline.set_visible(False)
    # Panel c: sin CNOT, el logit es b + w₀·m₀(x₁) + w₁·m₁(x₂): una suma de dos curvas.
    axes[2].axhline(0, color=REJILLA, lw=.8)
    axes[2].plot(line, pieces[0], color=AZUL, label="m₀(x₁) · qubit 0")
    axes[2].plot(line, pieces[1], color=AZUL, ls="--", label="m₁(x₂) · qubit 1")
    axes[2].set(xlabel="Coordenada de entrada (rad)", ylabel="Expectativa sin CNOT", ylim=(-1.08, 1.5),
                yticks=[-1, -.5, 0, .5, 1],
                xticks=[-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi], xticklabels=["−π", "−π/2", "0", "π/2", "π"])
    axes[2].legend(loc="upper center", fontsize=8.8, ncols=2)
    soft_grid(axes[2])
    panel(axes[2], "c", "Sin CNOT: suma de dos curvas")
    return fig


def depth_figure(rows):
    """Los doce entrenamientos de validación: profundidad y CNOT con las mismas tres semillas.

    rows son las filas de ``ablaciones.csv`` (seed, capas, cnot, parametros, loss_val, accuracy_val).
    Panel a: aciertos de validación por semilla y su media. Panel b: pérdida de validación.
    Relleno: con CNOT; hueco: sin CNOT. Las líneas grises unen la misma semilla.
    """
    settings = [(1, 1), (2, 1), (2, 0), (3, 1)]
    seeds = sorted({int(row["seed"]) for row in rows})
    lookup = {(int(row["seed"]), int(row["capas"]), int(row["cnot"])): row for row in rows}
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9), layout="constrained")
    for ax, key, scale, letter, title, ylabel in (
            (axes[0], "accuracy_val", 40, "a", "Tres capas aciertan más en validación", "Aciertos en validación (de 40)"),
            (axes[1], "loss_val", 1, "b", "La pérdida ordena mejor que los aciertos", "Pérdida de validación")):
        values = np.array([[float(lookup[seed, depth, cnot][key]) * scale for depth, cnot in settings] for seed in seeds])
        # Una línea gris por semilla: mismos datos, misma partición y misma inicialización.
        for series in values:
            ax.plot(range(len(settings)), series, color=tint(PIZARRA, .55), lw=1, zorder=1)
        for k, (depth, cnot) in enumerate(settings):
            ax.scatter([k] * len(seeds), values[:, k], s=46, color=MORADO if cnot else "white", edgecolors=MORADO,
                       linewidths=1.5, zorder=3)
            ax.plot([k - .22, k + .22], [values[:, k].mean()] * 2, color=TINTA, lw=2, zorder=4)
            ax.annotate(f"{values[:, k].mean():.{1 if scale > 1 else 3}f}", (k + .24, values[:, k].mean()),
                        xytext=(3, 0), textcoords="offset points", va="center", fontsize=8.8, color=TINTA)
        labels = [f"{depth} capa{'s' if depth > 1 else ''}\n{'con' if cnot else 'sin'} CNOT\n"
                  f"{lookup[seeds[0], depth, cnot]['parametros']} parámetros" for depth, cnot in settings]
        ax.set(xticks=range(len(settings)), xticklabels=labels, xlim=(-.5, len(settings) - .3), ylabel=ylabel)
        soft_grid(ax)
        panel(ax, letter, title)
    handles = [Line2D([], [], ls="", marker="o", color=MORADO, markersize=7, label="Con CNOT (una semilla)"),
               Line2D([], [], ls="", marker="o", mfc="white", mec=MORADO, mew=1.5, markersize=7, label="Sin CNOT"),
               Line2D([], [], color=TINTA, lw=2, label="Media de tres semillas")]
    axes[1].legend(handles=handles, loc="upper right", fontsize=8.6)
    return fig


def study_figure(runs, frames):
    """Estudio guardado con cinco semillas: efecto de la CNOT en test según la profundidad.

    runs son las filas de ``runs.csv`` (seed, x = capas, series, value = exactitud en test, epoch) y
    frames, el contenido de ``frames.json`` (puntos de entrenamiento de la semilla 42 y la frontera
    de cada serie en cada época).
    Panel a: diferencia emparejada por semilla (con − sin CNOT), su media y el intervalo t al 95 %.
    Panel b: exactitud media ± desviación. Paneles c–e: fronteras de la semilla 42 en la época elegida.
    """
    depths = sorted({int(row["x"]) for row in runs})
    seeds = sorted({int(row["seed"]) for row in runs})
    value = {(int(row["seed"]), int(row["x"]), row["series"]): float(row["value"]) for row in runs}
    chosen = {(int(row["x"]), row["series"]): int(row["epoch"]) for row in runs if int(row["seed"]) == frames["seed"]}
    fig = plt.figure(figsize=(11, 6.9), layout="constrained")
    grid = fig.add_gridspec(2, 6, height_ratios=[1, 1.05])
    ax_gap, ax_mean = fig.add_subplot(grid[0, :3]), fig.add_subplot(grid[0, 3:])
    # Panel a: cada punto es una semilla; el intervalo usa la t de Student con 4 grados de libertad.
    ax_gap.axhline(0, color=PIZARRA, lw=1, ls="--")
    t_quantile = 2.776
    for depth in depths:
        gaps = 100 * np.array([value[seed, depth, "Con CNOT"] - value[seed, depth, "Sin CNOT"] for seed in seeds])
        half = t_quantile * gaps.std(ddof=1) / np.sqrt(len(gaps))
        ax_gap.errorbar([depth + .16], [gaps.mean()], yerr=[half], fmt="D", color=TINTA, capsize=4, ms=6, zorder=4)
        offsets = np.linspace(-.2, .04, len(gaps))
        ax_gap.scatter(depth + offsets, gaps, s=40, color=MORADO, edgecolors="white", linewidths=.6, zorder=3)
        ax_gap.annotate(f"media {signed(gaps.mean(), 1, plus=True)}", (depth + .16, gaps.mean() + half), xytext=(0, 5),
                        textcoords="offset points", ha="center", fontsize=8.8, color=TINTA)
    ax_gap.set(xticks=depths, xticklabels=[f"{d} capa{'s' if d > 1 else ''}" for d in depths], xlim=(depths[0] - .5, depths[-1] + .6),
               ylabel="Exactitud en test · con − sin CNOT (puntos)")
    handles = [Line2D([], [], ls="", marker="o", color=MORADO, markersize=6.5, label="Una semilla (misma partición e inicio)"),
               Line2D([], [], ls="", marker="D", color=TINTA, markersize=6, label="Media ± intervalo t al 95 %")]
    ax_gap.legend(handles=handles, loc="upper left", fontsize=8.4)
    soft_grid(ax_gap)
    panel(ax_gap, "a", "La diferencia media cambia de signo")
    # Panel b: media y desviación de cada familia; la MLP sirve de referencia clásica.
    styles = {"Con CNOT": dict(color=MORADO, marker="o"), "Sin CNOT": dict(color=MORADO, marker="o", mfc="white", ls="--"),
              "MLP": dict(color=PIZARRA, marker="s", ls=":")}
    for shift, (name, style) in zip((-.06, 0, .06), styles.items()):
        scores = np.array([[value[seed, depth, name] for seed in seeds] for depth in depths])
        ax_mean.errorbar(np.array(depths) + shift, scores.mean(axis=1), yerr=scores.std(axis=1, ddof=1), capsize=3,
                         lw=1.5, label=name, **style)
    ax_mean.set(xticks=depths, xticklabels=[f"{d} capa{'s' if d > 1 else ''}" for d in depths], xlim=(depths[0] - .4, depths[-1] + .4),
                ylabel="Exactitud en test · media ± sd de 5 semillas", ylim=(.68, 1.04))
    ax_mean.legend(loc="lower right", fontsize=8.6)
    soft_grid(ax_mean)
    panel(ax_mean, "b", "Las tres familias se solapan")
    # La leyenda del panel b también identifica los trazos en los mapas inferiores.
    # Paneles c–e: fronteras guardadas de la semilla 42, sin volver a entrenar.
    points = np.array(frames["points"])
    for k, depth in enumerate(depths):
        ax = fig.add_subplot(grid[1, 2 * k:2 * k + 2])
        scatter_classes(ax, points[:, :2], points[:, 2].astype(int), size=13, alpha=.75)
        for name, style in styles.items():
            frame = next(f for f in frames["frames"] if f["x"] == depth and f["series"] == name and f["epoch"] == chosen[depth, name])
            for segment in frame["lines"]:
                ax.plot(*np.array(segment).T, color=style["color"], ls=style.get("ls", "-"), lw=1.8)
        bounds = frames["bounds"]
        ax.set(xlim=bounds[:2], ylim=bounds[2:], xlabel=PLANE_LABELS[0], ylabel=PLANE_LABELS[1] if k == 0 else "")
        ax.set_box_aspect(.82)
        panel(ax, "cde"[k], f"{depth} capa{'s' if depth > 1 else ''} · semilla {frames['seed']}")
    return fig


# --------------------------------------------------------------------------- Sección 4
def wilson(hits, total, z=1.96):
    """Intervalo de Wilson para una proporción: (centro − radio, centro + radio)."""
    share = hits / total
    centre = (share + z**2 / (2 * total)) / (1 + z**2 / total)
    radius = z * np.sqrt(share * (1 - share) / total + z**2 / (4 * total**2)) / (1 + z**2 / total)
    return centre - radius, centre + radius


def reference_figure(rows, seed=42, total=40):
    """Exactitud en test de las tres referencias: variación entre semillas e incertidumbre binomial.

    rows son las filas de ``benchmark.csv`` (modelo, accuracy, seed). Panel a: cada semilla (misma
    partición para los tres modelos), media y desviación muestral. Panel b: para una semilla, los
    aciertos de 40 y su intervalo de Wilson al 95 %.
    """
    names = list(dict.fromkeys(row["modelo"] for row in rows))
    seeds = list(dict.fromkeys(int(row["seed"]) for row in rows))
    score = {(row["modelo"], int(row["seed"])): float(row["accuracy"]) for row in rows}
    tones = {"Logística": tint(PIZARRA, .35), "MLP": PIZARRA, "QNN": MORADO}
    fig, (ax_seed, ax_one) = plt.subplots(1, 2, figsize=(10.2, 3.8), layout="constrained")
    # Panel a: una línea gris por semilla une los tres modelos evaluados en la misma partición.
    for current, marker in zip(seeds, ("o", "s", "D")):
        ax_seed.plot(range(len(names)), [score[name, current] for name in names], color=tint(PIZARRA, .55), lw=1,
                     marker=marker, ms=6.5, mfc="white", mec=PIZARRA, zorder=2, label=f"Semilla {current}")
    for k, name in enumerate(names):
        values = np.array([score[name, current] for current in seeds])
        ax_seed.errorbar([k + .3], [values.mean()], yerr=[values.std(ddof=1)], fmt="o", color=tones.get(name, TINTA),
                         capsize=4, ms=8, zorder=3)
        ax_seed.annotate(f"{100 * values.mean():.1f}\n± {100 * values.std(ddof=1):.1f}", (k + .3, values.mean()),
                         xytext=(8, 0), textcoords="offset points", ha="left", va="center", fontsize=8.8, color=TINTA)
    ax_seed.set(xticks=range(len(names)), xticklabels=names, xlim=(-.4, len(names) - .1), ylim=(.74, 1.02),
                ylabel="Exactitud en test")
    ax_seed.legend(loc="lower left", fontsize=8.4, ncols=3, columnspacing=1, handletextpad=.3)
    soft_grid(ax_seed)
    panel(ax_seed, "a", "Tres semillas: media ± desviación")
    # Panel b: con 40 casos, el intervalo binomial abarca varios aciertos de diferencia.
    for k, name in enumerate(names):
        hits = round(score[name, seed] * total)
        low, high = wilson(hits, total)
        ax_one.plot([low, high], [k, k], color=tones.get(name, TINTA), lw=5, alpha=.45, solid_capstyle="round")
        ax_one.scatter([hits / total], [k], s=70, color=tones.get(name, TINTA), edgecolors="white", zorder=3)
        ax_one.text(high + .008, k, f"{hits}/{total} · [{low:.2f}, {high:.2f}]", va="center", fontsize=8.8, color=TINTA)
    ax_one.set(yticks=range(len(names)), yticklabels=names, ylim=(len(names) - .5, -.5), xlim=(.72, 1.14),
               xticks=[.75, .8, .85, .9, .95, 1], xlabel=f"Exactitud en test · semilla {seed} · intervalo de Wilson al 95 %")
    soft_grid(ax_one, "x")
    panel(ax_one, "b", "Intervalos amplios con 40 casos")
    return fig


def confusion_figure(gx, gy, scores, names, points, labels, predictions):
    """Evaluación final de una semilla: dónde falla cada modelo y su matriz de confusión.

    scores: logits de cada modelo sobre la malla; points y labels: el conjunto de test, que aquí se
    dibuja por primera vez; predictions: la clase predicha por cada modelo para esos puntos.
    Fila superior: mapa de decisión con los puntos de test; un anillo rodea cada error.
    Fila inferior: matriz de confusión (filas: clase real; columnas: clase predicha).
    """
    count = len(names)
    fig = plt.figure(figsize=(10.6, 5.9), layout="constrained")
    grid = fig.add_gridspec(2, count, height_ratios=[1.55, 1])
    labels = np.asarray(labels)
    for k, (name, score, predicted) in enumerate(zip(names, scores, predictions)):
        predicted = np.asarray(predicted).astype(int)
        wrong = predicted != labels
        # Fila superior: los errores quedan del lado equivocado de la frontera.
        ax = fig.add_subplot(grid[0, k])
        bands = decision_map(ax, gx, gy, score, points, labels, size=24)
        ax.scatter(*points[wrong].T, s=150, facecolors="none", edgecolors=TINTA, linewidths=1.5, zorder=6)
        ax.set_box_aspect(.9)
        if k:
            ax.set_ylabel("")
        panel(ax, "abc"[k], f"{name} · {int((~wrong).sum())} de {len(labels)} aciertos")
        # Fila inferior: TN y TP en la diagonal; FP arriba a la derecha y FN abajo a la izquierda.
        ax = fig.add_subplot(grid[1, k])
        matrix = np.array([[np.sum((labels == real) & (predicted == guess)) for guess in (0, 1)] for real in (0, 1)])
        ax.imshow(matrix, cmap=CMAP_AZUL, vmin=0, vmax=len(labels) / 2)
        for (i, j), entry in np.ndenumerate(matrix):
            ax.text(j, i - .08, str(entry), ha="center", va="center", fontsize=15, fontweight="bold",
                    color="white" if entry > .3 * len(labels) else TINTA)
            ax.text(j, i + .27, (("TN", "FP"), ("FN", "TP"))[i][j], ha="center", va="center", fontsize=8.5,
                    color="white" if entry > .3 * len(labels) else PIZARRA)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Predicha 0", "Predicha 1"],
               yticklabels=["Real 0", "Real 1"] if k == 0 else [])
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        f1 = 2 * matrix[1, 1] / max(2 * matrix[1, 1] + matrix[0, 1] + matrix[1, 0], 1)
        panel(ax, "def"[k], f"{name} · F₁ = {f1:.3f}")
    return fig


def digits_figure(gx, gy, score, linear_score, parts, components, variance, failures):
    """Extensión a dígitos: lo que ve el circuito después del PCA.

    (gx, gy, score): malla del plano PCA y logits de la QNN; linear_score, los de la regresión
    logística. parts: [(componentes, etiquetas)] de entrenamiento, validación y test.
    components: las dos direcciones principales como imágenes 8 × 8; variance, su varianza explicada.
    failures: lista de (imagen 8 × 8, texto) con errores y aciertos cercanos al umbral.
    """
    fig = plt.figure(figsize=(11, 4.4), layout="constrained")
    grid = fig.add_gridspec(2, 4, width_ratios=[2.5, 1, 1, 1])
    # Panel a: test sobre el mapa de decisión de la QNN; la línea discontinua es la regresión logística.
    ax = fig.add_subplot(grid[:, 0])
    bands = decision_map(ax, gx, gy, score, *parts[2], size=24)
    ax.contour(gx, gy, np.asarray(linear_score).reshape(gx.shape), levels=[0], colors=[TINTA], linewidths=1.3,
               linestyles="--")
    ax.set(xlabel="Componente principal 1 (estandarizada)", ylabel="Componente principal 2 (estandarizada)")
    handles = [Line2D([], [], color=TINTA, lw=1.7, label="Frontera de la QNN"),
               Line2D([], [], color=TINTA, lw=1.3, ls="--", label="Regresión logística"),
               Line2D([], [], ls="", marker="o", color=AZUL, mec="white", label="Dígito 0 (test)"),
               Line2D([], [], ls="", marker="^", color=NARANJA, mec="white", label="Dígito 1 (test)")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, 1.0), fontsize=8.4, ncols=2)
    ax.set_title("a · El PCA ya separa los dos dígitos", loc="left", pad=36)
    probability_bar(fig, bands, [ax], location="bottom", shrink=.6, pad=.03, aspect=30)
    # Paneles b y c: las dos direcciones del PCA son plantillas con signo sobre los 64 píxeles.
    top = np.abs(components).max()
    for k in (0, 1):
        ax = fig.add_subplot(grid[0, 1 + k])
        ax.imshow(components[k], cmap=CMAP_SIGNO, vmin=-top, vmax=top)
        ax.set(xticks=[], yticks=[])
        panel(ax, "bc"[k], f"CP{k + 1} · {100 * variance[k]:.1f} %")
    # Panel d: la varianza que no entra al circuito.
    ax = fig.add_subplot(grid[0, 3])
    kept = float(np.sum(variance))
    ax.bar([0], [kept], color=AZUL, width=.6)
    ax.bar([0], [1 - kept], bottom=[kept], color=tint(PIZARRA, .7), width=.6)
    ax.text(0, kept / 2, f"{100 * kept:.0f} %\nentra", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
    ax.text(0, kept + (1 - kept) / 2, f"{100 * (1 - kept):.0f} %\nse descarta", ha="center", va="center", color=TINTA, fontsize=9)
    ax.set(xticks=[], yticks=[], ylim=(0, 1), xlim=(-.6, .6))
    panel(ax, "d", "Varianza")
    # Fila inferior: ejemplos de test y, si los hay, los que la QNN clasifica mal.
    for k, (image, text) in enumerate(failures[:3]):
        ax = fig.add_subplot(grid[1, 1 + k])
        ax.imshow(image, cmap="Greys", vmin=0, vmax=16)
        ax.set(xticks=[], yticks=[])
        ax.set_xlabel(text, fontsize=8.6)
        if k == 0:
            panel(ax, "e", "Test")
    return fig
