"""Figuras y animaciones del Laboratorio 06 · Quantum Kernel Arena.

Cada función recibe resultados ya calculados en el notebook y solo se ocupa de dibujarlos.
El color sigue el código del laboratorio: azul para kernels, valores exactos y la clase 0;
naranja para etiquetas, estimaciones con disparos y la clase 1; verde para autovalores y fases;
morado para los parámetros del mapa y los multiplicadores que se optimizan.

Las funciones terminadas en ``_story`` devuelven ``(fig, update)``, listos para
``show_animation``. Las terminadas en ``_figure`` devuelven una figura estática. El resto
dibuja sobre unos ejes que recibe como primer argumento.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from . import (AZUL, CMAP_AZUL, CMAP_NARANJA, CMAP_SIGNO, MORADO, NARANJA, PIZARRA, REJILLA, TINTA,
               VERDE, label_bars, note, panel, reference_line, soft_grid, tint)

CLASS_COLORS, CLASS_MARKERS = (AZUL, NARANJA), ("o", "^")
PLANE_LABELS = ("Característica 1", "Característica 2")


# --------------------------------------------------------------------------- piezas comunes
def scatter_classes(ax, points, labels, size=20, alpha=1.0, zorder=3):
    """Dibujar puntos con el color y el marcador de su clase: círculo azul (0) y triángulo naranja (1)."""
    return [ax.scatter(*points[labels == cls].T, s=size, c=CLASS_COLORS[cls], marker=CLASS_MARKERS[cls],
                       edgecolors="white", linewidths=.4, alpha=alpha, zorder=zorder) for cls in (0, 1)]


def wipe(artists):
    """Borrar de la figura los artistas del fotograma anterior y vaciar la lista que los guarda."""
    for artist in artists:
        artist.remove()
    artists.clear()


def badge(ax, text, loc="lower left", size=8.6, color=TINTA):
    """Escribir una lectura corta en una esquina del panel, sobre un fondo blanco translúcido."""
    places = {"lower left": (.03, .035, "left", "bottom"), "upper left": (.03, .965, "left", "top"),
              "lower right": (.97, .035, "right", "bottom"), "upper right": (.97, .965, "right", "top")}
    x, y, ha, va = places[loc]
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=size, color=color, zorder=9,
            linespacing=1.35, bbox=dict(boxstyle="round,pad=.32", facecolor="white", edgecolor=REJILLA, alpha=.92))


def boundary(ax, gx, gy, score, points, labels, *, support=None, bound=None, margins=True,
             size=20, ylabel=True):
    """Función de decisión de un clasificador binario sobre la malla común.

    score contiene f(x) en cada nodo: f < 0 predice la clase 0 (fondo azul) y f > 0 la clase 1
    (fondo naranja). La línea continua es la frontera f = 0. Con margins=True el fondo se aclara
    dentro de la banda |f| < 1 y las líneas discontinuas marcan f = ±1, los bordes del margen.
    support son los índices de los vectores de soporte (anillo oscuro); bound, los que además
    tocan la cota α = C (anillo morado). Devuelve los artistas creados, para que una animación
    pueda borrarlos antes de dibujar el fotograma siguiente.
    """
    score = np.asarray(score, float).reshape(gx.shape)
    limit = max(1.5, np.abs(score).max() + .1)
    if margins:
        levels = [-limit, -1, 0, 1, limit]
        colors = [tint(AZUL, .70), tint(AZUL, .90), tint(NARANJA, .90), tint(NARANJA, .70)]
    else:
        levels, colors = [-limit, 0, limit], [tint(AZUL, .82), tint(NARANJA, .82)]
    drawn = [ax.contourf(gx, gy, score, levels=levels, colors=colors)]
    # Solo se trazan los niveles que la función alcanza dentro de la malla.
    edges = [level for level in (-1, 1) if score.min() < level < score.max()]
    if margins and edges:
        drawn.append(ax.contour(gx, gy, score, levels=edges, colors=[PIZARRA], linewidths=.9, linestyles="--"))
    if score.min() < 0 < score.max():
        drawn.append(ax.contour(gx, gy, score, levels=[0], colors=[TINTA], linewidths=1.6))
    drawn += scatter_classes(ax, points, labels, size=size)
    if support is not None:
        drawn.append(ax.scatter(*points[support].T, s=size * 2.9, facecolors="none", edgecolors=TINTA,
                                linewidths=.85, zorder=4))
    if bound is not None and len(bound):
        drawn.append(ax.scatter(*points[bound].T, s=size * 2.9, facecolors="none", edgecolors=MORADO,
                                linewidths=1.25, zorder=5))
    ax.set(xlim=(gx.min(), gx.max()), ylim=(gy.min(), gy.max()), xlabel=PLANE_LABELS[0],
           ylabel=PLANE_LABELS[1] if ylabel else "")
    return drawn


def frontier_length(gx, gy, score):
    """Longitud de la frontera f = 0 dentro de la malla: una medida de su irregularidad."""
    from contourpy import contour_generator

    lines = contour_generator(x=gx, y=gy, z=np.asarray(score, float).reshape(gx.shape)).lines(0.0)
    return float(sum(np.linalg.norm(np.diff(line, axis=0), axis=1).sum() for line in lines))


def matrix_panel(ax, matrix, cmap=CMAP_AZUL, vmin=0, vmax=1, split=None, ticks=True):
    """Dibujar una matriz de similitudes; split traza la separación entre las dos clases."""
    image = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    n = len(matrix)
    if split is not None:
        for draw in (ax.axhline, ax.axvline):
            draw(split - .5, color="white", linewidth=1.6)
            draw(split - .5, color=TINTA, linewidth=.6)
    ax.set_xticks(range(0, n, max(1, n // 4)) if ticks else [])
    ax.set_yticks(range(0, n, max(1, n // 4)) if ticks else [])
    ax.tick_params(length=2.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


# --------------------------------------------------------------------------- sección 1 · margen
def gamma_story(gx, gy, points, labels, sweep, marks=(0.3, 1.5)):
    """Animación de la frontera RBF al crecer γ con C fijo. Devuelve (fig, update).

    sweep es una lista con un diccionario por valor de γ: gamma, score (f en la malla), support
    (índices de los vectores de soporte), train y val (exactitudes). El panel a dibuja la frontera
    del fotograma. El panel b revela, hasta el γ actual, la exactitud de entrenamiento, la de
    validación y la fracción de ejemplos que son vectores de soporte. marks señala los dos
    valores de γ que compara la selección en validación.
    """
    fig, (ax_map, ax_curve) = plt.subplots(1, 2, figsize=(9, 4.4), layout="constrained",
                                           gridspec_kw={"width_ratios": [1, 1.15]})
    gammas = np.array([step["gamma"] for step in sweep])
    fraction = np.array([len(step["support"]) for step in sweep]) / len(labels)
    series = [("Exactitud en entrenamiento", np.array([step["train"] for step in sweep]), PIZARRA, "--"),
              ("Exactitud en validación", np.array([step["val"] for step in sweep]), NARANJA, "-"),
              ("Fracción de vectores de soporte", fraction, MORADO, "-")]
    # Panel b: ejes, referencias y leyenda se crean una vez; en cada fotograma solo cambian los datos.
    for mark in marks:
        ax_curve.axvline(mark, color=REJILLA, linewidth=1.2)
        ax_curve.text(mark, 1.115, f"γ = {mark:g}", ha="center", va="top", fontsize=8, color=PIZARRA)
    curves = [ax_curve.plot([], [], style, color=color, label=name, linewidth=2)[0] for name, _, color, style in series]
    heads = [ax_curve.plot([], [], "o", color=color, markersize=6)[0] for _, _, color, _ in series]
    cursor = ax_curve.axvline(gammas[0], color=TINTA, linewidth=.8)
    ax_curve.set(xscale="log", xlim=(gammas[0] * .8, gammas[-1] * 1.25), ylim=(0, 1.13),
                 yticks=np.linspace(0, 1, 6), xlabel="Ancho inverso del kernel, γ", ylabel="Proporción")
    soft_grid(ax_curve)
    ax_curve.legend(loc="lower left", fontsize=8.5)
    drawn = []

    def update(k):
        step = sweep[k]
        # Panel a: frontera, margen y vectores de soporte para el γ de este fotograma.
        wipe(drawn)
        drawn.extend(boundary(ax_map, gx, gy, step["score"], points, labels, support=step["support"], size=15))
        panel(ax_map, "a", f"γ = {step['gamma']:.3g} · {len(step['support'])} vectores de soporte")
        # Panel b: las tres curvas avanzan hasta el γ actual y el cursor marca dónde estamos.
        for curve, head, (_, values, _, _) in zip(curves, heads, series):
            curve.set_data(gammas[:k + 1], values[:k + 1])
            head.set_data([gammas[k]], [values[k]])
        cursor.set_xdata([gammas[k], gammas[k]])
        panel(ax_curve, "b", f"Validación: {100 * step['val']:.1f} %")

    return fig, update


def c_effect_figure(gx, gy, points, labels, cases, sweep, f1_table, c_grid, gamma_grid, chosen):
    """Efecto de la regularización C con el ancho del kernel fijo. Devuelve la figura.

    cases: un diccionario por valor de C con las claves C, score (f en la malla), support,
    en_cota, alphas y margen. Paneles a–c: frontera de cada caso, con anillo oscuro en los
    vectores de soporte libres y anillo morado en los que tocan la cota α = C.
    Panel d: multiplicadores α_i/C ordenados de mayor a menor. Panel e: número de vectores de
    soporte y anchura del margen al barrer C (sweep: C, soportes, en_cota, margen).
    Panel f: F1 de validación de los candidatos (f1_table, filas c_grid y columnas gamma_grid);
    chosen = (fila, columna) del candidato elegido.
    """
    fig = plt.figure(figsize=(10.5, 6.7), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1.08, 1])
    shades = [tint(MORADO, .55), tint(MORADO, .25), MORADO]
    # Fila superior: la misma malla y los mismos puntos; solo cambia C.
    for k, case in enumerate(cases):
        ax = fig.add_subplot(grid[0, k])
        boundary(ax, gx, gy, case["score"], points, labels, support=case["support"],
                 bound=case["en_cota"], size=17, ylabel=k == 0)
        if k:
            ax.set_yticklabels([])
        panel(ax, "abc"[k], f"C = {case['C']:g}: {len(case['en_cota'])} en la cota")
        ax.set_xlabel(f"Característica 1\n{len(case['support'])} soportes · margen {case['margen']:.2f}", fontsize=9.5)
    # Panel d: los α_i ordenados muestran la meseta en α = C y la cola de ceros.
    ax = fig.add_subplot(grid[1, 0])
    for case, color in zip(cases, shades):
        ordered = np.sort(case["alphas"])[::-1] / case["C"]
        ax.step(np.arange(1, len(ordered) + 1), ordered, where="mid", color=color, label=f"C = {case['C']:g}")
    ax.set(xlabel="Ejemplos ordenados por α", ylabel="Multiplicador relativo, α / C", ylim=(-.04, 1.12),
           xlim=(0, len(labels) + 1))
    reference_line(ax, 1, "cota α = C")
    soft_grid(ax)
    ax.legend(loc="center", bbox_to_anchor=(.55, .5))
    panel(ax, "d", "Meseta en la cota α = C")
    # Panel e: al crecer C se castigan más las violaciones: menos soportes y margen más estrecho.
    ax = fig.add_subplot(grid[1, 1])
    ax.plot(sweep["C"], sweep["soportes"], color=MORADO, label="Vectores de soporte")
    ax.plot(sweep["C"], sweep["en_cota"], "--", color=MORADO, label="En la cota α = C")
    ax.set(xscale="log", xlabel="Regularización, C", ylabel="Número de ejemplos", ylim=(0, len(labels) + 6))
    soft_grid(ax)
    twin = ax.twinx()
    twin.plot(sweep["C"], sweep["margen"], ":", color=PIZARRA, label="Margen 2/‖w‖")
    twin.set(yscale="log", ylabel="Anchura del margen, 2/‖w‖")
    twin.set_yticks([.5, 1, 2, 4], labels=["0.5", "1", "2", "4"])
    twin.minorticks_off()
    twin.spines["right"].set_visible(True)
    handles = ax.get_legend_handles_labels()[0] + twin.get_legend_handles_labels()[0]
    ax.legend(handles=handles, loc="upper right", fontsize=8.5)
    panel(ax, "e", "Más C, menos soportes")
    # Panel f: la selección no mira la figura, sino el F1 de validación de cada candidato.
    ax = fig.add_subplot(grid[1, 2])
    table = np.asarray(f1_table)
    ax.imshow(table, cmap=CMAP_NARANJA, vmin=table.min() - .08, vmax=table.max() + .02, aspect="auto")
    for (row, column), value in np.ndenumerate(table):
        ax.text(column, row, f"{value:.3f}", ha="center", va="center", fontsize=10.5, color=TINTA,
                fontweight="bold" if (row, column) == tuple(chosen) else "normal")
    ax.add_patch(Rectangle((chosen[1] - .5, chosen[0] - .5), 1, 1, fill=False, edgecolor=TINTA, linewidth=2.2))
    ax.set(xticks=range(len(gamma_grid)), xticklabels=[f"γ = {g:g}" for g in gamma_grid],
           yticks=range(len(c_grid)), yticklabels=[f"C = {c:g}" for c in c_grid])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    panel(ax, "f", "Decide el F1 de validación")
    return fig


# --------------------------------------------------------------------------- sección 2 · fidelidad
def gram_figure(outcomes, exact, eigenvalues, pair=(0, 1), tolerance=1e-8):
    """Una entrada del kernel, la matriz de Gram exacta del atlas y su espectro. Devuelve la figura.

    outcomes: probabilidades de los resultados 00, 01, 10 y 11 del circuito U†(z)U(x) para el par
    elegido (diccionario). Panel a: esas cuatro probabilidades; la barra azul de 00 es K(x, z) y
    el contorno discontinuo es el caso x = z, que vuelve siempre a 00. Panel b: matriz exacta con
    el par marcado y la separación entre clases. Panel c: autovalores en escala logarítmica;
    los que quedan por debajo de tolerance cuentan como cero.
    """
    fig, (ax_bar, ax_gram, ax_spec) = plt.subplots(1, 3, figsize=(10.5, 3.75), layout="constrained",
                                                   gridspec_kw={"width_ratios": [.92, 1.05, 1.03]})
    # Panel a: el kernel es la probabilidad de volver a 00.
    names = ["00", "01", "10", "11"]
    values = [outcomes[name] for name in names]
    ax_bar.bar(names, [1, 0, 0, 0], facecolor="none", edgecolor=PIZARRA, linestyle="--", linewidth=1.1,
               label="x = z: vuelve siempre")
    bars = ax_bar.bar(names, values, color=[AZUL] + [tint(PIZARRA, .55)] * 3, width=.62,
                      label="Entrada K[0,1]")
    label_bars(ax_bar, bars, fmt="{:.3f}")
    ax_bar.set(ylim=(0, 1.12), xlabel="Resultado de la medición", ylabel="Probabilidad")
    soft_grid(ax_bar)
    ax_bar.legend(loc="upper right", fontsize=8.5)
    panel(ax_bar, "a", f"K = P(00) = {values[0]:.3f}")
    # Panel b: cada casilla es un circuito distinto; el par elegido lleva un recuadro naranja.
    image = matrix_panel(ax_gram, exact, split=len(exact) // 2)
    for row, column in (pair, pair[::-1]):
        ax_gram.add_patch(Rectangle((column - .5, row - .5), 1, 1, fill=False, edgecolor=NARANJA, linewidth=2))
    ax_gram.set(xlabel="Índice del atlas", ylabel="Índice del atlas")
    bar = fig.colorbar(image, ax=ax_gram, shrink=.82, pad=.03, label="Fidelidad K")
    bar.outline.set_visible(False)
    panel(ax_gram, "b", "Gram exacta: dos bloques")
    # Panel c: el espectro ordenado; el suelo de la escala representa el cero numérico.
    ordered = np.sort(np.asarray(eigenvalues))[::-1]
    floor = 1e-18
    shown = np.clip(ordered, floor, None)
    index = np.arange(1, len(ordered) + 1)
    kept = ordered > tolerance
    ax_spec.plot(index, shown, color=tint(VERDE, .5), linewidth=1.3)
    ax_spec.plot(index[kept], shown[kept], "o", color=VERDE, label=f"{kept.sum()} autovalores > 10⁻⁸")
    ax_spec.plot(index[~kept], shown[~kept], "o", markerfacecolor="white", color=VERDE,
                 label=f"{(~kept).sum()} por debajo: cero numérico")
    ax_spec.set(yscale="log", ylim=(floor / 4, 40), xlabel="Autovalor (de mayor a menor)", ylabel="Autovalor λ",
                xticks=[1, 4, 8, 12, 16])
    ax_spec.axhline(tolerance, color=PIZARRA, linestyle="--", linewidth=1.2)
    ax_spec.text(1, tolerance * 3, "tolerancia 10⁻⁸", ha="left", va="bottom", fontsize=8.5, color=PIZARRA)
    soft_grid(ax_spec)
    ax_spec.legend(loc="lower left", fontsize=8.5)
    panel(ax_spec, "c", f"Rango {kept.sum()}, no {len(ordered)}")
    return fig


def estimate_figure(rows, draws, exact_value, shots, observed, exact_spectrum, sampled_spectrum):
    """Estimación de fidelidades con un número finito de disparos y su efecto en el espectro. Devuelve la figura.

    rows: filas de la tabla qke_shots (par, shots, exacta, estimada, ic95_inf, ic95_sup).
    Panel a: estimación (naranja) con su intervalo de Wilson frente al valor exacto (azul) y a la
    banda teórica K ± 1.96·√[K(1−K)/S]. Panel b: distribución del estimador del primer par con
    `shots` disparos: histograma de las repeticiones simuladas en draws (naranja) frente a la
    binomial (azul); observed es la estimación que obtuvimos. Panel c: autovalores ordenados
    de la matriz exacta y de la muestreada, en escala lineal cerca de cero y logarítmica lejos.
    """
    from scipy.stats import binom

    fig, (ax_ci, ax_hist, ax_spec) = plt.subplots(1, 3, figsize=(10.5, 3.9), layout="constrained")
    # Panel a: un grupo de tres presupuestos por par.
    budgets = np.geomspace(90, 2900, 60)
    for name in dict.fromkeys(row["par"] for row in rows):
        group = [row for row in rows if row["par"] == name]
        k = group[0]["exacta"]
        half = 1.959964 * np.sqrt(k * (1 - k) / budgets)
        ax_ci.fill_between(budgets, k - half, k + half, color=AZUL, alpha=.13, linewidth=0)
        ax_ci.plot(budgets[[0, -1]], [k, k], color=AZUL, linewidth=1.2)
        x = [row["shots"] for row in group]
        estimate = np.array([row["estimada"] for row in group])
        low = estimate - np.array([row["ic95_inf"] for row in group])
        high = np.array([row["ic95_sup"] for row in group]) - estimate
        ax_ci.errorbar(x, estimate, [np.maximum(low, 0), np.maximum(high, 0)], fmt="o", color=NARANJA,
                       capsize=3.5, markersize=5.5, linewidth=1.5)
        ax_ci.text(3100, k, f"par {name}", va="center", ha="left", fontsize=8.5, color=TINTA)
    ax_ci.plot([], [], color=AZUL, label="Exacta y banda teórica")
    ax_ci.errorbar([], [], [], fmt="o", color=NARANJA, capsize=3.5, label="Estimada · IC de Wilson")
    ax_ci.set(xscale="log", xlim=(84, 6800), ylim=(0, 1), xlabel="Disparos por par, S", ylabel="Fidelidad")
    ax_ci.set_xticks([128, 512, 2048], labels=["128", "512", "2048"])
    ax_ci.minorticks_off()
    soft_grid(ax_ci)
    ax_ci.legend(loc="center left", bbox_to_anchor=(0, .58), fontsize=8.5)
    panel(ax_ci, "a", "El intervalo se estrecha")
    # Panel b: cada repetición del experimento da un cociente distinto.
    counts = np.arange(0, shots + 1)
    lower, upper = binom.ppf([.0005, .9995], shots, exact_value).astype(int)
    window = counts[lower:upper + 1]
    observed_counts = np.rint(np.asarray(draws) * shots).astype(int)
    frequency = np.bincount(observed_counts, minlength=shots + 1)[lower:upper + 1] / len(draws)
    ax_hist.bar(window / shots, frequency, width=1 / shots, color=tint(NARANJA, .35), label=f"{len(draws)} repeticiones")
    ax_hist.plot(window / shots, binom.pmf(window, shots, exact_value), color=AZUL, marker=".", markersize=4,
                 linewidth=1.3, label="Binomial(S, K)")
    ax_hist.axvline(exact_value, color=AZUL, linestyle="--", linewidth=1.2)
    error = np.sqrt(exact_value * (1 - exact_value) / shots)
    top = binom.pmf(int(round(exact_value * shots)), shots, exact_value)
    ax_hist.annotate("", (exact_value - error, top * 1.12), (exact_value + error, top * 1.12),
                     arrowprops=dict(arrowstyle="<->", color=AZUL, linewidth=1.2))
    ax_hist.text(exact_value, top * 1.16, f"± error estándar = {error:.3f}", ha="center", va="bottom",
                 fontsize=8.5, color=AZUL)
    note(ax_hist, f"lote observado\n{int(round(observed * shots))} de {shots}", (observed, .01),
         (observed + 1.75 * error, top * .68))
    ax_hist.set(xlabel=f"Estimación con S = {shots}", ylabel="Probabilidad", ylim=(0, top * 1.42))
    soft_grid(ax_hist)
    ax_hist.legend(loc="upper right", fontsize=8.5)
    panel(ax_hist, "b", f"Binomial · {shots} disparos")
    # Panel c: el eje simétrico-logarítmico deja ver a la vez los negativos pequeños y los grandes.
    index = np.arange(1, len(exact_spectrum) + 1)
    negative = np.asarray(sampled_spectrum) < -1e-8
    ax_spec.axhspan(-1, 0, color=tint(NARANJA, .88), linewidth=0)
    ax_spec.axhline(0, color=TINTA, linewidth=.8)
    ax_spec.plot(index, exact_spectrum, "o-", color=AZUL, markersize=5, label="Exacta")
    ax_spec.plot(index, sampled_spectrum, "o-", color=NARANJA, markersize=5, label=f"{shots} disparos por par")
    ax_spec.plot(index[negative], np.asarray(sampled_spectrum)[negative], "o", markersize=9, markerfacecolor="none",
                 color=TINTA, linewidth=0)
    ax_spec.set(yscale="symlog", ylim=(-.5, 12), xlabel="Autovalor (de menor a mayor)", ylabel="Autovalor λ",
                xticks=[1, 4, 8, 12, 16])
    ax_spec.set_yscale("symlog", linthresh=.1, linscale=.9)
    ax_spec.set_yticks([-.1, 0, .1, 1, 10], labels=["−0.1", "0", "0.1", "1", "10"])
    ax_spec.minorticks_off()
    soft_grid(ax_spec)
    ax_spec.legend(loc="upper left", fontsize=8.5)
    panel(ax_spec, "c", f"{negative.sum()} autovalores bajo cero")
    return fig


def shots_story(exact, steps, rms, guide):
    """Animación de una matriz de Gram que acumula disparos. Devuelve (fig, update).

    steps: un diccionario por fotograma con shots, matrix (estimación), error (norma de Frobenius
    de la diferencia con la exacta) y lambda_min. Panel a: matriz estimada (naranja). Panel b:
    error entrada a entrada (azul si sobrestima, naranja si subestima). Panel c: en ejes
    logarítmicos, el error de Frobenius medido frente a la ley teórica rms(S), y la magnitud del
    autovalor mínimo frente a la guía guide(S), ambas proporcionales a 1/√S.
    """
    fig, (ax_est, ax_err, ax_law) = plt.subplots(1, 3, figsize=(9, 3.45), layout="constrained",
                                                 gridspec_kw={"width_ratios": [1, 1, 1.3]})
    shots = np.array([step["shots"] for step in steps])
    errors = np.array([step["error"] for step in steps])
    lowest = np.abs([step["lambda_min"] for step in steps])
    split = len(exact) // 2
    # Paneles a y b: las imágenes se crean una vez y después solo cambian sus datos.
    image_est = matrix_panel(ax_est, steps[0]["matrix"], cmap=CMAP_NARANJA, split=split, ticks=False)
    image_err = matrix_panel(ax_err, steps[0]["matrix"] - exact, cmap=CMAP_SIGNO, vmin=-.3, vmax=.3,
                             split=split, ticks=False)
    ax_err.set_xlabel("azul: sobrestima · naranja: subestima", fontsize=8.5)
    ax_est.set_xlabel("16 puntos del atlas", fontsize=8.5)
    # Panel c: leyes teóricas fijas y medidas que se van revelando.
    dense = np.geomspace(shots[0], shots[-1], 50)
    ax_law.plot(dense, rms(dense), color=AZUL, linewidth=1.6, label="Teoría ‖K̂ − K‖")
    ax_law.plot(dense, guide(dense), "--", color=VERDE, linewidth=1.4, label="Guía ∝ 1/√S")
    points_err, = ax_law.plot([], [], "o", color=NARANJA, markersize=4.5, label="Error de Frobenius")
    points_low, = ax_law.plot([], [], "s", color=VERDE, markersize=4, label="|λ mín| (negativo)")
    ax_law.set(xscale="log", yscale="log", xlim=(shots[0] * .75, shots[-1] * 1.35), ylim=(.008, 5),
               xlabel="Disparos por par, S", ylabel="Magnitud")
    soft_grid(ax_law, axis="both")
    ax_law.legend(loc="lower left", fontsize=8, ncols=1)

    def update(k):
        step = steps[k]
        image_est.set_data(step["matrix"])
        image_err.set_data(step["matrix"] - exact)
        panel(ax_est, "a", f"Estimada · S = {step['shots']}")
        panel(ax_err, "b", "Error K̂ − K")
        points_err.set_data(shots[:k + 1], errors[:k + 1])
        points_low.set_data(shots[:k + 1], lowest[:k + 1])
        panel(ax_law, "c", f"‖K̂ − K‖ = {step['error']:.3f} · λ mín = {step['lambda_min']:+.3f}")

    return fig, update


# --------------------------------------------------------------------------- sección 4 · alineación
def alignment_figure(matrices, titles, scores, identity):
    """Tres matrices de Gram del subconjunto de alineación y la traza del optimizador. Devuelve la figura.

    matrices: tres matrices con los ejemplos ordenados por etiqueta; titles: sus rótulos.
    scores: alineación de cada evaluación, en orden. identity: alineación de K = I, es decir
    1/√n, la referencia de un mapa en el que cada ejemplo solo se parece a sí mismo.
    """
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 3.05), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1, 1, 1.55]})
    # Paneles a–c: misma escala de color y misma permutación de ejemplos.
    for k, (ax, matrix, title) in enumerate(zip(axes[:3], matrices, titles)):
        image = matrix_panel(ax, matrix, split=len(matrix) // 2)
        ax.set_xlabel("Índice de entrenamiento")
        if k == 0:
            ax.set_ylabel("Índice de entrenamiento")
        else:
            ax.set_yticklabels([])
        panel(ax, "abc"[k], title)
    bar = fig.colorbar(image, ax=axes[:3], shrink=.82, pad=.02, label="Fidelidad K")
    bar.outline.set_visible(False)
    # Panel d: cada punto es una propuesta del optimizador; la línea guarda el mejor valor visto.
    ax = axes[3]
    scores = np.asarray(scores, float)
    evaluations = np.arange(1, len(scores) + 1)
    winner = scores.argmax()
    ax.plot(evaluations, scores, "o", color=tint(PIZARRA, .45), markersize=4.5, label="Evaluado")
    ax.step(evaluations, np.maximum.accumulate(scores), where="post", color=AZUL, label="Mejor hasta aquí")
    ax.plot(evaluations[winner], scores[winner], "o", color=MORADO, markersize=8, zorder=5,
            label=f"Evaluación {winner + 1}")
    reference_line(ax, identity, "K = I")
    ax.set(xlabel="Evaluación", ylabel="Alineación", xlim=(0, len(scores) + 1),
           ylim=(0, max(.42, scores.max() * 1.2)))
    soft_grid(ax)
    ax.legend(loc="lower right", fontsize=8.5)
    panel(ax, "d", f"De {scores[0]:.3f} a {scores.max():.3f}")
    return fig


# --------------------------------------------------------------------------- sección 5 · fronteras y comparación de modelos
def boundaries_figure(gx, gy, points, labels, cases, columns=3, height=3.7, size=15):
    """Fronteras de varios clasificadores sobre la malla común. Devuelve la figura.

    cases: un diccionario por panel con title y score (f en la malla). Claves opcionales:
    support (índices de los vectores de soporte), margins (False en modelos sin margen, como una
    red), badge (texto de la esquina), overlay (otra función de decisión, cuya frontera se
    superpone en verde discontinuo) y overlay_label (su rótulo en la leyenda).
    """
    rows = int(np.ceil(len(cases) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(10.5, height * rows), layout="constrained", squeeze=False)
    for k, (ax, case) in enumerate(zip(axes.flat, cases)):
        boundary(ax, gx, gy, case["score"], points, labels, support=case.get("support"),
                 margins=case.get("margins", True), size=size, ylabel=k % columns == 0)
        if k % columns:
            ax.set_yticklabels([])
        if k + columns < len(cases):
            ax.set_xlabel("")
            ax.set_xticklabels([])
        if "overlay" in case:
            other = np.asarray(case["overlay"], float).reshape(gx.shape)
            # La segunda frontera se dibuja encima: si coincide, tapa a la primera a trazos.
            if other.min() < 0 < other.max():
                ax.contour(gx, gy, other, levels=[0], colors=[VERDE], linewidths=2, linestyles="--")
            ax.plot([], [], color=TINTA, linewidth=1.6, label=case.get("base_label", "Frontera"))
            ax.plot([], [], "--", color=VERDE, linewidth=2, label=case.get("overlay_label", "Segunda interfaz"))
            ax.legend(loc="upper right", fontsize=8, bbox_to_anchor=(1, 1.01), handlelength=1.3, borderaxespad=.25)
        panel(ax, "abcdefgh"[k], case["title"])
        if case.get("badge"):
            ax.set_xlabel(PLANE_LABELS[0] + "\n" + case["badge"].replace("\n", " · "), fontsize=9)
    for ax in axes.flat[len(cases):]:
        ax.axis("off")
    return fig


def confusion_figure(truth, predictions):
    """Matrices de confusión de varios modelos sobre el mismo conjunto de prueba. Devuelve la figura.

    predictions: diccionario {modelo: predicción}. Las filas son la clase real y las columnas la
    predicha; la diagonal reúne los aciertos, que se cuentan bajo cada matriz.
    """
    from sklearn.metrics import confusion_matrix

    fig, axes = plt.subplots(1, len(predictions), figsize=(10.5, 2.85), layout="constrained")
    for k, (ax, (name, predicted)) in enumerate(zip(axes, predictions.items())):
        table = confusion_matrix(truth, np.asarray(predicted).astype(int), labels=[0, 1])
        ax.imshow(table, cmap=CMAP_AZUL, vmin=0, vmax=table.sum() / 2)
        for (row, column), value in np.ndenumerate(table):
            ax.text(column, row, str(value), ha="center", va="center", fontsize=13, fontweight="bold",
                    color="white" if value > table.sum() * .3 else TINTA)
        ax.set(xticks=[0, 1], yticks=[0, 1], xlabel=f"Clase predicha\n{np.trace(table)} de {table.sum()} aciertos")
        ax.set_ylabel("Clase real" if k == 0 else "")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        panel(ax, "abcdefgh"[k], name)
    return fig


def comparison_figure(rows, families, markers=("s", "^", "D", "v", "P")):
    """Exactitud de prueba de cada modelo en cada semilla, con media y desviación estándar. Devuelve la figura.

    rows: filas con seed, modelo y accuracy, como las de `compare_models`. families: diccionario
    {modelo: (familia, color)}. Cada símbolo es una semilla; el punto oscuro es la media y su
    barra abarca una desviación estándar muestral a cada lado.
    """
    names = list(dict.fromkeys(row["modelo"] for row in rows))
    seeds = list(dict.fromkeys(row["seed"] for row in rows))
    fig, ax = plt.subplots(figsize=(9.2, 4.3), layout="constrained")
    for i, name in enumerate(names):
        values = np.array([100 * row["accuracy"] for row in rows if row["modelo"] == name])
        mean, sd = values.mean(), values.std(ddof=1)
        color = families[name][1]
        ax.errorbar(mean, i - .21, xerr=sd, fmt="o", color=TINTA, capsize=4, markersize=7, linewidth=1.5, zorder=4)
        for k, value in enumerate(values):
            # Un pequeño desplazamiento vertical separa las semillas que empatan.
            ax.scatter(value, i + .15 + (k - (len(values) - 1) / 2) * .22, marker=markers[k], color=color, s=36,
                       edgecolors="white", linewidths=.5, zorder=3)
        ax.text(103.4, i, f"{mean:.1f} ± {sd:.1f}", va="center", ha="left", fontsize=9.5, color=TINTA)
    # Leyenda doble: forma para la semilla y color para la familia del modelo.
    handles = [plt.Line2D([], [], marker=markers[k], linestyle="", color=PIZARRA, label=f"semilla {seed}")
               for k, seed in enumerate(seeds)]
    for family, color in dict.fromkeys(families.values()):
        handles.append(plt.Line2D([], [], marker="o", linestyle="", color=color, label=family))
    handles.append(plt.Line2D([], [], marker="o", color=TINTA, label="media ± desviación estándar muestral"))
    ax.legend(handles=handles, loc="upper left", fontsize=8.5, ncols=2)
    ax.set_yticks(range(len(names)), names)
    ax.set(xlabel="Exactitud de prueba (%)", xlim=(66, 112), ylim=(len(names) - .45, -2.75),
           xticks=np.arange(70, 101, 5))
    ax.text(103.4, -.75, "media ± DE", ha="left", va="center", fontsize=8.5, color=PIZARRA)
    soft_grid(ax, axis="x")
    return fig


def paired_figure(seeds, fixed, aligned, added=(), markers=("s", "^", "D", "v", "P")):
    """Efecto emparejado de alinear el mapa, semilla a semilla. Devuelve la figura.

    fixed y aligned: exactitud de prueba (en %) del kernel fijo y del alineado en cada semilla.
    Panel a: una línea por semilla, del kernel fijo al alineado (azul si mejora, naranja si
    empeora, gris si empata). Panel b: diferencia alineado − fijo, con su media y una banda de
    ± un error estándar de esa media. added: semillas de un estudio posterior, con relleno blanco.
    """
    fixed, aligned = np.asarray(fixed, float), np.asarray(aligned, float)
    change = aligned - fixed
    colors = [AZUL if value > 1e-9 else NARANJA if value < -1e-9 else PIZARRA for value in change]
    fig, (ax_pair, ax_gain) = plt.subplots(1, 2, figsize=(9.2, 3.7), layout="constrained",
                                           gridspec_kw={"width_ratios": [1, 1.25]})
    # Panel a: emparejar conserva qué semilla gana y cuál pierde; el promedio lo oculta.
    for k, seed in enumerate(seeds):
        face = "white" if seed in added else colors[k]
        # Desplazar levemente los extremos empatados para que ningún marcador oculte a otro.
        ties = np.flatnonzero(np.isclose(aligned, aligned[k]))
        offset = .085 * (np.where(ties == k)[0][0] - (len(ties) - 1) / 2)
        ax_pair.plot([0, 1 + offset], [fixed[k], aligned[k]], color=colors[k], marker=markers[k], markerfacecolor=face,
                     markersize=7.5, linewidth=1.8, label=f"semilla {seed}: {change[k]:+.1f}")
    ax_pair.set(xlim=(-.35, 1.35), xticks=[0, 1], xticklabels=["QKE fijo", "QKE alineado"],
                ylabel="Exactitud de prueba (%)", ylim=(min(fixed.min(), aligned.min()) - 9, 100))
    soft_grid(ax_pair)
    ax_pair.legend(loc="lower center", fontsize=8.5, ncols=2)
    panel(ax_pair, "a", "Cada semilla, su propio par")
    # Panel b: la media y su error estándar resumen las diferencias emparejadas.
    mean, error = change.mean(), change.std(ddof=1) / np.sqrt(len(change))
    position = np.arange(len(seeds))
    bars = ax_gain.bar(position, change, color=[("white" if seed in added else color) for seed, color in zip(seeds, colors)],
                       edgecolor=colors, linewidth=1.6, width=.6)
    label_bars(ax_gain, bars, fmt="{:+.1f}")
    ax_gain.axhspan(mean - error, mean + error, color=tint(PIZARRA, .8), linewidth=0, zorder=0)
    ax_gain.axhline(mean, color=TINTA, linewidth=1.4, linestyle="--")
    ax_gain.axhline(0, color=TINTA, linewidth=.8)
    ax_gain.set(xticks=position, xticklabels=[str(seed) for seed in seeds], xlabel="Semilla",
                ylabel="Alineado − fijo (puntos porcentuales)", ylim=(min(change.min(), mean - error) - 4, max(change.max(), mean + error) + 4))
    soft_grid(ax_gain)
    panel(ax_gain, "b", f"Media {mean:+.2f} ± {error:.2f} p. p.")
    return fig


def validation_figure(scales, weights, scores, validation, trace):
    """Comparar la alineación y el F1 en una misma rejilla de mapas y situar la búsqueda de Powell."""
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), layout="constrained")
    best = np.unravel_index(scores.argmax(), scores.shape)
    winners = np.isclose(validation, validation.max())
    trajectory = np.array([params for params, _ in trace])
    # Las coordenadas representan el mismo circuito en ambos mapas de calor.
    for k, (values, cmap, title) in enumerate([(scores, CMAP_AZUL, "Alineación en 24 puntos"),
                                               (validation, CMAP_NARANJA, "F₁ en 40 puntos nuevos")]):
        ax = axes[k]
        heat = ax.pcolormesh(scales, weights, values, shading="nearest", cmap=cmap)
        fig.colorbar(heat, ax=ax, location="bottom", pad=.04, aspect=28, shrink=.86)
        # La estrella permite leer el F1 del mapa de máxima alineación.
        ax.plot(scales[best[1]], weights[best[0]], "*", ms=14, color=MORADO, mec="white", mew=.9, zorder=5)
        ax.set(xlabel="Escala s", ylabel="Peso w" if k == 0 else "", xticks=[.2, 1, 1.8, 2.5])
        panel(ax, "ab"[k], title)
    # Los parámetros propuestos por Powell pueden caer entre los nodos de la rejilla.
    axes[0].plot(*trajectory.T, ".-", color=TINTA, lw=.8, ms=4, alpha=.8)
    i, j = np.where(winners)
    axes[1].scatter(scales[j], weights[i], s=20, edgecolors=TINTA, facecolors="none", lw=1)
    # Cada punto representa un mapa. La recta indica la alineación de la identidad.
    ax = axes[2]
    ax.scatter(scores, validation, s=15, color=AZUL, alpha=.47, edgecolors="none")
    ax.plot(scores[best], validation[best], "*", ms=15, color=MORADO, mec="white", mew=.9)
    ax.scatter(scores[winners], validation[winners], s=25, facecolors="none", edgecolors=TINTA)
    ax.axvline(1 / np.sqrt(24), linestyle="--", lw=1.2, color=PIZARRA)
    ax.text(1 / np.sqrt(24) + .007, .04, "K = I", transform=ax.get_xaxis_transform(), fontsize=9)
    ax.set(xlabel="Alineación en entrenamiento", ylabel="F₁ de validación", ylim=(validation.min() - .04, 1.01))
    soft_grid(ax)
    panel(ax, "c", "Los máximos no coinciden")
    return fig


def lift_story(points, labels, models, rings, family):
    """Contrastar el precio de una violación y la elevación de dos círculos."""
    fig = plt.figure(figsize=(10.6, 4.25))
    left = fig.add_axes([.06, .16, .39, .72])
    right = fig.add_axes([.515, .08, .44, .84], projection='3d')
    gx, gy = np.meshgrid(np.linspace(-2.45, 2.45, 100), np.linspace(-1.55, 1.55, 72))
    grid = np.c_[gx.ravel(), gy.ravel()]
    a, b = np.meshgrid([-1.1, 1.1], [-1.1, 1.1])
    heights = (rings**2).sum(axis=1)
    fig.text(.73, .93, 'b   De dos círculos a dos alturas', ha='center', color=TINTA,
             fontsize=12, weight='bold')

    def update(i):
        left.clear()
        model = models[i]
        boundary(left, gx, gy, model.decision_function(grid), points, labels,
                 support=model.support_, size=61)
        left.scatter(*points[-1], marker='*', s=220, c=NARANJA, edgecolors=TINTA, zorder=7)
        panel(left, 'a', f'C = {model.C:.3f}  ·  {len(model.support_)} soportes')
        badge(left, f'Ancho = {2/np.linalg.norm(model.coef_):.2f}')
        right.clear()
        t = min(1., 1.25*i/(len(models)-1))
        right.view_init(elev=65-43*t, azim=-55+18*t)
        right.plot_surface(a, b, a*0+.6, color=VERDE, alpha=.18, shade=False)
        for cls in (0, 1):
            mask = family == cls
            right.scatter(*rings[mask].T, heights[mask]*t, marker=CLASS_MARKERS[cls],
                          color=CLASS_COLORS[cls], s=22, depthshade=False)
        right.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2), zlim=(0, 1.2), xticks=[-1,0,1],
                  yticks=[-1,0,1], zticks=[0,.6,1.2], xlabel='$x_0$', ylabel='$x_1$')
        right.tick_params(labelsize=8)
        right.text2D(.5, -.04, f'Altura = {t:.2f} × radio²   ·   plano en 0.60',
                     ha='center', transform=right.transAxes, color=TINTA)
    return fig, update


def return_story(atlas, path, returns, auxiliary):
    """Seguir un par de estados hasta que ambas preparaciones coincidan."""
    fig, axes = plt.subplots(1, 3, figsize=(11.1, 3.75), layout="constrained")
    left, center, right = axes
    scatter_classes(left, atlas, np.arange(len(atlas)) >= len(atlas)//2, alpha=.38)
    left.plot(*path.T, '--', color=PIZARRA, lw=1.1)
    left.scatter(*atlas[0], marker='*', s=200, color=AZUL, zorder=4)
    moving, = left.plot([], [], marker='o', ms=11, mfc='none', mec=MORADO, mew=2, zorder=5)
    left.set(xlabel='Característica 1', ylabel='Característica 2')
    panel(left, 'a', 'Acercar dos estados')
    bars = center.bar(['00', '01', '10', '11'], returns[0], color=[AZUL, PIZARRA, PIZARRA, PIZARRA])
    center.set(ylim=(0, 1.05), xlabel='Bits tras deshacer', ylabel='Probabilidad')
    panel(center, 'b', 'Retorno a cero')
    panel(right, 'c', 'Dos probabilidades')
    right.set(xlim=(0, 1), ylim=(0, 1.05), xlabel='Fracción del trayecto', ylabel='Probabilidad')
    steps = np.linspace(0, 1, len(path))
    lines = [right.plot([], [], color=color, label=label, lw=2)[0]
             for color, label in [(AZUL, 'Retorno · 00'), (NARANJA, 'Auxiliar · 0')]]
    right.legend(loc='lower right', fontsize=8.5)
    soft_grid(right)

    def update(i):
        moving.set_data([path[i, 0]], [path[i, 1]])
        for bar, height in zip(bars, returns[i]):
            bar.set_height(height)
        for line, probs in zip(lines, [returns, auxiliary]):
            line.set_data(steps[:i+1], probs[:i+1, 0])
    return fig, update
