"""Figuras y animaciones del Laboratorio 07 · Quantum Vision Lab.

Cada función recibe resultados ya calculados en el notebook y solo se ocupa de dibujarlos.
El color sigue el código del laboratorio: azul para la clase 0 y los valores exactos, naranja
para la clase 1 y las estimaciones con mediciones repetidas, verde para fases y correlaciones, y morado para
ángulos y parámetros entrenables. Los tres clasificadores heredan ese código: morado para la
QCNN (parámetros entrenables), pizarra para el circuito plano (el control) y verde para la
regresión logística (lee correlaciones).

Las funciones terminadas en ``_figure`` devuelven una figura estática. Las terminadas en
``_animation`` devuelven ``(fig, update, frames)``, listos para ``show_animation``.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

from . import (AZUL, CMAP_AZUL, CMAP_SIGNO, MARFIL, MORADO, NARANJA, ORO, PIZARRA, REJILLA, TINTA, VERDE,
               band, panel, reference_line, soft_grid, tint)

CLASS_COLORS = (AZUL, NARANJA)
CLASS_NAMES = ("Clase 0 · producto", "Clase 1 · pares CZ")
# Color, marcador y nombre corto de cada clasificador, en el orden de las tablas del laboratorio.
MODELS = {"Logística de observables": (VERDE, "^", "Logística"),
          "QCNN": (MORADO, "o", "QCNN"),
          "PQC plano": (PIZARRA, "s", "Circuito plano")}
BASES = ("XX", "ZZ", "XZ", "ZX")
BITSTRINGS = [format(k, "04b") for k in range(16)]
SUBSCRIPT = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def signed(value, digits=2):
    """Escribir un número con el signo menos tipográfico (−) y coma decimal, como en el texto."""
    text = f"{value:.{digits}f}"
    if float(text) == 0:
        text = text.replace("-", "")
    return text.replace("-", "−").replace(".", ",")


# --------------------------------------------------------------------------- 1 · familias
def _pair_map(ax, measured, ideal, pairs, diagonal):
    """Mapa de 4×4 de una correlación: medias medidas sobre la diagonal e ideales debajo."""
    matrix = np.full((4, 4), np.nan)
    for (i, j), mean, exact in zip(pairs, measured, ideal):
        # Cada par ocupa dos celdas simétricas: arriba el dato, abajo la predicción ideal.
        matrix[i, j], matrix[j, i] = mean, exact
    if diagonal:
        # Para XX y ZZ la diagonal vale 1 porque el cuadrado de una matriz de Pauli es la identidad.
        np.fill_diagonal(matrix, 1)
    cmap = CMAP_SIGNO.copy()
    cmap.set_bad(tint(PIZARRA, .86))
    image = ax.imshow(matrix, cmap=cmap, vmin=-1, vmax=1)
    for (row, col), value in np.ndenumerate(matrix):
        if np.isnan(value):
            continue
        # Los valores ideales son enteros; las medias medidas llevan dos decimales y negrita.
        text = signed(value) if row < col else f"{value:.0f}".replace("-0", "0")
        ax.text(col, row, text, ha="center", va="center", fontsize=8.5,
                fontweight="bold" if row < col else "normal",
                color="white" if abs(value) > .55 else TINTA)
    # Una escalera discontinua separa el triángulo de datos del triángulo de predicciones.
    ax.plot([-.5, .5, .5, 1.5, 1.5, 2.5, 2.5, 3.5], [.5, .5, 1.5, 1.5, 2.5, 2.5, 3.5, 3.5],
            color=PIZARRA, lw=.9, ls=(0, (3, 2)))
    ax.set(xticks=range(4), yticks=range(4), xticklabels=[f"q{k}" for k in range(4)],
           yticklabels=[f"q{k}" for k in range(4)])
    ax.tick_params(length=0, labelsize=8.5)
    for side in ax.spines.values():
        side.set_visible(False)
    return image


def families_figure(amplitudes, ideal_corr, mean_corr, pairs, spread):
    """Las dos familias: amplitudes con signo, histograma en Z y correlaciones de pares.

    amplitudes: amplitudes ideales de cada clase, con forma (2, 16).
    ideal_corr y mean_corr: correlaciones ideales y medias por clase de los estados perturbados,
    con forma (clase, base, par) y las bases en el orden XX, ZZ, XZ, ZX.
    pairs: los seis pares (i, j) en el orden de las columnas. spread: desviación s de las rotaciones.
    """
    fig = plt.figure(figsize=(11, 7.4), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 2.05])
    ax_amp, ax_prob = top.subplots(1, 2, width_ratios=[1.9, 1])
    positions = np.arange(16)

    # Panel a: amplitudes reales. La clase 1 tiene seis barras negativas: las cadenas en las que
    # exactamente uno de los dos pares vale 11.
    for cls, shift in ((0, -.2), (1, .2)):
        ax_amp.bar(positions + shift, amplitudes[cls], width=.38, color=CLASS_COLORS[cls], label=CLASS_NAMES[cls])
    ax_amp.axhline(0, color=PIZARRA, lw=.8)
    ax_amp.set(xticks=positions, ylim=(-.36, .46), ylabel="Amplitud ⟨z|ψ⟩", yticks=[-.25, 0, .25])
    ax_amp.set_xticklabels(BITSTRINGS, rotation=90, fontsize=8, family="monospace")
    ax_amp.legend(ncols=2, loc="upper left", borderaxespad=.2)
    soft_grid(ax_amp)
    panel(ax_amp, "a", "Las dos CZ cambian seis signos")

    # Panel b: al elevar al cuadrado, el signo desaparece y las dos clases dan 1/16.
    for cls, shift in ((0, -.2), (1, .2)):
        ax_prob.bar(positions + shift, amplitudes[cls]**2, width=.38, color=CLASS_COLORS[cls])
    reference_line(ax_prob, 1/16, "1/16")
    ax_prob.set(xticks=[0, 5, 10, 15], ylim=(0, .084), xlabel="Cadena z como entero", ylabel="P(z) = |⟨z|ψ⟩|²")
    soft_grid(ax_prob)
    panel(ax_prob, "b", "El histograma en Z no los ve")

    # Paneles c–f: una columna por correlación y una fila por clase.
    verdicts = ("solo la clase 0", "ninguna", "solo pares CZ", "solo pares CZ")
    axes = bottom.subplots(2, 4)
    for cls in (0, 1):
        for col, basis in enumerate(BASES):
            ax = axes[cls, col]
            image = _pair_map(ax, mean_corr[cls, col], ideal_corr[cls, col], pairs, diagonal=basis in ("XX", "ZZ"))
            if cls == 0:
                panel(ax, "cdef"[col], f"⟨{basis}⟩: {verdicts[col]}")
            if col == 0:
                ax.set_ylabel(CLASS_NAMES[cls], color=CLASS_COLORS[cls], fontweight="bold", fontsize=10.5)
    bar = bottom.colorbar(image, ax=axes, shrink=.82, pad=.015, ticks=[-1, -.5, 0, .5, 1], label="Valor esperado")
    bar.outline.set_visible(False)
    bottom.supxlabel(f"Sobre la escalera: media de los estados de entrenamiento (s = {signed(spread)} rad).   "
                     f"Debajo: valor ideal (s = 0).   Teoría: 1 → exp(−s²) = {signed(np.exp(-spread**2))}",
                     fontsize=9.5, color=PIZARRA)
    return fig


# --------------------------------------------------------------------------- 2 · circuitos
GATE_TEXT = {"RY": "RY", "RZ": "RZ", "IsingZZ": "ZZ", "IsingXX": "XX", "CRY": "RY"}
QCNN_BLOCKS = (("Convolución 1", 0, 4), ("Pooling 1", 4, 7), ("Convolución 2", 7, 11), ("Pooling 2", 11, 14))
FLAT_BLOCKS = (("Capa 1", 0, 2), ("Capa 2", 2, 4))


def _gate_box(ax, x, y, text, index, dead, size=.58, font=7.5):
    """Caja de una puerta con ángulo: morada si mueve la lectura, rayada si no la mueve."""
    style = (dict(facecolor="white", edgecolor=PIZARRA, hatch="////", linewidth=.9) if dead
             else dict(facecolor=tint(MORADO, .8), edgecolor=MORADO, linewidth=1.1))
    ax.add_patch(FancyBboxPatch((x - size/2, y - size/2), size, size, boxstyle="round,pad=0,rounding_size=.08",
                                zorder=3, **style))
    ax.text(x, y, text, ha="center", va="center", fontsize=font, color=TINTA, zorder=4,
            bbox=dict(facecolor="white", edgecolor="none", pad=.5) if dead else None)
    if index is not None:
        # El subíndice indica qué ángulo usa la puerta: dos cajas con el mismo número comparten peso.
        ax.text(x + size/2 + .02, y + size/2 + .03, f"θ{index + 1}".translate(SUBSCRIPT), ha="right", va="bottom",
                fontsize=font - 1, color=PIZARRA if dead else MORADO, zorder=4)


def draw_circuit(ax, layers, blocks, dead=(), readout=0, font=7.5, legend=True):
    """Dibujar el esquema de un circuito a partir de las capas que devuelve ``gate_layers``.

    blocks: tuplas (rótulo, primera capa, capa final excluida) que agrupan las capas en etapas.
    dead: índices de los ángulos que no cambian la lectura; sus cajas se dibujan rayadas.
    readout: wire que se mide al final. Un wire pasa a línea discontinua tras su última puerta.
    """
    count = len(layers)
    last = {wire: -1 for wire in range(4)}
    for level, layer in enumerate(layers):
        for _, wires, _ in layer["gates"]:
            for wire in wires:
                last[wire] = level
    # Fondos alternos y rótulos de las etapas (convolución, pooling o capa).
    for number, (label, start, stop) in enumerate(blocks):
        ax.add_patch(Rectangle((start + .5, -3.52), stop - start, 4.04, zorder=0, linewidth=0,
                               facecolor=MARFIL if number % 2 == 0 else tint(PIZARRA, .93)))
        ax.text((start + stop + 1) / 2, .74, label, ha="center", va="bottom", fontsize=font + 1.5,
                fontweight="bold", color=TINTA)
    # El estado de datos entra por la izquierda y ocupa los cuatro wires.
    ax.add_patch(FancyBboxPatch((-.02, -3.3), .34, 3.6, boxstyle="round,pad=0,rounding_size=.1", zorder=3,
                                facecolor=tint(AZUL, .86), edgecolor=AZUL, linewidth=1.1))
    ax.text(.15, -1.5, "|ψ⟩", ha="center", va="center", rotation=90, fontsize=font + 1.5, color=TINTA, zorder=4)
    for wire in range(4):
        y, stop = -wire, last[wire] + 1.45
        ax.text(-.14, y, f"q{wire}", ha="right", va="center", fontsize=font + 1.5, color=TINTA)
        end = count + .62 if wire == readout else stop
        ax.plot([.32, end], [y, y], color=TINTA, lw=1.15, zorder=1, solid_capstyle="butt")
        if wire != readout:
            # Tras su última puerta, el qubit sigue existiendo pero ya no interviene en la lectura.
            ax.plot([stop, count + 1.3], [y, y], color=tint(PIZARRA, .45), lw=1.0, ls=(0, (2, 2.5)), zorder=1)
    for level, layer in enumerate(layers):
        for name, wires, index in layer["gates"]:
            x = level + 1
            # En el plano las dos XX finales comparten capa. Separar sus conectores
            # para que la línea larga de (3, 0) no atraviese las cajas de (1, 2).
            if name == "IsingXX" and wires in ((1, 2), (3, 0)):
                x += -.22 if wires == (1, 2) else .22
            lifeless = index in dead
            if len(wires) == 2:
                # Las puertas de dos qubits unen sus wires con una línea vertical.
                ax.plot([x, x], [-wires[0], -wires[1]], color=PIZARRA if lifeless or name == "CNOT" else MORADO,
                        lw=1.5, zorder=2)
            if name in ("CRY", "CNOT"):
                control, target = wires
                ax.add_patch(Circle((x, -control), .085, color=TINTA, zorder=4))
                if name == "CNOT":
                    ax.add_patch(Circle((x, -target), .2, facecolor="white", edgecolor=TINTA, linewidth=1.2, zorder=3))
                    ax.plot([x - .2, x + .2], [-target, -target], color=TINTA, lw=1.2, zorder=4)
                    ax.plot([x, x], [-target - .2, -target + .2], color=TINTA, lw=1.2, zorder=4)
                else:
                    _gate_box(ax, x, -target, "RY", index, lifeless, font=font)
            else:
                for position, wire in enumerate(wires):
                    _gate_box(ax, x, -wire, GATE_TEXT[name], index if position == 0 else None, lifeless, font=font)
    # La lectura final: el valor esperado de Z en el único wire que queda activo.
    ax.add_patch(FancyBboxPatch((count + .62, -readout - .3), .7, .6, boxstyle="round,pad=0,rounding_size=.08",
                                facecolor=tint(AZUL, .86), edgecolor=AZUL, linewidth=1.2, zorder=3))
    ax.text(count + .97, -readout, "⟨Z⟩", ha="center", va="center", fontsize=font + 1, color=TINTA, zorder=4)
    ax.set(xlim=(-.55, count + 1.45), ylim=(-3.62, 1.32))
    ax.axis("off")


def circuits_figure(layers, jacobians, ranks):
    """Comparar la QCNN y el circuito plano: esquema, pesos compartidos y sensibilidad de la lectura.

    layers: {"QCNN": capas, "PQC plano": capas}, tal como las devuelve ``gate_layers``.
    jacobians: {nombre: matriz (estados, 12)} con las derivadas de la lectura respecto de cada ángulo.
    ranks: {nombre: rango de esa matriz}, el número de direcciones independientes.
    """
    fig = plt.figure(figsize=(11, 6.5), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.35], height_ratios=[1.12, 1])
    ax_qcnn, ax_flat, ax_bars = fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])
    # Una columna del jacobiano idénticamente nula señala un ángulo que no mueve la lectura.
    dead = {name: set(np.flatnonzero(np.abs(matrix).max(axis=0) < 1e-10)) for name, matrix in jacobians.items()}

    # Panel a: la QCNN repite el bloque θ1–θ6 en los dos pares y abandona un qubit en cada pooling.
    draw_circuit(ax_qcnn, layers["QCNN"], QCNN_BLOCKS, dead["QCNN"])
    panel(ax_qcnn, "a", "QCNN: el bloque θ₁–θ₆ se repite en dos pares y cada par conserva un qubit")
    # Panel b: el circuito plano gasta un ángulo por puerta y mide el mismo qubit.
    draw_circuit(ax_flat, layers["PQC plano"], FLAT_BLOCKS, dead["PQC plano"], font=8)
    panel(ax_flat, "b", f"Circuito plano: {len(dead['PQC plano'])} derivadas nulas")

    # Panel c: sensibilidad cuadrática media de la lectura a cada ángulo, sobre los estados de sondeo.
    positions = np.arange(12)
    for shift, name in ((-.2, "QCNN"), (.2, "PQC plano")):
        color, _, short = MODELS[name]
        strength = np.sqrt((jacobians[name]**2).mean(axis=0))
        ax_bars.bar(positions + shift, strength, width=.38, color=color,
                    label=f"{short} · rango {ranks[name]} de 12")
        # Una cruz marca los ángulos cuya derivada es exactamente cero en todos los estados.
        silent = sorted(dead[name])
        if silent:
            ax_bars.plot(positions[silent] + shift, np.full(len(silent), .03), "x", color=color, ms=7, mew=2, zorder=5)
    ax_bars.set(xticks=positions, xticklabels=[f"θ{k + 1}".translate(SUBSCRIPT) for k in positions],
                xlabel="Ángulo entrenable", ylabel="Sensibilidad RMS  |∂⟨Z₀⟩/∂θ|")
    ax_bars.plot([], [], "x", color=PIZARRA, ms=7, mew=2, ls="none", label="Derivada nula en las 24 sondas")
    ax_bars.set_ylim(0, 1.02)
    ax_bars.legend(loc="upper right")
    soft_grid(ax_bars)
    panel(ax_bars, "c", "Doce ángulos, menos direcciones útiles")
    return fig


# --------------------------------------------------------------------------- 3 · entrenamiento
def _model_style(name):
    """Color, marcador y nombre corto de un clasificador; admite el nombre abreviado «Logística»."""
    return MODELS["Logística de observables" if name.startswith("Logística") else name]


def training_figure(histories):
    """Curvas de ajuste de los dos circuitos: pérdida y exactitud de validación por época.

    histories: {"QCNN": filas, "PQC plano": filas}; cada fila es un diccionario con las claves
    epoca, loss_train, loss_val y accuracy_val, como las que guarda ``fit_classifier``.
    """
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 3.7), layout="constrained")
    for name, history in histories.items():
        color, marker, short = _model_style(name)
        epochs = [int(row["epoca"]) for row in history]
        # Panel a: línea continua para entrenamiento y discontinua para validación.
        ax_loss.plot(epochs, [row["loss_train"] for row in history], color=color, label=f"{short} · entrenamiento")
        ax_loss.plot(epochs, [row["loss_val"] for row in history], color=color, ls="--", lw=1.6, label=f"{short} · validación")
        # Panel b: la exactitud de validación sube en escalones porque solo hay 24 estados.
        accuracy = np.array([row["accuracy_val"] for row in history])
        ax_acc.step(epochs, 100*accuracy, where="mid", color=color, label=short)
        first = epochs[int(np.argmax(accuracy > .999))]
        ax_acc.plot(first, 100, marker, color=color, ms=8, mec="white", zorder=5)
        ax_acc.annotate(f"100 % desde la época {first}", (first, 100), xytext=(8, -15 if name == "QCNN" else -31),
                        textcoords="offset points", fontsize=9, color=color)
    # Una pérdida de ln 2 corresponde a responder 1/2 para todos los estados.
    ax_loss.axhline(np.log(2), color=PIZARRA, lw=1, ls=":")
    ax_loss.text(35, np.log(2) + .012, "azar: ln 2 ≈ 0,69", ha="right", va="bottom", fontsize=9, color=PIZARRA)
    ax_loss.set(xlabel="Época", ylabel="Entropía cruzada", ylim=(0, .86))
    ax_loss.legend(loc="upper right", bbox_to_anchor=(1, .8), fontsize=9)
    ax_acc.set(xlabel="Época", ylabel="Exactitud de validación (%)", ylim=(15, 108))
    ax_acc.legend(loc="lower right")
    for ax in (ax_loss, ax_acc):
        soft_grid(ax)
    panel(ax_loss, "a", "La pérdida baja hasta la última época")
    panel(ax_acc, "b", "La exactitud se satura mucho antes")
    return fig


def confusion_figure(labels, predictions):
    """Matrices de confusión en prueba, una por clasificador.

    labels: etiquetas verdaderas. predictions: {nombre del modelo: etiquetas predichas}.
    Las filas son la clase verdadera y las columnas la predicha; la diagonal son los aciertos.
    """
    fig, axes = plt.subplots(1, len(predictions), figsize=(9.6, 3.3), layout="constrained")
    for ax, letter, (name, predicted) in zip(axes, "abc", predictions.items()):
        counts = np.array([[np.sum((labels == true) & (predicted == guess)) for guess in (0, 1)] for true in (0, 1)])
        short = _model_style(name)[2]
        ax.imshow(counts, cmap=CMAP_AZUL, vmin=0, vmax=counts.sum(axis=1).max() * 1.25)
        for (row, col), value in np.ndenumerate(counts):
            ax.text(col, row, str(value), ha="center", va="center", fontsize=15, fontweight="bold",
                    color="white" if value > counts.max() / 2 else TINTA)
        ax.set(xticks=(0, 1), yticks=(0, 1), xlabel="Clase predicha", ylabel="Clase verdadera" if letter == "a" else "")
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
        panel(ax, letter, f"{short} · {np.trace(counts)} de {counts.sum()}")
    return fig


def readout_figure(learned, labels, thresholds, reference=None):
    """Pérdida por época y distribución de la lectura ⟨Z₀⟩ en prueba para los dos circuitos.

    learned: {nombre: (predicción, lecturas ⟨Z₀⟩ en prueba, historial)} de la semilla de clase.
    thresholds: {nombre: (umbral f* = −b/w, signo de w)} de la cabeza clásica.
    reference: {nombre: historial guardado} para comprobar que la ejecución reproduce la referencia.
    """
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.2), layout="constrained")
    bins = np.linspace(-1, 1, 21)
    for col, name in enumerate(("QCNN", "PQC plano")):
        _, expectation, history = learned[name]
        color, _, short = _model_style(name)
        epochs = [int(row["epoca"]) for row in history]
        ax = axes[0, col]
        if reference:
            # La referencia guardada va debajo, en gris ancho: si coincide, queda oculta por la curva nueva.
            ax.plot([row["epoca"] for row in reference[name]], [row["loss_val"] for row in reference[name]],
                    color=REJILLA, lw=6, label="Referencia guardada (validación)")
        ax.plot(epochs, [row["loss_train"] for row in history], color=color, label="Entrenamiento")
        ax.plot(epochs, [row["loss_val"] for row in history], color=color, ls="--", lw=1.6, label="Validación")
        best = int(np.argmin([row["loss_val"] for row in history]))
        ax.plot(epochs[best], history[best]["loss_val"], "o", color=color, ms=8, mec="white", zorder=5)
        ax.annotate(f"época elegida: {epochs[best]}", (epochs[best], history[best]["loss_val"]), xytext=(-8, 27),
                    textcoords="offset points", ha="right", fontsize=9, color=color)
        ax.set(xlabel="Época", ylabel="Entropía cruzada", ylim=(0, .86))
        ax.legend(loc="upper right")
        soft_grid(ax)
        panel(ax, "ab"[col], f"{short} · pérdida")
        # Fila inferior: histograma de la lectura por clase, antes de la cabeza clásica.
        ax = axes[1, col]
        top = 0
        for cls in (0, 1):
            counts, _, _ = ax.hist(expectation[labels == cls], bins=bins, alpha=.78, color=CLASS_COLORS[cls])
            # Rótulo directo sobre cada grupo de barras, en el color de su clase.
            ax.text(np.clip(np.median(expectation[labels == cls]), -.85, .85), counts.max() + .35, f"Clase {cls}", ha="center", va="bottom",
                    fontsize=9.5, fontweight="bold", color=CLASS_COLORS[cls])
            top = max(top, counts.max())
        threshold, sign = thresholds[name]
        # A un lado del umbral f* el logit es positivo (clase 1); el signo de w decide cuál.
        ax.axvline(threshold, color=TINTA, ls="--", lw=1.3)
        side = "izquierda" if sign < 0 else "derecha"
        ax.annotate(f"umbral f* = {signed(threshold)}\nclase 1 a la {side}", (threshold, 1), xycoords=("data", "axes fraction"),
                    xytext=(6, -6), textcoords="offset points", va="top", fontsize=8.8, color=TINTA)
        ax.set(xlabel="Lectura ⟨Z₀⟩ en prueba", ylabel="Estados", xlim=(-1.08, 1.08), ylim=(0, 1.5 * top))
        soft_grid(ax)
        panel(ax, "cd"[col], f"{short} · lectura por clase")
    return fig


# --------------------------------------------------------------------------- 3 · robustez
def transfer_figure(rows, total=48):
    """Aciertos de cada clasificador al crecer la perturbación, sin reentrenar (una semilla).

    rows: filas con las claves modelo, accuracy y spread, como las de la tabla de transferencia.
    total: número de estados evaluados en cada nivel.
    """
    fig, ax = plt.subplots(figsize=(8.8, 4.0), layout="constrained")
    names = list(dict.fromkeys(row["modelo"] for row in rows))
    final = {}
    for name in names:
        color, marker, short = _model_style(name)
        points = [row for row in rows if row["modelo"] == name]
        spreads = np.array([float(row["spread"]) for row in points])
        hits = np.rint([total * float(row["accuracy"]) for row in points]).astype(int)
        # El circuito plano va con marcador hueco para que se vea cuando coincide con la QCNN.
        ax.plot(spreads, hits, marker=marker, color=color, ms=9 if name == "PQC plano" else 7,
                mfc="white" if name == "PQC plano" else color, mew=1.8, zorder=3 if name == "PQC plano" else 4)
        final[name] = (spreads[-1], hits[-1], color, short)
    # Rótulos directos al final de cada línea, con los aciertos del último nivel.
    for name, (x, y, color, short) in final.items():
        ax.annotate(f"{short} · {y}", (x, y), xytext=(10, 0), textcoords="offset points", va="center",
                    fontsize=10, color=color, fontweight="bold")
    ax.annotate(f"los tres: {total} de {total}", (spreads[0], total), xytext=(10, 9), textcoords="offset points",
                fontsize=9.5, color=TINTA)
    ax.axvspan(spreads[0] - .06, spreads[0] + .06, color=MARFIL, zorder=0)
    ax.annotate("perturbación\nde entrenamiento", (spreads[0], 34.3), ha="center", va="bottom", fontsize=8.5, color=PIZARRA)
    ax.set(xticks=spreads, xticklabels=[signed(value) for value in spreads], xlim=(spreads[0] - .1, spreads[-1] + .34),
           ylim=(34, 50.2), yticks=range(36, 49, 3), xlabel="Desviación s de las rotaciones locales (rad)",
           ylabel=f"Aciertos de {total}")
    soft_grid(ax)
    ax.set_title("Un empate a 48 de 48 que se deshace al salir de la distribución de entrenamiento", loc="left")
    return fig


def seeds_figure(runs, level=1.1, example=42, total=48):
    """El estudio con cinco semillas: exactitud frente a la perturbación y detalle de un nivel.

    runs: filas del estudio con las claves seed, x (desviación s), series (modelo) y value (exactitud).
    level: nivel de perturbación que se detalla por semilla. example: semilla del ejemplo de clase.
    """
    fig, (ax_curve, ax_seed) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained", width_ratios=[1.25, 1])
    series = list(dict.fromkeys(row["series"] for row in runs))
    seeds = sorted({int(row["seed"]) for row in runs})
    levels = sorted({float(row["x"]) for row in runs})
    table = {name: np.array([[next(float(r["value"]) for r in runs if r["series"] == name and int(r["seed"]) == seed
                                   and float(r["x"]) == x) for x in levels] for seed in seeds]) for name in series}
    column = levels.index(level)
    for name in series:
        color, marker, short = _model_style(name)
        values = 100 * table[name]
        # Panel a: media de las cinco semillas con banda de ±1 desviación estándar muestral.
        band(ax_curve, levels, values.mean(axis=0), values.std(axis=0, ddof=1), color=color, label=short, marker=marker, ms=5)
        # Los marcadores huecos son la semilla del ejemplo de clase.
        ax_curve.plot(levels, values[seeds.index(example)], marker, color=color, mfc="white", ms=8, mew=1.6, ls="none", zorder=5)
        # Panel b: aciertos de cada semilla en el nivel elegido, y su media con barra de ±1 desviación.
        hits = total * table[name][:, column]
        ax_seed.plot(range(len(seeds)), hits, marker, color=color, ms=9, ls="none", zorder=4, label=short)
        ax_seed.errorbar(len(seeds) + .45 + .16 * (series.index(name) - 1), hits.mean(), yerr=hits.std(ddof=1), fmt=marker,
                         color=color, ms=8, capsize=3, lw=1.5)
    ax_curve.plot([], [], "o", color=TINTA, mfc="white", ms=8, mew=1.6, ls="none", label=f"Semilla {example} (ejemplo de clase)")
    ax_curve.axvline(level, color=PIZARRA, lw=1, ls=":")
    ax_curve.set(xticks=levels, xticklabels=[signed(x) for x in levels], xlabel="Desviación s de las rotaciones locales (rad)",
                 ylabel="Exactitud (%)", ylim=(50, 102))
    ax_curve.legend(loc="lower left")
    soft_grid(ax_curve)
    panel(ax_curve, "a", "La QCNN lidera en promedio a 1,10 rad")
    # Un trazo vertical une la QCNN con el circuito plano en cada semilla: su color indica quién gana.
    qcnn, flat = total * table["QCNN"][:, column], total * table["PQC plano"][:, column]
    for position, (a, b) in enumerate(zip(qcnn, flat)):
        ax_seed.plot([position, position], [a, b], color=MODELS["QCNN" if a > b else "PQC plano"][0], lw=2.2, alpha=.55, zorder=2)
    ax_seed.axvspan(-.42, .42, color=MARFIL, zorder=0)
    ax_seed.axvline(len(seeds) - .28, color=REJILLA, lw=1)
    ax_seed.set(xticks=[*range(len(seeds)), len(seeds) + .45], xticklabels=[*(str(seed) for seed in seeds), "media\n± d. e."],
                xlabel="Semilla de datos y de inicialización", ylabel=f"Aciertos de {total} con s = {signed(level)} rad",
                xlim=(-.55, len(seeds) + .95), ylim=(28.2, 48.8), yticks=range(30, 49, 3))
    ax_seed.legend(loc="lower left", ncols=3, columnspacing=1.0, handletextpad=.2, fontsize=8.8)
    soft_grid(ax_seed)
    wins = int(np.sum(qcnn > flat))
    panel(ax_seed, "b", f"La QCNN supera al plano en {wins} de {len(seeds)} semillas")
    return fig


def paired_transfer_figure(levels, seeds, accuracy):
    """Exactitud por modelo y brecha emparejada. Cada matriz tiene forma (semillas, niveles)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for name, values in accuracy.items():
        color, marker, short = _model_style(name)
        a.plot(levels, 100 * values.mean(axis=0), marker=marker, color=color, label=short)
    ticks = [signed(x) for x in levels]
    a.set(xlabel="Dispersión angular (rad)", ylabel="Exactitud media (%)", xticks=levels, xticklabels=ticks)
    panel(a, "a", "Transferencia sin reajustar pesos")
    soft_grid(a)
    a.legend(fontsize=9)

    # El blanco indica empate. Cada extremo usa el color del modelo que gana.
    delta = 100 * (accuracy["QCNN"] - accuracy["PQC plano"])
    limit = max(1, abs(delta).max())
    colors = [MODELS["PQC plano"][0], "white", MODELS["QCNN"][0]]
    cmap = LinearSegmentedColormap.from_list("diferencia", colors)
    b.imshow(delta, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
    b.set(xticks=range(len(levels)), xticklabels=ticks, xlabel="Dispersión angular (rad)",
          yticks=range(len(seeds)), yticklabels=seeds, ylabel="Semilla")
    panel(b, "b", "QCNN menos circuito plano (puntos porcentuales)")
    for (i, j), value in np.ndenumerate(delta):
        label = f"{value:+.1f}".replace(".", ",") if value else "0"
        b.text(j, i, label, ha="center", va="center",
               color="white" if abs(value) > .7 * limit else TINTA)
    return fig


def readings_animation(spreads, readings, labels, accuracy, reference_curves):
    """Tres lecturas fijas de los mismos estados mientras crece la perturbación.

    spreads: desviación s de cada fotograma. readings: {rótulo: (valores[fotograma, estado], clase alta)};
    «clase alta» es la clase que el umbral 1/2 asigna a las lecturas mayores que 1/2.
    labels: clase de cada estado. accuracy: {rótulo: exactitud por fotograma, en tanto por uno}.
    reference_curves: {rótulo: (malla de s, curva)} con la exactitud de otra muestra medida por los QNodes.
    Devuelve (fig, update, frames).
    """
    fig, (ax_strip, ax_acc) = plt.subplots(1, 2, figsize=(9, 4.6), layout="constrained", width_ratios=[1.2, 1])
    names, rows = list(readings), len(readings)
    colors = dict(zip(names, (TINTA, tint(PIZARRA, .3), VERDE)))
    # Altura fija de cada punto: una franja por lectura y un desplazamiento que solo evita que se tapen.
    jitter = np.random.default_rng(7).uniform(-.3, .3, size=len(labels))
    heights = np.concatenate([rows - 1 - row + jitter for row in range(rows)])
    base = np.tile([to_rgba(CLASS_COLORS[label]) for label in labels], (rows, 1))

    # Panel a: elementos fijos (franjas, umbral y leyenda) y una sola colección con todos los puntos.
    for row in range(rows):
        ax_strip.axhspan(rows - 1 - row - .42, rows - 1 - row + .42, color=MARFIL if row % 2 == 0 else "white", zorder=0)
    ax_strip.axvline(.5, ymax=.89, color=TINTA, ls="--", lw=1.2)
    ax_strip.text(.5, rows - .52, "umbral ½", ha="center", va="bottom", fontsize=9, color=TINTA)
    points = ax_strip.scatter(np.zeros(len(heights)), heights, s=27, linewidths=1.2, zorder=3)
    for cls in (0, 1):
        ax_strip.scatter([], [], s=27, color=CLASS_COLORS[cls], label=f"Clase {cls}")
    ax_strip.scatter([], [], s=27, facecolors="white", edgecolors=PIZARRA, linewidths=1.3, label="Fallo con el umbral")
    ax_strip.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncols=3, columnspacing=1.2, handletextpad=.2)
    ax_strip.set(xlim=(-1.08, 1.08), ylim=(-.5, rows - .2), yticks=range(rows), yticklabels=names[::-1],
                 xticks=[-1, -.5, 0, .5, 1], xticklabels=["−1", "−0,5", "0", "0,5", "1"], xlabel="Valor de la lectura")
    ax_strip.tick_params(axis="y", length=0, labelsize=11)
    for tick, name in zip(ax_strip.get_yticklabels(), names[::-1]):
        tick.set_color(colors[name])
        tick.set_fontweight("bold")

    # Panel b: la curva fina aproxima la media poblacional y la gruesa usa los estados del fotograma.
    lines, dots, texts = {}, {}, {}
    for row, name in enumerate(names):
        ax_acc.plot(reference_curves[name][0], 100 * reference_curves[name][1], color=colors[name], lw=1.1, ls=(0, (4, 2)))
        lines[name], = ax_acc.plot([], [], color=colors[name], lw=2.4)
        dots[name], = ax_acc.plot([], [], "o", color=colors[name], ms=7.5, mec="white", zorder=5)
        texts[name] = ax_acc.text(.05, .05 + .082 * (rows - 1 - row), "", transform=ax_acc.transAxes, fontsize=10.5,
                                  fontweight="bold", color=colors[name])
    ax_acc.text(.05, .05 + .082 * rows + .01, "grueso: estos 48 estados\nfino: otros 4 096 estados", transform=ax_acc.transAxes,
                fontsize=8.5, color=PIZARRA, va="bottom")
    # La línea de puntos marca la desviación con la que se generaron los datos de entrenamiento.
    ax_acc.axvline(.35, ymin=.44, color=PIZARRA, lw=1, ls=":")
    ax_acc.set(xlim=(0, spreads[-1] + .06), ylim=(30, 104), xticks=[0, .35, .7, 1.1, 1.5],
               xticklabels=["0", "0,35\nentrenamiento", "0,70", "1,10", "1,50"], xlabel="Desviación s (rad)", ylabel="Exactitud (%)")
    soft_grid(ax_acc)
    panel(ax_acc, "b", "Exactitud con el umbral ½")

    def update(frame):
        """Mover los puntos a sus lecturas del fotograma y alargar las curvas de exactitud."""
        values = np.concatenate([readings[name][0][frame] for name in names])
        # Regla común: una lectura mayor que 1/2 se asigna a la «clase alta» de esa lectura.
        right = np.concatenate([np.where(readings[name][0][frame] >= .5, readings[name][1], 1 - readings[name][1]) == labels
                                for name in names])[:, None]
        points.set_offsets(np.column_stack([values, heights]))
        # Acierto: punto relleno con el color de su clase. Fallo: punto hueco con el borde de su clase.
        points.set_facecolors(np.where(right, base, 1.))
        points.set_edgecolors(np.where(right, 1., base))
        for name in names:
            lines[name].set_data(spreads[:frame + 1], 100 * accuracy[name][:frame + 1])
            dots[name].set_data([spreads[frame]], [100 * accuracy[name][frame]])
            texts[name].set_text(f"{name} · {100 * accuracy[name][frame]:.0f} %")
        panel(ax_strip, "a", f"{len(labels)} estados · rotaciones con s = {signed(spreads[frame])} rad")

    return fig, update, len(spreads)


# --------------------------------------------------------------------------- 4 · quanvolution
CORNERS = ("↖", "↗", "↙", "↘")


def _channel_map(ax, values, filled=16, current=None, numbers=True, size=7.5):
    """Mapa de 4×4 de un canal; las celdas aún no visitadas por el filtro quedan en gris."""
    shown = np.where(np.arange(16).reshape(4, 4) < filled, values, np.nan)
    cmap = CMAP_SIGNO.copy()
    cmap.set_bad(tint(PIZARRA, .88))
    image = ax.imshow(shown, cmap=cmap, vmin=-1, vmax=1)
    if numbers:
        for (row, col), value in np.ndenumerate(shown):
            if not np.isnan(value):
                ax.text(col, row, signed(value, 1), ha="center", va="center", fontsize=size,
                        color="white" if abs(value) > .75 else TINTA)
    if current is not None:
        # Doble borde (blanco y oro) para que el parche activo se distinga sobre cualquier color.
        for color, width in (("white", 4.2), (ORO, 2.4)):
            ax.add_patch(Rectangle((current[1] - .5, current[0] - .5), 1, 1, fill=False, edgecolor=color, linewidth=width, zorder=5))
    ax.set(xticks=[], yticks=[])
    for side in ax.spines.values():
        side.set_visible(False)
    return image


def _digit(ax, image, current=None):
    """Imagen de 8×8 con la rejilla de parches de 2×2 y, si se indica, el parche activo resaltado."""
    ax.imshow(image, cmap="gray_r", vmin=0, vmax=1)
    for edge in (1.5, 3.5, 5.5):
        ax.axhline(edge, color=tint(ORO, .25), lw=.9)
        ax.axvline(edge, color=tint(ORO, .25), lw=.9)
    if current is not None:
        for color, width in (("white", 5), (ORO, 3)):
            ax.add_patch(Rectangle((2*current[1] - .5, 2*current[0] - .5), 2, 2, fill=False, edgecolor=color, linewidth=width, zorder=5))
    ax.set(xticks=[], yticks=[])
    for side in ax.spines.values():
        side.set_edgecolor(REJILLA)
        side.set_visible(True)


def quanvolution_figure(images, maps, digits):
    """Dígitos de 8×8 y sus cuatro canales de quanvolution, con la misma escala de color.

    images: imágenes normalizadas a [0, 1]. maps: un arreglo (4, 4, 4) por imagen con ⟨Z_j⟩ de cada parche.
    digits: la etiqueta de cada imagen, solo para rotularla.
    """
    fig, axes = plt.subplots(len(images), 5, figsize=(11, 4.6), layout="constrained")
    for row, (image, channels, digit) in enumerate(zip(images, maps, digits)):
        # Columna izquierda: la imagen de entrada con sus 16 parches.
        _digit(axes[row, 0], image)
        panel(axes[row, 0], "ab"[row], f"Dígito {digit}")
        for channel in range(4):
            # El canal j guarda la lectura del qubit j, cargado con el píxel de esa esquina del parche.
            mapped = _channel_map(axes[row, channel + 1], channels[:, :, channel])
            if row == 0:
                axes[row, channel + 1].set_title(f"Canal {channel} · píxel {CORNERS[channel]}", loc="left", fontsize=10.5)
    bar = fig.colorbar(mapped, ax=axes[:, 1:], shrink=.86, pad=.015, ticks=[-1, -.5, 0, .5, 1], label="Lectura ⟨Zⱼ⟩ del parche")
    bar.outline.set_visible(False)
    return fig


def quanvolution_animation(image, channels, digit):
    """El filtro de 2×2 recorre los 16 parches de un dígito y rellena los cuatro canales de salida.

    image: imagen de 8×8 normalizada a [0, 1]. channels: arreglo (4, 4, 4) con las lecturas de cada parche.
    El primer fotograma muestra la carga de cuatro píxeles. Después escribimos un parche por paso
    en los cuatro mapas a la vez. Devuelve (fig, update, frames).
    """
    fig = plt.figure(figsize=(9, 4.3), layout="constrained")
    grid = fig.add_gridspec(2, 4, width_ratios=[1.28, 1.62, .66, .66])
    ax_image, ax_circuit = fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[:, 1])
    ax_maps = [fig.add_subplot(grid[k // 2, 2 + k % 2]) for k in range(4)]
    frames = [(0, 0)] + [(patch, 1) for patch in range(16)]
    steps = ("Cuatro píxeles fijan cuatro ángulos", "Cuatro lecturas, una celda por canal")

    def update(frame):
        """Dibujar el parche activo, su paso por el circuito y el estado de los cuatro mapas."""
        patch, phase = frame
        row, col = divmod(patch, 4)
        # Los cuatro píxeles se aplanan por filas: ese orden asigna cada uno a un qubit.
        pixels = image[2*row:2*row + 2, 2*col:2*col + 2].ravel()
        ax_image.clear()
        _digit(ax_image, image, current=(row, col))
        ax_image.set_anchor("N")
        ax_image.set_xlabel("16 parches de 2×2 píxeles, sin solape", fontsize=9, color=PIZARRA)
        panel(ax_image, "a", f"Dígito {digit} · parche {patch + 1}/16")

        ax_circuit.clear()
        for column, text in zip((.36, 1.62, 3.0, 4.38, 5.55), ("píxel xⱼ", "RY(π·xⱼ)", "anillo CZ", "RY(π/3)", "⟨Zⱼ⟩")):
            ax_circuit.text(column, 3.74, text, ha="center", va="bottom", fontsize=8.6, color=PIZARRA)
        for wire in range(4):
            y = 3 - wire
            ax_circuit.plot([.75, 5.1], [y, y], color=TINTA, lw=1.1, zorder=1)
            ax_circuit.text(-.2, y, f"q{wire} {CORNERS[wire]}", ha="right", va="center", fontsize=9.5, color=TINTA)
            # Entrada: el píxel con su tono de gris y su intensidad normalizada.
            shade = str(1 - .92 * pixels[wire])
            ax_circuit.add_patch(Rectangle((0, y - .36), .72, .72, facecolor=shade, edgecolor=PIZARRA, linewidth=1, zorder=3))
            ax_circuit.text(.36, y, signed(pixels[wire]), ha="center", va="center", fontsize=9,
                            color="white" if pixels[wire] > .5 else TINTA, zorder=4)
            # Carga angular (morado): el píxel fija el ángulo de la primera rotación.
            _gate_box(ax_circuit, 1.62, y, "RY", None, False, size=.64, font=9)
            ax_circuit.text(1.62, y + .36, f"{signed(pixels[wire])}π", ha="center", va="bottom", fontsize=8.5, color=MORADO)
            # Rotación final fija de π/3 en todos los qubits.
            _gate_box(ax_circuit, 4.38, y, "RY", None, False, size=.64, font=9)
            # Salida: la lectura de cada qubit, vacía en el primer fotograma.
            value = channels[row, col, wire]
            face = CMAP_SIGNO((value + 1) / 2) if phase else "white"
            ax_circuit.add_patch(Rectangle((5.19, y - .36), .72, .72, facecolor=face, edgecolor=PIZARRA, linewidth=1, zorder=3))
            ax_circuit.text(5.55, y, signed(value) if phase else "?", ha="center", va="center", fontsize=8.3,
                            color="white" if phase and abs(value) > .75 else TINTA, zorder=4)
        # Anillo de CZ (verde: fases): 0–1, 1–2, 2–3 y 3–0, en el orden del aplanado por filas.
        for x, (a, b) in zip((2.62, 2.87, 3.12, 3.38), ((0, 1), (1, 2), (2, 3), (3, 0))):
            ax_circuit.plot([x, x], [3 - a, 3 - b], color=VERDE, lw=1.6, zorder=2)
            ax_circuit.plot([x, x], [3 - a, 3 - b], "o", color=VERDE, ms=5.5, zorder=3)
        ax_circuit.text(2.95, -.78, steps[phase], ha="center", va="center", fontsize=9.5, color=TINTA, fontweight="bold")
        ax_circuit.set(xlim=(-1.05, 6.05), ylim=(-1.05, 4.2))
        ax_circuit.axis("off")
        panel(ax_circuit, "b", "El mismo circuito en cada parche")

        for channel, ax in enumerate(ax_maps):
            ax.clear()
            _channel_map(ax, channels[:, :, channel], filled=patch + phase, current=(row, col), size=7.5)
            ax.set_title(("c · " if channel == 0 else "") + f"Canal {channel} {CORNERS[channel]}", loc="left", fontsize=10.5)

    return fig, update, frames
