"""Figuras y animaciones del Laboratorio 02 · Quantum Signal Lab.

Cada función recibe números ya calculados en el notebook y solo dibuja. El color sigue el
código del laboratorio: azul para índices de salida y probabilidades exactas, naranja para
frecuencias de mediciones repetidas, verde para fases y morado para los parámetros del problema
(el índice de entrada, el período y el número de bits).

Las funciones que terminan en ``_sweep`` o ``_slide`` preparan una animación: devuelven la
figura, la función ``update(frame)`` y la lista de fotogramas que espera ``show_animation``.
"""
from fractions import Fraction

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

from . import (AZUL, CMAP_AZUL, MORADO, NARANJA, PIZARRA, REJILLA, TINTA, VERDE,
               panel, reference_line, soft_grid, tint)

# Tonos claros de los colores semánticos para barras secundarias y fondos resaltados.
AZUL_CLARO, MORADO_CLARO = tint(AZUL, .62), tint(MORADO, .55)
GRIS = tint(PIZARRA, .55)


# --------------------------------------------------------------------------- utilidades comunes
def kernel(delta, size):
    """Forma cerrada de la Ec. (8): probabilidad de leer un punto de rejilla a distancia ``delta``.

    ``delta`` es la diferencia entre la fase y el punto, en vueltas, y ``size`` es M = 2**m.
    El cociente de senos cardinales evita la indeterminación 0/0 cuando ``delta`` es entero.
    """
    delta = (np.asarray(delta, dtype=float) + .5) % 1 - .5
    return (np.sinc(size * delta) / np.sinc(delta)) ** 2


def fraction_label(value, limit=64):
    """Escribir un número como fracción corta («3/8») cuando lo es, o con tres decimales."""
    fraction = Fraction(float(value)).limit_denominator(limit)
    if abs(float(fraction) - float(value)) > 1e-9:
        return f"{value:.3g}"
    return str(fraction.numerator) if fraction.denominator == 1 else f"{fraction.numerator}/{fraction.denominator}"


def phase_label(phase):
    """Rotular una fase como fracción binaria («3/8») si lo es, o con dos decimales («0.30»)."""
    fraction = Fraction(float(phase)).limit_denominator(64)
    binary = fraction.denominator & (fraction.denominator - 1) == 0 and abs(float(fraction) - phase) < 1e-12
    return fraction_label(phase) if binary else f"{phase:.2f}"


def _dials(ax, x, y, angles, radius=.105, color=VERDE, zorder=5):
    """Dibujar relojes de fase: un disco blanco y una flecha que apunta según el ángulo.

    El tamaño se fija en pulgadas, no en unidades de los datos; así la flecha conserva su
    dirección real (arriba significa +i) aunque los ejes tengan escalas distintas.
    """
    x, y, angles = np.atleast_1d(x), np.atleast_1d(y), np.atleast_1d(angles)
    # El área del marcador se mide en puntos al cuadrado: 72 puntos por pulgada.
    ax.scatter(x, y, s=(2 * radius * 72) ** 2, facecolors="white", edgecolors=tint(color, .35),
               linewidths=1, zorder=zorder)
    arrows = ax.quiver(x, y, np.cos(angles), np.sin(angles), angles="uv", pivot="middle", units="inches",
                       scale_units="inches", scale=1 / (1.7 * radius), width=.022, headwidth=3.4,
                       headlength=3.6, headaxislength=3.2, color=color, zorder=zorder + 1)
    # Las flechas viven dentro de los ejes: no deben empujar los márgenes de la figura.
    arrows.set_in_layout(False)


def _arrow(ax, tail, tip, color, width=1.8, head=9, zorder=4):
    """Flecha entre dos puntos en coordenadas de datos (para sumas punta con cola)."""
    ax.annotate("", xy=tip, xytext=tail, zorder=zorder,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=width, shrinkA=0, shrinkB=0,
                                mutation_scale=head))


def _chain(values):
    """Vértices de la suma punta con cola de una lista de números complejos."""
    return np.concatenate([[0], np.cumsum(values)])


def _lanes(segments, gap=.11):
    """Separar en carriles paralelos las flechas que se pisan sobre una misma recta.

    ``segments`` es una lista de pares (origen, destino) complejos. Cuando una flecha vuelve
    sobre otra anterior (por ejemplo +1 seguido de −1) se desplaza ``gap`` en perpendicular,
    de modo que la ida y la vuelta se vean como dos flechas y no como una sola línea.
    """
    placed, shifted = [], []
    for tail, tip in segments:
        direction = (tip - tail) / abs(tip - tail)
        # Orientar la recta de forma única: la ida y la vuelta comparten dirección canónica.
        if direction.real < -1e-9 or (abs(direction.real) < 1e-9 and direction.imag < 0):
            direction = -direction
        normal = 1j * direction
        offset = (tail * normal.conjugate()).real          # distancia de la recta al origen
        low, high = sorted([(tail * direction.conjugate()).real, (tip * direction.conjugate()).real])
        lane = 0
        while any(abs(direction - d) < 1e-6 and abs(offset - o) < 1e-6 and lane == used
                  and low < b - 1e-6 and a < high - 1e-6 for d, o, a, b, used in placed):
            lane += 1
        placed.append((direction, offset, low, high, lane))
        shifted.append((tail - lane * gap * normal, tip - lane * gap * normal))
    return shifted


# --------------------------------------------------------------------------- sección 1 · QFT
def qft_matrix(unitary, counts, column=3):
    """Tres lecturas de la QFT: tabla de flechas, producto F†F y número de compuertas.

    ``unitary`` es la matriz de la QFT; ``counts`` asocia a cada número de qubits n el recuento
    de compuertas de su circuito, ``{n: {"h": ..., "cp": ..., "swap": ...}}``; ``column`` es la
    columna que se resalta porque el apartado siguiente la factoriza.
    """
    size = len(unitary)
    fig, (ax_arrows, ax_gram, ax_gates) = plt.subplots(
        1, 3, figsize=(11.5, 3.95), layout="constrained", width_ratios=[1, 1, 1.1])

    # Panel a: cada entrada F[k, j] es una flecha de módulo 1/sqrt(N) y ángulo 2π jk/N.
    cols, rows = np.meshgrid(np.arange(size), np.arange(size))
    angles = np.angle(unitary)
    ax_arrows.add_patch(Rectangle((column - .5, -.5), 1, size, color=tint(MORADO, .8), zorder=0))
    ax_arrows.quiver(cols, rows, np.cos(angles), np.sin(angles), angles="uv", pivot="middle",
                     units="width", scale_units="width", scale=size / .72, width=.011,
                     headwidth=3.4, headlength=3.8, headaxislength=3.4, color=VERDE)
    ax_arrows.set(xlim=(-.5, size - .5), ylim=(size - .5, -.5), aspect="equal",
                  xticks=range(size), yticks=range(size))
    ax_arrows.set_xlabel("Columna j (entrada)", color=MORADO)
    ax_arrows.set_ylabel("Fila k (salida)", color=AZUL)
    ax_arrows.tick_params(length=0)
    panel(ax_arrows, "a", "Cada entrada gira jk/8 de vuelta")

    # Panel b: el producto F†F debe ser la identidad; se escribe cada valor redondeado.
    gram = abs(unitary.conj().T @ unitary)
    ax_gram.imshow(gram, cmap=CMAP_AZUL, vmin=0, vmax=1.35)
    for (row, col), value in np.ndenumerate(gram):
        ax_gram.text(col, row, f"{value:.0f}", ha="center", va="center", fontsize=8.5,
                     color="white" if value > .5 else PIZARRA)
    ax_gram.set(xticks=range(size), yticks=range(size), xlabel="Columna j", ylabel="Columna j′")
    ax_gram.tick_params(length=0)
    panel(ax_gram, "b", "F†F = I: columnas ortonormales")

    # Panel c: recuento medido en el circuito (marcadores) frente a las fórmulas (líneas).
    qubits = np.array(sorted(counts))
    fine = np.linspace(qubits.min(), qubits.max(), 200)
    series = [("cp", "Fases controladas  n(n−1)/2", VERDE, "o", fine * (fine - 1) / 2),
              ("h", "Hadamard  n", AZUL, "s", fine),
              ("swap", "SWAP  ⌊n/2⌋", PIZARRA, "^", None)]
    for key, label, color, marker, curve in series:
        if curve is None:
            # La parte entera es una escalera: se dibuja con peldaños, no con una curva suave.
            ax_gates.step(qubits, qubits // 2, where="post", color=color, lw=1.4, alpha=.7)
        else:
            ax_gates.plot(fine, curve, color=color, lw=1.4, alpha=.7)
        ax_gates.plot(qubits, [counts[n].get(key, 0) for n in qubits], marker, color=color, label=label)
    ax_gates.axvline(3, color=REJILLA, lw=6, zorder=0)
    ax_gates.annotate("n = 3", (3, ax_gates.get_ylim()[1] * .62), ha="center", fontsize=9, color=PIZARRA)
    ax_gates.set(xlabel="Qubits n", ylabel="Compuertas", xticks=qubits)
    ax_gates.legend(loc="upper left")
    soft_grid(ax_gates)
    panel(ax_gates, "c", "El costo crece como n²/2")
    return fig


def binary_clocks(unitary, highlight=3):
    """Relojes de la forma producto (Ec. 4): un reloj por qubit y por entrada j.

    La fila ℓ muestra la fase relativa del qubit ℓ, que gira j/2**ℓ de vuelta. La columna
    ``highlight`` se resalta y, a la derecha, se suman sus relojes para reconstruir F|j>.
    """
    size = len(unitary)
    qubits = size.bit_length() - 1
    # La fase de una amplitud con un solo bit activo revela el giro de ese qubit.
    phases = (np.angle(unitary / unitary[0:1, :]) / (2*np.pi)) % 1
    phases[np.isclose(phases, 1)] = 0
    fig, (ax_clock, ax_sum) = plt.subplots(1, 2, figsize=(11.5, 3.6), layout="constrained",
                                           width_ratios=[1.08, 1])

    # Panel a: rejilla de relojes; la columna resaltada es la entrada j que se factoriza.
    ax_clock.add_patch(Rectangle((highlight - .5, .45), 1, qubits + .1, color=tint(MORADO, .8), zorder=0))
    for level in range(1, qubits + 1):
        for j in range(size):
            turn = phases[2**(qubits-level), j]
            ax_clock.add_patch(Circle((j, level), .36, facecolor="white", edgecolor=tint(VERDE, .45), lw=1))
            _arrow(ax_clock, (j, level), (j + .33 * np.cos(2 * np.pi * turn), level - .33 * np.sin(2 * np.pi * turn)),
                   VERDE, width=1.7, head=8)
        ax_clock.text(size - .3, level, f"gira j/{2 ** level}", va="center", fontsize=9.5, color=VERDE)
    ax_clock.set(xlim=(-.6, size + 1.25), ylim=(qubits + .62, .38), aspect="equal",
                 xticks=range(size), yticks=range(1, qubits + 1))
    ax_clock.set_xticklabels([f"{j}\n{j:0{qubits}b}" for j in range(size)])
    ax_clock.set_yticklabels([f"ℓ = {level}" for level in range(1, qubits + 1)])
    ax_clock.set_xlabel("Entrada j (decimal y binario)", color=MORADO)
    ax_clock.tick_params(length=0)
    ax_clock.spines[["left", "bottom"]].set_visible(False)
    panel(ax_clock, "a", r"Cada qubit es un reloj: el qubit $\ell$ gira $j/2^{\ell}$ de vuelta")

    # Panel b: la amplitud de la salida k suma los relojes de los bits de k que valen 1.
    turns = [phases[2**(qubits-level), highlight] for level in range(1, qubits + 1)]
    for k in range(size):
        bits = f"{k:0{qubits}b}"
        total = phases[k, highlight]
        ax_sum.add_patch(Circle((k, 0), .36, facecolor="white", edgecolor=tint(AZUL, .45), lw=1))
        _arrow(ax_sum, (k, 0), (k + .33 * np.cos(2 * np.pi * total), .33 * np.sin(2 * np.pi * total)),
               VERDE, width=1.7, head=8)
        # Sobre el reloj, la fase resultante; debajo, los relojes del panel a que se suman.
        parts = [fraction_label(turn) for turn, bit in zip(turns, bits) if bit == "1"]
        ax_sum.text(k, .5, fraction_label(total), ha="center", va="bottom", fontsize=9.5, color=VERDE)
        ax_sum.text(k, -.5, "\n+ ".join(parts) if parts else "—", ha="center", va="top", fontsize=8.5,
                    color=PIZARRA, linespacing=1.2)
    ax_sum.set(xlim=(-.6, size - .4), ylim=(-1.75, 1.0), aspect="equal", xticks=range(size), yticks=[])
    ax_sum.set_xticklabels([f"{k}\n{k:0{qubits}b}" for k in range(size)])
    ax_sum.set_xlabel("Salida k (decimal y binario)", color=AZUL)
    ax_sum.tick_params(length=0)
    ax_sum.spines[["left", "bottom"]].set_visible(False)
    panel(ax_sum, "b", f"F|{highlight}⟩: cada salida k suma los relojes de sus bits en 1")
    return fig


def signal_spectrum(pairs, unitary):
    """Entrada, suma de flechas y salida de la QFT para cada señal (una fila por señal).

    ``pairs`` es una lista de ternas (nombre, amplitudes de entrada, amplitudes de salida).
    En las columnas exteriores la altura es el módulo y el reloj verde indica la fase; la
    columna central dibuja, para cada salida k, las flechas giradas puestas punta con cola
    (verde) y su suma (azul), que es la amplitud de salida sin el factor 1/sqrt(N).
    """
    size = len(pairs[0][1])
    fig, axes = plt.subplots(len(pairs), 3, figsize=(11.5, 3.05 * len(pairs)), layout="constrained",
                             width_ratios=[1, 1.42, 1], squeeze=False)
    letters = iter("abcdefghi")
    for row, (name, initial, final) in enumerate(pairs):
        ax_in, ax_sum, ax_out = axes[row]

        # Columnas exteriores: módulo como barra y fase como reloj sobre cada barra no nula.
        for ax, values, color, edge in [(ax_in, initial, MORADO_CLARO, MORADO), (ax_out, final, AZUL_CLARO, AZUL)]:
            alive = np.flatnonzero(abs(values) > 1e-9)
            ax.bar(alive, abs(values[alive]), width=.62, color=color, edgecolor=edge, linewidth=1)
            _dials(ax, alive, abs(values[alive]) + .125, np.angle(values[alive]))
            ax.set(xlim=(-.85, size - .15), xticks=range(size), ylim=(0, 1.1), yticks=[0, .25, .5, .75, 1])
            soft_grid(ax)
        ax_in.set_ylabel(r"Módulo $|a_j|$")
        ax_out.set_ylabel(r"Módulo $|b_k|$")
        ax_in.set_xlabel("Índice de entrada j", color=MORADO)
        ax_out.set_xlabel("Índice de salida k", color=AZUL)
        # Sobre cada pico de salida se escribe su probabilidad, el cuadrado del módulo.
        peaks = np.flatnonzero(abs(final) > 1e-9)
        for k in peaks:
            ax_out.text(k, abs(final[k]) + .25, f"P={abs(final[k]) ** 2:.2f}", ha="center", va="bottom",
                        fontsize=8.5, color=AZUL)
        panel(ax_in, next(letters), f"Señal {name}: entrada")

        # Columna central: una celda por salida k con la suma punta con cola de las flechas giradas.
        scale, columns, tall = .4, size // 2, 1.16
        for k in range(size):
            origin = complex(k % columns, -(tall + .08) * (k // columns))
            rotated = initial * unitary[k] * np.sqrt(size)
            vertices = _chain(rotated[abs(rotated) > 1e-9])
            total = vertices[-1]
            segments = list(zip(vertices[:-1], vertices[1:]))
            if abs(total) > 1e-9:
                segments.append((vertices[0], total))       # la suma ocupa su propio carril si se pisa
            segments = _lanes(segments)
            # Centrar el dibujo en su celda para que quepa sea cual sea su forma.
            ends = np.array(segments).ravel()
            center = (ends.real.max() + ends.real.min()) / 2 + 1j * (ends.imag.max() + ends.imag.min()) / 2
            place = lambda z: (origin.real + scale * (z - center).real, origin.imag - .17 + scale * (z - center).imag)
            ax_sum.add_patch(Rectangle((origin.real - .47, origin.imag - tall / 2), .94, tall, facecolor="white",
                                       edgecolor=REJILLA, lw=.8))
            for index, (tail, tip) in enumerate(segments):
                is_total = abs(total) > 1e-9 and index == len(segments) - 1
                _arrow(ax_sum, place(tail), place(tip), AZUL if is_total else VERDE,
                       width=2.6 if is_total else 1.5, head=11 if is_total else 7, zorder=3 if is_total else 4)
            # Cabecera de la celda: la salida k y la probabilidad que resulta de la suma.
            top = origin.imag + tall / 2 - .06
            ax_sum.text(origin.real - .42, top, f"k = {k}", fontsize=8.8, color=AZUL, va="top", weight="bold")
            ax_sum.text(origin.real - .42, top - .17, f"P = {abs(total) ** 2 / size:.2f}" if abs(total) > 1e-9 else "P = 0",
                        fontsize=8.6, color=AZUL if abs(total) > 1e-9 else PIZARRA, va="top")
        ax_sum.set(xlim=(-.5, columns - .5), ylim=(-1.5 * tall - .12, tall / 2 + .04), aspect="equal",
                   xticks=[], yticks=[])
        ax_sum.spines[["left", "bottom"]].set_visible(False)
        panel(ax_sum, next(letters), f"Señal {name}: flechas giradas y su suma")
        heights = sorted({round(abs(final[k]) ** 2, 3) for k in peaks})
        panel(ax_out, next(letters), f"{len(peaks)} picos" + (f" de probabilidad {fraction_label(heights[0])}" if len(heights) == 1 else ""))
    return fig


def phasor_sweep(signals, substeps=5, hold=2):
    """Animación: girar las flechas de cada señal al recorrer la salida k y construir el espectro.

    ``signals`` contiene (nombre, barrido de circuitos, salida QFT), una columna por señal. Para cada k
    entero el registro tiene una salida; entre dos enteros se dibujan ``substeps`` posiciones
    intermedias para ver cómo se deforma el polígono. ``hold`` repite los fotogramas de k entero
    para que se puedan leer. Devuelve (figura, update, fotogramas); cada fotograma es un valor de k.
    """
    size = len(signals[0][2])
    fine = signals[0][1][0]
    samples = (len(fine)-1) // size
    if samples % substeps:
        raise ValueError("Cada fotograma debe coincidir con un circuito del barrido.")
    frames = [k + step / substeps for k in range(size) for step in [0] * hold + list(range(1, substeps))] + [float(size)]

    fig, axes = plt.subplots(2, len(signals), figsize=(9, 5), layout="constrained", height_ratios=[1.75, 1],
                             squeeze=False)
    artists = []
    for col, (name, (_, states, curve), spectrum) in enumerate(signals):
        ax_sum, ax_out = axes[:, col]
        arrows = states[:, abs(states[0]) > 1e-9]
        count = arrows.shape[1]

        # Fila superior: flechas giradas punta con cola (verde) y su suma (azul).
        reach = np.concatenate([_chain(arrows[round(k*samples)]) for k in frames])
        pad = .18
        ax_sum.set(xlim=(reach.real.min() - pad, reach.real.max() + pad),
                   ylim=(reach.imag.min() - pad, reach.imag.max() + pad), aspect="equal", xticks=[], yticks=[])
        ax_sum.spines[["left", "bottom"]].set_visible(False)
        ax_sum.axhline(0, color=REJILLA, lw=.8, zorder=0)
        ax_sum.axvline(0, color=REJILLA, lw=.8, zorder=0)
        chain = ax_sum.quiver(np.zeros(count), np.zeros(count), np.ones(count), np.zeros(count), angles="xy",
                              scale_units="xy", scale=1, color=VERDE, width=.013, headwidth=3.6, headlength=4,
                              headaxislength=3.6, zorder=4)
        total = ax_sum.quiver([0], [0], [1], [0], angles="xy", scale_units="xy", scale=1, color=AZUL, width=.022,
                              headwidth=3.2, headlength=3.6, headaxislength=3.2, zorder=3)
        ax_sum.plot(0, 0, "o", ms=4.5, color=TINTA, zorder=5)

        # Fila inferior: la curva gris es |suma|²/N para k real; las barras, las salidas enteras.
        ax_out.plot(fine, curve, color=GRIS, lw=1.1, zorder=1)
        trace, = ax_out.plot([], [], color=AZUL, lw=1.6, zorder=3)
        bars = ax_out.bar(range(size + 1), np.zeros(size + 1), width=.5, color=AZUL_CLARO, edgecolor=AZUL,
                          linewidth=1, zorder=2)
        marker, = ax_out.plot([], [], "o", color=AZUL, ms=7, zorder=5)
        ax_out.set(xlim=(-.45, size + .45), ylim=(0, .62), xticks=range(size + 1))
        ax_out.set_xticklabels([str(k) for k in range(size)] + [f"{size}≡0"])
        ax_out.set_xlabel("Salida k", color=AZUL)
        ax_out.set_ylabel("Probabilidad P(k)")
        soft_grid(ax_out)
        artists.append((arrows, spectrum, curve, chain, total, trace, bars, marker, ax_sum, ax_out, name))

    def update(k):
        """Redibujar las dos señales para el valor de k del fotograma."""
        whole = abs(k - round(k)) < 1e-9
        status = "regreso a k = 0" if k == size else "salida del registro" if whole else "entre dos salidas"
        fig.suptitle(f"Índice k = {k:.1f}  ·  {status}",
                     x=.02, ha="left", fontsize=12)
        for col, (arrows, spectrum, curve, chain, total, trace, bars, marker, ax_sum, ax_out, name) in enumerate(artists):
            vertices = _chain(arrows[round(k*samples)])
            steps = np.diff(vertices)
            # Cada flecha empieza donde acaba la anterior; la azul une el origen con el final.
            chain.set_offsets(np.column_stack([vertices[:-1].real, vertices[:-1].imag]))
            chain.set_UVC(steps.real, steps.imag)
            total.set_UVC([vertices[-1].real], [vertices[-1].imag])
            probability = curve[round(k*samples)]
            seen = fine <= k + 1e-9
            trace.set_data(fine[seen], curve[seen])
            marker.set_data([k], [probability])
            # Solo las salidas enteras ya recorridas tienen barra.
            for index, bar in enumerate(bars):
                bar.set_height(abs(spectrum[index % size]) ** 2 if index <= k + 1e-9 else 0)
            panel(ax_sum, "ab"[col], f"Señal {name}: |suma|² / {size} = {probability:.2f}")
            panel(ax_out, "cd"[col], f"Señal {name}: espectro recorrido")

    return fig, update, frames


def period_sweep(combs):
    """Animación: un peine de período r y su espectro, con los picos previstos en múltiplos de N/r.

    ``combs`` es una lista de ternas (r, amplitudes de entrada, amplitudes de salida), una por
    fotograma. Las líneas verdes marcan las posiciones s·N/r de la Ec. (3a); las barras azules
    son los módulos calculados con la QFT. Devuelve (figura, update, fotogramas).
    """
    size = len(combs[0][1])
    fig, (ax_in, ax_out) = plt.subplots(2, 1, figsize=(9, 4.9), layout="constrained", height_ratios=[1, 1.55])

    def update(index):
        """Redibujar el peine y su espectro para el período del fotograma."""
        period, signal, transformed = combs[index]
        exact = size % period == 0
        # Panel a: módulos de la entrada; hay un pulso cada r posiciones.
        ax_in.clear()
        teeth = np.flatnonzero(abs(signal) > 1e-12)
        ax_in.vlines(teeth, 0, abs(signal[teeth]), color=MORADO, lw=2.2)
        ax_in.plot(teeth, abs(signal[teeth]), "o", color=MORADO, ms=4.5)
        ax_in.set(xlim=(-1, size), ylim=(0, .8), xlabel="Índice de entrada j", ylabel="Módulo")
        ax_in.xaxis.label.set_color(MORADO)
        panel(ax_in, "a", f"Entrada: un pulso cada r = {period} posiciones ({len(teeth)} pulsos)")
        # Panel b: módulos de salida y posiciones previstas s·N/r.
        ax_out.clear()
        for s in range(period):
            ax_out.axvline(s * size / period, color=VERDE, lw=1.1, ls="--", alpha=.8, zorder=1)
        ax_out.bar(range(size), abs(transformed), width=.82, color=AZUL, zorder=2)
        ax_out.set(xlim=(-1, size), ylim=(0, .8), xlabel="Índice de salida k", ylabel="Módulo")
        ax_out.xaxis.label.set_color(AZUL)
        soft_grid(ax_out)
        verdict = (f"r divide a {size}: {period} picos exactos de probabilidad 1/{period}" if exact
                   else f"r no divide a {size}: algunas líneas verdes caen entre índices")
        ax_out.text(.985, .93, verdict, transform=ax_out.transAxes, ha="right", va="top", fontsize=10,
                    color=AZUL if exact else NARANJA,
                    bbox=dict(boxstyle="round,pad=.35", facecolor="white", edgecolor=REJILLA))
        panel(ax_out, "b", f"Salida · separación ideal N/r = {size}/{period} = {size / period:.2f} posiciones")
        fig.suptitle(f"Período r = {period} posiciones", x=.02, ha="left", fontsize=12)

    return fig, update, list(range(len(combs)))


# --------------------------------------------------------------------------- sección 2 · QPE
def _phase_axis(ax, bits=None):
    """Eje horizontal común de las figuras de QPE: la fase estimada, de 0 a 1 vuelta."""
    ax.set(xlim=(-.045, 1.0), xticks=[0, .25, .5, .75, 1])
    ax.set_xticklabels(["0", "1/4", "1/2", "3/4", "1"])


def phase_grid(cases, columns=3):
    """Histogramas exactos de QPE frente a la forma cerrada, un panel por (fase, bits).

    ``cases`` es una lista de ternas (fase, bits, probabilidades). Las barras son la salida del
    circuito; la curva fina es la Ec. (8) evaluada en toda la vuelta y la línea verde, la fase.
    Todos los paneles comparten la escala vertical para poder comparar alturas.
    """
    rows = int(np.ceil(len(cases) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(11.5, 2.95 * rows), layout="constrained",
                             sharey=True, squeeze=False)
    fine = np.linspace(-.045, 1, 2400)
    for ax, letter, (phase, bits, probabilities) in zip(axes.flat, "abcdefghijkl", cases):
        size = len(probabilities)
        grid = np.arange(size) / size
        modes = np.flatnonzero(np.isclose(probabilities, probabilities.max(), atol=1e-9))
        # Barras claras para toda la distribución y oscuras para la moda (o las modas empatadas).
        ax.bar(grid, probabilities, width=.78 / size, color=AZUL_CLARO, zorder=2)
        ax.bar(grid[modes], probabilities[modes], width=.78 / size, color=AZUL, zorder=3)
        # La forma cerrada pasa por la punta de todas las barras: son muestras de una misma curva.
        ax.plot(fine, kernel(phase - fine, size), color=AZUL, lw=.9, alpha=.75, zorder=4)
        ax.axvline(phase, color=VERDE, ls="--", lw=1.6, zorder=5)
        ax.text(phase + .015, 1.1, f"φ = {phase_label(phase)}", color=VERDE, fontsize=9.5, va="top")
        # Altura de la moda: al lado si la barra llega arriba, encima en los demás casos.
        for k in modes:
            if probabilities[k] > .95:
                ax.text(grid[k] + .5 / size + .012, .93, f"{probabilities[k]:.2f}", fontsize=9, color=AZUL)
            else:
                ax.text(grid[k], probabilities[k] + .025, f"{probabilities[k]:.2f}", fontsize=9, color=AZUL,
                        ha="center", bbox=dict(facecolor="white", edgecolor="none", pad=.6, alpha=.85), zorder=6)
        _phase_axis(ax)
        ax.set_ylim(0, 1.13)
        soft_grid(ax)
        if len(modes) > 1:
            verdict = "empate entre " + " y ".join(f"{k}/{size}" for k in modes)
        elif probabilities.max() > 1 - 1e-9:
            verdict = f"una sola barra en {modes[0]}/{size}"
        else:
            verdict = f"pico en {modes[0]}/{size} y colas"
        panel(ax, letter, f"m = {bits} · {verdict}")
    for ax in axes[-1]:
        ax.set_xlabel("Fase estimada k/2ᵐ (vueltas)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Probabilidad")
    return fig


def grid_slide(phases, distributions, peak, mean_error, bits, mark=None):
    """Animación: la fase se desliza entre dos puntos de la rejilla y las barras se reparten.

    ``phases`` son las fases de los fotogramas y ``distributions`` sus probabilidades; ``peak``
    y ``mean_error`` son la altura de la moda y el error circular medio para cada fase, que se
    trazan a la derecha. ``mark`` señala una fase de interés con una línea de referencia.
    Devuelve (figura, update, fotogramas).
    """
    size = 2 ** bits
    grid = np.arange(size) / size
    fine = np.linspace(-.06, 1, 1600)
    fig = plt.figure(figsize=(9, 4.8), layout="constrained")
    spec = fig.add_gridspec(2, 2, width_ratios=[1.55, 1])
    ax_bars, ax_peak, ax_error = fig.add_subplot(spec[:, 0]), fig.add_subplot(spec[0, 1]), fig.add_subplot(spec[1, 1])

    # Elementos fijos de los paneles de la derecha: la curva completa en gris y las referencias.
    for ax, values in [(ax_peak, peak), (ax_error, mean_error)]:
        ax.plot(phases, values, color=GRIS, lw=1.2)
        ax.set_xlim(phases[0], phases[-1])
        ax.set_xticks([phases[0], (phases[0] + phases[-1]) / 2, phases[-1]])
        ax.set_xticklabels([phase_label(phases[0]), "punto medio", phase_label(phases[-1])])
        soft_grid(ax)
        if mark is not None:
            # Fase de interés de la clase: una línea punteada con su valor.
            ax.axvline(mark, color=VERDE, lw=1, ls=":")
            ax.annotate(f"{mark:.2f}", (mark, 0), xycoords=("data", "axes fraction"), xytext=(-3, 4),
                        textcoords="offset points", ha="right", fontsize=8.5, color=VERDE)
    ax_peak.set(ylim=(0, 1.08), ylabel="P(moda)")
    reference_line(ax_peak, 4 / np.pi ** 2, "4/π² ≈ 0.41")
    ax_error.set(ylim=(0, 1.25 * max(mean_error)), ylabel="Error medio (vueltas)", xlabel="Fase verdadera φ (vueltas)")
    ax_error.xaxis.label.set_color(VERDE)
    trace_peak, = ax_peak.plot([], [], color=AZUL)
    trace_error, = ax_error.plot([], [], color=AZUL)
    dot_peak, = ax_peak.plot([], [], "o", color=AZUL, ms=7)
    dot_error, = ax_error.plot([], [], "o", color=AZUL, ms=7)

    # Panel izquierdo: barras de la rejilla, forma cerrada y fase verdadera.
    bars = ax_bars.bar(grid, np.zeros(size), width=.78 / size, color=AZUL_CLARO, edgecolor=AZUL, linewidth=.8, zorder=2)
    envelope, = ax_bars.plot([], [], color=AZUL, lw=.9, alpha=.75, zorder=3)
    line = ax_bars.axvline(phases[0], color=VERDE, ls="--", lw=1.7, zorder=4)
    tag = ax_bars.text(phases[0], 1.1, "", color=VERDE, fontsize=10, va="top")
    ax_bars.set(xlim=(-.06, 1), ylim=(0, 1.13), xticks=grid, ylabel="Probabilidad")
    ax_bars.set_xticklabels([fraction_label(point) for point in grid])
    ax_bars.set_xlabel(f"Fase estimada k/{size} (vueltas)")
    soft_grid(ax_bars)

    def update(index):
        """Mover la fase al valor del fotograma y actualizar barras y trazas."""
        phase, probabilities = phases[index], distributions[index]
        top = probabilities.max()
        for bar, height in zip(bars, probabilities):
            bar.set_height(height)
            # La moda (o las dos modas empatadas) se pinta en azul pleno.
            bar.set_facecolor(AZUL if np.isclose(height, top, atol=1e-9) else AZUL_CLARO)
        envelope.set_data(fine, kernel(phase - fine, size))
        line.set_xdata([phase, phase])
        tag.set_position((phase + .015, 1.1))
        tag.set_text("φ")
        trace_peak.set_data(phases[:index + 1], peak[:index + 1])
        trace_error.set_data(phases[:index + 1], mean_error[:index + 1])
        dot_peak.set_data([phase], [peak[index]])
        dot_error.set_data([phase], [mean_error[index]])
        offset = abs(size * phase - round(size * phase))
        where = ("cae en la rejilla" if offset < 1e-9 else "equidista de dos puntos" if abs(offset - .5) < 1e-9
                 else "cae entre dos puntos")
        panel(ax_bars, "a", f"{size}φ = {size * phase:.2f}: la fase {where}")
        panel(ax_peak, "b", f"Altura del pico: {peak[index]:.2f}")
        panel(ax_error, "c", f"Error circular medio: {mean_error[index]:.3f}")
        fig.suptitle(f"Fase φ = {phase:.4f} vueltas · m = {bits} bits", x=.02, ha="left", fontsize=12)

    return fig, update, list(range(len(phases)))


def error_panels(rows, main=.30, titles=("Error de la moda", "Altura del pico", "Error medio de la distribución")):
    """Tres lecturas de una misma tabla de QPE: dónde cae la moda, cuánto mide y el error medio.

    ``rows`` son las filas de la tabla ``qpe`` (fase, bits, error_modal, p_max y error_medio).
    La fase ``main`` se dibuja en azul con sus valores; las demás, en gris, sirven de control.
    ``titles`` son los titulares de los tres paneles.
    """
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), layout="constrained")
    bits = sorted({row["bits"] for row in rows})
    fine = np.linspace(min(bits), max(bits), 100)
    specs = [("error_modal", "Error circular (vueltas)", "{:.4f}"), ("p_max", "P(moda)", "{:.4f}"),
             ("error_medio", "Error circular (vueltas)", "{:.4f}")]
    for ax, letter, title, (key, ylabel, fmt) in zip(axes, "abc", titles, specs):
        for phase in sorted({row["fase"] for row in rows}, reverse=True):
            group = sorted((row for row in rows if row["fase"] == phase), key=lambda row: row["bits"])
            is_main = np.isclose(phase, main)
            # Las resoluciones son discretas y puede haber tamaños de registro omitidos.
            ax.plot([row["bits"] for row in group], [row[key] for row in group],
                    marker="o" if is_main else "s", linestyle="none", color=AZUL if is_main else PIZARRA,
                    label=f"φ = {phase_label(phase)}", zorder=3 if is_main else 2)
            if is_main:
                # Cada punto de la fase principal lleva su valor para leerlo sin ir a la tabla.
                # El último rótulo se escribe a la derecha para dejar visible la cota.
                for row in group:
                    last = row is group[-1]
                    offset = (0, -15) if key == "error_modal" and row[key] > 0 else (0, 8)
                    ax.annotate(fmt.format(row[key]), (row["bits"], row[key]), xytext=(8, 4) if last else offset,
                                textcoords="offset points", ha="left" if last else "center", fontsize=8.8, color=AZUL)
        ax.set(xticks=range(min(bits), max(bits) + 1), xlim=(min(bits) - .5, max(bits) + 1),
               xlabel="Bits de fase m", ylabel=ylabel)
        ax.xaxis.label.set_color(MORADO)
        soft_grid(ax)
        panel(ax, letter, title)
    # Referencias teóricas: la cota de redondeo 1/2^(m+1) y el suelo 4/π² de la altura del pico.
    axes[0].plot(fine, .5 / 2 ** fine, color=PIZARRA, lw=1.1, ls=":", label="Cota de redondeo 1/2ᵐ⁺¹")
    reference_line(axes[1], 4 / np.pi ** 2, "4/π²")
    axes[1].set_ylim(0, 1.14)
    axes[0].set_ylim(-.004, 1.18 * max(row["error_modal"] for row in rows))
    axes[2].set_ylim(-.004, 1.18 * max(row["error_medio"] for row in rows))
    axes[0].legend(loc="upper right")
    return fig


def resolution_sweep(phase, exact, frequencies, metrics):
    """Animación: la misma fase leída con registros de m bits cada vez mayores.

    ``exact`` asocia a cada m las probabilidades exactas y ``frequencies`` las frecuencias medidas
    por semilla (una fila por semilla). ``metrics`` reúne, por cada m y en el mismo orden, las listas
    "exacto" (error circular medio exacto), "media" y "sd" (el mismo error estimado con las
    semillas), "moda" (altura del pico) y "cerca" (masa en los dos puntos que rodean a la fase).
    Devuelve (figura, update, fotogramas).
    """
    bits = sorted(exact)
    fine = np.linspace(-.03, 1, 4000)
    fig = plt.figure(figsize=(9, 4.9), layout="constrained")
    spec = fig.add_gridspec(2, 2, width_ratios=[1.5, 1])
    ax_bars, ax_error, ax_mass = fig.add_subplot(spec[:, 0]), fig.add_subplot(spec[0, 1]), fig.add_subplot(spec[1, 1])
    steps = np.array(bits, dtype=float)

    def update(index):
        """Dibujar el registro de bits[index] y las métricas acumuladas hasta ese tamaño."""
        m = bits[index]
        size = 2 ** m
        grid = np.arange(size) / size
        # Panel a: barras exactas, forma cerrada y frecuencias de las semillas (media y rango).
        ax_bars.clear()
        probabilities, measured = exact[m], np.asarray(frequencies[m])
        ax_bars.bar(grid, probabilities, width=.8 / size, color=AZUL_CLARO, zorder=2)
        ax_bars.bar(grid[probabilities.argmax()], probabilities.max(), width=.8 / size, color=AZUL, zorder=3)
        ax_bars.plot(fine, kernel(phase - fine, size), color=AZUL, lw=.7, alpha=.6, zorder=4)
        visible = measured.mean(axis=0) > .004
        ax_bars.errorbar(grid[visible], measured.mean(axis=0)[visible],
                         yerr=[(measured.mean(axis=0) - measured.min(axis=0))[visible],
                               (measured.max(axis=0) - measured.mean(axis=0))[visible]],
                         fmt="o", ms=3.6, color=NARANJA, elinewidth=1.2, capsize=2, zorder=6,
                         label=f"{len(measured)} semillas: media y rango")
        ax_bars.axvline(phase, color=VERDE, ls="--", lw=1.5, zorder=5)
        ax_bars.text(phase + .015, 1.07, f"φ = {phase_label(phase)}", color=VERDE, fontsize=9.5, va="top")
        _phase_axis(ax_bars)
        ax_bars.set(ylim=(0, 1.1), ylabel="Probabilidad", xlabel="Fase estimada k/2ᵐ (vueltas)")
        soft_grid(ax_bars)
        ax_bars.legend(loc="upper right", fontsize=8.8)
        panel(ax_bars, "a", f"{size} posiciones · paso 1/{size} · pico de altura {probabilities.max():.2f}")
        # Panel b: error circular medio, exacto y estimado, frente a la cota de redondeo.
        ax_error.clear()
        ax_error.plot(steps, .5 / 2 ** steps, color=PIZARRA, ls=":", lw=1.1, label="Cota modal 1/2ᵐ⁺¹")
        ax_error.plot(steps[:index + 1], metrics["exacto"][:index + 1], "o-", color=AZUL, label="Exacto")
        ax_error.errorbar(steps[:index + 1], metrics["media"][:index + 1], yerr=metrics["sd"][:index + 1], fmt="s",
                          ms=4.5, color=NARANJA, capsize=3, label="Media ± 1 DE", zorder=4)
        ax_error.set(yscale="log", ylim=(.002, .3), xlim=(bits[0] - .4, bits[-1] + .4), xticks=bits,
                     ylabel="Error medio (vueltas)")
        ax_error.legend(loc="lower left", fontsize=8, ncols=1, handlelength=1.6)
        soft_grid(ax_error)
        panel(ax_error, "b", f"Error medio: {metrics['exacto'][index]:.4f}")
        # Panel c: altura del pico y masa en los dos puntos vecinos, con sus suelos teóricos.
        ax_mass.clear()
        ax_mass.plot(steps[:index + 1], metrics["cerca"][:index + 1], "^-", color=AZUL, label="Dos puntos vecinos")
        ax_mass.plot(steps[:index + 1], metrics["moda"][:index + 1], "o--", color=AZUL, alpha=.75, label="Pico")
        ax_mass.axhline(8 / np.pi ** 2, color=PIZARRA, ls=":", lw=1.1)
        ax_mass.axhline(4 / np.pi ** 2, color=PIZARRA, ls=":", lw=1.1)
        ax_mass.set(ylim=(0, 1.08), xlim=(bits[0] - .4, bits[-1] + .4), xticks=bits, xlabel="Bits de fase m",
                    ylabel="Probabilidad")
        ax_mass.xaxis.label.set_color(MORADO)
        ax_mass.legend(loc="lower left", fontsize=8, handlelength=1.6)
        soft_grid(ax_mass)
        panel(ax_mass, "c", f"Masa junto a φ: {metrics['cerca'][index]:.2f}")
        fig.suptitle(f"Registro de m = {m} bits · {size - 1} usos de U por lectura", x=.02, ha="left", fontsize=12)

    return fig, update, list(range(len(bits)))
