"""Figuras y animaciones del Lab 01 · Quantum Playground.

Las funciones de este módulo solo dibujan: reciben estados, probabilidades o tablas que el
notebook ya calculó y los convierten en paneles. Así, cada celda conserva a la vista el cálculo
que enseña algo y delega aquí la geometría de la figura.

El color significa lo mismo que en las ecuaciones del laboratorio:

- azul      · |0⟩, el resultado +1, las poblaciones, los qubits de Alice y lo exacto;
- naranja   · |1⟩, el resultado −1, el qubit de Bob y lo estimado por muestreo;
- verde     · fases relativas y coherencias;
- morado    · parámetros (θ, α, p) y el estado |ψ⟩ que se prepara o se teletransporta.

En los histogramas de dos qubits el color indica cómo puntúa cada cadena en el correlador de
la Ec. (9): azul si los dos bits coinciden (+1) y naranja si difieren (−1).
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, Patch, Rectangle
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from ..foundations import bloch, measurement_distribution
from . import (AZUL, CMAP_SIGNO, MORADO, NARANJA, PIZARRA, REJILLA, TINTA, VERDE, label_bars,
               note, panel, reference_line, soft_grid, tint)

# Cadenas de dos bits en el orden de Qiskit (q1 a la izquierda, q0 a la derecha).
BITS = ["00", "01", "10", "11"]
# Color de cada cadena según su aportación al correlador: azul suma, naranja resta.
PARITY_COLORS = [AZUL, NARANJA, NARANJA, AZUL]
SUBSCRIPT = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def _number(value, digits=2):
    """Escribir un número con pocos decimales y sin el signo de un cero negativo."""
    return f"{0 if abs(value) < .5 * 10 ** -digits else value:.{digits}f}"


def _vector_text(vector):
    return "(" + ", ".join(_number(v) for v in vector) + ")"


# ----------------------------------------------------------------------------------------------
# Esfera de Bloch en proyección ortográfica
# ----------------------------------------------------------------------------------------------
# Ejes de la pantalla expresados en coordenadas de Bloch: la cámara mira desde una elevación de
# 30°, con +X hacia abajo a la izquierda, +Y hacia abajo a la derecha y +Z hacia arriba.
_SCREEN_X = np.array([-.8, .6, 0.])
_SCREEN_Y = np.array([-.3, -.4, np.sqrt(.75)])
_TOWARDS_VIEWER = np.cross(_SCREEN_X, _SCREEN_Y)
# Azimut del meridiano que la proyección muestra de perfil: sus puntos no tienen profundidad.
FRONT_AZIMUTH = float(np.arctan2(_SCREEN_X[1], _SCREEN_X[0]))
_CIRCLE = np.linspace(0, 2 * np.pi, 121)


def project(points):
    """Proyectar puntos de Bloch (..., 3) sobre la pantalla; devuelve x, y y profundidad."""
    points = np.asarray(points, float)
    return points @ _SCREEN_X, points @ _SCREEN_Y, points @ _TOWARDS_VIEWER


def bloch_path(ax, points, color=PIZARRA, lw=1.4, alpha=1., zorder=2):
    """Dibujar una curva en la esfera: continua por delante y discontinua por detrás."""
    x, y, depth = project(points)
    front = depth >= -1e-9
    ax.plot(np.where(front, x, np.nan), np.where(front, y, np.nan), color=color, lw=lw,
            alpha=alpha, solid_capstyle="round", zorder=zorder)
    if not front.all():
        ax.plot(np.where(front, np.nan, x), np.where(front, np.nan, y), color=color, lw=.75 * lw,
                alpha=.6 * alpha, ls=(0, (2.2, 2.2)), zorder=zorder)


def bloch_sphere(ax, kets=True, size=9):
    """Dibujar una esfera de Bloch vacía en el eje ax.

    kets rotula los extremos de los ejes con los autoestados |+⟩, |+i⟩, |0⟩ y |1⟩; con False se
    escriben solo las letras x, y, z. size es el tamaño de esos rótulos.
    """
    ax.set_aspect("equal")
    ax.set(xlim=(-1.3, 1.3), ylim=(-1.3, 1.3))
    ax.axis("off")
    # Contorno de la esfera unidad: es el horizonte visible desde cualquier dirección.
    ax.add_patch(Circle((0, 0), 1, fc=tint(PIZARRA, .945), ec=tint(PIZARRA, .45), lw=1.1, zorder=0))
    # Tres círculos máximos (ecuador y dos meridianos) dan la sensación de volumen.
    for axis in range(3):
        circle = np.roll([np.cos(_CIRCLE), np.sin(_CIRCLE), np.zeros_like(_CIRCLE)], axis, axis=0).T
        bloch_path(ax, circle, color=tint(PIZARRA, .55), lw=.85, zorder=1)
    # Ejes X, Y, Z con el nombre del autoestado +1 de cada Pauli en su extremo positivo.
    labels = ["|+⟩", "|+i⟩", "|0⟩"] if kets else ["x", "y", "z"]
    for axis in range(3):
        end = np.eye(3)[axis]
        x, y, _ = project(np.array([-end, end]))
        ax.plot(x, y, color=tint(PIZARRA, .4), lw=.8, zorder=1)
        ax.text(1.17 * x[1], 1.17 * y[1], labels[axis], ha="center", va="center", fontsize=size, color=PIZARRA)
    if kets:
        x, y, _ = project([0, 0, -1])
        ax.text(1.17 * x, 1.17 * y, "|1⟩", ha="center", va="center", fontsize=size, color=PIZARRA)


def bloch_arrow(ax, vector, color=MORADO, lw=2.6, shadow=False, ghost=False, zorder=5):
    """Dibujar un vector de Bloch desde el centro de la esfera.

    shadow añade la sombra del vector sobre el plano ecuatorial (ayuda a leer el ángulo φ).
    ghost lo dibuja fino y discontinuo: se usa para el estado objetivo de una comparación.
    """
    vector = np.asarray(vector, float)
    x, y, _ = project(vector)
    if shadow and np.hypot(*vector[:2]) > .03 and abs(vector[2]) > .03:
        # La sombra es la proyección (x, y, 0); el segmento vertical marca la altura z.
        sx, sy, _ = project([vector[0], vector[1], 0])
        ax.plot([0, sx, x], [0, sy, y], color=tint(color, .4), lw=1, ls=(0, (1.5, 1.8)), zorder=zorder - 1)
        ax.plot(sx, sy, "o", ms=3.2, color=tint(color, .4), zorder=zorder - 1)
    if np.linalg.norm(vector) < .06:
        # Un estado máximamente mezclado no tiene dirección: se dibuja como un punto en el centro.
        ax.plot(x, y, "o", ms=7, mfc="white" if ghost else color, mec=color, mew=1.6, zorder=zorder)
        return
    style = dict(arrowstyle="-|>", color=color, lw=1.4 if ghost else lw, mutation_scale=10 if ghost else 14,
                 shrinkA=0, shrinkB=0, ls=(0, (3, 2)) if ghost else "-")
    ax.annotate("", xy=(x, y), xytext=(0, 0), arrowprops=style, zorder=zorder)
    if not ghost:
        ax.plot(x, y, "o", ms=4.5, color=color, zorder=zorder)


# ----------------------------------------------------------------------------------------------
# Sección 1 · Un qubit: esfera, amplitudes y probabilidades sincronizadas
# ----------------------------------------------------------------------------------------------
def amplitude_plane(ax, amplitudes):
    """Dibujar las dos amplitudes como flechas en el plano complejo.

    α (amplitud de |0⟩) va en azul y β (amplitud de |1⟩) en naranja. El arco verde indica
    la fase relativa del estado actual, que puede diferir de la fase de preparación φ.
    """
    alpha, beta = np.asarray(amplitudes, complex)
    ax.set_aspect("equal")
    ax.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2))
    ax.axis("off")
    # Círculo unidad: ninguna amplitud puede salir de él porque |α|² + |β|² = 1.
    ax.add_patch(Circle((0, 0), 1, fc=tint(PIZARRA, .965), ec=REJILLA, lw=1))
    ax.plot([-1.1, 1.1], [0, 0], color=tint(PIZARRA, .4), lw=.8)
    ax.plot([0, 0], [-1.1, 1.1], color=tint(PIZARRA, .4), lw=.8)
    ax.text(1.18, -.05, "Re", ha="right", va="top", fontsize=8.5, color=PIZARRA)
    ax.text(.05, 1.18, "Im", ha="left", va="top", fontsize=8.5, color=PIZARRA)
    # arg(α*β) elimina la fase global. En los polos una amplitud se anula.
    phase = "no definida"
    if min(abs(alpha), abs(beta)) > 1e-12:
        relative = np.degrees(np.angle(alpha.conjugate() * beta))
        phase = _number(relative, 1).removesuffix(".0").replace("-", "−") + "°"
        if abs(relative) > 1:
            start = np.degrees(np.angle(alpha))
            # Matplotlib recorre los arcos en sentido antihorario, incluso si la fase es negativa.
            ax.add_patch(Arc((0, 0), .56, .56, angle=start, theta1=min(0, relative),
                             theta2=max(0, relative), color=VERDE, lw=2))
    ax.text(0, -1.7, f"Fase relativa {phase}", ha="center", va="top",
            fontsize=9.5, color=VERDE, fontweight="bold")
    # α se dibuja con anillo y β con punto para distinguirlas cuando coinciden.
    for value, color, ring in ((alpha, AZUL, True), (beta, NARANJA, False)):
        ax.plot([0, value.real], [0, value.imag], color=color, lw=2.4, solid_capstyle="round",
                zorder=3 if ring else 4)
        ax.plot(value.real, value.imag, "o", ms=11 if ring else 6, mfc="none" if ring else color,
                mec=color, mew=2, zorder=3 if ring else 4)


def probability_columns(ax, plus_one):
    """Dibujar, para cada base X, Y, Z, la probabilidad de +1 (azul) y de −1 (naranja) apiladas."""
    plus_one = np.clip(np.asarray(plus_one, float), 0, 1)
    bases = ["X", "Y", "Z"]
    # La primera serie contiene P(+1); la segunda completa cada columna hasta 1 con P(−1).
    ax.bar(bases, plus_one, color=AZUL, width=.56, label="resultado +1")
    ax.bar(bases, 1 - plus_one, bottom=plus_one, color=NARANJA, width=.56, label="resultado −1")
    for k, value in enumerate(plus_one):
        ax.text(k, 1.03, f"{value:.2f}", ha="center", va="bottom", fontsize=9.5, color=AZUL, fontweight="bold")
    ax.set(xlim=(-.6, 2.6), ylim=(0, 1.2), yticks=[0, .5, 1], ylabel="Probabilidad", xlabel="Base de medición")
    soft_grid(ax)


def qubit_axes(figsize=(10, 3.7)):
    """Crear la figura de tres paneles que usa qubit_view; devuelve (figura, ejes)."""
    fig = plt.figure(figsize=figsize, layout="constrained")
    grid = fig.add_gridspec(1, 3, width_ratios=[1.12, .92, 1.08])
    # El panel de barras se crea el último: así es siempre el último eje de la figura.
    return fig, [fig.add_subplot(grid[k]) for k in range(3)]


def qubit_view(amplitudes, axes=None, trail=None, gate=None, step=None):
    """Mostrar un estado de un qubit de tres formas sincronizadas.

    amplitudes  vector (α, β) del estado que se dibuja.
    axes        ejes creados con qubit_axes; si se omite se crea una figura nueva.
    trail       puntos de Bloch ya recorridos, para dejar la estela de una animación.
    gate        nombre de la compuerta ya aplicada (por ejemplo "H"); solo cambia los rótulos.
    step        texto corto que encabeza el primer panel (el paso de una animación).

    Panel a: vector de Bloch. Panel b: amplitudes en el plano complejo. Panel c: probabilidad de
    cada resultado al medir en X, Y y Z. Las tres vistas salen del mismo vector de amplitudes.
    """
    state = Statevector(np.asarray(amplitudes, complex))
    fig = None
    if axes is None:
        fig, axes = qubit_axes()
    sphere, plane, columns = axes
    for ax in axes:
        ax.clear()
    # Dos rutas independientes: las expectativas de Pauli dan el vector y los circuitos de
    # cambio de base dan las probabilidades. La Ec. (2) exige que coincidan.
    vector = bloch(state)
    plus_one = np.array([measurement_distribution(state, basis)[0] for basis in "XYZ"])
    if not np.allclose(plus_one, (1 + vector) / 2, atol=1e-9):
        raise ValueError("Las probabilidades no coinciden con (1 + r) / 2.")
    after = f" tras {gate}" if gate else ""
    # a) Esfera de Bloch con la sombra ecuatorial y, si se pide, la estela del recorrido.
    bloch_sphere(sphere)
    if trail is not None and len(trail) > 1:
        bloch_path(sphere, np.asarray(trail), color=tint(MORADO, .3), lw=2.2)
    bloch_arrow(sphere, vector, shadow=True)
    sphere.text(0, -1.42, "r = " + _vector_text(vector), ha="center", va="top", fontsize=9.5, color=MORADO)
    panel(sphere, "a", step or f"Vector de Bloch{after}")
    # b) Amplitudes: el módulo fija las barras de Z y la fase relativa decide X e Y.
    amplitude_plane(plane, state.data)
    for k, (name, value, color) in enumerate(zip("αβ", state.data, (AZUL, NARANJA))):
        sign = "−" if value.imag < -5e-3 else "+"
        plane.text(0, -1.3 - .2 * k, f"{name} = {_number(value.real)} {sign} {_number(abs(value.imag))} i",
                   ha="center", va="top", fontsize=9.5, color=color, fontweight="bold")
    panel(plane, "b", f"Amplitudes{after}")
    # c) Probabilidades por base; el título anuncia la base en la que el resultado es seguro.
    probability_columns(columns, plus_one)
    sure = [basis for basis, value in zip("XYZ", plus_one) if min(value, 1 - value) < 1e-9]
    panel(columns, "c", f"Resultado seguro en {' y '.join(sure)}" if sure else "±1 posibles en X, Y y Z")
    columns.legend(loc="upper center", bbox_to_anchor=(.5, -.24), ncol=2, fontsize=8.5, handlelength=1.2)
    return fig


def phase_curves(degrees, simulated, predicted):
    """Resumir la animación de la fase: P(+1) en X, Y y Z frente a φ, sin H y con H.

    degrees    fases de preparación φ en grados.
    simulated  {"sin H": matriz (fases, 3), "con H": ...} con P(+1) en X, Y, Z del simulador.
    predicted  mismas claves, con las curvas de las Ecs. (4a) y (5a) en una rejilla fina:
               cada valor es (grados, matriz).
    Las líneas son la teoría y los puntos la simulación; la curva plana está resaltada.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained", sharey=True)
    styles = {"X": "-", "Y": (0, (4, 2)), "Z": (0, (1, 1.4))}
    for ax, letter, (name, values) in zip(axes, "ab", simulated.items()):
        fine, curves = predicted[name]
        flat = [basis for k, basis in enumerate("XYZ") if np.ptp(curves[:, k]) < 1e-9]
        for k, basis in enumerate("XYZ"):
            # La base que no ve la fase se dibuja en tinta gruesa; las que oscilan, en azul.
            color, width = (TINTA, 3) if basis in flat else (AZUL, 1.8)
            ax.plot(fine, curves[:, k], color=color, lw=width, ls=styles[basis])
            ax.plot(degrees, values[:, k], "o", ms=4.2, color=color)
            # Rótulo directo en el punto donde las tres curvas están más separadas.
            where = np.argmin(np.abs(fine - {"X": 180, "Y": 262, "Z": 20}[basis]))
            ax.annotate(basis, (fine[where], curves[where, k]), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=10.5, fontweight="bold", color=color,
                        bbox=dict(fc="white", ec="none", pad=1))
        ax.set(xlim=(0, 360), ylim=(-.06, 1.14), xticks=range(0, 361, 90), xlabel="Fase de preparación φ (°)")
        ax.xaxis.label.set_color(VERDE)
        soft_grid(ax)
        panel(ax, letter, f"{name}: la fase no se ve en {flat[0]}" if flat else name)
    axes[0].set_ylabel("Probabilidad del resultado +1")
    return fig


# ----------------------------------------------------------------------------------------------
# Sección 2 · Bell frente a una mezcla correlacionada
# ----------------------------------------------------------------------------------------------
def bell_steps(stages, local, titles):
    """Seguir la preparación del par de Bell operación por operación.

    stages  vectores de estado tras cada etapa (cadenas en orden q1 q0).
    local   por etapa, los vectores de Bloch de q0 y de q1 vistos por separado.
    titles  rótulo corto de cada etapa.

    Fila superior: histograma en Z con la amplitud escrita dentro de cada barra. Fila inferior:
    esfera de Bloch de cada qubit por separado; |r| = 0 indica el estado I/2.
    """
    fig = plt.figure(figsize=(10, 5.3), layout="constrained")
    grid = fig.add_gridspec(2, 6, height_ratios=[1.15, 1])
    for k, (state, vectors, title) in enumerate(zip(stages, local, titles)):
        ax = fig.add_subplot(grid[0, 2 * k:2 * k + 2])
        bars = ax.bar(BITS, state.probabilities(), color=PARITY_COLORS, width=.62)
        label_bars(ax, bars, size=9.5, min_height=1e-9)
        for bar, amplitude in zip(bars, state.data):
            if abs(amplitude) > 1e-9:
                # La amplitud conserva el signo que la probabilidad pierde al elevar al cuadrado.
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() / 2, f"{amplitude.real:+.2f}",
                        ha="center", va="center", fontsize=9, color="white", fontweight="bold")
        ax.set(ylim=(0, 1.2), yticks=[0, .5, 1], xlabel="Cadena q₁q₀")
        if k == 0:
            ax.set_ylabel("Probabilidad en Z")
        soft_grid(ax)
        panel(ax, "abc"[k], title)
        for q in (0, 1):
            sphere = fig.add_subplot(grid[1, 2 * k + q])
            bloch_sphere(sphere, size=7.5)
            bloch_arrow(sphere, vectors[q], lw=2.2)
            sphere.set_title(f"q{str(q).translate(SUBSCRIPT)} solo · |r| = {np.linalg.norm(vectors[q]):.2f}",
                             loc="center", fontsize=9.5, fontweight="normal", color=PIZARRA, pad=2)
    return fig


def _source_legend(fig_or_ax, names, **options):
    """Leyenda común de los histogramas de dos fuentes: relleno por fuente y color por paridad."""
    handles = [Patch(fc=tint(PIZARRA, .25), ec="white", label=f"{names[0]} (barra lisa)"),
               Patch(fc=tint(PIZARRA, .6), ec="white", hatch="////", label=f"{names[1]} (barra rayada)"),
               Patch(fc=AZUL, label="bits iguales · suman"),
               Patch(fc=NARANJA, label="bits distintos · restan")]
    return fig_or_ax.legend(handles=handles, **options)


def compare_bases(distributions, titles=None):
    """Comparar los histogramas de dos fuentes en una o varias bases de medición.

    distributions  {base: {nombre de la fuente: probabilidades de 00, 01, 10, 11}}.
    titles         {base: conclusión que encabeza el panel}; por defecto, «Medición <base>».

    La primera fuente se dibuja con barras lisas y la segunda con barras rayadas. El color dice
    cómo puntúa cada cadena en el correlador: azul suma (+1) y naranja resta (−1).
    """
    bases = list(distributions)
    fig, axes = plt.subplots(1, len(bases), figsize=(10 if len(bases) > 1 else 7.2, 3.6),
                             layout="constrained", squeeze=False, sharey=True)
    for k, (ax, basis) in enumerate(zip(axes[0], bases)):
        for j, (name, probabilities) in enumerate(distributions[basis].items()):
            colors = PARITY_COLORS if j == 0 else [tint(color, .38) for color in PARITY_COLORS]
            bars = ax.bar(np.arange(4) + (j - .5) * .39, probabilities, .37, color=colors,
                          hatch=None if j == 0 else "////", edgecolor="white", linewidth=.6)
            label_bars(ax, bars, size=9, min_height=1e-9)
        ax.set(ylim=(0, .64), yticks=[0, .25, .5], xticks=range(4), xticklabels=BITS,
               xlabel=f"Resultado al medir en {basis} (cadena q₁q₀)")
        soft_grid(ax)
        panel(ax, "abcd"[k], (titles or {}).get(basis, f"Medición {basis}"))
    axes[0, 0].set_ylabel("Probabilidad")
    names = list(distributions[bases[0]])
    _source_legend(fig, names, loc="outside lower center", ncol=4, fontsize=9)
    return fig


def density_map(ax, matrix, labels=BITS, limit=.5, marks=False):
    """Dibujar una matriz real con el mapa de signo (naranja −, blanco 0, azul +).

    Las entradas no nulas llevan su valor escrito. Con marks=True se rayan las casillas que la
    traza parcial sobre el qubit de la derecha descarta (aquellas en las que ese bit difiere
    entre fila y columna) y se separan los cuatro bloques de 2 × 2.
    """
    matrix = np.asarray(matrix, float)
    size = len(matrix)
    image = ax.imshow(matrix, vmin=-limit, vmax=limit, cmap=CMAP_SIGNO)
    ax.set_xticks(range(size), labels)
    ax.set_yticks(range(size), labels)
    ax.tick_params(length=0, labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    # Rejilla blanca entre casillas: se dibuja en las posiciones intermedias.
    ax.set_xticks(np.arange(size + 1) - .5, minor=True)
    ax.set_yticks(np.arange(size + 1) - .5, minor=True)
    ax.grid(which="minor", color=REJILLA, linewidth=1)
    ax.tick_params(which="minor", length=0)
    for row in range(size):
        for col in range(size):
            if marks and (row + col) % 2:
                ax.add_patch(Rectangle((col - .5, row - .5), 1, 1, fc="none", ec=tint(PIZARRA, .55),
                                       hatch="////", lw=0))
            if abs(matrix[row, col]) > 1e-9:
                ax.text(col, row, _number(matrix[row, col]), ha="center", va="center", fontsize=9,
                        color="white" if abs(matrix[row, col]) > .3 * limit else TINTA, fontweight="bold",
                        bbox=dict(fc=CMAP_SIGNO(.5 + matrix[row, col] / (2 * limit)), ec="none", pad=1.5))
                if row != col:
                    # Las coherencias (fuera de la diagonal) se enmarcan en verde, como en la Ec. (7).
                    ax.add_patch(Rectangle((col - .47, row - .47), .94, .94, fc="none", ec=VERDE, lw=2.2))
    if marks:
        ax.axhline(size / 2 - .5, color=TINTA, lw=1.3)
        ax.axvline(size / 2 - .5, color=TINTA, lw=1.3)
    return image


def partial_trace_view(states, reduced, purity):
    """Explicar con paneles la traza parcial y las purezas de las dos fuentes.

    states   {nombre: matriz de densidad de dos qubits}.
    reduced  {nombre: matriz de densidad de un qubit tras descartar el otro}.
    purity   {nombre: {"global": Tr ρ², "local": Tr ρ_A²}}.

    Por fila: Re ρ con las casillas descartadas rayadas, el estado reducido y las dos purezas.
    """
    fig = plt.figure(figsize=(10, 5.5), layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=[1.25, .78, 1.05])
    letters = iter("abcdef")
    for row, name in enumerate(states):
        # Columna 1: la matriz completa; la traza parcial solo suma las casillas sin rayar.
        full = fig.add_subplot(grid[row, 0])
        image = density_map(full, states[name].data.real, marks=True)
        panel(full, next(letters), f"{name} · Re ρ del par")
        # Columna 2: cada entrada del estado reducido suma la diagonal de un bloque de 2 × 2.
        local = fig.add_subplot(grid[row, 1])
        density_map(local, reduced[name].data.real, labels=["0", "1"])
        panel(local, next(letters), "Un qubit solo: I/2")
        # Columna 3: pureza del par completo frente a la de un qubit por separado.
        bars_ax = fig.add_subplot(grid[row, 2])
        values = [purity[name]["global"], purity[name]["local"]]
        bars = bars_ax.bar(["par completo", "un qubit"], values, color=[TINTA, tint(PIZARRA, .25)], width=.5)
        for bar, value in zip(bars, values):
            bars_ax.text(bar.get_x() + bar.get_width() / 2, value / 2, f"{value:.2f}",
                         ha="center", va="center", color="white", weight="bold", zorder=4)
        bars_ax.set(ylim=(0, 1.3), yticks=[0, .5, 1], ylabel="Pureza Tr(ρ²)")
        reference_line(bars_ax, 1, "estado puro")
        reference_line(bars_ax, .5, "I/2 para un qubit", zorder=0)
        soft_grid(bars_ax)
        kind = "puro" if np.isclose(values[0], 1) else "mezclado"
        panel(bars_ax, next(letters), f"{name} · Par {kind}")
    fig.colorbar(image, ax=fig.axes[:2] + fig.axes[3:5], location="left", shrink=.55, pad=.02,
                 label="Valor de la entrada")
    return fig


def state_comparison(states, distributions, correlators):
    """Figura «Bell frente a mezcla»: matrices de densidad e histogramas con escalas comunes.

    states         {nombre: matriz de densidad}.
    distributions  {nombre: {"ZZ": probabilidades, "XX": probabilidades}}.
    correlators    {nombre: {"ZZ": valor, "XX": valor}}, que se escriben en los títulos.

    Por fila: partes real e imaginaria de ρ (misma escala de color, coherencias enmarcadas en
    verde) y los histogramas en ZZ y XX coloreados según la puntuación de la Ec. (9).
    """
    fig = plt.figure(figsize=(10, 5.7), layout="constrained")
    grid = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1.02, 1.02])
    letters = iter("abcdefgh")
    maps = []
    for row, (name, state) in enumerate(states.items()):
        for col, (part, label) in enumerate(((state.data.real, "Re ρ"), (state.data.imag, "Im ρ"))):
            ax = fig.add_subplot(grid[row, col])
            image = density_map(ax, part)
            maps.append(ax)
            panel(ax, next(letters), f"{name} · {label}")
        for col, basis in enumerate(("ZZ", "XX")):
            ax = fig.add_subplot(grid[row, 2 + col])
            bars = ax.bar(BITS, distributions[name][basis], color=PARITY_COLORS, width=.62,
                          hatch="////" if row else None, edgecolor="white", linewidth=.6)
            label_bars(ax, bars, size=9, min_height=1e-9)
            ax.set(ylim=(0, .66), yticks=[0, .25, .5], xlabel=f"Resultado en {basis}")
            if col == 0:
                ax.set_ylabel("Probabilidad")
            soft_grid(ax)
            panel(ax, next(letters), f"{name} · ⟨{basis}⟩ = {_number(correlators[name][basis])}")
    fig.colorbar(image, ax=maps, location="left", shrink=.5, pad=.02, label="Valor de la entrada")
    return fig


def rotation_axes(figsize=(9, 3.7)):
    """Crear la figura de la animación del giro de base; devuelve (figura, ejes)."""
    fig = plt.figure(figsize=figsize, layout="constrained")
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.6])
    return fig, [fig.add_subplot(grid[k]) for k in range(3)]


def rotation_frame(axes, k, degrees, histograms, simulated, populations, coherences):
    """Dibujar un fotograma del giro de la base común de medida.

    axes         ejes creados con rotation_axes.
    k            índice del ángulo que se muestra.
    degrees      ángulos α en grados (0° es ZZ y 90° es XX).
    histograms   {fuente: lista de histogramas, uno por ángulo}; la primera fuente es Bell.
    simulated    {fuente: correlador simulado en cada ángulo}.
    populations  aportación de las poblaciones al correlador, cos²α (Ec. 9b).
    coherences   aportación de las coherencias de Bell, sin²α (Ec. 9b).

    Paneles a y b: histograma de cada fuente en la base girada. Panel c: correlador frente a α;
    el área azul es lo que aportan las poblaciones y el área verde lo que añaden las coherencias.
    """
    first, second = list(histograms)
    for ax in axes:
        ax.clear()
    for ax, name, letter in zip(axes[:2], (first, second), "ab"):
        bars = ax.bar(BITS, histograms[name][k], color=PARITY_COLORS, width=.64,
                      hatch="////" if name == second else None, edgecolor="white", linewidth=.6)
        label_bars(ax, bars, size=8.5, min_height=.004)
        ax.set(ylim=(0, .64), yticks=[0, .25, .5], xlabel="Resultado")
        soft_grid(ax)
        panel(ax, letter, f"{name}: {_number(simulated[name][k])}")
    axes[0].set_ylabel("Probabilidad")
    curve = axes[2]
    # Áreas apiladas de la Ec. (9b): poblaciones (azul) y coherencias (verde, solo Bell).
    curve.fill_between(degrees, 0, populations, color=tint(AZUL, .8), lw=0)
    curve.fill_between(degrees, populations, populations + coherences, color=tint(VERDE, .8), lw=0)
    curve.plot(degrees, populations + coherences, color=TINTA, lw=2)
    curve.plot(degrees, populations, color=AZUL, lw=2)
    curve.text(25, .3, "poblaciones\ncos²α", color=AZUL, fontsize=9, ha="center", va="center")
    curve.text(71, .68, "coherencias\nsin²α", color=VERDE, fontsize=9, ha="center", va="center")
    # Puntos ya simulados y posición actual de cada fuente sobre su curva.
    curve.plot(degrees[:k + 1:3], simulated[first][:k + 1:3], "o", ms=3.4, color=TINTA)
    curve.plot(degrees[:k + 1:3], simulated[second][:k + 1:3], "o", ms=3.4, color=AZUL)
    curve.axvline(degrees[k], ymax=.85, color=MORADO, lw=1, ls=(0, (1, 2)))
    curve.plot(degrees[k], simulated[first][k], "o", ms=9, color=TINTA, zorder=5)
    curve.plot(degrees[k], simulated[second][k], "o", ms=9, mfc="white", mec=AZUL, mew=2.2, zorder=5)
    # Las coordenadas fijas evitan superponer los rótulos cuando ambas curvas coinciden en ZZ.
    for name, color, x in ((first, TINTA, .03), (second, AZUL, .56)):
        curve.text(x, .94, f"{name} {_number(simulated[name][k])}", transform=curve.transAxes,
                   fontsize=9, color=color, fontweight="bold", va="center")
    curve.set(xlim=(0, 90), ylim=(0, 1.2), yticks=[0, .5, 1], ylabel="Correlador ⟨M(α) ⊗ M(α)⟩",
              xlabel="Ángulo α de la base común")
    curve.set_xticks([0, 30, 60, 90], ["0° · ZZ", "30°", "60°", "90° · XX"])
    curve.xaxis.label.set_color(MORADO)
    panel(curve, "c", f"α = {degrees[k]:2.0f}°")


def chsh_view(degrees, population_term, coherence_term, simulated, fixed, estimates, exact):
    """Leer la desigualdad CHSH en dos paneles.

    degrees          ángulo β (°) que separa de Z los dos ejes de Bob.
    population_term  2 cos β ⟨ZZ⟩, la parte de S que aportan las poblaciones (Ec. 12a).
    coherence_term   2 sin β ⟨XX⟩ del par de Bell, la parte que aportan sus coherencias.
    simulated        {fuente: S(β) evaluado con el simulador}; la primera fuente es Bell.
    fixed            ángulo β de la Ec. (10), en grados.
    estimates        {fuente: lista de (mediciones por pareja de ajustes, S estimado, error estándar)}.
    exact            {fuente: S exacto en el ángulo fixed}.

    Panel a: S frente a β con la cota local y la de Tsirelson. Panel b: estimaciones por muestreo.
    """
    first, second = list(simulated)
    fig, (curve, shots) = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained", width_ratios=[1.45, 1])
    tsirelson = 2 * np.sqrt(2)
    # a) Áreas apiladas: lo que aportan las poblaciones (azul) y las coherencias de Bell (verde).
    curve.fill_between(degrees, 0, population_term, color=tint(AZUL, .82), lw=0)
    curve.fill_between(degrees, population_term, population_term + coherence_term, color=tint(VERDE, .82), lw=0)
    curve.plot(degrees, population_term + coherence_term, color=TINTA, label=f"{first}: 2 cos β + 2 sin β")
    curve.plot(degrees, population_term, color=AZUL, label=f"{second}: 2 cos β")
    # Los puntos son el simulador; las líneas, la Ec. (12a).
    curve.plot(degrees[::6], simulated[first][::6], "o", ms=4.5, color=TINTA)
    curve.plot(degrees[::6], simulated[second][::6], "o", ms=4.5, color=AZUL)
    curve.axhline(2, ls="--", lw=1.2, color=PIZARRA)
    curve.text(70, 1.89, "cota local 2", color=PIZARRA, ha="center", va="top", fontsize=8.5)
    reference_line(curve, tsirelson, "cota de Tsirelson 2√2")
    curve.axvline(fixed, color=MORADO, lw=1, ls=(0, (1, 2)))
    note(curve, f"S = {exact[first]:.2f}", (fixed, exact[first]), (fixed + 9, 2.32), color=TINTA)
    note(curve, f"S = {exact[second]:.2f}", (fixed, exact[second]), (fixed - 9, .91), color=AZUL)
    curve.text(15, .8, "poblaciones", color=AZUL, fontsize=9, ha="center")
    curve.text(72, 1.55, "coherencias", color=VERDE, fontsize=9, ha="center")
    curve.set(xlim=(0, 90), ylim=(0, 3.25), xticks=range(0, 91, 15), xlabel="Ángulo β entre Z y los ejes de Bob (°)",
              ylabel="Parámetro S de CHSH")
    curve.xaxis.label.set_color(MORADO)
    curve.legend(loc="lower left", fontsize=9)
    panel(curve, "a", f"Solo {first} cruza la cota local")
    # b) Estimaciones por muestreo (naranja) frente a los valores exactos (azul).
    budgets = [entry[0] for entry in estimates[first]]
    for j, (name, marker, fill) in enumerate(((first, "o", NARANJA), (second, "s", "white"))):
        value = np.array([entry[1] for entry in estimates[name]])
        error = np.array([entry[2] for entry in estimates[name]])
        shots.axhline(exact[name], color=AZUL, lw=1.6)
        shots.errorbar(np.arange(len(budgets)) + (j - .5) * .16, value, error, fmt=marker, color=NARANJA,
                       mfc=fill, mew=1.8, capsize=3, label=f"{name} · estimado ± 1 EE")
        shots.annotate(f"{name} exacto: {exact[name]:.2f}", (len(budgets) - .52, exact[name]), xytext=(0, 5),
                       textcoords="offset points", ha="right", fontsize=8.5, color=AZUL)
    reference_line(shots, 2, "cota local 2")
    shots.set(xlim=(-.5, len(budgets) - .5), ylim=(.75, 3.6), xlabel="Mediciones por pareja de ajustes")
    shots.set_xticks(range(len(budgets)), [str(b) for b in budgets])
    shots.legend(loc="upper left", fontsize=8.5, ncol=1)
    soft_grid(shots)
    panel(shots, "b", "Bell supera la cota local")
    return fig


# ----------------------------------------------------------------------------------------------
# Sección 3 · Teletransportación
# ----------------------------------------------------------------------------------------------
def _gate(ax, x, y, label, color, size=13):
    """Caja de una compuerta de un qubit."""
    ax.text(x, y, label, ha="center", va="center", fontsize=size, color=color, fontweight="bold",
            bbox=dict(boxstyle="square,pad=.32", fc="white", ec=color, lw=1.6), zorder=4)


def _cnot(ax, x, control, target, color):
    """Compuerta CNOT: punto en el qubit de control y ⊕ en el qubit objetivo."""
    ax.plot([x, x], [control, target], color=color, lw=1.8, zorder=3)
    ax.plot(x, control, "o", ms=7, color=color, zorder=4)
    ax.plot(x, target, "o", ms=16, mfc="white", mec=color, mew=1.8, zorder=4)
    ax.plot(x, target, "+", ms=15, mew=1.6, color=color, zorder=5)


def _meter(ax, x, y, color):
    """Símbolo de medición en la base computacional."""
    ax.add_patch(Rectangle((x - .36, y - .36), .72, .72, fc="white", ec=color, lw=1.5, zorder=4))
    ax.add_patch(Arc((x, y - .14), .48, .44, theta1=0, theta2=180, color=color, lw=1.3, zorder=5))
    ax.plot([x, x + .17], [y - .14, y + .2], color=color, lw=1.3, zorder=5)


def teleport_steps(counts=None):
    """Dibujar el protocolo de teletransportación por etapas y, si se dan, las cuentas de Alice.

    counts  diccionario de Qiskit {cadena m1 m0: número de ejecuciones}. Con él se añade un panel
            que compara las cuatro ramas con el valor esperado (un cuarto de las ejecuciones) y su
            banda binomial de ±1 desviación estándar.

    En el circuito, Alice (q0, q1 y los bits m0, m1) va en azul, Bob (q2 y sus correcciones) en
    naranja y el estado |ψ⟩ en morado. Las líneas discontinuas son los dos bits clásicos.
    """
    if counts is None:
        fig, ax = plt.subplots(figsize=(8.4, 3.7), layout="constrained")
    else:
        fig, (ax, branch) = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained", width_ratios=[2.35, 1])
    ax.set(xlim=(-1.75, 12.6), ylim=(-.95, 4.25))
    ax.axis("off")
    wires = {0: 3., 1: 1.6, 2: .2}
    # Cuatro etapas separadas por líneas verticales tenues.
    for x, label in [(1.05, "1 · Compartir"), (4.3, "2 · Enlazar"), (7.3, "3 · Medir"), (10.55, "4 · Corregir")]:
        ax.text(x, 3.95, label, ha="center", fontsize=10.5, fontweight="bold", color=TINTA)
    for x in (2.6, 5.95, 8.75):
        ax.plot([x, x], [-.3, 3.6], color=REJILLA, lw=1.2, ls="--", zorder=0)
    # Hilos cuánticos: q0 y q1 terminan en la medición; q2 continúa hasta el final.
    for q, (end, color, ket) in enumerate([(7.75, AZUL, "|ψ⟩"), (6.75, AZUL, "|0⟩"), (12.3, NARANJA, "|0⟩")]):
        ax.plot([0, end], [wires[q]] * 2, color=color, lw=1.6, zorder=1)
        ax.text(-.95, wires[q], f"q{q}".translate(SUBSCRIPT), ha="right", va="center", fontsize=11.5, color=color,
                fontweight="bold")
        ax.text(-.2, wires[q], ket, ha="right", va="center", fontsize=11.5, color=MORADO if q == 0 else PIZARRA)
    ax.text(-1.75, 2.3, "Alice", rotation=90, ha="center", va="center", fontsize=10.5, color=AZUL, fontweight="bold")
    ax.text(-1.75, .2, "Bob", rotation=90, ha="center", va="center", fontsize=10.5, color=NARANJA, fontweight="bold")
    # Etapa 1: H y CNOT crean el par de Bell entre q1 y q2. Etapa 2: CNOT y H de Alice.
    _gate(ax, .6, wires[1], "H", TINTA)
    _cnot(ax, 1.8, wires[1], wires[2], TINTA)
    _cnot(ax, 3.55, wires[0], wires[1], AZUL)
    _gate(ax, 4.95, wires[0], "H", AZUL)
    # Etapas 3 y 4: cada medición envía un bit clásico que controla una corrección de Bob.
    for q, (x, gate_x, gate) in enumerate([(7.75, 11.3, "Z"), (6.75, 9.8, "X")]):
        ax.plot([x, gate_x, gate_x], [wires[q], wires[q], wires[2] + .42], color=AZUL, lw=1.6, ls=(0, (4, 2.5)), zorder=2)
        _meter(ax, x, wires[q], AZUL)
        ax.text(x + .5, wires[q] + .17, f"m{q}".translate(SUBSCRIPT), fontsize=11.5, color=AZUL, fontweight="bold")
        _gate(ax, gate_x, wires[2], gate, NARANJA)
        ax.text(gate_x, -.62, f"si m{q} = 1".translate(SUBSCRIPT), ha="center", fontsize=9, color=NARANJA)
    ax.text(12.4, wires[2] + .3, "|ψ⟩", ha="center", fontsize=11.5, color=MORADO, fontweight="bold")
    if counts is None:
        ax.set_title("De la entrada de Alice al qubit de Bob", loc="left")
        return fig
    panel(ax, "a", "Dos bits clásicos deciden las correcciones de Bob")
    # Panel b: cuentas observadas (naranja) frente al valor esperado (azul) con su banda binomial.
    shots = sum(counts.values())
    expected, spread = shots / 4, np.sqrt(shots * .25 * .75)
    branch.axhspan(expected - spread, expected + spread, color=AZUL, alpha=.16, lw=0)
    branch.axhline(expected, color=AZUL, lw=1.6)
    bars = branch.bar(BITS, [counts.get(key, 0) for key in BITS], color=NARANJA, width=.6)
    # Mostrar las cuentas en el centro de cada barra deja libre la franja de incertidumbre.
    for bar in bars:
        branch.text(bar.get_x() + bar.get_width() / 2, bar.get_height() / 2,
                    f"{bar.get_height():.0f}", ha="center", va="center", color="white",
                    fontsize=9.5, weight="bold")
    corrections = ["—", "Z", "X", "X, Z"]
    branch.set_xticks(range(4), [f"{key}\n{fix}" for key, fix in zip(BITS, corrections)])
    branch.set(ylim=(0, 1.42 * expected), xlabel="Cadena m₁m₀ y corrección", ylabel="Ejecuciones")
    branch.text(.5, .94, f"Esperado {expected:.0f} ± {spread:.0f}", transform=branch.transAxes,
                ha="center", va="top", fontsize=9.5, color=AZUL)
    soft_grid(branch)
    panel(branch, "b", "Cuatro ramas equiprobables")
    return fig


def apply_corrections(state, m0, m1, progress):
    """Vector de Bloch de Bob cuando se ha completado una parte de las correcciones.

    progress recorre de 0 a 2. De 0 a 1 se aplica X^{m1} como media vuelta alrededor del eje X;
    de 1 a 2 se aplica Z^{m0} como media vuelta alrededor del eje Z. Si el bit vale 0 la
    compuerta es la identidad y el vector no se mueve.
    """
    circuit = QuantumCircuit(1)
    circuit.rx(np.pi * m1 * np.clip(progress, 0, 1), 0)
    circuit.rz(np.pi * m0 * np.clip(progress - 1, 0, 1), 0)
    return bloch(state.evolve(circuit))


def branch_axes(figsize=(9, 3.15)):
    """Crear la figura de cuatro esferas para la animación de las ramas; devuelve (figura, ejes)."""
    fig, axes = plt.subplots(1, 4, figsize=figsize, layout="constrained")
    return fig, list(axes)


def branch_frame(axes, progress, starts, target, counts=None):
    """Dibujar las cuatro ramas de la teletransportación en un instante de la corrección.

    axes      ejes creados con branch_axes.
    progress  avance de las correcciones, de 0 (recién medido) a 2 (X y Z aplicadas).
    starts    {(m0, m1): Statevector de Bob antes de corregir}.
    target    vector de Bloch del estado |ψ⟩ que se quiere recuperar (flecha morada discontinua).
    counts    cuentas de Qiskit {cadena m1 m0: ejecuciones}, para rotular cada rama.

    La flecha naranja es el qubit de Bob. La estela naranja es la media vuelta de X y la estela
    verde la media vuelta de Z, que solo cambia la fase.
    """
    stage = ("Tras la medida de Alice: una dirección por rama" if progress <= 0 else
             "Paso 1 · Bob aplica X si m₁ = 1 (media vuelta alrededor de X)" if progress <= 1 else
             "Paso 2 · Bob aplica Z si m₀ = 1 (media vuelta alrededor de Z)" if progress < 2 else
             "Corregido: las cuatro ramas coinciden con |ψ⟩")
    axes[0].figure.suptitle(stage, fontsize=11, x=.5)
    for ax, (m0, m1) in zip(axes, sorted(starts)):
        ax.clear()
        bloch_sphere(ax, size=7.5)
        # Estelas: tramo recorrido por X (de 0 a 1) y tramo recorrido por Z (de 1 a 2).
        for lo, hi, color in ((0, 1, tint(NARANJA, .35)), (1, 2, VERDE)):
            if progress > lo and (m1 if lo == 0 else m0):
                path = [apply_corrections(starts[m0, m1], m0, m1, t) for t in np.linspace(lo, min(progress, hi), 24)]
                bloch_path(ax, np.array(path), color=color, lw=2)
        start = project(bloch(starts[m0, m1]))
        ax.plot(start[0], start[1], "o", ms=5, mfc="white", mec=NARANJA, mew=1.4, zorder=4)
        bloch_arrow(ax, target, ghost=True, zorder=6)
        bloch_arrow(ax, apply_corrections(starts[m0, m1], m0, m1, progress), color=NARANJA, lw=2.3)
        fix = " y ".join(gate for gate, bit in (("X", m1), ("Z", m0)) if bit) or "sin giro"
        ax.set_title(f"m₀m₁ = {m0}{m1} · {fix}", loc="center", fontsize=9.5)
        if counts is not None:
            ax.text(0, -1.38, f"{counts.get(f'{m1}{m0}', 0)} ejecuciones", ha="center", va="top", fontsize=8.5,
                    color=PIZARRA)


def fidelity_bars(rows, predicted):
    """Comparar la fidelidad de seis entradas con el protocolo completo y sin la corrección Z.

    rows       filas de la tabla de teletransportación (estado, F_aer, F_sin_Z).
    predicted  predicción (1 + z²) / 2 de la Ec. (15a) para cada entrada, en el mismo orden.
    """
    fig, ax = plt.subplots(figsize=(8.6, 3.5), layout="constrained")
    position = np.arange(len(rows))
    full = ax.bar(position - .2, [row["F_aer"] for row in rows], .38, color=AZUL, label="protocolo completo (Aer)")
    missing = ax.bar(position + .2, [row["F_sin_Z"] for row in rows], .38, color=NARANJA, label="sin la corrección Z")
    label_bars(ax, full, size=9)
    label_bars(ax, missing, size=9, pad=7)
    # Los rombos son la predicción teórica para el protocolo sin Z.
    ax.plot(position + .2, predicted, "D", ms=6, mfc="white", mec=TINTA, mew=1.5, ls="none",
            label="predicción (1 + z²) / 2")
    ax.set_xticks(position, [f"|{row['estado']}⟩" for row in rows])
    ax.set(ylim=(0, 1.3), yticks=[0, .5, 1], ylabel="Fidelidad con la entrada", xlabel="Estado que envía Alice")
    ax.axhline(.5, ls="--", lw=1.2, color=PIZARRA, zorder=0)
    ax.legend(loc="upper center", ncol=3, fontsize=9, bbox_to_anchor=(.5, 1.02))
    soft_grid(ax)
    panel(ax, "a", "Los polos no notan el fallo; el ecuador cae a ½")
    return fig


def bloch_compare(panels):
    """Dibujar varias esferas de Bloch con la misma orientación para compararlas.

    panels  lista de diccionarios con las claves: title (título), vector (vector de Bloch),
            color (color de la flecha), target (vector objetivo opcional, discontinuo) y
            caption (texto bajo la esfera).
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(10, 3.4), layout="constrained")
    for ax, letter, item in zip(axes, "abcdef", panels):
        bloch_sphere(ax, size=8.5)
        if item.get("target") is not None:
            bloch_arrow(ax, item["target"], ghost=True, zorder=6)
        bloch_arrow(ax, item["vector"], color=item.get("color", NARANJA), shadow=True)
        ax.text(0, -1.38, item.get("caption", ""), ha="center", va="top", fontsize=9, color=TINTA,
                linespacing=1.35)
        panel(ax, letter, item["title"])
    return fig


# ----------------------------------------------------------------------------------------------
# Sección 4 · Ruido de fase y presupuesto de mediciones
# ----------------------------------------------------------------------------------------------
def noise_view(rows):
    """Leer a la vez el efecto del canal de fase y el del muestreo.

    rows  filas de la tabla ruido_y_shots: tres presupuestos de mediciones por cada probabilidad p.

    Panel a: fidelidad exacta (línea azul), densidad de Aer (círculos huecos) y estimaciones con
    ±1 error estándar (naranja, un marcador por presupuesto, desplazadas en horizontal para que
    no se tapen). Panel b: módulo de la coherencia del estado de Bob (verde).
    """
    fig, (fidelity, coherence) = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained", width_ratios=[1.5, 1])
    exact = {row["error_fase"]: row for row in rows}
    p = np.array(sorted(exact))
    fine = np.linspace(p.min(), p.max(), 101)
    # a) El canal fija el centro (línea azul); el muestreo determina la dispersión (naranja).
    fidelity.plot(fine, 1 - fine, color=AZUL, label="exacta: 1 − p")
    fidelity.plot(p, [exact[x]["F_aer"] for x in p], "o", ms=9, mfc="none", mec=AZUL, mew=1.5, label="densidad de Aer")
    budgets = sorted({row["shots"] for row in rows})
    for j, (shots, marker, shade) in enumerate(zip(budgets, "os^", (.45, .2, 0))):
        subset = [row for row in rows if row["shots"] == shots]
        fidelity.errorbar([row["error_fase"] + (j - 1) * .011 for row in subset], [row["F_estimada"] for row in subset],
                          [row["error_estandar"] for row in subset], fmt=marker, ms=5.5, capsize=2.5,
                          color=tint(NARANJA, shade), label=f"{shots} mediciones ± 1 EE")
    fidelity.set(xlim=(-.035, .545), ylim=(.38, 1.06), xlabel="Probabilidad p de error de fase", ylabel="Fidelidad de Bob")
    fidelity.xaxis.label.set_color(MORADO)
    fidelity.legend(loc="lower left", fontsize=9)
    soft_grid(fidelity)
    note(fidelity, "p = 0.2 → F = 0.80\npara todo presupuesto", (.2, .8), (.36, .93), color=AZUL)
    panel(fidelity, "a", "La fidelidad exacta depende del canal")
    # b) La coherencia depende solo del canal: recta |1 − 2p| / 2 y valores del simulador.
    coherence.plot(fine, np.abs(1 - 2 * fine) / 2, color=VERDE, label="|1 − 2p| / 2")
    coherence.plot(p, [exact[x]["coherencia"] for x in p], "o", color=VERDE, label="simulador")
    coherence.set(xlim=(-.035, .545), ylim=(-.03, .56), yticks=[0, .25, .5], xlabel="Probabilidad p de error de fase",
                  ylabel="Coherencia |ρ₀₁| de Bob")
    coherence.xaxis.label.set_color(MORADO)
    coherence.legend(loc="upper right", fontsize=9)
    soft_grid(coherence)
    note(coherence, "p = ½: sin coherencia,\ncomo omitir Z", (.5, 0), (.16, .12), color=VERDE)
    panel(coherence, "b", "La coherencia cae como |1 − 2p| / 2")
    return fig


def channel_axes(figsize=(9, 3.9)):
    """Crear la figura de la animación del canal de fase; devuelve (figura, ejes)."""
    fig, axes = plt.subplots(1, 2, figsize=figsize, layout="constrained", width_ratios=[1, 1.35])
    return fig, list(axes)


def channel_frame(axes, k, p_grid, vectors, simulated, predicted):
    """Dibujar un fotograma del canal de fase.

    axes       ejes creados con channel_axes.
    k          índice de la probabilidad de error que se muestra.
    p_grid     valores de p recorridos por la animación.
    vectors    {rótulo de la entrada: vectores de Bloch de la salida, uno por cada p}.
    simulated  {rótulo: fidelidad con la entrada calculada con el simulador para cada p}.
    predicted  {rótulo: fidelidad de la Ec. (18) para cada p}.

    Panel a: la esfera de Bloch (gris) y su imagen bajo el canal (verde), que se contrae hacia
    el eje Z; cada flecha es una entrada. Panel b: familia de curvas de fidelidad, con un tono
    por entrada, la teoría en línea y el simulador en puntos.
    """
    sphere, curves = axes
    sphere.clear()
    curves.clear()
    p = p_grid[k]
    shrink = np.array([1 - 2 * p, 1 - 2 * p, 1])
    shades = np.linspace(0, .40, len(vectors))
    bloch_sphere(sphere)
    # Imagen de la esfera: x e y se multiplican por 1 − 2p y z no cambia (Ec. 17a).
    for axis in range(3):
        circle = np.roll([np.cos(_CIRCLE), np.sin(_CIRCLE), np.zeros_like(_CIRCLE)], axis, axis=0).T
        bloch_path(sphere, circle * shrink, color=VERDE, lw=1.5 if axis == 0 else 1.1, zorder=3)
    for shade, (label, path) in zip(shades, vectors.items()):
        color = tint(MORADO, shade)
        # Estela desde la entrada (p = 0) hasta la salida actual.
        bloch_path(sphere, path[:k + 1], color=color, lw=1.3, zorder=4)
        bloch_arrow(sphere, path[k], color=color, lw=2.2)
    sphere.text(0, -1.4, f"radio del ecuador: 1 − 2p = {_number(1 - 2 * p)}", ha="center", va="top", fontsize=9.5,
                color=VERDE)
    panel(sphere, "a", f"p = {_number(p)}: la esfera se contrae")
    for shade, label in zip(shades, vectors):
        color = tint(MORADO, shade)
        curves.plot(p_grid, predicted[label], color=color, lw=1.8)
        curves.plot(p_grid[:k + 1:4], simulated[label][:k + 1:4], "o", ms=4, color=color)
        curves.plot(p, simulated[label][k], "o", ms=8, color=color, zorder=5)
        curves.annotate(label, (p_grid[-1], predicted[label][-1]), xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=TINTA)
    curves.axvline(p, color=MORADO, lw=1, ls=(0, (1, 2)))
    curves.set(xlim=(0, .66), ylim=(.42, 1.06), xticks=[0, .1, .2, .3, .4, .5], xlabel="Probabilidad p de error de fase",
               ylabel="Fidelidad con la entrada")
    curves.xaxis.label.set_color(MORADO)
    soft_grid(curves)
    panel(curves, "b", "F = (1 − p) + p z²: el ecuador es lo más frágil")


def _histogram(ax, estimates, fidelity, shots, step=1 / 128, limits=(.66, .94)):
    """Histograma de estimaciones (naranja) con la campana normal de la Ec. (19a) (azul)."""
    edges = np.arange(limits[0] - step / 2, limits[1] + step, step)
    ax.hist(estimates, bins=edges, color=tint(NARANJA, .25), edgecolor="white", linewidth=.4)
    sigma = np.sqrt(fidelity * (1 - fidelity) / shots)
    grid = np.linspace(*limits, 400)
    # La campana se escala al número de estimaciones y al ancho de las barras para poder superponerla.
    bell = len(estimates) * step * np.exp(-(grid - fidelity) ** 2 / (2 * sigma ** 2)) / (sigma * np.sqrt(2 * np.pi))
    ax.plot(grid, bell, color=AZUL, lw=1.8)
    ax.axvspan(fidelity - sigma, fidelity + sigma, color=AZUL, alpha=.1, lw=0)
    ax.axvline(fidelity, color=AZUL, lw=1.1, ls="--")
    ax.set_xlim(*limits)
    return sigma


def sampling_view(replicas, fidelity, calibration):
    """Figura de calibración: histogramas de las estimaciones y ley de escala de su dispersión.

    replicas     {shots: estimaciones de fidelidad, una por experimento}.
    fidelity     fidelidad física común a todas las estimaciones.
    calibration  filas de fidelity_sampling_check (shots, media, sd_empirica, sd_teorica).

    Paneles a–c: histograma (naranja) y campana normal con la anchura de la Ec. (19) (azul); la
    franja azul marca ±1 desviación estándar teórica. Panel d: desviación estándar empírica y teórica.
    """
    budgets = list(replicas)
    fig = plt.figure(figsize=(10, 3.7), layout="constrained")
    grid = fig.add_gridspec(1, len(budgets) + 1, width_ratios=[1] * len(budgets) + [1.25])
    first = None
    for k, (shots, row) in enumerate(zip(budgets, calibration)):
        ax = fig.add_subplot(grid[k], sharey=first)
        first = first or ax
        sigma = _histogram(ax, replicas[shots], fidelity, shots)
        ax.set(xlabel="Fidelidad estimada", xticks=[.7, .8, .9])
        ax.tick_params(labelleft=k == 0)
        if k == 0:
            ax.set_ylabel(f"Estimaciones (de {len(replicas[shots])})")
        ax.text(.97, .95, f"σ teórica {sigma:.4f}\nσ empírica {row['sd_empirica']:.4f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=8.3, color=TINTA, linespacing=1.4,
                bbox=dict(facecolor="white", alpha=.94, edgecolor="none", pad=2))
        panel(ax, "abc"[k], f"{shots} mediciones")
    first.set_ylim(0, 172)
    # d) Ley de escala: la dispersión cae como la raíz inversa del número de mediciones.
    law = fig.add_subplot(grid[-1])
    fine = np.geomspace(budgets[0] * .7, budgets[-1] * 1.4, 50)
    law.plot(fine, np.sqrt(fidelity * (1 - fidelity) / fine), color=AZUL, label="teoría: √[F(1 − F)/S]")
    law.plot(budgets, [row["sd_empirica"] for row in calibration], "o", ms=7.5, color=NARANJA,
             label=f"{len(replicas[budgets[0]])} estimaciones")
    law.set(xscale="log", yscale="log", xlabel="Mediciones S por estimación", ylabel="Desviación estándar de la estimación")
    law.set_xticks(budgets, [str(b) for b in budgets])
    law.minorticks_off()
    law.set_yticks([.01, .02, .04], ["0.01", "0.02", "0.04"])
    law.legend(loc="lower left", fontsize=8.5)
    law.grid(True, which="major", color=REJILLA, linewidth=.8)
    panel(law, "d", "De S a 4S, de σ a σ/2")
    return fig


def sampling_axes(figsize=(9, 3.6)):
    """Crear la figura de la animación del muestreo; devuelve (figura, ejes)."""
    fig, axes = plt.subplots(1, 2, figsize=figsize, layout="constrained", width_ratios=[1, 1.15])
    return fig, list(axes)


def sampling_frame(axes, k, budgets, estimates, fidelity):
    """Dibujar un fotograma del histograma que se estrecha al aumentar el número de mediciones.

    axes       ejes creados con sampling_axes.
    k          índice del presupuesto que se muestra.
    budgets    presupuestos de mediciones recorridos (múltiplos de 128, para alinear el histograma).
    estimates  lista con las estimaciones de cada presupuesto (una por experimento).
    fidelity   fidelidad física, igual en todos los fotogramas.

    Panel a: histograma de las estimaciones con la campana normal teórica. Panel b: «embudo» con
    todas las estimaciones de los presupuestos ya recorridos y las curvas F ± σ y F ± 2σ.
    """
    histogram, funnel = axes
    histogram.clear()
    funnel.clear()
    shots = budgets[k]
    sigma = _histogram(histogram, estimates[k], fidelity, shots)
    histogram.set(ylim=(0, 172), xticks=[.7, .8, .9], xlabel="Fidelidad estimada",
                  ylabel=f"Estimaciones (de {len(estimates[k])})")
    histogram.text(.97, .95, f"σ teórica {sigma:.4f}\nσ empírica {np.std(estimates[k], ddof=1):.4f}",
                   transform=histogram.transAxes, ha="right", va="top", fontsize=8.5, color=TINTA, linespacing=1.4)
    panel(histogram, "a", f"S = {shots} mediciones")
    # b) Embudo: cada punto es un experimento completo; las curvas son F ± σ(S) y F ± 2σ(S).
    fine = np.linspace(budgets[0] * .6, budgets[-1] * 1.05, 200)
    spread = np.sqrt(fidelity * (1 - fidelity) / fine)
    funnel.fill_between(fine, fidelity - 2 * spread, fidelity + 2 * spread, color=AZUL, alpha=.08, lw=0)
    funnel.fill_between(fine, fidelity - spread, fidelity + spread, color=AZUL, alpha=.14, lw=0)
    funnel.axhline(fidelity, color=AZUL, lw=1.2, ls="--")
    for j in range(k + 1):
        # El presupuesto actual se resalta; los anteriores quedan atenuados.
        funnel.plot(np.full(len(estimates[j]), budgets[j]), estimates[j], "o", ms=2.2, alpha=.5, lw=0,
                    color=NARANJA if j == k else tint(NARANJA, .55))
    funnel.set(xlim=(0, budgets[-1] * 1.05), ylim=(.66, .94), yticks=[.7, .8, .9], xlabel="Mediciones S por estimación",
               ylabel="Fidelidad estimada")
    funnel.set_xticks(range(0, budgets[-1] + 1, 512))
    funnel.text(.97, .06, "franjas: F ± σ y F ± 2σ", transform=funnel.transAxes, ha="right", fontsize=8.5, color=AZUL)
    soft_grid(funnel)
    panel(funnel, "b", "Mismo centro, menor dispersión")


def closing_view(study, theory, p_values, chsh_fixed, chsh_best, threshold):
    """Figura de cierre sobre el error de muestreo y la pérdida de coherencia.

    study       {rótulo de la serie: (shots, media del RMSE, desviación estándar muestral entre semillas)}.
    theory      {rótulo de la serie: (shots en rejilla fina, √[F(1 − F)/N])}.
    p_values    probabilidades de error de fase del panel b.
    chsh_fixed  S de CHSH con los ajustes fijos de la Ec. (10), simulado para cada p.
    chsh_best   S máximo al reoptimizar el ángulo de Bob para cada p.
    threshold   valor de p en el que los ajustes fijos alcanzan la cota local (Ec. 19b).

    Panel a: RMSE de la fidelidad estimada frente al número de mediciones, media entre semillas con barras
    de ±1 desviación estándar muestral entre semillas (naranja) y ley binomial (azul). Panel b: S frente a p.
    """
    fig, (rmse, chsh) = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
    for (label, (shots, mean, spread)), marker in zip(study.items(), "o^s"):
        fine, law = theory[label]
        rmse.plot(fine, law, color=AZUL, lw=1.5)
        rmse.errorbar(shots, mean, spread, fmt=marker, ms=5.5, color=NARANJA, capsize=2.5, lw=1.2)
        rmse.annotate(label, (shots[-1], mean[-1]), xytext=(7, 0), textcoords="offset points", va="center",
                      fontsize=8.5, color=TINTA)
    rmse.plot([], [], color=AZUL, lw=1.5, label="teoría: √[F(1 − F)/N]")
    rmse.errorbar([], [], [], fmt="o", ms=5.5, color=NARANJA, capsize=2.5, label="semillas: media ± 1 DE")
    rmse.set(xscale="log", yscale="log", xlabel="Mediciones N por estimación", ylabel="RMSE de la fidelidad estimada")
    ticks = [32, 128, 512, 2048]
    rmse.set_xticks(ticks, [str(t) for t in ticks])
    rmse.set_xlim(24, 5200)
    rmse.minorticks_off()
    rmse.set_yticks([.005, .01, .02, .05, .1], ["0.005", "0.01", "0.02", "0.05", "0.1"])
    rmse.legend(loc="lower left", fontsize=8.5)
    rmse.grid(True, which="major", color=REJILLA, linewidth=.8)
    panel(rmse, "a", "Más mediciones reducen el error de muestreo")
    # b) El canal no depende del muestreo: S cae con p aunque se mida sin error estadístico.
    chsh.plot(p_values, chsh_fixed, color=AZUL, label="ajustes fijos de la Ec. (10)")
    chsh.plot(p_values, chsh_best, color=VERDE, ls=(0, (4, 2)), label="ángulo de Bob reoptimizado")
    chsh.axhline(2, ls="--", lw=1.2, color=PIZARRA)
    chsh.text(.012, 2.035, "cota local 2", color=PIZARRA, fontsize=8.5)
    reference_line(chsh, 2 * np.sqrt(2), "cota de Tsirelson 2√2")
    chsh.axvline(threshold, color=MORADO, lw=1, ls=(0, (1, 2)))
    note(chsh, f"p* = 1 − 1/√2 ≈ {threshold:.3f}", (threshold, 2), (threshold - .13, 1.62), color=MORADO)
    chsh.set(xlim=(0, .5), ylim=(1.3, 3.05), xlabel="Probabilidad p de error de fase", ylabel="Parámetro S de CHSH")
    chsh.xaxis.label.set_color(MORADO)
    chsh.legend(loc="lower left", fontsize=8.5)
    soft_grid(chsh)
    panel(chsh, "b", "La pérdida de coherencia reduce S")
    return fig
