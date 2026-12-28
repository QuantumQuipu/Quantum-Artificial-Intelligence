"""Estilo gráfico, animaciones y retroalimentación compartidos por los nueve laboratorios.

El código de color coincide con el de las ecuaciones de cada notebook:
azul para lo exacto o de referencia, naranja para lo estimado o medido,
verde para fases y gradientes, y morado para parámetros.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler
from matplotlib.colors import LinearSegmentedColormap, to_rgb

# Los cuatro colores semánticos son distinguibles con daltonismo (paleta Okabe-Ito).
AZUL, NARANJA, VERDE, MORADO = "#0072B2", "#D55E00", "#009E73", "#B8528D"
# Neutros de la identidad del taller para texto, ejes, rejillas y fondos.
TINTA, PIZARRA, REJILLA, MARFIL, ORO = "#14213D", "#485673", "#DDE2EB", "#FFF8EF", "#E9A33B"
SERIE = (AZUL, NARANJA, VERDE, MORADO, PIZARRA)

# Con False, show_animation dibuja solo el último fotograma (útil en equipos lentos).
ANIMATE = True


def set_animations(active=True):
    """Activar o desactivar la generación de animaciones en todo el notebook."""
    global ANIMATE
    ANIMATE = bool(active)


def tint(color, amount=0.82):
    """Aclarar un color mezclándolo con blanco; amount=1 devuelve blanco."""
    rgb = np.array(to_rgb(color))
    return tuple(rgb + (1 - rgb) * amount)


def sequential(color, name=None):
    """Mapa de color de blanco a un color semántico, para magnitudes y probabilidades."""
    return LinearSegmentedColormap.from_list(name or f"seq_{color}", ["white", tint(color, .55), color])


# Cantidades con signo: naranja para −1, blanco para 0 y azul para +1.
CMAP_SIGNO = LinearSegmentedColormap.from_list("signo", [NARANJA, tint(NARANJA, .6), "white", tint(AZUL, .6), AZUL])
# Probabilidad de la clase 1: azul para la clase 0, blanco en la frontera y naranja para la clase 1.
CMAP_CLASES = LinearSegmentedColormap.from_list("clases", [AZUL, tint(AZUL, .6), "white", tint(NARANJA, .6), NARANJA])
CMAP_AZUL, CMAP_NARANJA = sequential(AZUL, "azul"), sequential(NARANJA, "naranja")
CMAP_VERDE, CMAP_MORADO = sequential(VERDE, "verde"), sequential(MORADO, "morado")


def apply_style():
    """Aplicar el estilo común de las figuras; se llama una vez tras start_lab."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "figure.facecolor": "white",
        "axes.facecolor": "white", "savefig.facecolor": "white",
        "font.size": 10.5, "axes.titlesize": 11.5, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlepad": 8, "axes.labelsize": 10.5,
        "figure.titlesize": 13, "figure.titleweight": "bold",
        "text.color": TINTA, "axes.labelcolor": TINTA, "axes.edgecolor": PIZARRA,
        "xtick.color": TINTA, "ytick.color": PIZARRA, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.grid": False, "grid.color": REJILLA, "grid.linewidth": .8,
        "legend.frameon": False, "legend.fontsize": 9.5,
        "lines.linewidth": 2.1, "lines.markersize": 6.5,
        "axes.prop_cycle": cycler(color=SERIE), "image.cmap": "viridis",
    })


def soft_grid(ax, axis="y"):
    """Rejilla tenue detrás de los datos; no se usa sobre imágenes ni matrices."""
    ax.grid(True, axis=axis, color=REJILLA, linewidth=.8)


def panel(ax, letter, title):
    """Titular un panel como «a · Título» para poder citarlo desde el texto."""
    ax.set_title(f"{letter} · {title}", loc="left")


def label_bars(ax, bars, fmt="{:.2f}", pad=2, color=TINTA, size=8.5, min_height=None):
    """Escribir el valor sobre cada barra; min_height omite las barras casi vacías."""
    for bar in bars:
        height = bar.get_height()
        if min_height is not None and abs(height) < min_height:
            continue
        ax.annotate(fmt.format(height), (bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, pad if height >= 0 else -pad - 8), textcoords="offset points",
                    ha="center", va="bottom", fontsize=size, color=color)


def note(ax, text, xy, xytext, color=TINTA, size=9, **arrow):
    """Anotar un punto con una flecha fina; xy y xytext van en coordenadas de datos."""
    style = dict(arrowstyle="-|>", color=color, lw=1.1, shrinkA=0, shrinkB=3) | arrow
    return ax.annotate(text, xy=xy, xytext=xytext, fontsize=size, color=color,
                       ha="center", va="center", arrowprops=style)


def band(ax, x, mean, sd, color=AZUL, label=None, **line):
    """Dibujar una media y su banda de ±1 desviación estándar."""
    mean, sd = np.asarray(mean, float), np.asarray(sd, float)
    ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=.18, linewidth=0)
    return ax.plot(x, mean, color=color, label=label, **line)[0]


def reference_line(ax, value, text, axis="y", color=PIZARRA, **line):
    """Marcar un valor de referencia con una línea discontinua rotulada."""
    style = dict(color=color, linestyle="--", linewidth=1.2) | line
    if axis == "y":
        ax.axhline(value, **style)
        ax.annotate(text, (1, value), xycoords=("axes fraction", "data"), xytext=(-4, 3),
                    textcoords="offset points", ha="right", va="bottom", fontsize=8.5, color=color)
    else:
        ax.axvline(value, **style)
        ax.annotate(text, (value, 1), xycoords=("data", "axes fraction"), xytext=(4, -4),
                    textcoords="offset points", ha="left", va="top", fontsize=8.5, color=color)


def _cell(value, digits):
    if isinstance(value, (bool, np.bool_)):
        return "sí" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{value:.{digits}f}"
    return str(value)


def show_table(rows, columns=None, digits=3, title=None, best=None):
    """Mostrar una lista de diccionarios como tabla.

    columns permite elegir y renombrar columnas con un diccionario {clave: rótulo}.
    best resalta en negrita el máximo ("max") o el mínimo ("min") de una columna.
    """
    from IPython.display import Markdown, display

    rows = list(rows)
    if not rows:
        raise ValueError("La tabla requiere al menos una fila.")
    columns = columns or {key: key for key in rows[0]}
    if not isinstance(columns, dict):
        columns = {key: key for key in columns}
    marked = set()
    for key, rule in (best or {}).items():
        values = [float(row[key]) for row in rows]
        target = max(values) if rule == "max" else min(values)
        marked |= {(i, key) for i, value in enumerate(values) if np.isclose(value, target)}
    numeric = {key: all(isinstance(row[key], (int, float, np.integer, np.floating))
                        and not isinstance(row[key], (bool, np.bool_)) for row in rows)
               for key in columns}
    # Una barra en |0⟩ o en una norma no debe crear una columna de Markdown.
    def escape(value):
        return str(value).replace("|", "&#124;").replace("\n", " ")

    lines = ["| " + " | ".join(map(escape, columns.values())) + " |",
             "|" + "|".join("---:" if numeric[key] else ":---" for key in columns) + "|"]
    for i, row in enumerate(rows):
        cells = [escape(_cell(row[key], digits)) for key in columns]
        cells = [f"**{text}**" if (i, key) in marked else text for text, key in zip(cells, columns)]
        lines.append("| " + " | ".join(cells) + " |")
    display(Markdown((f"**{title}**\n\n" if title else "") + "\n".join(lines)))


def show_animation(fig, update, frames, out, name, fps=10, dpi=80, hold=1.6, colors=128):
    """Guardar una animación como GIF en la carpeta de resultados y mostrarla.

    update(frame) redibuja la figura para un fotograma; frames es un entero o una secuencia.
    hold es el tiempo en segundos que permanece el último fotograma antes de recomenzar.
    La maquetación se calcula en el primer fotograma y se congela: así el encuadre no cambia
    y cada fotograma se dibuja más rápido. Con las animaciones desactivadas se muestra
    únicamente el estado final.
    """
    from io import BytesIO

    from IPython.display import Image as Embedded, display
    from PIL import Image

    frames = list(range(frames)) if isinstance(frames, (int, np.integer)) else list(frames)
    if not frames:
        raise ValueError("La animación requiere al menos un fotograma.")
    if not ANIMATE:
        update(frames[-1])
        fig.savefig(Path(out) / f"{name}.png", dpi=dpi)
        plt.show()
        plt.close(fig)
        return
    size = tuple(int(side * dpi) for side in fig.get_size_inches())
    engine = fig.get_layout_engine()
    if engine is not None and hasattr(engine, "set"):
        # Un margen algo mayor evita que los títulos toquen el borde del fotograma.
        try:
            engine.set(w_pad=.09, h_pad=.09)
        except TypeError:
            pass
    images = []
    for index, frame in enumerate(frames):
        update(frame)
        if index == 0:
            fig.canvas.draw()
            fig.set_layout_engine("none")
        buffer = BytesIO()
        fig.savefig(buffer, format="rgba", dpi=dpi)
        images.append(Image.frombuffer("RGBA", size, buffer.getvalue(), "raw", "RGBA", 0, 1).convert("RGB"))
    plt.close(fig)
    # Una paleta común, calculada sobre varios fotogramas, reduce el archivo a menos de la mitad.
    sample = images[::max(1, len(images) // 6)][:6] + [images[-1]]
    mosaic = Image.new("RGB", (size[0], size[1] * len(sample)))
    for row, image in enumerate(sample):
        mosaic.paste(image, (0, row * size[1]))
    palette = mosaic.quantize(colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    images = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
    path = Path(out) / f"{name}.gif"
    durations = [round(1000 / fps)] * (len(images) - 1) + [round(1000 * hold)]
    images[0].save(path, save_all=True, append_images=images[1:], duration=durations, loop=0)
    display(Embedded(data=path.read_bytes(), format="gif"))


def check(answer, expected, hint="Vuelve a la figura o a la ecuación anterior.", tol=1e-6):
    """Dar retroalimentación uniforme a una predicción escrita por el participante.

    answer=None indica que la predicción sigue pendiente. expected puede ser un valor,
    una secuencia numérica o una función que reciba la respuesta y devuelva True o False.
    """
    if answer is None:
        print("… Pendiente · escribe tu predicción y vuelve a ejecutar la celda.")
        return None
    try:
        if callable(expected):
            right = bool(expected(answer))
        elif isinstance(expected, str) or isinstance(answer, str):
            right = str(answer).strip().lower() == str(expected).strip().lower()
        else:
            right = np.shape(answer) == np.shape(expected) and bool(np.allclose(answer, expected, atol=tol))
    except Exception:
        right = False
    print("✓ ¡Correcto!" if right else f"✗ Todavía no · {hint}")
    return right
