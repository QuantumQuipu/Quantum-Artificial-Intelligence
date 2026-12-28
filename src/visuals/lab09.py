"""Dibujos del Lab 09 · Quantum Agent Arena.

Cada función recibe datos ya calculados en el notebook y devuelve una figura (o los tres
elementos que necesita ``show_animation``). El código de color es el del laboratorio:
azul para la política cuántica, naranja para la MLP y para retornos y empujes a la derecha,
verde para gradientes, morado para parámetros y pizarra para la política uniforme.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import FuncNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Wedge

from . import (AZUL, CMAP_CLASES, CMAP_SIGNO, MORADO, NARANJA, ORO, PIZARRA, REJILLA, TINTA, VERDE,
               panel, soft_grid, tint)

# Nombre legible y color de cada política en todas las figuras del laboratorio.
MODELS = {"cuantica": ("Cuántica", AZUL), "mlp": ("MLP", NARANJA), "uniforme": ("Uniforme", PIZARRA)}
# Umbral de fallo del ángulo en CartPole-v1 (12 grados) y longitud dibujada del poste, en metros.
LIMIT_DEG, POLE = 12.0, 1.0
COORDINATES = ("Posición [m]", "Velocidad [m/s]", "Ángulo [rad]", "Velocidad angular [rad/s]")


def es(value, fmt=".2f"):
    """Escribir un número con coma decimal y signo menos tipográfico, como en el texto."""
    return format(value, fmt).replace(".", ",").replace("-", "−")


def miles(value):
    """Escribir un entero con espacio fino de millares: 2600 → «2 600»."""
    return f"{int(value):,}".replace(",", "\u202f")


# --------------------------------------------------------------------------- Sección 1: el entorno
def cart_scene(ax, color, title):
    """Crear los elementos móviles de un carro con poste y devolverlos en un diccionario.

    El abanico claro marca los ±12° permitidos: cuando el poste sale de él, la partida termina.
    """
    ax.set(xlim=(-.95, .95), ylim=(-.12, 1.42), aspect="equal", xticks=[-.5, 0, .5], yticks=[])
    ax.set_xlabel("Posición del carro [m]", fontsize=8.5)
    ax.tick_params(labelsize=8)
    ax.spines["left"].set_visible(False)
    ax.set_title(title, loc="left", fontsize=10.5)
    # El riel es fijo; el abanico, el carro y el poste se recolocan en cada fotograma.
    ax.axhline(0, color=PIZARRA, lw=1.2)
    cone = Wedge((0, .18), POLE * 1.06, 90 - LIMIT_DEG, 90 + LIMIT_DEG, color=tint(color, .84), lw=0)
    cart = Rectangle((-.2, 0), .4, .18, color=color)
    ax.add_patch(cone)
    ax.add_patch(cart)
    pole, = ax.plot([], [], "-", color=TINTA, lw=3.4, solid_capstyle="round")
    tip, = ax.plot([], [], "o", color=TINTA, ms=6)
    # La flecha indica la acción sorteada en el estado que se está mostrando.
    arrow = ax.annotate("", xy=(0, .09), xytext=(0, .09),
                        arrowprops=dict(arrowstyle="-|>", color=TINTA, lw=2.4, mutation_scale=16))
    status = ax.text(.03, .97, "", transform=ax.transAxes, ha="left", va="top", fontsize=8.8)
    return dict(cone=cone, cart=cart, pole=pole, tip=tip, arrow=arrow, status=status)


def place_cart(scene, state, action=None, text=""):
    """Colocar el carro y el poste en un estado; action=None oculta la flecha (partida terminada)."""
    position, _, angle, _ = state
    scene["cart"].set_x(position - .2)
    scene["cone"].set_center((position, .18))
    end = (position + POLE * np.sin(angle), .18 + POLE * np.cos(angle))
    scene["pole"].set_data([position, end[0]], [.18, end[1]])
    scene["tip"].set_data([end[0]], [end[1]])
    arrow = scene["arrow"]
    arrow.set_visible(action is not None)
    if action is not None:
        # La flecha nace en el costado del carro hacia el que se empuja.
        sign = 1 if action else -1
        arrow.set_position((position + sign * .24, .09))
        arrow.xy = (position + sign * .72, .09)
    scene["status"].set_text(text)


def replay_scene(games, p_right, dice, colors=(PIZARRA, AZUL, NARANJA), scenario=None):
    """Preparar la repetición sincronizada de partidas con el mismo inicio y los mismos sorteos.

    games    diccionario {nombre: Trajectory}, en el orden de los paneles superiores;
    p_right  diccionario {nombre: P(derecha | s_t)} en cada estado visitado;
    dice     dado común de la partida: en el paso t se empuja a la derecha si P(derecha) ≥ dado[t].
    Devuelve (fig, update, frames) para ``show_animation``; cada fotograma es un paso del entorno.
    """
    names = list(games)
    last = max(len(game.actions) for game in games.values())
    fig = plt.figure(figsize=(9, 5), layout="constrained")
    # Dos franjas independientes: arriba los tres carros, abajo las dos series temporales.
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.05])
    scenes = [cart_scene(ax, color, f"{'abc'[k]} · {name}")
              for k, (ax, name, color) in enumerate(zip(top.subplots(1, 3), names, colors))]
    ax_p, ax_a = bottom.subplots(1, 2)
    # Panel d: probabilidad de «derecha» de cada agente y dado compartido por los tres.
    styles = [dict(ls=(0, (4, 2)), lw=1.8), dict(ls="-", lw=3.6, alpha=.8), dict(ls="-", lw=1.4)]
    curves = [ax_p.plot([], [], color=color, label=name, **style)[0]
              for name, color, style in zip(names, colors, styles)]
    dots, = ax_p.plot([], [], "o", color=TINTA, ms=4.2, ls="", label="Dado común")
    ax_p.axhline(.5, color=REJILLA, lw=1)
    # El eje se alarga a la derecha para que la leyenda no tape ninguna decisión.
    ax_p.set(xlim=(-.6, last + 12.5), ylim=(0, 1), xticks=range(0, last + 1, 5),
             xlabel="Paso", ylabel="P(derecha)")
    panel(ax_p, "d", "Derecha si P(derecha) supera el dado")
    ax_p.legend(loc="center right", fontsize=8, handlelength=1.9, borderaxespad=.1)
    # Panel e: ángulo del poste y umbrales de fallo.
    traces = [ax_a.plot([], [], color=color, **style)[0] for color, style in zip(colors, styles)]
    heads = [ax_a.plot([], [], "o", color=color, ms=5)[0] for color in colors]
    for sign in (-1, 1):
        ax_a.axhline(sign * LIMIT_DEG, color=TINTA, ls="--", lw=1.1)
    ax_a.text(.3, LIMIT_DEG - .8, "umbral de fallo ±12°", fontsize=8, va="top", color=TINTA)
    ax_a.set(xlim=(-.6, last + .6), ylim=(-15, 15), xlabel="Paso", ylabel="Ángulo del poste [°]")
    soft_grid(ax_a)
    panel(ax_a, "e", "El ángulo decide el final")
    head = f"Escenario {scenario} · " if scenario is not None else ""

    def update(step):
        """Mostrar el estado de cada agente tras `step` transiciones (congelado si ya terminó)."""
        for scene, curve, trace, marker, name in zip(scenes, curves, traces, heads, names):
            game = games[name]
            total = len(game.actions)
            k = min(step, total)
            degrees = np.degrees(game.states[:k + 1, 2])
            if k < total:
                text = f"paso {k} · ángulo {es(degrees[-1], '+.1f')}°"
                place_cart(scene, game.states[k], game.actions[k], text)
            else:
                place_cart(scene, game.states[k], None, f"terminó tras {total} pasos")
            # Decisiones ya tomadas: una probabilidad por estado con acción.
            shown = min(step + 1, total)
            curve.set_data(np.arange(shown), p_right[name][:shown])
            trace.set_data(np.arange(k + 1), degrees)
            marker.set_data([k], [degrees[-1]])
        dots.set_data(np.arange(min(step + 1, last)), dice[:min(step + 1, last)])
        fig.suptitle(f"{head}paso {step} de {last}", x=.01, ha="left")

    return fig, update, range(last + 1)


def episode_figure(episode, limits, titles=COORDINATES):
    """Las cuatro coordenadas de un episodio, el empuje elegido en cada paso y los umbrales de fallo.

    limits = {columna: umbral} para las coordenadas cuyo valor puede terminar la partida.
    """
    states, actions = episode.states, episode.actions
    steps = np.arange(len(states))
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.4), layout="constrained", sharex=True)
    for k, (ax, letter) in enumerate(zip(axes.flat, "abcd")):
        ax.plot(steps, states[:, k], color=PIZARRA, lw=1.3, zorder=1)
        # Cada estado con acción se colorea según el empuje elegido en ese instante.
        for action, color, label in ((0, AZUL, "empuje a la izquierda"), (1, NARANJA, "empuje a la derecha")):
            chosen = np.flatnonzero(actions == action)
            ax.plot(chosen, states[chosen, k], "o", color=color, ms=4.8, zorder=2, label=label)
        # El último estado no tiene acción asociada: es el que cruza el umbral.
        ax.plot(steps[-1], states[-1, k], "X", color=TINTA, ms=8, zorder=3, label="estado final, sin acción")
        if k in limits:
            limit = float(limits[k])
            for sign in (-1, 1):
                ax.axhline(sign * limit, color=TINTA, ls="--", lw=1.1)
                ax.axhspan(sign * limit, sign * 1.3 * limit, color=tint(NARANJA, .78), lw=0)
            ax.set_ylim(-1.3 * limit, 1.3 * limit)
            share = 100 * np.abs(states[:, k]).max() / limit
            ax.text(.02, .2, f"máximo alcanzado: {es(share, '.0f')} % del umbral",
                    transform=ax.transAxes, fontsize=8.8)
            ax.text(.02, .955, "zona de fallo", transform=ax.transAxes, fontsize=8.2, va="top", color=NARANJA)
        else:
            ax.axhline(0, color=REJILLA, lw=1)
        ax.set_ylabel(titles[k])
        panel(ax, letter, titles[k].split(" [")[0])
    for ax in axes[1]:
        ax.set_xlabel("Paso")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=9)
    return fig


def fork_figure(left, right, theory, durations, sample):
    """Dos ramas que solo difieren en el primer empuje y la duración típica de la política uniforme.

    left, right  estados de las dos ramas (misma semilla y mismos empujes posteriores);
    theory       separación angular prevista por la ley del seno hiperbólico, en grados;
    durations    duración de muchas partidas con política uniforme; sample, la del episodio mostrado.
    """
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(10, 3.6), layout="constrained")
    count = min(len(left), len(right))
    for states, color, label in ((left, AZUL, "primero a la izquierda"), (right, NARANJA, "primero a la derecha")):
        ax_a.plot(np.arange(len(states)), np.degrees(states[:, 2]), "o-", color=color, ms=3.6, lw=1.6, label=label)
    for sign in (-1, 1):
        ax_a.axhline(sign * LIMIT_DEG, color=TINTA, ls="--", lw=1.1)
    ax_a.set(xlabel="Paso", ylabel="Ángulo del poste [°]", ylim=(-16, 16))
    ax_a.legend(loc="center left", bbox_to_anchor=(0, .29), fontsize=8.3)
    soft_grid(ax_a)
    panel(ax_a, "a", "Un empuje, dos partidas")
    # La separación solo aparece en el ángulo dos pasos después: el empuje cambia antes las velocidades.
    steps = np.arange(2, count)
    gap = np.abs(np.degrees(right[:count, 2] - left[:count, 2]))
    ax_b.semilogy(steps, theory[2:count], "-", color=VERDE, lw=2.2, label="ley sinh, Ec. (1c)")
    ax_b.semilogy(steps, gap[2:], "o", color=TINTA, ms=4.5, label="simulación")
    ax_b.axhline(LIMIT_DEG, color=TINTA, ls="--", lw=1.1)
    ax_b.text(steps[0], LIMIT_DEG * .9, "referencia de 12°", fontsize=8.5, va="top")
    ax_b.set(xlabel="Paso", ylabel="Separación entre ramas [°]", xticks=range(2, count, 3),
             ylim=(None, LIMIT_DEG * 1.25))
    ax_b.set_yticks([1, 2, 5, 10], labels=["1", "2", "5", "10"])
    ax_b.legend(loc="lower right", fontsize=8.3)
    soft_grid(ax_b)
    panel(ax_b, "b", "La diferencia crece")
    # Distribución de duraciones al azar: un episodio es una muestra de este histograma.
    ax_c.hist(durations, bins=np.arange(8, durations.max() + 4, 4), color=tint(PIZARRA, .55), edgecolor="white")
    ax_c.axvline(durations.mean(), color=TINTA, lw=1.6)
    ax_c.axvline(sample, color=NARANJA, lw=1.6, ls="--")
    top = ax_c.get_ylim()[1]
    ax_c.text(durations.mean() + 2.5, .97 * top, f"media {es(durations.mean(), '.1f')}", fontsize=8.6, va="top")
    ax_c.text(durations.mean() + 2.5, .86 * top, f"nuestro episodio: {int(sample)}", fontsize=8.6, va="top",
              color=NARANJA)
    ax_c.set(xlabel="Duración [pasos]", ylabel="Partidas", xlim=(5, durations.max() + 4))
    panel(ax_c, "c", f"Al azar, en {miles(len(durations))} partidas")
    return fig


# --------------------------------------------------------------------------- Sección 2: la política
def decision_map(ax, angle, velocity, probability, title, path=None, limit=None, rule=None):
    """Mapa de P(derecha) en el corte x = ẋ = 0, con la frontera P = ½.

    path   estados de una partida para superponer su recorrido en (ángulo, velocidad angular);
    limit  umbral de fallo del ángulo, en radianes; rule = c dibuja la recta ϑ + c·ϑ̇ = 0.
    """
    grid = np.asarray(probability).reshape(angle.shape)
    image = ax.pcolormesh(angle, velocity, grid, shading="gouraud", cmap=CMAP_CLASES, vmin=0, vmax=1,
                          rasterized=True)
    # La frontera solo existe si el mapa cruza el valor ½ dentro del corte.
    if grid.min() < .5 < grid.max():
        ax.contour(angle, velocity, grid, levels=[.5], colors=[TINTA], linewidths=1.4)
    if limit is not None:
        for sign in (-1, 1):
            ax.axvline(sign * limit, color=TINTA, ls=":", lw=1)
    if rule is not None:
        ax.plot(angle[0], -angle[0] / rule, color=VERDE, ls="--", lw=1.6)
    if path is not None:
        ax.plot(path[:, 2], path[:, 3], "-", color=TINTA, lw=1.1)
        ax.plot(path[0, 2], path[0, 3], "o", color="white", mec=TINTA, ms=5.5)
        ax.plot(path[-1, 2], path[-1, 3], "X", color=TINTA, ms=7)
    ax.set(xlim=(angle.min(), angle.max()), ylim=(velocity.min(), velocity.max()),
           xlabel="Ángulo [rad]", ylabel="Velocidad angular [rad/s]")
    ax.set_title(title, loc="left")
    return image


def readout_figure(angle_axis, z_angle, speed_axis, z_speed, angle, velocity, p_right, limit):
    """Las dos lecturas del circuito, cada una frente a su coordenada, y el mapa que producen."""
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(10, 3.5), layout="constrained",
                                           width_ratios=[1, 1, 1.25])
    for ax, letter, axis, values, scale, name, unit in (
            (ax_a, "a", angle_axis, z_angle, limit, r"$\langle Z_2\rangle$ lee el ángulo", "Ángulo [rad]"),
            (ax_b, "b", speed_axis, z_speed, 2., r"$\langle Z_3\rangle$ lee la velocidad",
             "Velocidad angular [rad/s]")):
        # Referencia de la Ec. (3): un qubit sin capas entrenables daría −sin(arctan(s/c)).
        ax.plot(axis, -np.sin(np.arctan(axis / scale)), color=PIZARRA, ls="--", lw=1.4, label="un qubit, Ec. (3)")
        ax.plot(axis, values, color=AZUL, lw=2.4, label="circuito inicial")
        ax.axhline(0, color=REJILLA, lw=1)
        ax.axvline(0, color=REJILLA, lw=1)
        ax.set(xlabel=unit, ylabel="Valor esperado", ylim=(-1.05, 1.05))
        panel(ax, letter, name)
    ax_a.legend(loc="upper right", fontsize=8.3)
    image = decision_map(ax_c, angle, velocity, p_right, "c · Política cuántica inicial", limit=limit)
    fig.colorbar(image, ax=ax_c, label="P(empujar a la derecha)")
    return fig


def before_after_figure(angle, velocity, before, after, cut, probes, limit,
                        labels=("Inicial", "2 600 interacciones")):
    """Mapas de decisión antes y después del ajuste y su corte a velocidad angular cero.

    before, after  P(derecha) en la malla; cut = (ángulos, P antes, P después) con ϑ̇ = 0;
    probes         ángulos de sondeo en los que se anota el cambio de probabilidad.
    """
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(10, 3.6), layout="constrained",
                                           width_ratios=[1, 1, 1.1])
    for ax, letter, values, label in ((ax_a, "a", before, labels[0]), (ax_b, "b", after, labels[1])):
        image = decision_map(ax, angle, velocity, values, f"{letter} · {label}", limit=limit)
        # La horizontal marca el corte que se dibuja en el panel c.
        ax.axhline(0, color=TINTA, lw=.9, ls=(0, (1, 2)))
    ax_b.set_ylabel("")
    fig.colorbar(image, ax=[ax_a, ax_b], label="P(empujar a la derecha)", pad=.02)
    axis, p_before, p_after = cut
    ax_c.plot(axis, p_before, color=AZUL, ls=(0, (4, 2)), lw=1.8, label=labels[0])
    ax_c.plot(axis, p_after, color=AZUL, lw=2.6, label=labels[1])
    ax_c.axhline(.5, color=REJILLA, lw=1)
    for probe in probes:
        # Flecha del valor inicial al final en cada ángulo de sondeo.
        start, end = np.interp(probe, axis, p_before), np.interp(probe, axis, p_after)
        ax_c.annotate("", xy=(probe, end), xytext=(probe, start),
                      arrowprops=dict(arrowstyle="-|>", color=NARANJA, lw=1.8, shrinkA=0, shrinkB=0))
        ax_c.plot([probe, probe], [start, end], "o", color=NARANJA, ms=4.5)
        side = -1 if probe < 0 else 1
        ax_c.text(probe + side * .014, (start + end) / 2 - (.045 if side > 0 else 0), es(end - start, "+.3f"), fontsize=8.8, color=NARANJA,
                  va="center", ha="right" if side < 0 else "left")
    ax_c.set(xlabel="Ángulo [rad]", ylabel="P(derecha) en el corte", ylim=(0, 1),
             xlim=(axis.min(), axis.max()))
    ax_c.legend(loc="upper left", fontsize=8.3)
    soft_grid(ax_c)
    panel(ax_c, "c", "Corte con velocidad angular cero")
    return fig


# --------------------------------------------------------------------------- Sección 3: REINFORCE
def returns_scene(returns, rewards):
    """Animar la recurrencia G_t = r_t + γ·G_{t+1}, del último paso al primero.

    returns = {γ: retornos descontados de la partida}; rewards, las recompensas (todas valen 1).
    """
    gammas = list(returns)
    total = len(rewards)
    steps = np.arange(total)
    fig, axes = plt.subplots(1, len(gammas), figsize=(9, 4.1), layout="constrained", sharey=True)
    top = total + 2.5

    def update(frame):
        """Dibujar los `frame` retornos ya calculados; el que se está construyendo va en dos tramos."""
        cursor = total - frame
        for ax, letter, gamma in zip(axes, "abc", gammas):
            g = returns[gamma]
            ax.clear()
            # Referencia sin descuento: pasos que quedan hasta el final de la partida.
            ax.plot(steps, total - steps, color=PIZARRA, lw=1.2, ls="--", label="pasos restantes (γ = 1)")
            ax.bar(steps[cursor + 1:], g[cursor + 1:], color=tint(NARANJA, .6), width=.84, label="retornos ya calculados")
            if cursor < total:
                later = g[cursor + 1] if cursor + 1 < total else 0.
                # Tramo inferior: lo que ya valía el futuro, descontado un paso. Tramo superior: la recompensa.
                ax.bar([cursor], [gamma * later], color=tint(NARANJA, .25), width=.84, label="γ · retorno siguiente")
                ax.bar([cursor], [rewards[cursor]], bottom=[gamma * later], color=TINTA, width=.84,
                       label="recompensa del paso")
                text = (f"$G_{{{cursor}}}$ = {es(rewards[cursor], '.0f')} + {es(gamma)} × {es(later)}"
                        f" = {es(g[cursor])}")
            else:
                text = "Empezamos por el final: después no hay recompensa"
            ax.text(.98, .97, text, transform=ax.transAxes, ha="right", va="top", fontsize=9.6)
            horizon = 1 / (1 - gamma)
            if horizon < top:
                ax.axhline(horizon, color=VERDE, lw=1.3, ls=":")
                ax.text(.3, horizon + .4, f"límite 1/(1−γ) = {es(horizon, '.0f')}", color=VERDE, fontsize=8.6)
            ax.set(xlim=(-.8, total - .2), ylim=(0, top), xlabel="Paso t", xticks=range(0, total, 4))
            soft_grid(ax)
            panel(ax, letter, f"γ = {es(gamma)}")
        axes[0].set_ylabel("Retorno descontado $G_t$")
        axes[-1].legend(loc="center right", bbox_to_anchor=(1, .67), fontsize=8.2)
        fig.suptitle(f"La recurrencia recorre la partida hacia atrás · pasos calculados: {frame} de {total}", x=.01, ha="left")

    return fig, update, range(total + 1)


def credit_figure(returns, baseline, gamma):
    """Peso γ^t (G_t − B) de cada transición de un lote real, sin referencia y con ella.

    returns es la lista de retornos descontados de los episodios del lote; baseline, la referencia B.
    Cada fila es un episodio y cada casilla, una transición.
    """
    returns = sorted(returns, key=len, reverse=True)
    longest = len(returns[0])
    weights = {}
    for reference in (0., baseline):
        table = np.full((len(returns), longest), np.nan)
        for row, g in enumerate(returns):
            table[row, :len(g)] = gamma**np.arange(len(g)) * (g - reference)
        weights[reference] = table
    scale = np.nanmax(np.abs(weights[0.]))
    # La raíz con signo hace visibles los pesos pequeños sin ocultar los grandes.
    norm = FuncNorm((lambda w: np.sign(w) * np.sqrt(np.abs(w)), lambda r: np.sign(r) * r**2), vmin=-scale, vmax=scale)
    fig = plt.figure(figsize=(10, 4.1), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[2.1, 1])
    ax_a, ax_b, ax_c = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[:, 1])
    rows = np.arange(len(returns))
    for ax, letter, reference, title in ((ax_a, "a", 0., "Sin referencia: todo suma"),
                                         (ax_b, "b", baseline, f"Con referencia B = {es(baseline, '.1f')}: el final resta")):
        image = ax.pcolormesh(np.arange(longest + 1), np.arange(len(returns) + 1), weights[reference],
                              cmap=CMAP_SIGNO, norm=norm, rasterized=True)
        # Una marca separa, en cada episodio, las transiciones reforzadas de las desaconsejadas.
        for row, values in enumerate(weights[reference]):
            negative = np.flatnonzero(values < 0)
            if len(negative):
                ax.plot([negative[0]] * 2, [row + .08, row + .92], color=TINTA, lw=1.5)
        ax.set(yticks=rows + .5, yticklabels=[f"{len(g)} pasos" for g in returns], xlim=(0, longest))
        ax.invert_yaxis()
        ax.tick_params(length=0)
        panel(ax, letter, title)
    ax_a.tick_params(labelbottom=False)
    ax_b.set_xlabel("Paso t dentro del episodio")
    bar = fig.colorbar(image, ax=[ax_a, ax_b], label="Peso de la transición", pad=.015)
    bar.set_ticks([-60, -20, -5, 0, 5, 20, 60])
    # El balance de pesos de cada fila todavía no incluye las derivadas de los logaritmos.
    for reference, offset, color, label in ((0., -.19, tint(PIZARRA, .45), "sin referencia"),
                                            (baseline, .19, TINTA, "con referencia")):
        sums = np.nansum(weights[reference], axis=1)
        bars = ax_c.barh(rows + offset, sums, height=.36, color=color, label=label)
        for bar, value in zip(bars, sums):
            ax_c.annotate(miles(value) if value >= 0 else es(value, ".0f"),
                          (value, bar.get_y() + bar.get_height() / 2), xytext=(4 if value >= 0 else -4, 0),
                          textcoords="offset points", va="center", ha="left" if value >= 0 else "right",
                          fontsize=8)
    ax_c.axvline(0, color=TINTA, lw=.9)
    ax_c.set(yticks=rows, yticklabels=[f"{len(g)} pasos" for g in returns], xlabel="Suma de pesos del episodio")
    ax_c.invert_yaxis()
    ax_c.margins(x=.22)
    ax_c.legend(loc="lower right", fontsize=8.3)
    soft_grid(ax_c, "x")
    panel(ax_c, "c", "Balance por episodio")
    return fig


def variance_figure(grid, curves, marks, samples, component):
    """Varianza del estimador del gradiente en función de la referencia B.

    curves   {modelo: V(B) / V(0)} sobre la malla grid;
    marks    {modelo: {"usada": B del entrenamiento, "optima": B*}};
    samples  (sin referencia, con B*): una componente del gradiente, episodio a episodio.
    """
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(9.6, 3.7), layout="constrained")
    for kind, ratio in curves.items():
        name, color = MODELS[kind]
        ax_a.plot(grid, ratio, color=color, label=name)
        for key, marker in (("usada", "s"), ("optima", "*")):
            value = marks[kind][key]
            ax_a.plot(value, np.interp(value, grid, ratio), marker, color=color, ms=11 if marker == "*" else 6.5,
                      mec="white", zorder=3)
    ax_a.axhline(1, color=PIZARRA, ls="--", lw=1.1)
    ax_a.text(grid[0], 1.12, "sin referencia", ha="left", fontsize=8.6, color=PIZARRA)
    ax_a.plot([], [], "s", color=PIZARRA, label="B usada al entrenar")
    ax_a.plot([], [], "*", color=PIZARRA, ms=11, label="B* óptima, Ec. (7b)")
    ax_a.set(xlabel="Referencia B", ylabel="Varianza relativa V(B) / V(0)", ylim=(0, None))
    ax_a.legend(fontsize=8.3, loc="upper left")
    soft_grid(ax_a)
    panel(ax_a, "a", "La varianza es una parábola en B")
    plain, reduced = samples
    edges = np.linspace(min(plain.min(), reduced.min()), max(plain.max(), reduced.max()), 31)
    ax_b.hist(plain, bins=edges, color=tint(PIZARRA, .5), label=f"sin referencia · sd {es(plain.std(ddof=1), '.1f')}")
    ax_b.hist(reduced, bins=edges, color=VERDE, alpha=.75, label=f"con B* · sd {es(reduced.std(ddof=1), '.1f')}")
    ax_b.axvline(plain.mean(), color=TINTA, lw=1.4)
    ax_b.set(xlabel=f"Gradiente estimado con un episodio · {component}", ylabel="Episodios")
    ax_b.legend(fontsize=8.3)
    panel(ax_b, "b", "Menor dispersión del sesgo")
    return fig


# --------------------------------------------------------------------------- Sección 4: comparación
def training_figure(curves, budgets, first):
    """Retornos de entrenamiento: una semilla en detalle y las tres medias móviles.

    curves[(modelo, semilla)] = dict(end=…, returns=…, mean=…, sd=…, window=…).
    """
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained", sharey=True)
    for (kind, seed), curve in curves.items():
        name, color = MODELS[kind]
        window, end = curve["window"], curve["end"]
        if seed == first:
            # Panel a: cada punto es un episodio completo; la banda es la dispersión de la ventana.
            ax_a.scatter(end, curve["returns"], color=color, s=9, alpha=.28, linewidths=0)
            ax_a.plot(end[window - 1:], curve["mean"], color=color, label=name)
            ax_a.fill_between(end[window - 1:], np.maximum(curve["mean"] - curve["sd"], 0),
                              curve["mean"] + curve["sd"], color=color, alpha=.13, linewidth=0)
        ax_b.plot(end[window - 1:], curve["mean"], color=color, lw=2.2 if seed == first else 1.1,
                  alpha=1 if seed == first else .6, label=name if seed == first else None)
    for ax in (ax_a, ax_b):
        for budget in budgets:
            ax.axvline(budget, color=TINTA, ls=":", lw=1)
        ax.set_xlabel("Interacciones acumuladas")
        soft_grid(ax)
    ax_a.set_ylabel("Retorno total del episodio")
    ax_b.legend(loc="upper left")
    top = ax_a.get_ylim()[1]
    for budget in budgets:
        ax_a.text(budget - 25, .97 * top, f"checkpoint\n{miles(budget)}", ha="right", va="top", fontsize=8.2)
    panel(ax_a, "a", f"Semilla {first}: episodios, media móvil y dispersión")
    panel(ax_b, "b", "Media móvil de las tres semillas")
    return fig


def checkpoint_figure(evaluation, summary, kinds, budgets):
    """Retorno medio de evaluación en cada checkpoint: réplicas, media y desviación entre semillas."""
    fig, ax = plt.subplots(figsize=(7.6, 4), layout="constrained")
    shifts = np.linspace(-45, 45, len(kinds))
    for kind, shift in zip(kinds, shifts):
        name, color = MODELS[kind]
        group = [row for row in summary if row["modelo"] == kind]
        x = np.array([row["pasos_train"] for row in group]) + shift
        mean = np.array([row["retorno_medio"] for row in group])
        ax.errorbar(x, mean, yerr=[row["sd_entre_seeds"] for row in group], fmt="o-", capsize=4,
                    color=color, label=name, zorder=3)
        # Las réplicas individuales se dibujan huecas detrás de la media.
        for row in evaluation:
            if row["modelo"] == kind:
                ax.plot(row["pasos_train"] + shift, row["retorno_medio"], "o", mfc="white", mec=color, ms=5,
                        alpha=.9, zorder=2)
        ax.annotate(es(mean[-1], ".1f"), (x[-1], mean[-1]), xytext=(9, 0), textcoords="offset points",
                    color=color, fontsize=9, va="center")
    ax.set(xlabel="Interacciones de entrenamiento", ylabel="Retorno medio de evaluación",
           xlim=(-160, budgets[-1] + 330))
    ax.set_xticks([0, *budgets], labels=[miles(value) for value in (0, *budgets)])
    ax.plot([], [], "o", mfc="white", mec=PIZARRA, ms=5, label="una réplica (10 escenarios)")
    ax.legend(loc="upper left")
    soft_grid(ax)
    ax.set_title("Media y desviación entre tres entrenamientos", loc="left")
    return fig


def errorbar_anatomy(returns, seeds, budget):
    """Anatomía de una barra de error: episodios, media de cada réplica y dispersión entre réplicas.

    returns[modelo] es una matriz (réplicas, escenarios) de retornos en un mismo checkpoint.
    """
    fig, axes = plt.subplots(1, len(returns), figsize=(10, 3.8), layout="constrained", sharey=True)
    for ax, letter, (kind, values) in zip(axes, "abc", returns.items()):
        name, color = MODELS[kind]
        means = values.mean(axis=1)
        overall, spread = means.mean(), means.std(ddof=1)
        # Banda: media ± desviación entre réplicas, lo que dibuja la barra de error de la Ec. (10).
        ax.axhspan(overall - spread, overall + spread, color=tint(color, .78), lw=0)
        ax.axhline(overall, color=color, lw=1.6)
        for i, row in enumerate(values):
            ax.plot(i + np.linspace(-.2, .2, len(row)), row, "o", color=color, ms=4.2, alpha=.5)
            ax.plot(i, means[i], "D", color=TINTA, ms=7, zorder=3)
        ax.set(xticks=range(len(seeds)), xticklabels=[f"semilla\n{seed}" for seed in seeds],
               xlim=(-.55, len(seeds) - .45))
        soft_grid(ax)
        panel(ax, letter, f"{name} · $s_R$ = {es(spread, '.1f')}")
    axes[0].set_ylabel(f"Retorno tras {miles(budget)} interacciones")
    axes[0].plot([], [], "o", color=PIZARRA, ms=4.2, alpha=.6, label="un episodio")
    axes[0].plot([], [], "D", color=TINTA, ms=7, label="media de la réplica")
    axes[2].legend(*axes[0].get_legend_handles_labels(), loc="upper left", fontsize=8.3)
    return fig


def paired_figure(quantum, classical, scenarios, seeds, highlight=0):
    """Comparación emparejada cuántica–MLP: por escenario, por entrenamiento y diferencia a diferencia.

    quantum, classical  matrices (réplicas, escenarios) de retornos con los pesos finales;
    highlight           índice del escenario de la partida inicial.
    """
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(10.4, 4), layout="constrained",
                                           width_ratios=[1.15, 1, 1])
    blue, orange = MODELS["cuantica"][1], MODELS["mlp"][1]
    for ax, a, b, labels in ((ax_a, quantum[0], classical[0], scenarios),
                             (ax_b, quantum.mean(axis=1), classical.mean(axis=1), seeds)):
        rows = np.arange(len(a))
        ax.hlines(rows, a, b, color=PIZARRA, lw=1.6, alpha=.55)
        ax.plot(a, rows, "o", color=blue, ms=8, label="Cuántica")
        ax.plot(b, rows, "s", color=orange, ms=5.5, label="MLP")
        ax.set(yticks=rows, yticklabels=labels, xlabel="Retorno sin descuento")
        ax.invert_yaxis()
        soft_grid(ax, "x")
    # La partida del inicio es una sola fila de las diez del panel a.
    ax_a.axhspan(highlight - .45, highlight + .45, color=tint(ORO, .65), lw=0, zorder=0)
    ax_a.annotate("la partida del inicio", (quantum[0, highlight], highlight), xytext=(26, 1),
                  textcoords="offset points", fontsize=8.6, va="center")
    ax_a.set_ylabel("Escenario de evaluación")
    ax_a.legend(loc="lower right", fontsize=8.3)
    panel(ax_a, "a", f"Semilla {seeds[0]}: diez escenarios")
    ax_b.set_ylabel("Semilla de entrenamiento")
    for row, (a, b) in enumerate(zip(quantum.mean(axis=1), classical.mean(axis=1))):
        ax_b.annotate(es(a - b, "+.1f"), (max(a, b), row), xytext=(8, 0), textcoords="offset points",
                      fontsize=8.8, va="center")
    ax_b.margins(x=.22, y=.25)
    panel(ax_b, "b", "Media de diez escenarios")
    # Panel c: las treinta diferencias, agrupadas por entrenamiento.
    difference = quantum - classical
    for row, values in enumerate(difference):
        ax_c.plot(values, row + np.linspace(-.22, .22, len(values)), "o", color=PIZARRA, ms=4.6, alpha=.6)
        ax_c.plot(values.mean(), row, "D", color=TINTA, ms=7.5, zorder=3)
    ax_c.axvline(0, color=TINTA, lw=1)
    ax_c.set(yticks=range(len(seeds)), yticklabels=seeds, xlabel="Cuántica − MLP en el mismo escenario",
             ylim=(len(seeds) - .5, -.5))
    ax_c.text(.02, .02, "← MLP", transform=ax_c.transAxes, fontsize=8.4, color=orange)
    ax_c.text(.98, .02, "cuántica →", transform=ax_c.transAxes, fontsize=8.4, color=blue, ha="right")
    soft_grid(ax_c, "x")
    panel(ax_c, "c", "Treinta diferencias")
    return fig


def seeds_figure(study, budgets, differences, null):
    """Estudio con cinco semillas: quién va delante en cada corte y qué dicen las diferencias.

    study[serie][presupuesto]  medias por semilla (diez escenarios cada una);
    differences[presupuesto]   cuántica − MLP, semilla a semilla;
    null[presupuesto]          medias de las 32 reasignaciones de signo (prueba de permutación).
    """
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(10.4, 3.9), layout="constrained",
                                           width_ratios=[1.25, .9, 1])
    names = {"Cuántica": AZUL, "MLP": NARANJA, "Uniforme": PIZARRA}
    points = [0, *budgets]
    for (name, color), shift in zip(names.items(), (-.22, 0, .22)):
        for column, budget in enumerate(points):
            values = np.asarray(study[name][budget])
            ax_a.plot(np.full(len(values), column + shift), values, "o", mfc="white", mec=color, ms=4.6, alpha=.9)
            ax_a.errorbar(column + shift, values.mean(), yerr=values.std(ddof=1), fmt="D", color=color, ms=6.5,
                          capsize=4, zorder=3, label=name if column == 0 else None)
    ax_a.set(xticks=range(len(points)), xticklabels=[miles(p) for p in points],
             xlabel="Interacciones de entrenamiento", ylabel="Retorno medio de evaluación")
    ax_a.legend(loc="upper left", fontsize=8.5)
    soft_grid(ax_a)
    panel(ax_a, "a", "Cinco entrenamientos por política")
    for column, budget in enumerate(budgets):
        values = np.asarray(differences[budget])
        ax_b.plot(column + np.linspace(-.16, .16, len(values)), values, "o", color=PIZARRA, ms=5.5, alpha=.75)
        error = values.std(ddof=1) / np.sqrt(len(values))
        ax_b.errorbar(column + .32, values.mean(), yerr=error, fmt="D", color=TINTA, ms=7, capsize=4)
        ax_b.annotate(es(values.mean(), "+.1f"), (column + .32, values.mean()), xytext=(9, 0),
                      textcoords="offset points", ha="left", va="center", fontsize=8.8)
    ax_b.axhline(0, color=TINTA, lw=1)
    ax_b.set(xticks=np.arange(len(budgets)) + .1, xticklabels=[miles(b) for b in budgets],
             xlim=(-.5, len(budgets) - .05), xlabel="Interacciones de entrenamiento",
             ylabel="Cuántica − MLP por semilla")
    soft_grid(ax_b)
    panel(ax_b, "b", "Diferencias emparejadas")
    # Panel c: si las etiquetas fueran intercambiables, cada signo podría invertirse.
    for row, budget in enumerate(budgets):
        observed = np.mean(differences[budget])
        values = np.sort(np.asarray(null[budget]))
        extreme = np.abs(values) >= abs(observed) - 1e-9
        ax_c.plot(values[~extreme], np.full((~extreme).sum(), row), "|", color=PIZARRA, ms=15, mew=1.6)
        ax_c.plot(values[extreme], np.full(extreme.sum(), row), "|", color=VERDE, ms=15, mew=1.9)
        ax_c.plot(observed, row, "D", color=TINTA, ms=7, zorder=3)
        ax_c.text(0, row - .33, f"{extreme.sum()} de {len(values)} tan extremas o más · "
                  f"p = {es(extreme.mean(), '.3f')}", ha="center", fontsize=8.5)
    ax_c.axvline(0, color=REJILLA, lw=1)
    ax_c.set(yticks=range(len(budgets)), yticklabels=[miles(b) for b in budgets], ylim=(len(budgets) - .45, -.75),
             xlabel="Diferencia media al invertir signos", ylabel="Interacciones")
    panel(ax_c, "c", "¿Podría ser solo azar?")
    return fig


# --------------------------------------------------------------------------- Sección 5: la política aprendida
def checkpoint_maps(angle, velocity, maps, budgets, paths=None, limit=None, rule=None):
    """Mapas de decisión por arquitectura (filas) y checkpoint (columnas), con una partida superpuesta.

    maps[(modelo, presupuesto)] = P(derecha) en la malla; paths usa las mismas claves.
    """
    kinds = [kind for kind in MODELS if any(key[0] == kind for key in maps)]
    fig, axes = plt.subplots(len(kinds), len(budgets), figsize=(10, 2.9 * len(kinds)), layout="constrained",
                             sharex=True, sharey=True, squeeze=False)
    for row, kind in enumerate(kinds):
        for column, budget in enumerate(budgets):
            ax = axes[row, column]
            when = "inicial" if budget == 0 else miles(budget)
            path = None if paths is None else paths[kind, budget].states
            image = decision_map(ax, angle, velocity, maps[kind, budget],
                                 f"{'abcdef'[row * len(budgets) + column]} · {MODELS[kind][0]} · {when}",
                                 path=path, limit=limit, rule=rule)
            if path is not None:
                ax.text(.5, .04, f"{len(path) - 1} pasos", transform=ax.transAxes, ha="center", fontsize=8.6,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=.8, pad=2))
            if row < len(kinds) - 1:
                ax.set_xlabel("")
            if column:
                ax.set_ylabel("")
    fig.colorbar(image, ax=axes, label="P(empujar a la derecha)", pad=.015)
    # Una sola leyenda, debajo de la malla, explica los trazos comunes a los seis mapas.
    keys = [Line2D([], [], color=TINTA, lw=1.4, label="frontera P = ½"),
            Line2D([], [], color=TINTA, lw=1, ls=":", label="umbral de ±12°")]
    if rule is not None:
        keys.append(Line2D([], [], color=VERDE, lw=1.6, ls="--", label=f"regla a mano, c = {es(rule, '.1f')} s"))
    if paths is not None:
        keys.append(Line2D([], [], color=TINTA, lw=1.1, marker="X", ms=6, label="partida del escenario 9100"))
    fig.legend(handles=keys, loc="outside lower center", ncols=len(keys), fontsize=8.2)
    return fig


def training_map_scene(angle, velocity, snapshots, timeline, curves, budgets, limit=None):
    """Animar los mapas de decisión de las dos políticas mientras se entrenan.

    snapshots[modelo]  lista de (interacciones, P(derecha) en la malla), empezando por la política inicial;
    timeline           interacciones mostradas en cada fotograma;
    curves[modelo]     (interacciones, media móvil del retorno de entrenamiento).
    """
    kinds = list(snapshots)
    fig, axes = plt.subplots(1, len(kinds) + 1, figsize=(9, 3.5), layout="constrained",
                             width_ratios=[1] * len(kinds) + [1.05])
    top = 1.08 * max(curve[1].max() for curve in curves.values())

    def update(frame):
        """Mostrar, para cada política, la última actualización hecha antes de `timeline[frame]`."""
        now = timeline[frame]
        for ax, letter, kind in zip(axes, "ab", kinds):
            ax.clear()
            done = [k for k, (steps, _) in enumerate(snapshots[kind]) if steps <= now]
            decision_map(ax, angle, velocity, snapshots[kind][done[-1]][1],
                         f"{letter} · {MODELS[kind][0]} · lote {len(done) - 1}", limit=limit)
        axes[1].set_ylabel("")
        ax = axes[-1]
        ax.clear()
        for kind in kinds:
            end, mean = curves[kind]
            ax.plot(end, mean, color=tint(MODELS[kind][1], .7), lw=1.4)
            ax.plot(end[end <= now], mean[end <= now], color=MODELS[kind][1], label=MODELS[kind][0])
        for budget in budgets:
            ax.axvline(budget, color=TINTA, ls=":", lw=1)
        ax.axvline(now, color=TINTA, lw=1.3)
        ax.set(xlim=(0, budgets[-1] * 1.03), ylim=(0, top), xlabel="Interacciones", ylabel="Retorno (media móvil)")
        ax.legend(loc="upper left", fontsize=8.3, facecolor="white", frameon=True, framealpha=.93, edgecolor="none")
        soft_grid(ax)
        panel(ax, "c", "Retorno al entrenar")
        fig.suptitle(f"Interacciones usadas: {miles(now)} de {miles(budgets[-1])}", x=.01, ha="left")

    return fig, update, range(len(timeline))


def scale_figure(tilts, rule_returns, learned, sampled, greedy, labels, uniform, limit=500):
    """Qué exige la tarea y qué cambia al dejar de sortear.

    tilts, rule_returns  inclinación c de la regla ϑ + c·ϑ̇ > 0 y su duración media;
    learned[modelo]      inclinación local aprendida por cada réplica;
    sampled, greedy      {modelo: duración media por réplica} sorteando acciones o eligiendo la más probable.
    """
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained", width_ratios=[1.1, 1])
    ax_a.semilogx(tilts, rule_returns, "o-", color=VERDE, ms=4.5, label="regla a mano")
    for kind, values in learned.items():
        name, color = MODELS[kind]
        for k, value in enumerate(values):
            ax_a.axvline(value, color=color, lw=1.5, ls="-" if kind == "cuantica" else "--",
                         label=f"{name}: inclinación aprendida" if k == 0 else None)
    ax_a.axhline(limit, color=TINTA, ls=":", lw=1)
    ax_a.set(xlabel=r"Inclinación $c$ de la regla $\vartheta + c\,\dot\vartheta > 0$  [s]",
             ylabel="Duración media en diez escenarios", ylim=(0, limit * 1.12))
    ax_a.legend(loc="lower right", fontsize=8.2)
    soft_grid(ax_a)
    panel(ax_a, "a", "Anticipar un paso basta en esta muestra")
    row = 0
    ticks = []
    for kind in sampled:
        name, color = MODELS[kind]
        for a, b, label in zip(sampled[kind], greedy[kind], labels):
            ax_b.hlines(row, a, b, color=color, lw=1.8, alpha=.6)
            ax_b.plot(a, row, "o", mfc="white", mec=color, ms=7, mew=1.8)
            ax_b.plot(b, row, "o", color=color, ms=7.5)
            ticks.append(f"{name} · {label}")
            row += 1
    ax_b.axvline(uniform, color=PIZARRA, ls="--", lw=1.2)
    ax_b.text(uniform * 1.06, row - .45, "uniforme", fontsize=8.4, color=PIZARRA, va="bottom")
    ax_b.axvline(limit, color=TINTA, ls=":", lw=1)
    ax_b.plot([], [], "o", mfc="white", mec=PIZARRA, ms=7, mew=1.8, label="sorteando acciones")
    ax_b.plot([], [], "o", color=PIZARRA, ms=7.5, label="acción más probable")
    ax_b.set(xscale="log", yticks=range(row), yticklabels=ticks, xlabel="Duración media en diez escenarios",
             ylim=(row - .4, -1.5), xlim=(15, limit * 1.25))
    ax_b.set_xticks([20, 50, 100, 200, 500], labels=["20", "50", "100", "200", "500"])
    ax_b.legend(loc="upper center", fontsize=8.3, ncols=2)
    soft_grid(ax_b, "x")
    panel(ax_b, "b", "Los mismos pesos, sin sorteo")
    return fig
