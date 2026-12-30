"""Comparación final con los mismos datos para todos los clasificadores."""
import matplotlib.pyplot as plt
import numpy as np
from . import AZUL, NARANJA, PIZARRA, TINTA, MORADO, VERDE, tint


def model_atlas(plane, rows):
    """Fronteras y confusiones de prueba de una misma semilla."""
    gx, gy, surfaces, points, labels = plane
    fig = plt.figure(figsize=(13, 9))
    grid = fig.add_gridspec(4, 4, height_ratios=(3, 1, 3, 1), hspace=.28, wspace=.24,
                            left=.035, right=.98, top=.90, bottom=.045)
    fig.suptitle(f"Las mismas dos lunas · semilla {rows[0]['seed']}", y=.98)
    fig.text(.5, .938, "Círculo azul = clase 0     ·     Triángulo naranja = clase 1"
             "", ha='center', color=PIZARRA)
    names = {'linear': 'SVM lineal', 'rbf': 'SVM RBF', 'QKE fijo': 'QSVM fija',
             'QKE alineado': 'QSVM alineada'}
    for index, row in enumerate(rows):
        band, col = divmod(index, 4)
        ax = fig.add_subplot(grid[2*band, col])
        name = row['modelo']
        field = surfaces[name]
        ax.contourf(gx, gy, field >= 0, levels=[-.5, .5, 1.5],
                    colors=[tint(AZUL, .88), tint(NARANJA, .87)])
        ax.contour(gx, gy, field, levels=[0], colors=TINTA, linewidths=1.3)
        for k, (color, symbol) in enumerate(((AZUL, 'o'), (NARANJA, '^'))):
            ax.scatter(*points[labels == k].T, c=color, marker=symbol, s=33,
                       edgecolors='white', linewidths=.6)
        ax.set(xlim=(gx.min(), gx.max()), ylim=(gy.min(), gy.max()), xticks=[], yticks=[])
        ax.set_title(names.get(name, name), color=TINTA, fontsize=11)
        ax.set_title(f"{int(row['vp']+row['vn'])}/{len(labels)}", loc='right', color=VERDE, fontsize=11)
        for spine in ax.spines.values():
            spine.set_visible(False)

        # Las cuatro casillas tienen posición fija para comparar errores por clase.
        table = fig.add_subplot(grid[2*band+1, col])
        table.axis("off")
        for pos, key in enumerate(('vn', 'fp', 'fn', 'vp')):
            i, j = divmod(pos, 2)
            clr = VERDE if i == j else NARANJA
            table.add_patch(plt.Rectangle((.28+.27*j, .51-.43*i), .26, .39,
                                          color=tint(clr, .86), ec="none"))
            table.text(.41+.27*j, .70-.43*i, str(row[key]), ha='center', va='center',
                       fontweight='bold', color=TINTA)
            if not j:
                table.text(.25, .70-.43*i, str(i), ha='right', va='center', fontsize=9)
            if not i:
                table.text(.41+.27*j, 1.03, str(j), ha='center', va='center', fontsize=9)
    key_ax = fig.add_subplot(grid[2:, 3])
    key_ax.axis("off")
    for y, text, color, weight in [
        (.96, "Cómo leer cada panel", TINTA, 'bold'),
        (.84, "El fondo indica la predicción.\nLos 40 símbolos de prueba\nmuestran la clase real.", PIZARRA, 'normal'),
        (.53, "Matriz de confusión", TINTA, 'bold'),
        (.42, "Filas · clase real\nColumnas · clase predicha", PIZARRA, 'normal'),
        (.20, "Diagonal · aciertos", VERDE, 'bold'),
        (.09, "Fuera de la diagonal · errores", NARANJA, 'bold')]:
        key_ax.text(.04, y, text, va='top', fontsize=10, linespacing=1.5, color=color, weight=weight)
    return fig
