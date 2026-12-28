"""Experimentos emparejados en las dos lunas para los laboratorios 04–06."""
import json
from time import perf_counter

from contourpy import contour_generator
import numpy as np
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
import torch
from torch import nn

from . import late_gain
from ..common import atlas_subset, decision_grid, moons_split, write_table
from ..encoding import angle_map, fidelity_gram
from ..kernels import align_map, alignment, gram
from ..qnn import HybridClassifier, fit_classifier, logits, parameters


def _save(out, rows, view):
    write_table(out, "runs", rows)
    (out / "frames.json").write_text(
        json.dumps(view, allow_nan=False, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


def _fit_net(cfg, train, val, seed, depth, name, grid=None):
    torch.manual_seed(seed)
    if name == "MLP":
        width = cfg["mlp_width"]
        layers = []
        for index in range(depth):
            layers.extend((nn.Linear(width if index else 2, width), nn.Tanh()))
        model = nn.Sequential(*layers, nn.Linear(width, 1), nn.Flatten(0, 1))
        lr = cfg["mlp_lr"]
    else:
        model = HybridClassifier(depth, entangle=(name == "Con CNOT"))
        lr = cfg["qnn_lr"]
    history, frames, best, _ = fit_classifier(
        model, train, val, seed=seed, lr=lr, batch_size=cfg["batch_size"],
        epochs=cfg["epochs"], patience=cfg["patience"], min_delta=cfg["min_delta"],
        grid=grid, snapshot_epochs=range(1, cfg["epochs"] + 1),
    )
    return model, history, frames, best


def _boundaries(cfg, train, val, seed, results):
    """Repetir la primera semilla para que la visualización no altere el coste."""
    x, y = train[:2]
    gx, gy, grid = decision_grid(x, size=cfg["grid_size"])
    view = dict(seed=seed, points=np.column_stack((x, y)).round(7).tolist(),
                bounds=[gx.min(), gx.max(), gy.min(), gy.max()], frames=[])
    for row in results:
        depth, name = row["x"], row["series"]
        _, history, snapshots, best = _fit_net(cfg, train, val, seed, depth, name, grid)
        if best != row["epoch"] or not np.isclose(history[best-1]["loss_val"], row["loss_val"]):
            raise RuntimeError("La repetición de los contornos no reprodujo el ajuste.")
        for epoch, score in snapshots.items():
            lines = contour_generator(x=gx, y=gy, z=score.reshape(gx.shape)).lines(0.)
            view["frames"].append(dict(x=depth, series=name, epoch=epoch,
                loss_val=history[epoch-1]["loss_val"],
                lines=[vertices.round(6).tolist() for vertices in lines]))
    return view


def _depths(cfg, out):
    # Evitar que la primera fila cargue los módulos de optimización de PyTorch.
    warmup = nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.Adam([warmup])
    warmup.sum().backward()
    optimizer.step()
    rows = []
    first = cfg["seeds"][0]
    for seed in cfg["seeds"]:
        train, val, test = moons_split(seed)
        for depth in cfg["depths"]:
            for name in ("Con CNOT", "Sin CNOT", "MLP"):
                start = perf_counter()
                model, history, _, best = _fit_net(cfg, train, val, seed, depth, name)
                pred_val = logits(model, val[0]) >= 0
                prediction = logits(model, test[0]) >= 0
                seconds = perf_counter() - start
                rows.append(dict(seed=seed, x=depth, series=name,
                    value=np.mean(prediction == test[1]), seconds=seconds,
                    cost=getattr(model, "encoded_points", 0), parameters=parameters(model),
                    epoch=best, epochs_run=len(history),
                    late_gain=late_gain(history, cfg["patience"]), loss_val=history[best-1]["loss_val"],
                    accuracy_val=np.mean(pred_val == val[1]),
                    f1=f1_score(test[1], prediction, zero_division=0)))
    train, val, _ = moons_split(first)
    view = _boundaries(cfg, train, val, first, [r for r in rows if r["seed"] == first])
    _save(out, rows, view)


def _atlas(train, seed):
    x, y, ids = train
    index = atlas_subset(x, y, seed)
    return index, dict(seed=seed, ids=ids[index].tolist(), labels=y[index].tolist(), frames=[])


def _frame(view, index, row, matrix):
    selected = matrix[np.ix_(index, index)]
    view["frames"].append(dict(x=row["x"], series=row["series"],
                               matrix=selected.round(10).tolist()))


def _scales(cfg, out):
    rows = []
    maps = {"Producto": angle_map(), "Fase ZZ": angle_map(mode="phase"), "RBF": None}
    first = cfg["seeds"][0]
    for seed in cfg["seeds"]:
        train, _, _ = moons_split(seed)
        x, y, _ = train
        if seed == first:
            index, view = _atlas(train, seed)
        i, j = np.triu_indices(len(y), 1)
        same = y[i] == y[j]
        for scale in cfg["scales"]:
            for name, circuit in maps.items():
                start = perf_counter()
                if circuit is None:
                    matrix = rbf_kernel(x, gamma=scale**2 / 4)
                else:
                    matrix = fidelity_gram([circuit(point, scale=scale) for point in x])
                pairs = matrix[i, j]
                within, between = pairs[same].mean(), pairs[~same].mean()
                rows.append(dict(seed=seed, x=scale, series=name, value=within-between,
                                 seconds=perf_counter()-start, cost=0 if circuit is None else len(i),
                                 within=within, between=between))
                if seed == first:
                    _frame(view, index, rows[-1], matrix)
    _save(out, rows, view)


def _choose_svc(k_train, y, k_val, y_val, cfg, classical):
    """Seleccionar sin conocer el conjunto de prueba."""
    best_f1 = -1.
    for c in cfg["C"]:
        for gamma in cfg["rbf_gamma"] if classical else ["scale"]:
            svm = SVC(kernel="rbf" if classical else "precomputed", C=c, gamma=gamma)
            svm.fit(k_train, y)
            pred = svm.predict(k_val)
            f1 = f1_score(y_val, pred, zero_division=0)
            if f1 > best_f1:
                best, best_f1, acc = svm, f1, np.mean(pred == y_val)
    return best, best_f1, acc


def _kernel_fit(cfg, seed, split, subset, budget, name):
    (x, y, _), (xv, yv, _), (xt, yt, _) = split
    classical = name == "RBF"
    start = perf_counter()
    params = cfg["start"]
    calls = cost = 0
    if name == "QKE alineado":
        params, trace = align_map(x[subset], 2*y[subset]-1, start=params, budget=budget)
        calls = len(trace)
        cost = calls * len(subset) * (len(subset)-1) // 2
    if classical:
        train, val = x, xv
    else:
        train, val = gram(x, None, *params), gram(xv, x, *params)
        cost += len(x)*(len(x)-1)//2 + len(x)*(len(xv)+len(xt))
    svm, f1, accuracy = _choose_svc(train, y, val, yv, cfg, classical)
    prediction = svm.predict(xt if classical else gram(xt, x, *params))
    elapsed = perf_counter() - start
    # El diagnóstico usa el subconjunto de Powell, nunca las etiquetas de prueba.
    matrix = rbf_kernel(x, gamma=svm.gamma) if classical else train
    similarity = alignment(matrix[np.ix_(subset, subset)], 2*y[subset]-1)
    row = dict(seed=seed, x=budget, series=name, value=np.mean(prediction == yt),
               seconds=elapsed, cost=cost, alignment=similarity, evaluations=calls,
               f1_val=f1, accuracy_val=accuracy, f1=f1_score(yt, prediction, zero_division=0),
               C=svm.C, gamma=svm.gamma if classical else None,
               scale=None if classical else params[0], weight=None if classical else params[1])
    return row, matrix


def _alignment(cfg, out):
    rows = []
    first = cfg["seeds"][0]
    for seed in cfg["seeds"]:
        split = moons_split(seed)
        y = split[0][1]
        subset, _ = train_test_split(np.arange(len(y)), train_size=cfg["alignment_size"],
                                     stratify=y, random_state=seed)
        if seed == first:
            index, view = _atlas(split[0], seed)
        for budget in cfg["budgets"]:
            for name in ("QKE fijo", "QKE alineado", "RBF"):
                row, matrix = _kernel_fit(cfg, seed, split, subset, budget, name)
                rows.append(row)
                if seed == first:
                    _frame(view, index, row, matrix)
    _save(out, rows, view)


def run(lab, config, out):
    """Generar runs.csv para todas las réplicas y frames.json para la primera."""
    studies = {"04": _scales, "05": _depths, "06": _alignment}
    if lab != "05":
        return studies[lab](config, out)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            _depths(config, out)
    finally:
        torch.set_num_threads(threads)
