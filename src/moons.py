"""Comparaciones emparejadas de las dos lunas para el día 2."""
import csv
from pathlib import Path
import numpy as np
from .common import REPEAT_SEEDS, moons_split


def compare_models(reference):
    """Unir por semilla y modelo, comprobando que la QNN repetida coincide."""
    pairs = {}
    for lab in ('05', '06'):
        with (Path(reference)/f'lab_{lab}/benchmark.csv').open(encoding='utf8') as f:
            for row in csv.DictReader(f):
                key = (int(row['seed']), row['modelo'])
                metrics = [float(row[k]) for k in ('accuracy', 'f1_clase_1')]
                if key in pairs:
                    if key[1] != 'QNN' or not np.allclose(metrics, pairs[key][:2]):
                        raise ValueError(f'Réplicas inconsistentes en {key}')
                pairs[key] = (*metrics, int(row.get('pares_qke', 0)))
    names = ('Logística', 'MLP', 'linear', 'rbf', 'QKE fijo', 'QKE alineado', 'QNN')
    return [dict(seed=seed, modelo=name, accuracy=acc, f1=f1, pares_qke=cost)
            for seed in REPEAT_SEEDS for name in names
            for acc, f1, cost in [pairs[seed, name]]]


def paired_effect(rows):
    """Diferencias de exactitud en puntos porcentuales y coste por réplica."""
    lookup = {(r['seed'], r['modelo']): r for r in rows}
    differences = []
    for seed in REPEAT_SEEDS:
        a, b = (lookup[seed, model] for model in ('QKE alineado', 'QKE fijo'))
        differences.append((seed, round(100*(a['accuracy']-b['accuracy']), 8),
                            a['pares_qke']-b['pares_qke']))
    return differences


def ablations(seeds=REPEAT_SEEDS, on_run=None):
    """Ajustar solo con entrenamiento y validación. La prueba queda reservada."""
    import torch
    from .qnn import HybridClassifier, parameters, fit_classifier
    from .common import decision_grid
    rows = []
    for seed in seeds:
        tr, va, _ = moons_split(seed)
        for depth, cnot in [(1, True), (2, True), (2, False), (3, True)]:
            torch.manual_seed(seed)
            model = HybridClassifier(depth, entangle=cnot)
            capture = on_run is not None and depth == 2 and seed == 42
            grid = decision_grid(tr[0])[-1] if capture else None
            history, frames, epoch, _ = fit_classifier(
                model, tr, va, seed=seed, grid=grid, snapshot_epochs=range(1, 31))
            best = history[epoch-1]
            rows.append(dict(seed=seed, capas=depth, cnot=int(cnot), parametros=parameters(model),
                             epoca=epoch, loss_val=best['loss_val'], accuracy_val=best['accuracy_val']))
            if capture:
                on_run(cnot, history, frames)
    return rows
