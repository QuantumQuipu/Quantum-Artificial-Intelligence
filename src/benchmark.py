"""Evaluación comparativa reproducible para el laboratorio de kernels."""
from itertools import product
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from .common import classification_row
from .kernels import align_map, state_matrix
from .encoding import fidelity_gram
from .qnn import HybridClassifier, fit_classifier, logits


def benchmark_models(tr, va, te, seed, *, costs=None):
    """Comparar SVC, QKE y QNN con los mismos datos y selección por validación.

    ajuste_s incluye la selección en validación. prueba_ms mide la predicción
    del lote completo, incluida la construcción de la Gram de prueba en QKE.
    segundos conserva el tiempo total de ambas fases para los lectores anteriores.
    """
    x, y, _ = tr
    x_val, y_val = va[:2]
    x_test, y_test = te[:2]

    def register(name, started, trained, train_points=0, test_points=0):
        """Cerrar el cronómetro antes de calcular métricas de prueba o dibujar."""
        fit, test = trained - started, perf_counter() - trained
        if costs is not None:
            costs[name] = (fit, test, train_points, test_points)
        return dict(segundos=fit + test, ajuste_s=fit, prueba_ms=1000 * test)

    def select(candidates, fit, score):
        # Validación decide; el orden de candidatos deshace empates de forma reproducible.
        best_f1 = -1
        for setting in candidates:
            estimator = fit(setting)
            f1 = f1_score(y_val, score(estimator), zero_division=0)
            if f1 > best_f1:
                best, best_f1 = estimator, f1
        return best, best_f1

    rows, artifacts = [], {}
    cs = [.1, 1, 10]
    for kind in ("linear", "rbf"):
        started = perf_counter()
        gamma_options = ["scale"] if kind == "linear" else [.3, 1.5]
        estimator, val_f1 = select(product(cs, gamma_options),
            lambda setting: SVC(kernel=kind, C=setting[0], gamma=setting[1]).fit(x, y),
            lambda svc: svc.predict(x_val))
        trained = perf_counter()
        prediction = estimator.predict(x_test)
        timing = register(kind, started, trained)
        rows.append(classification_row(kind, y_test, prediction, seed=seed, f1_val=val_f1,
                    **timing, C=estimator.C,
                    gamma_svc=estimator.gamma if kind == "rbf" else None,
                    escala_mapa=None, peso_mapa=None, pares_qke=0, puntos_qnn=0, shots=None))
        artifacts[kind] = (estimator, prediction)

    # QKA recibe únicamente etiquetas del subconjunto estratificado de train.
    subset, _ = train_test_split(np.arange(len(y)), train_size=24, stratify=y, random_state=seed)
    p0 = (1., .7)
    for name in ("QKE fijo", "QKE alineado"):
        started = perf_counter()
        params, trace = align_map(x[subset], 2*y[subset]-1) if name.endswith("alineado") else (p0, [])
        # La SVC precomputada espera una columna por ejemplo de entrenamiento.
        # El simulador permite guardar los estados de entrenamiento y reutilizarlos.
        states = state_matrix(x, *params)
        k_train = fidelity_gram(states)
        k_val = fidelity_gram(state_matrix(x_val, *params), states)
        classifier, val_f1 = select(cs, lambda c: SVC(kernel="precomputed", C=c).fit(k_train, y),
                                    lambda svc: svc.predict(k_val))
        trained = perf_counter()
        k_test = fidelity_gram(state_matrix(x_test, *params), states)
        prediction = classifier.predict(k_test)
        timing = register(name, started, trained, len(trace)*len(subset)+len(x)+len(x_val), len(x_test))
        assert k_train.shape == (len(x), len(x)) and k_test.shape == (len(x_test), len(x))
        # Conteo hipotético de QKE físico: omite diagonal y pares simétricos repetidos.
        pairs = len(x)*(len(x)-1)//2 + len(x)*(len(x_val)+len(x_test))
        pairs += len(trace)*len(subset)*(len(subset)-1)//2
        rows.append(classification_row(name, y_test, prediction, seed=seed, f1_val=val_f1,
                    **timing, C=classifier.C, gamma_svc=None,
                    escala_mapa=params[0], peso_mapa=params[1],
                    pares_qke=pairs, puntos_qnn=0, shots=0))
        artifacts[name] = (classifier, prediction, params, trace, k_train, k_test)

    # Repetir la configuración QNN del laboratorio 05 sobre la misma partición.
    started = perf_counter()
    torch.manual_seed(seed)
    hybrid = HybridClassifier(2)
    fit_classifier(hybrid, tr, va, seed=seed)
    validation_prediction = logits(hybrid, x_val) >= 0
    val_f1 = f1_score(y_val, validation_prediction, zero_division=0)
    points = hybrid.encoded_points
    trained = perf_counter()
    prediction = logits(hybrid, x_test) >= 0
    timing = register("QNN", started, trained, points, hybrid.encoded_points-points)
    rows.append(classification_row("QNN", y_test, prediction, seed=seed, f1_val=val_f1,
                **timing, C=None, gamma_svc=None, escala_mapa=None, peso_mapa=None, pares_qke=0,
                puntos_qnn=hybrid.encoded_points, shots=0))
    artifacts["QNN"] = (hybrid, prediction)
    return rows, artifacts, subset


# --- Funciones añadidas para seguir la alineación paso a paso en el laboratorio 06 ----------------

def alignment_subset(labels, seed, size=24):
    """Subconjunto estratificado de train donde `benchmark_models` optimiza la alineación."""
    subset, _ = train_test_split(np.arange(len(labels)), train_size=size, stratify=labels,
                                 random_state=seed)
    return subset


def map_validation(train, validation, scale=1.0, weight=0.7, cs=(.1, 1, 10)):
    """Entrenar la SVM con un mapa dado y devolver sus métricas de validación.

    Repite la selección de `benchmark_models`: prueba cada C en orden y conserva el de mayor
    F1 de validación. Cada circuito se ejecuta una vez por dato. Reutilizamos las filas
    de entrenamiento para la alineación y para las tres SVM.
    """

    x, y = train[:2]
    x_val, y_val = validation[:2]
    train_states = state_matrix(x, scale, weight)
    val_states = state_matrix(x_val, scale, weight)
    k_train = fidelity_gram(train_states)
    k_val = fidelity_gram(val_states, train_states)
    best = None
    for c in cs:
        svc = SVC(kernel="precomputed", C=c).fit(k_train, y)
        prediction = svc.predict(k_val)
        f1 = f1_score(y_val, prediction, zero_division=0)
        # La desigualdad estricta deja el primer candidato en caso de empate.
        if best is None or f1 > best["f1_val"]:
            best = {"C": c, "f1_val": f1, "accuracy_val": np.mean(prediction == y_val),
                    "soportes": len(svc.support_), "modelo": svc, "gram_train": k_train}
    return best


def seven_models(seed, *, draw=False, predictions=None):
    """Recalcular la comparación de los Labs 05 y 06 en una partición común.

    Si se proporciona una lista en predictions, añadir una fila por modelo y
    ejemplo de prueba. La pareja (seed, id_ejemplo) identifica el mismo punto
    en los siete modelos, incluso cuando no se dibujan las fronteras.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix, precision_score, recall_score
    from torch import nn
    from .common import decision_grid, moons_split

    tr, va, te = moons_split(seed)
    xt, yt, test_ids = te
    costs = {}
    # Los mismos ajustes que en la primera comparación del Lab 06.
    _, models, _ = benchmark_models(tr, va, te, seed, costs=costs)
    start = perf_counter()
    logistic = LogisticRegression().fit(*tr[:2])
    ready = perf_counter()
    models['Logística'] = logistic, logistic.predict(xt)
    costs['Logística'] = ready-start, perf_counter()-ready, 0, 0

    # La red clásica conserva las cuatro unidades y las 30 épocas del Lab 05.
    start = perf_counter()
    torch.manual_seed(seed)
    mlp = nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 1), nn.Flatten(0, 1))
    fit_classifier(mlp, tr, va, seed=seed, lr=.025)
    ready = perf_counter()
    models['MLP'] = mlp, logits(mlp, xt) >= 0
    costs['MLP'] = ready-start, perf_counter()-ready, 0, 0

    order = ['Logística', 'MLP', 'linear', 'rbf', 'QNN', 'QKE fijo', 'QKE alineado']
    metrics, surfaces = [], {}
    for name in order:
        model, pred, *extra = models[name]
        if predictions is not None:
            predictions.extend(
                dict(seed=seed, id_ejemplo=int(idx), modelo=name, real=int(label), prediccion=int(value))
                for idx, label, value in zip(test_ids, yt, pred, strict=True)
            )
        fit, test, n_fit, n_test = costs[name]
        tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
        metrics.append(classification_row(
            name, yt, pred, seed=seed,
            precision=precision_score(yt, pred, zero_division=0),
            recall=recall_score(yt, pred, zero_division=0),
            vn=tn, fp=fp, fn=fn, vp=tp, ajuste_s=fit, prueba_ms=1000*test,
            entradas_ajuste=n_fit, entradas_prueba=n_test))
        if draw:
            # Las mallas no intervienen en los tiempos ni en el ajuste.
            gx, gy, points = decision_grid(tr[0], size=65)
            if name.startswith('QKE'):
                params = extra[0]
                features = fidelity_gram(state_matrix(points, *params), state_matrix(tr[0], *params))
                score = model.decision_function(features)
            elif name in ('QNN', 'MLP'):
                score = logits(model, points)
            else:
                score = model.decision_function(points)
            surfaces[name] = score.reshape(gx.shape)
    if draw:
        return metrics, (gx, gy, surfaces, xt, yt)
    return metrics, None
