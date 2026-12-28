"""Evaluación comparativa reproducible para el laboratorio de kernels."""
from itertools import product
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from .common import classification_row
from .kernels import align_map, gram
from .qnn import HybridClassifier, fit_classifier, logits


def benchmark_models(tr, va, te, seed):
    """Comparar SVC, QKE y QNN con los mismos datos y selección por validación."""
    x, y, _ = tr
    x_val, y_val = va[:2]
    x_test, y_test = te[:2]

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
        prediction = estimator.predict(x_test)
        rows.append(classification_row(kind, y_test, prediction, seed=seed, f1_val=val_f1,
                    segundos=perf_counter()-started, C=estimator.C,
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
        k_train = gram(x, scale=params[0], weight=params[1])
        k_val = gram(x_val, x, *params)
        k_test = gram(x_test, x, *params)
        assert k_train.shape == (len(x), len(x)) and k_test.shape == (len(x_test), len(x))
        classifier, val_f1 = select(cs, lambda c: SVC(kernel="precomputed", C=c).fit(k_train, y),
                                    lambda svc: svc.predict(k_val))
        prediction = classifier.predict(k_test)
        # Conteo hipotético de QKE físico: omite diagonal y pares simétricos repetidos.
        pairs = len(x)*(len(x)-1)//2 + len(x)*(len(x_val)+len(x_test))
        pairs += len(trace)*len(subset)*(len(subset)-1)//2
        rows.append(classification_row(name, y_test, prediction, seed=seed, f1_val=val_f1,
                    segundos=perf_counter()-started, C=classifier.C, gamma_svc=None,
                    escala_mapa=params[0], peso_mapa=params[1],
                    pares_qke=pairs, puntos_qnn=0, shots=0))
        artifacts[name] = (classifier, prediction, params, trace, k_train, k_test)

    # Repetir la configuración QNN del laboratorio 05 sobre la misma partición.
    torch.manual_seed(seed)
    hybrid = HybridClassifier(2)
    _, _, _, elapsed = fit_classifier(hybrid, tr, va, seed=seed)
    validation_prediction = logits(hybrid, x_val) >= 0
    prediction = logits(hybrid, x_test) >= 0
    rows.append(classification_row("QNN", y_test, prediction, seed=seed,
                f1_val=f1_score(y_val, validation_prediction, zero_division=0),
                segundos=elapsed, C=None, gamma_svc=None, escala_mapa=None, peso_mapa=None, pares_qke=0,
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
    from .kernels import state_matrix
    from .encoding import fidelity_gram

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
