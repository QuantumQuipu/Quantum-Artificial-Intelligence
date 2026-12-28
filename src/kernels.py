"""Kernels de fidelidad, medición con Aer y alineación de mapas cuánticos."""
from functools import lru_cache

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from scipy.optimize import minimize

from .encoding import fidelity_gram


@lru_cache(maxsize=64)
def feature_map(scale=1.0, weight=0.7):
    x = ParameterVector("x", 2)
    circuit = QuantumCircuit(2)
    # Carga inicial de coordenadas con una escala compartida.
    circuit.ry(scale * x[0], 0)
    circuit.ry(scale * x[1], 1)
    # El término de interacción depende del punto y no se cancela en la fidelidad.
    circuit.rzz(weight * x[0] * x[1], 0, 1)
    circuit.ry(0.5 * weight * x[0], 0)
    circuit.ry(0.5 * weight * x[1], 1)
    return circuit


def bind(point, scale=1.0, weight=0.7):
    # Ligar con copia conserva intacta la plantilla parametrizada en caché.
    return feature_map(float(scale), float(weight)).assign_parameters(point)


def return_probability(a, b, scale=1.0, weight=0.7):
    # Primero preparar a, luego aplicar U(b) adjunta; la amplitud en cero es <b|a>.
    overlap = bind(a, scale, weight).compose(bind(b, scale, weight).inverse())
    return abs(Statevector.from_instruction(overlap).data[0])**2


def overlap_records(points, pairs, shots, seed, scale=1.0, weight=0.7):
    """Una fila por circuito y un booleano por disparo, verdadero solo para 00."""
    circuits = []
    for i, j in pairs:
        pair = bind(points[i], scale, weight).compose(bind(points[j], scale, weight).inverse())
        pair.measure_all()
        circuits.append(pair)
    # Una ejecución por lote. Aer mide ambos qubits y registra los bits de cada disparo.
    simulator = AerSimulator(method="statevector", max_parallel_threads=1)
    result = simulator.run(circuits, shots=int(shots), memory=True, seed_simulator=int(seed)).result()
    return np.stack([np.asarray(result.get_memory(i)) == "00" for i in range(len(circuits))])


def overlap_shots(a, b, shots, seed, scale=1.0, weight=0.7):
    """Estimar el retorno al estado 00 y su intervalo de Wilson a partir de medidas de Aer."""
    p = overlap_records([a, b], [(0, 1)], shots, seed, scale, weight).mean()
    # Intervalo de Wilson al 95 %, válido también si p es 0 o 1.
    z = 1.959963984540054
    center = (p + z*z/(2*shots)) / (1 + z*z/shots)
    radius = z * np.sqrt(p*(1-p)/shots + z*z/(4*shots**2)) / (1 + z*z/shots)
    return p, max(0, center - radius), min(1, center + radius)


def state_matrix(points, scale=1.0, weight=0.7):
    return np.array([Statevector.from_instruction(bind(x, scale, weight)).data for x in points])


def gram(points, other=None, scale=1.0, weight=0.7):
    a = state_matrix(points, scale, weight)
    b = None if other is None else state_matrix(other, scale, weight)
    return fidelity_gram(a, b)


def alignment(matrix, labels):
    # Etiquetas +/-1: producto positivo dentro de clase, negativo entre clases.
    target = np.outer(labels, labels)
    return np.sum(matrix * target) / (np.linalg.norm(matrix) * np.linalg.norm(target))


def align_map(features, labels, start=(1.0, 0.7), budget=35):
    trace = []

    def cost(params):
        matrix = gram(features, scale=params[0], weight=params[1])
        value = alignment(matrix, labels)
        trace.append((params.copy(), value))
        return -value

    minimize(cost, start, method="Powell", bounds=[(0.2, 2.5), (0.05, 2.5)],
             options={"maxfev": budget})
    # Un límite de evaluaciones puede interrumpir la última búsqueda lineal.
    best, _ = max(trace, key=lambda step: step[1])
    return best, trace


def gram_diagnostics(matrix, atol=1e-8):
    """Resumir espectro y similitudes fuera de la diagonal de una Gram simétrica."""
    kernel = np.asarray(matrix)
    n = len(kernel)
    if n < 2 or kernel.shape != (n, n) or not np.allclose(kernel, kernel.T):
        raise ValueError("Se requiere una matriz real simétrica de al menos dos puntos.")
    eigenvalues = np.linalg.eigvalsh(kernel)
    # Solo un triángulo contiene comparaciones no redundantes entre ejemplos distintos.
    off_diagonal = kernel[np.triu_indices(n, k=1)]
    return {"lambda_min": eigenvalues[0],
            "rango_numerico": np.count_nonzero(np.abs(eigenvalues) > atol),
            "autovalores_negativos": np.count_nonzero(eigenvalues < -atol),
            "similitud_media_no_diagonal": off_diagonal.mean(),
            "sd_similitud_no_diagonal": off_diagonal.std()}


def sample_gram(points, shots, seed, scale=1.0, weight=0.7):
    """Estimar los pares distintos con Aer, reflejar el triángulo y fijar la diagonal."""
    i, j = np.triu_indices(len(points), 1)
    sampled = np.eye(len(points))
    if len(i):
        hits = overlap_records(points, zip(i, j), shots, seed, scale, weight)
        sampled[i, j] = sampled[j, i] = hits.mean(axis=1)
    return sampled


def frobenius_rms(exact, shots):
    """Raíz del valor esperado de ||K_S − K||_F² cuando cada par usa `shots` disparos."""
    exact = np.asarray(exact)
    p = np.clip(exact[np.triu_indices(len(exact), 1)], 0, 1)
    # Cada par aparece dos veces en la matriz simétrica y aporta la varianza binomial p(1−p)/S.
    return np.sqrt(2 * np.sum(p * (1 - p)) / shots)


def psd_projection(matrix):
    """Matriz semidefinida positiva más cercana en norma de Frobenius."""
    values, vectors = np.linalg.eigh(np.asarray(matrix))
    # Recortar los autovalores negativos equivale a proyectar sobre el cono semidefinido.
    return (vectors * np.clip(values, 0, None)) @ vectors.T


def centered_alignment(matrix, labels):
    """Alineación tras centrar el kernel y las etiquetas con H = I − 11ᵀ/n."""
    n = len(labels)
    center = np.eye(n) - np.ones((n, n)) / n
    return alignment(center @ np.asarray(matrix) @ center, center @ np.asarray(labels, dtype=float))


def margin_summary(svc, kernel_train, labels):
    """Leer de una SVC ajustada sus multiplicadores, quién toca la cota y la anchura del margen.

    kernel_train es la matriz de Gram de entrenamiento (n × n) con la que se ajustó el modelo.
    Devuelve los α_i de todos los ejemplos, los índices de soporte en la cota α = C, los libres
    (0 < α < C) y la anchura 2/||w|| del margen en el espacio de características.
    """
    labels = np.asarray(labels)
    alphas = np.zeros(len(labels))
    alphas[svc.support_] = np.abs(svc.dual_coef_.ravel())
    signed = alphas * (2 * labels - 1)
    # ||w||² = Σ_ij α_i α_j y_i y_j K_ij, al sustituir w de la condición estacionaria.
    norm = np.sqrt(signed @ np.asarray(kernel_train) @ signed)
    at_bound = np.flatnonzero(alphas >= svc.C * (1 - 1e-6))
    free = np.setdiff1d(svc.support_, at_bound)
    return {"alphas": alphas, "en_cota": at_bound, "libres": free, "margen": 2 / norm}
