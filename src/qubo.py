"""QUBO para mochila y TSP, con implementación de QAOA en Qiskit."""
from dataclasses import dataclass

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from .variational import optimize_trace


@dataclass(frozen=True)
class Qubo:
    """Constante, términos lineales y coeficientes x_i x_j con i < j."""

    constant: float
    linear: np.ndarray
    quadratic: np.ndarray

    @property
    def num_bits(self):
        return len(self.linear)

    def energy(self, assignments):
        """Evaluar uno o varios bitstrings escritos en orden de qubit creciente."""
        x = np.asarray(assignments, dtype=float)
        return self.constant + x @ self.linear + np.einsum("...i,ij,...j->...", x, self.quadratic, x)

    def ising(self):
        """Coeficientes de I, Z_i y Z_i Z_j al sustituir x_i=(1-Z_i)/2."""
        constant = self.constant + self.linear.sum()/2 + self.quadratic.sum()/4
        incident = self.quadratic.sum(axis=0) + self.quadratic.sum(axis=1)
        fields = -self.linear/2 - incident/4
        return constant, fields, self.quadratic/4


def binary_assignments(num_bits):
    """La fila k representa |k> de Qiskit, con x_0 en la columna izquierda."""
    return (np.arange(1 << num_bits)[:, None] >> np.arange(num_bits)) & 1


def _squared_equalities(matrix, rhs, penalty):
    """Expandir penalty * ||A x - b||² y usar x_i²=x_i."""
    gram = matrix.T @ matrix
    linear = penalty * (np.diag(gram) - 2 * (matrix.T @ rhs))
    # x.T @ gram @ x visita cada interacción dos veces; aquí se guarda una sola.
    quadratic = np.triu(2 * penalty * gram, k=1)
    return Qubo(float(penalty * (rhs @ rhs)), linear, quadratic)


def knapsack_qubo(weights, values, capacity, penalty):
    """Mochila 0–1 con capacidad entera y holgura en binario."""
    weights = np.asarray(weights)
    values = np.asarray(values, dtype=float)
    if (weights.ndim != 1 or len(weights) == 0 or weights.shape != values.shape
            or np.any(weights <= 0) or not np.all(weights == np.floor(weights))
            or capacity < 0 or int(capacity) != capacity or not np.isfinite(penalty) or penalty <= 0):
        raise ValueError("Usa pesos enteros positivos, capacidad entera y penalización positiva.")
    slack_weights = 2 ** np.arange(int(capacity).bit_length(), dtype=int)
    row = np.r_[weights, slack_weights].astype(float)
    constraint = _squared_equalities(row[None, :], np.array([capacity]), penalty)
    linear = constraint.linear.copy()
    # El signo menos convierte la maximización del valor en minimización de energía.
    linear[:len(weights)] -= values
    return Qubo(constraint.constant, linear, constraint.quadratic), slack_weights


def tsp_qubo(distances, penalty):
    """TSP con ciudad 0 fija y orden (posición, ciudad restante) en el registro."""
    distances = np.asarray(distances, dtype=float)
    if (distances.ndim != 2 or distances.shape[0] != distances.shape[1]
            or len(distances) < 3 or not np.isfinite(distances).all() or np.any(distances < 0)
            or not np.allclose(np.diag(distances), 0) or not np.isfinite(penalty) or penalty <= 0):
        raise ValueError("Usa al menos tres ciudades, distancias finitas no negativas y penalización positiva.")
    remaining = len(distances) - 1
    indices = np.arange(remaining**2).reshape(remaining, remaining)
    # Las primeras restricciones recorren posiciones; las otras recorren ciudades.
    matrix = np.eye(remaining**2)[indices].sum(axis=1)
    city_matrix = np.eye(remaining**2)[indices.T].sum(axis=1)
    constraints = _squared_equalities(np.vstack((matrix, city_matrix)),
                                     np.ones(2 * remaining), penalty)
    linear = constraints.linear.copy()
    linear[indices[0]] += distances[0, 1:]
    linear[indices[-1]] += distances[1:, 0]
    quadratic = constraints.quadratic.copy()
    # Solo hay saltos entre posiciones consecutivas del registro; el depósito es lineal.
    for previous, following in zip(indices[:-1], indices[1:]):
        quadratic[np.ix_(previous, following)] += distances[1:, 1:]
    return Qubo(constraints.constant, linear, quadratic)


def tsp_routes(assignments, num_cities):
    """Devolver la máscara de rutas válidas y los ciclos correspondientes."""
    k = num_cities - 1
    tables = np.asarray(assignments).reshape(-1, k, k)
    feasible = np.all(tables.sum(axis=1) == 1, axis=1) & np.all(tables.sum(axis=2) == 1, axis=1)
    valid = tables[feasible]
    depot = np.zeros((len(valid), 1), dtype=int)
    return feasible, np.hstack((depot, valid.argmax(axis=2)+1, depot))


def qaoa_qubo_circuit(qubo, parameters):
    """Circuito de minimización con capa de costo RZ/RZZ y mezclador RX."""
    circuit = QuantumCircuit(qubo.num_bits)
    circuit.h(range(qubo.num_bits))
    _, fields, coupling = qubo.ising()
    active_fields = np.flatnonzero(fields)
    active_pairs = np.argwhere(coupling)
    for gamma, beta in np.asarray(parameters, dtype=float).reshape(-1, 2):
        # La constante de Ising aporta solo una fase global.
        for i in active_fields:
            circuit.rz(2 * gamma * fields[i], int(i))
        for i, j in active_pairs:
            circuit.rzz(2 * gamma * coupling[i, j], int(i), int(j))
        circuit.rx(2 * beta, range(qubo.num_bits))
    return circuit


def fit_qubo_qaoa(qubo, starts, budget=90):
    """Minimizar la expectativa exacta y devolver el mejor ajuste y sus evaluaciones."""
    energies = qubo.energy(binary_assignments(qubo.num_bits))

    def objective(angles):
        state = Statevector.from_instruction(qaoa_qubo_circuit(qubo, angles))
        return state.probabilities() @ energies

    runs = [optimize_trace(objective, start, budget) for start in starts]
    best = min((result for result, _ in runs), key=lambda result: result.fun)
    circuit = qaoa_qubo_circuit(qubo, best.x)
    return best, runs, Statevector.from_instruction(circuit).probabilities()


def solution_metrics(probabilities, energy, feasible, objective, optimum):
    """Separar energía penalizada, probabilidad válida y calidad condicional."""
    feasible_mass = probabilities[feasible].sum()
    is_optimal = feasible & np.isclose(objective, optimum, atol=1e-10, rtol=0)
    return {"energia_QUBO": probabilities @ energy,
            "p_factible": feasible_mass,
            "p_optimo": probabilities[is_optimal].sum(),
            "objetivo_condicional_factible": (probabilities[feasible] @ objective[feasible]
                                               / feasible_mass if feasible_mass > 0 else None)}
