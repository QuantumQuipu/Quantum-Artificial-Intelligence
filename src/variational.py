"""VQE y QAOA con simulación exacta y estimadores de shots finitos."""
import numpy as np
from qiskit_aer import AerSimulator
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector

HAMILTONIAN = SparsePauliOp.from_list([("IZ", 1), ("ZI", 1), ("XX", 0.5)])
SQUARE = ((0, 1), (1, 2), (2, 3), (3, 0))


def vqe_ansatz(parameters, entangle=True):
    first, second = parameters
    circuit = QuantumCircuit(2)
    # Preparar |11>, que minimiza los dos términos Z en ausencia de XX.
    circuit.x(0)
    circuit.x(1)
    circuit.ry(first, 0)
    if entangle:
        # Para segundo=0, restringe el estado al sector par {|00>, |11>}.
        circuit.cx(0, 1)
        circuit.x(1)
    circuit.ry(second, 1)
    return circuit


def vqe_energy(parameters, entangle=True):
    """Evaluar la expectativa exacta del Hamiltoniano del laboratorio."""
    state = Statevector.from_instruction(vqe_ansatz(parameters, entangle))
    return state.expectation_value(HAMILTONIAN).real


def measured_counts(circuit, shots, rng):
    """Medir en Z y ordenar el histograma por índice computacional, incluido el cero."""
    measured = circuit.measure_all(inplace=False)
    counts = AerSimulator().run(measured, shots=shots, seed_simulator=int(rng.integers(2**31))).result()
    histogram = np.zeros(2**circuit.num_qubits, dtype=int)
    for index, count in counts.get_counts().int_outcomes().items():
        histogram[index] = count
    return histogram


def pauli_shots(parameters, shots, rng):
    """Devolver los signos de Z₀, Z₁ y X₀X₁ en tres lotes independientes de Aer."""
    circuits = []
    for wires in ([0], [1], [0, 1]):
        circuit = vqe_ansatz(parameters)
        if len(wires) == 2:
            circuit.h(wires)  # Medir X en ambos qubits.
        circuit.measure_all()
        circuits.append(circuit)
    result = AerSimulator().run(circuits, shots=shots, memory=True,
                                seed_simulator=int(rng.integers(2**31))).result()
    # Aer escribe q₁q₀. El producto XX es positivo cuando coinciden los dos bits.
    return np.array([[1 if bits[1] == "0" else -1 for bits in result.get_memory(0)],
                     [1 if bits[0] == "0" else -1 for bits in result.get_memory(1)],
                     [1 if bits[0] == bits[1] else -1 for bits in result.get_memory(2)]])


def sampled_energy(parameters, shots, rng):
    means = pauli_shots(parameters, shots, rng).mean(axis=1)
    weights = HAMILTONIAN.coeffs.real
    return weights @ means, np.sqrt(weights**2 @ (1 - means**2) / shots)


def cut_values(n=4, edges=SQUARE):
    # XOR vale uno precisamente cuando los extremos tienen etiquetas distintas.
    labels = np.arange(2**n)
    return sum((((labels >> a) ^ (labels >> b)) & 1 for a, b in edges),
               start=np.zeros_like(labels))


def qaoa_circuit(parameters, n=4, edges=SQUARE):
    circuit = QuantumCircuit(n)
    circuit.h(range(n))
    for gamma, beta in np.asarray(parameters).reshape(-1, 2):
        # El signo de RZZ viene de C=(I-ZZ)/2; la parte identidad es fase global.
        for a, b in edges:
            circuit.rzz(-gamma, a, b)
        # RX usa la convención exp(-i * angulo * X / 2).
        circuit.rx(2 * beta, range(n))
    return circuit


def qaoa_distribution(parameters, n=4, edges=SQUARE):
    return Statevector.from_instruction(qaoa_circuit(parameters, n, edges)).probabilities()


def optimize_trace(objective, start, budget=150):
    """Registrar todas las evaluaciones, incluidas las propuestas rechazadas."""
    trace = []

    def recorded(parameters):
        value = objective(parameters)
        # Copiar el arreglo conserva cada punto si SciPy reutiliza sus buffers.
        trace.append((np.array(parameters, copy=True), float(value)))
        return value

    result = minimize(recorded, start, method="COBYLA",
                      options={"maxiter": budget, "tol": 1e-6})
    return result, trace


def vqe_slice_energy(theta):
    """Energía analítica del ansatz entrelazado con segundo ángulo cero."""
    return -2 * np.cos(theta) - .5 * np.sin(theta)


def vqe_landscape_energy(theta1, theta2):
    """Energía analítica del ansatz entrelazado para cualquier par de ángulos.

    Con theta2 = 0 coincide con vqe_slice_energy. Admite arreglos de NumPy.
    """
    # <Z0> = -cos θ1, <Z1> = -cos θ1 cos θ2 y <X0 X1> = -sin θ1 cos θ2.
    return -np.cos(theta1) * (1 + np.cos(theta2)) - .5 * np.sin(theta1) * np.cos(theta2)


def vqe_product_energy(theta1, theta2):
    """Energía analítica del ansatz producto (entangle=False). Admite arreglos de NumPy."""
    # Sin CNOT el correlador se factoriza: <X0 X1> = <X0><X1> = sin θ1 sin θ2.
    return -np.cos(theta1) - np.cos(theta2) + .5 * np.sin(theta1) * np.sin(theta2)
