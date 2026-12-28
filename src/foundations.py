"""Estados, medidas y teletransportación con feed-forward clásico."""
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import (DensityMatrix, Kraus, Pauli, Statevector,
                                  partial_trace)
from qiskit_aer import AerSimulator
from qiskit_aer.noise import pauli_error

AXIAL_STATES = {"0": (0, 0), "1": (np.pi, 0), "+": (np.pi / 2, 0),
                "-": (np.pi / 2, np.pi), "+i": (np.pi / 2, np.pi / 2),
                "-i": (np.pi / 2, -np.pi / 2)}


def qubit(theta, phi):
    """Preparar los ángulos de Bloch; la fase global queda libre."""
    circuit = QuantumCircuit(1)
    circuit.ry(theta, 0)
    circuit.rz(phi, 0)
    return circuit


def bloch(state):
    """Extraer coordenadas reales mediante las tres expectativas de Pauli."""
    return np.array([state.expectation_value(Pauli(axis)).real for axis in "XYZ"])


def phase_channel(p):
    """Canal I/Z en representación de Kraus, compatible con DensityMatrix y Aer."""
    return Kraus(pauli_error([("Z", p), ("I", 1 - p)])).to_instruction()


def bell_circuit(phase_error=0):
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    if phase_error:
        circuit.append(phase_channel(phase_error), [1])
    return circuit


def bell_and_mixture():
    # Desfasar por completo la mitad de Bob elimina los términos cruzados.
    return tuple(DensityMatrix.from_instruction(bell_circuit(p)) for p in (0, .5))


def measurement_distribution(state, basis):
    """bases en orden de la cadena de Qiskit (qubit más alto a la izquierda)."""
    circuit = QuantumCircuit(state.num_qubits)
    if len(basis) != state.num_qubits:
        raise ValueError("Indica una base de Pauli por qubit.")
    # La etiqueta de la izquierda representa el wire de mayor índice.
    for wire, axis in enumerate(reversed(basis)):
        if axis == "Y":
            circuit.sdg(wire)
        if axis in ("X", "Y"):
            circuit.h(wire)
        elif axis != "Z":
            raise ValueError(f"Base desconocida: {axis}")
    return state.evolve(circuit).probabilities()


def _teleport_start(theta, phi, phase_error):
    circuit = QuantumCircuit(3)
    circuit.compose(qubit(theta, phi), [0], inplace=True)
    circuit.compose(bell_circuit(phase_error), [1, 2], inplace=True)
    circuit.cx(0, 1)
    circuit.h(0)
    return circuit


def teleport_circuit(theta, phi, *, phase_error=0, apply_x=True, apply_z=True):
    circuit = QuantumCircuit(3, 2)
    circuit.compose(_teleport_start(theta, phi, phase_error), inplace=True)
    circuit.measure([0, 1], [0, 1])
    # Deshacer X^m1 Z^m0 requiere aplicar X y luego Z en orden temporal.
    if apply_x:
        with circuit.if_test((circuit.clbits[1], 1)):
            circuit.x(2)
    if apply_z:
        with circuit.if_test((circuit.clbits[0], 1)):
            circuit.z(2)
    return circuit


def teleport_sample(theta, phi, *, shots=1024, seed=42, **kwargs):
    """Promedio de densidades de Bob sobre ramas muestreadas por Aer."""
    circuit = teleport_circuit(theta, phi, **kwargs)
    # Aer reduce el estado a q2 y agrega las ramas de la medida de Alice.
    circuit.save_density_matrix([2], label="bob")
    simulator = AerSimulator(method="density_matrix", max_parallel_threads=1)
    compiled = transpile(circuit, simulator, seed_transpiler=seed, optimization_level=0)
    result = simulator.run(compiled, shots=shots, seed_simulator=seed).result()
    return DensityMatrix(result.data()["bob"]), result.get_counts()


def _deferred(theta, phi, phase_error, apply_x=True, apply_z=True):
    """Diferir la medida de Alice permite controlar las correcciones con sus qubits."""
    circuit = _teleport_start(theta, phi, phase_error)
    if apply_x:
        circuit.cx(1, 2)
    if apply_z:
        circuit.cz(0, 2)
    return circuit


def teleport_exact(theta, phi, *, phase_error=0, apply_x=True, apply_z=True):
    """Descartar a Alice tras los controles equivale a promediar sus ramas."""
    circuit = _deferred(theta, phi, phase_error, apply_x, apply_z)
    return partial_trace(DensityMatrix.from_instruction(circuit), [0, 1])


def _fidelity_shots(theta, phi, phase_error, shots, repeats, seed):
    """Una ejecución de Aer por lote, con un circuito medido por réplica."""
    if shots < 1 or repeats < 1:
        raise ValueError("Se necesitan shots y réplicas positivos.")
    circuit = QuantumCircuit(3, 1)
    circuit.compose(_deferred(theta, phi, phase_error), inplace=True)
    circuit.compose(qubit(theta, phi).inverse(), [2], inplace=True)
    circuit.measure(2, 0)
    simulator = AerSimulator(method="density_matrix", max_parallel_threads=1)
    result = simulator.run([circuit] * repeats, shots=shots, seed_simulator=seed).result()
    return np.array([result.get_counts(i).get("0", 0) / shots for i in range(repeats)])


def fidelity_test(theta, phi, *, phase_error, shots, seed):
    """Medir el proyector de entrada y estimar su error estándar."""
    estimate = _fidelity_shots(theta, phi, phase_error, shots, 1, seed)[0]
    return estimate, np.sqrt(estimate * (1 - estimate) / shots)


def bell_diagnostics(state):
    return {"pureza_global": state.purity().real,
            "pureza_local": partial_trace(state, [1]).purity().real,
            **{basis: state.expectation_value(Pauli(basis)).real for basis in ("XX", "ZZ")}}


def plot_qubit(theta, phi):
    import matplotlib.pyplot as plt
    from qiskit.visualization import plot_bloch_vector

    state = Statevector.from_instruction(qubit(theta, phi))
    fig = plt.figure(figsize=(8, 3))
    plot_bloch_vector(bloch(state), ax=fig.add_subplot(121, projection="3d"))
    ax = fig.add_subplot(122)
    p0 = [measurement_distribution(state, axis)[0] for axis in "XYZ"]
    ax.bar(list("XYZ"), p0, label="+1", color="#0072B2")
    ax.bar(list("XYZ"), 1 - np.asarray(p0), bottom=p0, label="−1", color="#D55E00")
    ax.set(ylabel="Probabilidad", ylim=(0, 1), xlabel="Base")
    ax.legend()
    return fig


def fidelity_sampling_check(probability, replicas):
    """Contrastar las réplicas de Aer con la desviación binomial."""
    return [{"shots": shots, "replicas": len(values), "media": values.mean(),
             "sd_empirica": values.std(ddof=1),
             "sd_teorica": np.sqrt(probability * (1 - probability) / shots)}
            for shots, values in replicas.items()]


def tilted_distribution(state, angles):
    """Medir el qubit q a lo largo del eje cos(α) Z + sin(α) X, con α = angles[q].

    Girar cada qubit con R_Y(−α) lleva ese eje al eje Z, así que basta leer la base
    computacional: α = 0 mide Z y α = π/2 mide X. Devuelve las probabilidades en el
    orden de las cadenas de Qiskit; el bit 0 corresponde al resultado +1.
    """
    if len(angles) != state.num_qubits:
        raise ValueError("Indica un ángulo por qubit.")
    circuit = QuantumCircuit(state.num_qubits)
    for wire, alpha in enumerate(angles):
        circuit.ry(-alpha, wire)
    return state.evolve(circuit).probabilities()


def teleport_branches(theta, phi):
    """Estado de Bob en cada rama (m0, m1) antes de corregir, con su probabilidad.

    Evoluciona el circuito sin mediciones y proyecta el vector de tres qubits sobre cada
    resultado de Alice. Devuelve {(m0, m1): (probabilidad, Statevector de q2)}.
    """
    circuit = _teleport_start(theta, phi, 0)
    # El índice de Qiskit es q2 q1 q0: al reordenar, amplitudes[q2, q1, q0].
    amplitudes = Statevector.from_instruction(circuit).data.reshape(2, 2, 2)
    branches = {}
    for m0 in (0, 1):
        for m1 in (0, 1):
            # Fijar los bits de Alice deja un vector de dos componentes para Bob.
            bob = amplitudes[:, m1, m0]
            probability = float(np.vdot(bob, bob).real)
            branches[(m0, m1)] = (probability, Statevector(bob / np.sqrt(probability)))
    return branches


def fidelity_sampling_estimates(phase_error, shot_counts, *, repeats=400, seed=42):
    """Teletransportar |+⟩ y verificarlo con presupuestos independientes de Aer."""
    if repeats < 2:
        raise ValueError("Se necesitan al menos dos réplicas.")
    estimates = {}
    for shots in shot_counts:
        # Derivar semillas distintas por presupuesto sin muestrear resultados.
        run_seed = int(np.random.SeedSequence([seed, shots]).generate_state(1)[0])
        estimates[shots] = _fidelity_shots(*AXIAL_STATES["+"], phase_error, shots, repeats, run_seed)
    return estimates
