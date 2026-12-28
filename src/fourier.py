"""Transformada de Fourier y estimación de fase."""

import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.circuit.library import QFTGate, StatePreparation, UnitaryGate
from qiskit.quantum_info import DensityMatrix, Statevector


def fourier_state(amplitudes):
    """Aplicar la QFT positiva de Qiskit a un vector de amplitudes no nulo."""
    amplitudes = np.asarray(amplitudes, dtype=complex)
    if amplitudes.ndim != 1 or not np.isfinite(amplitudes).all():
        raise ValueError("Se necesita un vector unidimensional de amplitudes finitas.")
    n = len(amplitudes).bit_length() - 1
    if n < 1 or 2**n != len(amplitudes):
        raise ValueError("La longitud debe ser una potencia de dos mayor que uno.")
    circuit = QuantumCircuit(n)
    norm = np.linalg.norm(amplitudes)
    if norm == 0:
        raise ValueError("El vector cero no define un estado cuántico.")
    circuit.append(StatePreparation(amplitudes / norm), range(n))
    circuit.append(QFTGate(n), range(n))
    return Statevector.from_instruction(circuit).data


def phase_circuit(unitary, bits, preparation=None):
    """Registro de fase q0…q(bits−1), con q0 como bit menos significativo."""
    matrix = np.asarray(unitary, dtype=complex)
    dimension = matrix.shape[0] if matrix.ndim == 2 else 0
    if bits < 1 or dimension < 2 or dimension & (dimension - 1) or matrix.shape != (dimension, dimension):
        raise ValueError("Se requieren bits positivos y una matriz cuadrada de dimensión 2**n.")
    target_width = dimension.bit_length() - 1
    targets = list(range(bits, bits + target_width))
    circuit = QuantumCircuit(bits + len(targets))
    if preparation is not None:
        circuit.append(StatePreparation(preparation), targets)
    circuit.h(range(bits))
    # El wire j aporta 2**j al entero almacenado en la rejilla de fases.
    for wire in range(bits):
        power = UnitaryGate(np.linalg.matrix_power(matrix, 2**wire),
                            label=f"U^{2**wire}")
        circuit.append(power.control(), [wire, *targets])
    circuit.append(QFTGate(bits).inverse(), range(bits))
    return circuit


def phase_distribution(unitary, bits, target):
    """Marginal exacta del registro de fase para una entrada pura o mixta."""
    if isinstance(target, DensityMatrix):
        # La linealidad en la densidad permite sumar resultados de estados puros.
        values, vectors = np.linalg.eigh(target.data)
        return sum(weight * phase_distribution(unitary, bits, vector)
                   for weight, vector in zip(values, vectors.T) if weight > 1e-12)
    circuit = phase_circuit(unitary, bits, target)
    return Statevector.from_instruction(circuit).probabilities(range(bits))


def phase_unitary(phase):
    return np.diag([1, np.exp(2j * np.pi * phase)])


def circular_error(estimate, phase):
    return np.abs((np.asarray(estimate) - phase + 0.5) % 1 - 0.5)


def phase_probability_reference(phase, bits):
    """Probabilidad analítica de QPE usando la serie geométrica normalizada."""
    if bits < 1:
        raise ValueError("QPE requiere al menos un bit de fase.")
    size = 2**bits
    grid = np.arange(size) / size
    # Centrar delta evita la singularidad aparente en desplazamientos enteros.
    delta = (phase - grid + .5) % 1 - .5
    return (np.sinc(size * delta) / np.sinc(delta))**2


def phase_counts(phase, bits, shots, seed):
    """Medir el registro de fase de QPE sobre |1⟩ con shots nativos de Aer."""
    from qiskit import transpile
    from qiskit_aer import AerSimulator

    circuit = phase_circuit(phase_unitary(phase), bits, [0, 1])
    # Solo el registro de fase se lee. El bit clásico j recibe el qubit j.
    register = ClassicalRegister(bits, "fase")
    circuit.add_register(register)
    circuit.measure(range(bits), register)
    backend = AerSimulator(method="statevector", max_parallel_threads=1)
    compiled = transpile(circuit, backend, optimization_level=0, seed_transpiler=42)
    result = backend.run(compiled, shots=shots, seed_simulator=int(seed)).result()
    counts = np.zeros(2**bits, dtype=int)
    for k, value in result.get_counts().int_outcomes().items():
        counts[k] = value
    if counts.sum() != shots:
        raise RuntimeError("Aer no devolvió el número de lecturas solicitado.")
    return counts


def phasor_scan(amplitudes, samples_per_bin=60):
    """Simular un banco de circuitos de fase y Hadamard, uno por frecuencia de prueba."""
    values = np.asarray(amplitudes, dtype=complex)
    size = len(values)
    n = size.bit_length() - 1
    if n < 1 or size != 2**n or samples_per_bin < 1:
        raise ValueError("Se necesitan 2**n amplitudes y al menos una muestra por intervalo.")
    prep = QuantumCircuit(n)
    prep.append(StatePreparation(values), range(n))
    initial = Statevector.from_instruction(prep)
    read = QuantumCircuit(n)
    read.h(range(n))
    grid = np.linspace(0, size, samples_per_bin * size + 1)
    rotated = np.empty((len(grid), size), dtype=complex)
    probabilities = np.empty(len(grid))
    for i, k in enumerate(grid):
        # El bit j del índice aporta 2**j al entero de la base computacional.
        ramp = QuantumCircuit(n)
        for j in range(n):
            ramp.p(2 * np.pi * k * 2**j / size, j)
        state = initial.evolve(ramp)
        rotated[i] = state.data
        probabilities[i] = state.evolve(read).probabilities()[0]
    return grid, rotated, probabilities
