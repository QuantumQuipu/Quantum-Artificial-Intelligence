"""Estados de cuatro qubits, clasificadores y extracción de mapas espaciales."""
from itertools import combinations

import numpy as np
import pennylane as qml
import torch
from torch import nn

WIRES = tuple(range(4))
PAIRS = tuple(combinations(WIRES, 2))
PAULI = {"I": np.eye(2), "X": np.array([[0., 1.], [1., 0.]]),
         "Z": np.diag([1., -1.])}


def prepare_family(label, angles):
    """Puertas compartidas por el simulador de estados y las mediciones con shots."""
    for wire in WIRES:
        qml.Hadamard(wires=wire)
    if label == 1:
        qml.CZ(wires=(0, 1))
        qml.CZ(wires=(2, 3))
    for wire in WIRES:
        qml.RY(angles[..., wire], wires=wire)


@qml.qnode(qml.device("default.qubit", wires=WIRES))
def _family_state(label, angles):
    prepare_family(label, angles)
    return qml.state()


def prepare_state(label, angles):
    """Preparar una entrada o un lote de una clase en el orden |q0 q1 q2 q3>."""
    angles = np.asarray(angles, dtype=float)
    if label not in (0, 1) or angles.ndim not in (1, 2) or angles.shape[-1] != 4:
        raise ValueError("Se requiere etiqueta binaria y cuatro ángulos por entrada.")
    # H, CZ y RY conservan las amplitudes reales. Comprobarlo antes de alimentar Torch.
    result = _family_state(label, angles)
    if not np.allclose(result.imag, 0.0, atol=1e-12):
        raise ValueError("El circuito de preparación dejó de ser real.")
    return result.real


def state_dataset(per_class=32, *, seed=42, spread=.35):
    """Un lote de QNode por clase y la misma permutación en datos y etiquetas."""
    rng = np.random.default_rng(seed)
    labels = np.repeat([0, 1], per_class)
    rotations = rng.normal(0, spread, size=(len(labels), 4))
    order = rng.permutation(len(labels))
    states = np.concatenate([prepare_state(label, rotations[labels == label])
                             for label in (0, 1)])
    return states[order], labels[order]


@qml.qnode(qml.device("default.qubit", wires=WIRES))
def _read_paulis(states, words):
    qml.StatePrep(states, wires=WIRES)
    return tuple(qml.expval(qml.pauli.string_to_pauli_word(word)) for word in words)


def pair_observables(states, bases=("XX", "ZZ", "XZ", "ZX")):
    """Expectativas de PennyLane en orden (ejemplo, base, par)."""
    states = np.atleast_2d(states)
    words = []
    for left, right in bases:
        for i, j in PAIRS:
            word = ["I"] * len(WIRES)
            word[i], word[j] = left, right
            words.append("".join(word))
    values = np.stack(_read_paulis(states, tuple(words)), axis=-1)
    return values.reshape(len(states), len(bases), len(PAIRS))


def _convolve(weights, left, right):
    qml.RY(weights[0], left)
    qml.RY(weights[0], right)
    qml.RZ(weights[1], left)
    qml.RZ(weights[1], right)
    qml.IsingZZ(weights[2], wires=(left, right))
    qml.IsingXX(weights[3], wires=(left, right))


def _pool(weights, keep, discard):
    # El wire descartado influye una última vez como control.
    qml.CRY(weights[0], wires=(discard, keep))
    qml.CNOT(wires=(keep, discard))
    qml.RY(weights[1], keep)


class StateClassifier(nn.Module):
    """PQC jerárquico o plano, con 12 ángulos y una cabeza escalar común."""

    def __init__(self, *, hierarchical=True):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(2, 6) * .4)
        self.head = nn.Linear(1, 1)
        device = qml.device("default.qubit", wires=WIRES)

        @qml.qnode(device, interface="torch", diff_method="backprop")
        def circuit(inputs, weights):
            # Cargar la amplitud de referencia como dato; solo se entrenan las puertas.
            qml.StatePrep(inputs, wires=WIRES)
            if hierarchical:
                for left, right in ((0, 1), (2, 3)):
                    _convolve(weights[0, :4], left, right)
                    _pool(weights[0, 4:], left, right)
                # Los wires 1 y 3 ya no participan en ninguna operación.
                _convolve(weights[1, :4], 0, 2)
                _pool(weights[1, 4:], 0, 2)
            else:
                for angles, edges in zip(weights, (((0, 1), (2, 3)), ((1, 2), (3, 0)))):
                    for wire in WIRES:
                        qml.RY(angles[wire], wire)
                    for angle, edge in zip(angles[4:], edges):
                        qml.IsingXX(angle, wires=edge)
            return qml.expval(qml.Z(0))

        self.qnode = circuit

    def expectation(self, features):
        return self.qnode(features, self.weights).to(dtype=self.head.weight.dtype)

    def forward(self, features):
        return self.head(self.expectation(features).unsqueeze(-1)).squeeze(-1)


def quanvolution(image):
    """Mapear cada parche no solapado de 2×2 a cuatro expectativas."""
    image = np.asarray(image, dtype=float)
    if image.ndim != 2 or any(size % 2 for size in image.shape):
        raise ValueError("La imagen debe ser bidimensional y tener lados pares.")
    rows, cols = (size // 2 for size in image.shape)
    # Reordenar a (fila_parche, columna_parche, fila_interna, columna_interna).
    patches = image.reshape(rows, 2, cols, 2).transpose(0, 2, 1, 3).reshape(-1, 4)
    device = qml.device("default.qubit", wires=WIRES)

    @qml.qnode(device)
    def filter_patch(values):
        qml.AngleEmbedding(np.pi * values, wires=WIRES, rotation="Y")
        for wire in WIRES:
            qml.CZ(wires=(wire, (wire+1) % 4))
        for wire in WIRES:
            qml.RY(np.pi / 3, wire)
        return tuple(qml.expval(qml.Z(wire)) for wire in WIRES)

    return np.stack(filter_patch(patches), axis=-1).reshape(rows, cols, 4)


# --- Herramientas de análisis: no modifican los modelos ni los datos anteriores ---------------
PAULI_Y = np.array([[0., -1.j], [1.j, 0.]])


def pauli_matrix(word):
    """Matriz de un producto de Pauli sobre los cuatro wires, por ejemplo "XZII" o "YYII"."""
    table = {**PAULI, "Y": PAULI_Y}
    if len(word) != len(WIRES) or set(word) - set(table):
        raise ValueError("Se requieren cuatro letras entre I, X, Y y Z.")
    matrix = table[word[0]]
    for symbol in word[1:]:
        matrix = np.kron(matrix, table[symbol])
    return matrix


def pauli_expectation(states, word):
    """Medir el producto de Pauli solicitado en un QNode de cuatro qubits."""
    if len(word) != len(WIRES):
        raise ValueError("Se esperan cuatro operadores de Pauli.")
    return _read_paulis(np.atleast_2d(states), (word,))[0]


def bloch_vectors(states, wire):
    """Medir X, Y y Z del mismo wire en un lote."""
    if wire not in WIRES:
        raise ValueError("Wire fuera del registro.")
    words = tuple("I"*wire + op + "I"*(3-wire) for op in "XYZ")
    return np.stack(_read_paulis(np.atleast_2d(states), words), axis=-1)


def gate_layers(model):
    """Capas de puertas de un StateClassifier, en orden de aplicación y sin la carga del estado.

    Una capa reúne las puertas que actúan a la vez sobre wires distintos. Cada capa es un
    diccionario con "gates", una lista de tuplas (nombre, wires, índice del ángulo o None), y
    "matrix", la unitaria de 16×16 de la capa completa.
    """
    reference = torch.zeros(2**len(WIRES))
    reference[0] = 1
    weights = model.weights.detach()
    # Una segunda cinta con los ángulos 1, 2, ..., 12 indica qué peso usa cada puerta.
    markers = torch.arange(1., weights.numel() + 1).reshape(weights.shape)
    real, marked = (qml.workflow.construct_tape(model.qnode)(reference, values).operations
                    for values in (weights, markers))
    depth, layers = dict.fromkeys(WIRES, 0), []
    for gate, marker in zip(real, marked):
        if gate.name == "StatePrep":
            continue
        # Una puerta entra en la primera capa en la que todos sus wires están libres.
        level = max(depth[wire] for wire in gate.wires)
        for wire in gate.wires:
            depth[wire] = level + 1
        if level == len(layers):
            layers.append({"gates": [], "matrix": np.eye(2**len(WIRES), dtype=complex)})
        index = int(round(float(marker.parameters[0]))) - 1 if marker.parameters else None
        layers[level]["gates"].append((gate.name, tuple(gate.wires), index))
        # Las puertas de una capa actúan sobre wires distintos y conmutan entre sí.
        layers[level]["matrix"] = np.asarray(qml.matrix(gate, wire_order=WIRES)) @ layers[level]["matrix"]
    return layers


def partial_gate(matrix, fraction):
    """Potencia fraccionaria de una unitaria: aplica solo una fracción de la puerta."""
    values, vectors = np.linalg.eig(matrix)
    phases = np.angle(values)
    # El autovalor -1 se lee siempre como fase +pi para que la trayectoria sea única.
    phases[phases < -np.pi + 1e-9] += 2*np.pi
    return (vectors * np.exp(1j * fraction * phases)) @ np.linalg.inv(vectors)


def readout_observable(model):
    """Tomografía de U† Z₀ U con 256 preparaciones evaluadas por el QNode."""
    size = 2**len(WIRES)
    basis = np.eye(size, dtype=complex)
    i, j = np.triu_indices(size, k=1)
    # Las fases 0 y π/2 permiten recuperar las partes real e imaginaria.
    probes = np.concatenate([basis, (basis[i]+basis[j])/np.sqrt(2),
                             (basis[i]+1j*basis[j])/np.sqrt(2)])
    with torch.no_grad():
        readings = model.qnode(torch.from_numpy(probes), model.weights.double()).numpy()
    diagonal = readings[:size]
    baseline = (diagonal[i] + diagonal[j])/2
    plus, phase = np.split(readings[size:], 2)
    observable = np.diag(diagonal.astype(complex))
    observable[i, j] = (plus - baseline) + 1j*(baseline - phase)
    observable[j, i] = observable[i, j].conj()
    return observable


def pauli_coefficients(observable):
    """Coeficientes c_P = Tr(P O) / 16 de un observable en los 256 productos de Pauli."""
    from itertools import product

    words = ("".join(letters) for letters in product("IXYZ", repeat=len(WIRES)))
    # Para un observable hermítico los coeficientes son reales; para U† Z_0 U sus cuadrados suman 1.
    return {word: float(np.trace(pauli_matrix(word) @ observable).real) / 2**len(WIRES)
            for word in words}
