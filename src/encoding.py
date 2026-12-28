"""Mapas cuánticos de características con PennyLane y NumPy."""
import numpy as np
import pennylane as qml


def basis_state(bits):
    # El primer wire de esta lista ocupa el bit más significativo en qml.state().
    wire_order = range(len(bits))
    dev = qml.device("default.qubit", wires=len(bits))

    @qml.qnode(dev)
    def circuit():
        qml.BasisState(np.asarray(bits), wires=wire_order)
        return qml.state()

    return circuit()


def amplitude_state(vector):
    if np.ndim(vector) != 1:
        raise ValueError("Se requiere un vector unidimensional.")
    return amplitude_states(vector)[0]


def amplitude_states(vectors):
    """Prepara un lote de vectores de igual dimensión con relleno hasta 2**n."""
    vector = np.atleast_2d(np.asarray(vectors, dtype=complex))
    if vector.ndim != 2 or vector.shape[1] < 2 or np.any(np.linalg.norm(vector, axis=1) == 0):
        raise ValueError("Se requiere un vector no nulo de al menos dos componentes.")
    # Techo de log2(d), sin errores de redondeo ni qubits extra si d=2**n.
    n = (vector.shape[1] - 1).bit_length()
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def circuit():
        qml.AmplitudeEmbedding(vector, wires=range(n), pad_with=0, normalize=True)
        return qml.state()

    return circuit()


def angle_map(n=2, mode="product", layers=2):
    """QNode para un punto o un lote. En recarga, layers cuenta la carga inicial."""
    if layers < 1:
        raise ValueError("Se requiere al menos una carga del dato.")
    if mode not in {"product", "phase", "reupload"}:
        raise ValueError(f"Mapa desconocido: {mode}")
    if mode == "phase" and n != 2:
        raise ValueError("El mapa con fase interactiva usa dos wires.")
    wires = range(n)
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def circuit(x, scale=1.0, weight=0.7):
        qml.AngleEmbedding(scale * x, wires=wires, rotation="Y")
        if mode == "phase":
            # La fase depende de ambas coordenadas y del sector de paridad.
            qml.IsingZZ(scale * scale * x[..., 0] * x[..., 1], wires=(0, 1))
        for _ in range(layers - 1 if mode == "reupload" else 0):
            # Cambiar de base antes de recargar altera cómo interfieren los datos.
            for wire in wires:
                qml.RX(weight, wires=wire)
            for wire in range(n - 1):
                qml.CNOT(wires=(wire, wire + 1))
            qml.AngleEmbedding(scale * x, wires=wires, rotation="Y")
        return qml.state()

    return circuit


def fidelity_gram(states_a, states_b=None):
    # Una fila por estado: el producto genera todos los pares i,j a la vez.
    a = np.asarray(states_a)
    b = a if states_b is None else np.asarray(states_b)
    return np.abs(a.conj() @ b.T) ** 2


def product_angle_fidelity(a, b, scale=1.0):
    """Modelo analítico de la fidelidad RY producto, con características al final."""
    displacement = scale * (np.asarray(b) - np.asarray(a)) / 2
    return np.prod(np.cos(displacement)**2, axis=-1)


def angle_states(points, mode="product", scale=1.0, weight=0.7, layers=2):
    """Ejecuta un lote de puntos de dos características en default.qubit."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("El lote requiere exactamente dos características.")
    return angle_map(mode=mode, layers=layers)(points, scale, weight)


@qml.qnode(qml.device("default.qubit", wires=2))
def product_xz(angles):
    """Lecturas de los dos qubits en el plano XZ, en orden X₀, Z₀, X₁, Z₁."""
    qml.AngleEmbedding(angles, wires=(0, 1), rotation="Y")
    return tuple(qml.expval(op(w)) for w in (0, 1) for op in (qml.X, qml.Z))


@qml.qnode(qml.device("default.qubit", wires=2))
def zz_sweep(phi):
    """Aplica ZZ a |++⟩ y mide en Z y X para cada fase del lote."""
    qml.Hadamard(0)
    qml.Hadamard(1)
    qml.IsingZZ(phi, wires=(0, 1))
    return qml.state(), qml.probs(wires=(0, 1)), qml.expval(qml.X(0))
