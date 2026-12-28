"""Clasificador híbrido y entrenamiento con selección por validación."""
from copy import deepcopy
from time import perf_counter

import numpy as np
import pennylane as qml
import torch
from torch import nn


def gradient_probe(shots=None, seed=42):
    """QNode de lectura de Z para un ángulo o un lote de ángulos.

    Con shots=[(S, R)], PennyLane devuelve R expectativas de S mediciones cada una.
    """
    dev = qml.device("default.qubit", wires=1, seed=seed)

    @qml.qnode(dev, interface="torch", diff_method="parameter-shift")
    def probe(theta):
        qml.RY(theta, wires=0)
        return qml.expval(qml.Z(0))

    return probe if shots is None else qml.set_shots(probe, shots=shots)


class HybridClassifier(nn.Module):
    """Dos expectativas cuánticas y una cabeza lineal que produce un logit."""

    def __init__(self, depth=2, *, entangle=True):
        super().__init__()
        dev = qml.device("default.qubit", wires=2)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(inputs, weights):
            # Cada capa recarga los dos datos antes de aplicar sus propios pesos.
            for angles in weights:
                qml.AngleEmbedding(inputs, wires=(0, 1), rotation="Y")
                for wire in (0, 1):
                    qml.Rot(*angles[wire], wires=wire)
                if entangle:
                    qml.CNOT(wires=(0, 1))
            # TorchLayer concatena la lista de expectativas en el eje de características.
            return [qml.expval(qml.Z(0)), qml.expval(qml.Z(1))]

        self.quantum = qml.qnn.TorchLayer(
            circuit, {"weights": (depth, 2, 3)}, init_method=nn.init.normal_)
        self.head = nn.Linear(2, 1)
        self.qnode = circuit
        self.qnode_calls = 0
        self.encoded_points = 0

    def forward(self, features):
        # Una llamada por lote puede representar varias entradas ligadas al circuito.
        self.qnode_calls += 1
        self.encoded_points += features.numel() // features.shape[-1]
        return self.head(self.quantum(features)).squeeze(-1)


def tensor(values):
    return torch.as_tensor(values, dtype=torch.float32)


def logits(model, features):
    # Inferencia sin retener el gráfico de diferenciación de PennyLane/PyTorch.
    model.eval()
    with torch.no_grad():
        return model(tensor(features)).numpy()


def fit_classifier(model, train, validation, *, seed=42, epochs=30, lr=0.035,
                   batch_size=24, grid=None, snapshot_epochs=None,
                   patience=None, min_delta=0.0):
    """Ajustar con train, seleccionar el checkpoint con pérdida de validación."""
    if epochs < 1 or batch_size < 1:
        raise ValueError("Se requieren épocas y tamaño de lote positivos.")
    x, y = (tensor(values) for values in train[:2])
    xv, yv = (tensor(values) for values in validation[:2])
    # Generador local: repetir la semilla reproduce el orden de los minibatches.
    rng = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    if snapshot_epochs is None:
        snapshot_epochs = {1, epochs // 2, epochs}
    history, snapshots = [], {}
    best, best_loss = None, np.inf
    started = perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        grad_norm = None
        # Permutar solo train, con un último lote más corto si es necesario.
        for index in torch.randperm(len(y), generator=rng).split(batch_size):
            optimizer.zero_grad()
            loss = criterion(model(x[index]), y[index])
            loss.backward()
            if grad_norm is None and isinstance(model, HybridClassifier):
                # Medir antes de Adam y solo en el primer lote de cada época.
                grad_norm = model.quantum.weights.grad.norm().item()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            # Reutilizar los mismos logits para evitar llamadas adicionales al QNode.
            train_logits = model(x)
            val_logits = model(xv)
            train_loss = criterion(train_logits, y).item()
            val_loss = criterion(val_logits, yv).item()
            accuracy_train = ((train_logits >= 0) == y.bool()).float().mean().item()
            accuracy_val = ((val_logits >= 0) == yv.bool()).float().mean().item()
        history.append({"epoca": epoch, "loss_train": train_loss, "loss_val": val_loss,
                        "accuracy_train": accuracy_train, "accuracy_val": accuracy_val,
                        "norma_grad_cuantico": grad_norm})
        if val_loss < best_loss:
            # Copia independiente: los pasos posteriores siguen mutando el modelo.
            best_loss, best, best_epoch = val_loss, deepcopy(model.state_dict()), epoch
        if grid is not None and epoch in snapshot_epochs:
            snapshots[epoch] = logits(model, grid)
        # El criterio usa mínimos de validación, sin consultar la prueba.
        # Se concede una ventana inicial completa antes de medir la mejora.
        if patience and epoch >= 2 * patience:
            previous = min(row["loss_val"] for row in history[:-patience])
            if previous - best_loss < min_delta:
                break
    if best is None:
        raise FloatingPointError("La validación no produjo una pérdida finita.")
    model.load_state_dict(best)
    return history, snapshots, best_epoch, perf_counter() - started


def parameters(model):
    return sum(weight.numel() for weight in model.parameters() if weight.requires_grad)


def expectations(model, features):
    """Expectativas (<Z0>, <Z1>) de cada entrada, antes de la cabeza clásica.

    Llama a la capa cuántica sin pasar por ``forward``: no altera los contadores
    ``qnode_calls`` ni ``encoded_points`` con los que se mide el coste del modelo.
    """
    with torch.no_grad():
        return model.quantum(tensor(features)).numpy()


class ExpectationTrace:
    """Registrar lo que entrega la capa cuántica cada vez que ``fit_classifier`` evalúa el modelo.

    Al final de cada época el bucle de ajuste evalúa train, validación y, si se pidió, la malla.
    Un gancho de PyTorch (*forward hook*) copia esas expectativas junto con los pesos de la cabeza
    en ese instante. No modifica el cálculo: solo lo observa. Uso:

        trace = ExpectationTrace(model)
        history, snapshots, best_epoch, elapsed = fit_classifier(model, train, validation)
        trace.close()
        m, w, b = trace.epochs(train[0])   # m[e] son las expectativas de train en la época e + 1
    """

    def __init__(self, model):
        self.model, self.calls = model, []
        self._handle = model.quantum.register_forward_hook(self._record)

    def _record(self, layer, inputs, output):
        # Los lotes de entrenamiento se descartan: interesan las evaluaciones de fin de época.
        if self.model.training:
            return
        head = self.model.head
        self.calls.append((inputs[0].detach().clone(), output.detach().numpy().copy(),
                           head.weight.detach().numpy().ravel().copy(),
                           float(head.bias.detach())))

    def close(self):
        """Retirar el gancho para que las evaluaciones posteriores no se registren."""
        self._handle.remove()

    def epochs(self, features):
        """Devolver (expectativas, pesos, sesgos) de las evaluaciones hechas sobre ``features``.

        Las expectativas tienen forma (evaluaciones, ejemplos, 2) y los pesos, (evaluaciones, 2).
        """
        target = tensor(features)
        chosen = [call for call in self.calls
                  if call[0].shape == target.shape and torch.equal(call[0], target)]
        if not chosen:
            raise ValueError("El modelo no se evaluó con esas entradas mientras se registraba.")
        return (np.stack([call[1] for call in chosen]), np.stack([call[2] for call in chosen]),
                np.array([call[3] for call in chosen]))
