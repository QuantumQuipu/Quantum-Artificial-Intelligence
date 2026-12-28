"""Distribuciones discretas, Born machine y un adversario clásico."""
import numpy as np
import pennylane as qml
import torch
from torch import nn
from torch.nn import functional as F

BITS = ((np.arange(16)[:, None] >> np.arange(3, -1, -1)) & 1).astype(int)


def bars_and_stripes():
    """Imágenes binarias 2×2, máscara de modos válidos y objetivo uniforme."""
    images = BITS.reshape(16, 2, 2)
    # Filas idénticas o columnas idénticas; la unión deduplica negro y blanco.
    valid = (images[:, 0] == images[:, 1]).all(axis=1)
    valid |= (images[:, :, 0] == images[:, :, 1]).all(axis=1)
    return images, valid, valid.astype(float) / valid.sum()


def independent_model(observed_indices):
    """Máxima verosimilitud Bernoulli por píxel usando solo muestras dadas."""
    pixel_means = BITS[np.asarray(observed_indices)].mean(axis=0)
    return np.where(BITS, pixel_means, 1 - pixel_means).prod(axis=1)


def total_variation(p, q):
    return np.abs(np.asarray(p) - q).sum() / 2


def distribution_metrics(p, target, *, min_mode_mass=0):
    """Separar validez, cobertura sobre el soporte y fidelidad distributiva."""
    valid = np.asarray(target) > 0
    p = np.asarray(p)
    return {"tvd": total_variation(p, target), "fraccion_valida": p[valid].sum(),
            "cobertura": np.mean(p[valid] > min_mode_mass)}


def sample_distribution(p, shots, rng):
    """Extraer bitstrings y devolver sus frecuencias en el orden del registro."""
    p = np.clip(np.asarray(p, dtype=float), 0, None)
    draws = rng.choice(len(p), size=shots, p=p/p.sum())
    return draws, np.bincount(draws, minlength=len(p)) / shots


class BornMachine(nn.Module):
    """Árbol binario de RY condicionadas por el prefijo de cada bitstring."""

    def __init__(self, *, seed=42):
        super().__init__()
        rng = torch.Generator().manual_seed(seed)
        self.angles = nn.Parameter(torch.pi / 2 + .25 * torch.randn(15, generator=rng,
                                                                    dtype=torch.float64))
        device = qml.device("default.qubit", wires=4)

        @qml.qnode(device, interface="torch", diff_method="backprop")
        def circuit(angles):
            for wire in range(4):
                # Nivel j: un ángulo por prefijo de j bits. El índice 2**j−1 inicia el nivel.
                for prefix in range(2**wire):
                    angle = angles[2**wire - 1 + prefix]
                    if wire == 0:
                        qml.RY(angle, wires=wire)
                    else:
                        controls = [int(bit) for bit in f"{prefix:0{wire}b}"]
                        qml.ctrl(qml.RY, control=range(wire), control_values=controls)(
                            angle, wires=wire)
            return qml.probs(wires=range(4))

        self.qnode = circuit

    def forward(self):
        return self.qnode(self.angles)


def tree_probability_reference(angles):
    """Producto clásico de probabilidades condicionales para verificar el circuito."""
    distribution = np.ones(16)
    prefixes = np.zeros(16, dtype=int)
    for wire in range(4):
        probability_one = np.sin(angles[2**wire - 1 + prefixes] / 2)**2
        bit = BITS[:, wire]
        distribution *= np.where(bit, probability_one, 1 - probability_one)
        prefixes = 2 * prefixes + bit
    return distribution


def train_generator(model, target, *, steps=90, lr=.08, discriminator=None,
                    save_all=False, on_step=None, schedule=None):
    """Entrenar por error cuadrático o alternar un QGAN con sumas exactas.

    on_step(step, model, discriminator) es opcional: se llama una vez por paso, después
    del turno del discriminador y antes de actualizar el generador, para inspeccionar el
    ajuste (por ejemplo, guardar las puntuaciones de D) sin modificarlo.
    """
    target = np.asarray(target)
    real = torch.as_tensor(target, dtype=torch.float64)
    pixels = torch.as_tensor(BITS, dtype=torch.float64)
    betas = tuple(schedule["betas"]) if schedule else (.9, .999)
    lr_d = schedule["lr_d"] if schedule else .02
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=betas)
    opt_d = None if discriminator is None else torch.optim.Adam(
        discriminator.parameters(), lr=lr_d, betas=betas)
    snapshots, checkpoints, history = {}, {}, []
    milestones = {0, steps // 3, 2 * steps // 3, steps}
    for step in range(steps + 1):
        fake = model()
        loss_d = None
        if discriminator is None:
            loss_g = (fake - real).square().sum()
        else:
            # D trata la distribución del generador como fija al actualizarse.
            factor, rounds = 1., 1
            if schedule:
                start, end = schedule["decay"]
                fraction = np.clip((step-start)/(end-start), 0., 1.)
                factor = 1 - (1-schedule["floor"])*fraction
                rounds = schedule["rounds"]
                optimizer.param_groups[0]["lr"] = lr*factor
                opt_d.param_groups[0]["lr"] = lr_d*factor
            # Mantener fija la distribución del generador en todos los turnos de D.
            for _ in range(rounds if step < steps else 1):
                logits = discriminator(pixels).squeeze(-1)
                loss_d = real @ F.softplus(-logits) + fake.detach() @ F.softplus(logits)
                if step < steps:
                    opt_d.zero_grad()
                    loss_d.backward()
                    opt_d.step()
            # En el paso de G se congelan las puntuaciones de D. La suma sobre
            # 16 resultados usa gradientes de p_theta sin diferenciar bitstrings.
            with torch.no_grad():
                costs = F.softplus(-discriminator(pixels).squeeze(-1))
            loss_g = fake @ costs
        p = fake.detach().numpy().copy()
        history.append({"paso": step, "loss_g": loss_g.item(),
                        "loss_d_antes_actualizar": None if loss_d is None else loss_d.item(),
                        **distribution_metrics(p, target, min_mode_mass=.025)})
        if save_all or step in milestones:
            snapshots[step] = p
            checkpoints[step] = model.angles.detach().clone()
        if on_step is not None:
            on_step(step, model, discriminator)
        if step < steps:
            optimizer.zero_grad()
            loss_g.backward()
            optimizer.step()
    return history, snapshots, checkpoints
