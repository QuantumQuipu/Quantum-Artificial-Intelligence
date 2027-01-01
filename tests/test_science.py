"""Controles analíticos de los laboratorios, sin entrenamientos ni archivos de resultados."""
import unittest

import numpy as np
from qiskit.quantum_info import Statevector
from sklearn.datasets import make_moons
import torch

from src.common import moons_split
from src.qubo import binary_assignments, knapsack_qubo, qaoa_qubo_circuit, tsp_qubo
from src.reinforcement import SCALES, Trajectory, reinforce_loss
from src.studies.control import ACTORES, Actor


class QuboTests(unittest.TestCase):
    def test_fases_relativas_de_la_mochila(self):
        """Con β = 0, cada amplitud conserva la fase que imprime su energía."""
        qubo, _ = knapsack_qubo([2, 3, 4, 2], [6, 8, 9, 5], capacity=5, penalty=10)
        gamma = 0.137
        state = Statevector.from_instruction(qaoa_qubo_circuit(qubo, [gamma, 0])).data
        # Qiskit coloca el objeto 0 en el bit menos significativo y la holgura en los tres altos.
        k = np.arange(128)
        items = (k[:, None] >> np.arange(4)) & 1
        residual = items @ [2, 3, 4, 2] + (k >> 4) - 5
        energy = 10 * residual**2 - items @ [6, 8, 9, 5]
        expected = np.exp(-1j * gamma * (energy - energy[0]))
        np.testing.assert_allclose(state / state[0], expected, atol=1e-12, rtol=0)

    def test_umbral_de_penalizacion_del_tsp(self):
        """En A = 3,5 empatan una ruta óptima y una asignación inválida."""
        distances = np.array([[0, 3, 6, 2], [3, 0, 3, 5], [6, 3, 0, 4], [2, 5, 4, 0]])
        bits = binary_assignments(9)
        visits = bits.reshape(-1, 3, 3)
        # La fórmula directa cuenta salidas, saltos consecutivos y regresos al depósito.
        cost = visits[:, 0] @ distances[0, 1:] + visits[:, -1] @ distances[1:, 0]
        cost += np.sum((visits[:, :-1] @ distances[1:, 1:]) * visits[:, 1:], axis=(1, 2))
        penalty = sum(((visits.sum(axis=axis) - 1)**2).sum(axis=1) for axis in (1, 2))
        valid = penalty == 0
        self.assertEqual(valid.sum(), 6)
        self.assertEqual(cost[valid].min(), 12)
        for a, sign in [(0.5, -1), (3.5, 0), (13, 1)]:
            with self.subTest(a=a):
                energy = tsp_qubo(distances, penalty=a).energy(bits)
                np.testing.assert_array_equal(energy, cost + a * penalty)
                self.assertEqual(np.sign(energy[~valid].min() - 12), sign)


class DataTests(unittest.TestCase):
    def test_particiones_y_escalado_de_las_lunas(self):
        raw, labels = make_moons(n_samples=200, noise=0.12, random_state=42)
        splits = moons_split(42)
        ids = np.concatenate([part[2] for part in splits])
        np.testing.assert_array_equal(np.sort(ids), np.arange(200))
        train = raw[splits[0][2]]
        for (features, target, index), size in zip(splits, (120, 40, 40), strict=True):
            self.assertEqual(len(index), size)
            np.testing.assert_array_equal(target, labels[index])
            np.testing.assert_array_equal(np.bincount(target), [size // 2, size // 2])
            expected = (raw[index] - train.mean(axis=0)) / train.std(axis=0)
            np.testing.assert_allclose(features, expected, atol=1e-12, rtol=0)


class PolicyTests(unittest.TestCase):
    def test_reinforce_por_transicion(self):
        """Cada estado activa una coordenada distinta para distinguir los tres gradientes."""
        episode = Trajectory(states=np.eye(4) * SCALES, actions=np.array([1, 0, 1]),
                             rewards=np.ones(3), terminated=True, truncated=False, budget_cut=False)
        policy = torch.nn.Linear(4, 2, bias=False)
        torch.nn.init.zeros_(policy.weight)
        loss, _ = reinforce_loss(policy, [episode], gamma=0.5, baseline=1.25)
        loss.backward()
        # G = (1,75, 1,5, 1). Los pesos descontados son 1/2, 1/8 y −1/16.
        # En la política uniforme la derivada de −log π respecto al primer logit vale ±1/2.
        first = (torch.pi / 4) * torch.tensor([1/4, -1/16, -1/32, 0.])
        torch.testing.assert_close(policy.weight.grad, torch.stack((first, -first)))

    def test_actores_ppo_en_equilibrio(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            for name in ACTORES:
                with self.subTest(actor=name):
                    actor = Actor(name).double()
                    logits = actor(torch.zeros(1, 4, dtype=torch.double))
                    torch.testing.assert_close(logits.softmax(-1), torch.full_like(logits, 0.5))
                    # El logit es constante en el origen aunque cambiemos los parámetros.
                    for grad in torch.autograd.grad(logits[0, 1], tuple(actor.parameters())):
                        torch.testing.assert_close(grad, torch.zeros_like(grad), atol=1e-12, rtol=0)
