"""Tres pruebas pequeñas con controles analíticos y presupuestos explícitos."""
from time import perf_counter
import json
import numpy as np
from qiskit.quantum_info import Statevector, state_fidelity
from scipy.optimize import minimize

from ..common import write_table
from ..foundations import teleport_exact
from ..fourier import circular_error, phase_distribution, phase_probability_reference, phase_unitary
from ..variational import cut_values, qaoa_distribution


def _number(x):
    return str(x).replace(".", ",")


def _noise(cfg):
    from ..foundations import fidelity_sampling_estimates

    rows, frames = [], []
    for seed in cfg["seeds"]:
        for n in cfg["shots"]:
            for i, p in enumerate(cfg["phase_errors"]):
                run_seed = int(np.random.SeedSequence([seed, i]).generate_state(1)[0])
                start = perf_counter()
                bob = teleport_exact(np.pi/2, 0, phase_error=p)
                f = float(state_fidelity(Statevector.from_label("+"), bob))
                estimates = fidelity_sampling_estimates(p, [n], repeats=cfg["repeats"], seed=run_seed)[n]
                rmse = np.sqrt(np.mean((estimates - f)**2))
                elapsed = perf_counter()-start
                assert np.isclose(f, 1-p)
                name = "p = " + _number(p)
                rows.append(dict(seed=seed, x=n, series=name, value=rmse, seconds=elapsed,
                                 cost=n*len(estimates), fidelity=f, mean_fidelity=estimates.mean(),
                                 theoretical_rmse=np.sqrt(f*(1-f)/n)))
                frames.append(dict(seed=seed, x=n, series=name, estimates=estimates.tolist()))
    return rows, frames


def _phase(cfg):
    from ..fourier import phase_counts

    rows, frames = [], []
    shots = cfg["shots"]
    for bits in cfg["bits"]:
        size = 2**bits
        for i, phi in enumerate(cfg["phases"]):
            name = "φ = " + _number(phi)
            expected = phase_probability_reference(phi, bits)
            errors = circular_error(np.arange(size)/size, phi)
            for seed in cfg["seeds"]:
                aer_seed = np.random.SeedSequence([seed, bits, i]).generate_state(1)[0]
                start = perf_counter()
                p = phase_distribution(phase_unitary(phi), bits, [0, 1])
                counts = phase_counts(phi, bits, shots, aer_seed)
                error = counts @ errors / shots
                elapsed = perf_counter()-start
                np.testing.assert_allclose(p, expected, atol=1e-11)
                rows.append(dict(seed=seed, x=bits, series=name, value=error, seconds=elapsed,
                                 cost=(size-1)*shots, exact_error=p @ errors,
                                 peak=int(p.argmax()), peak_mass=p.max(), shots=shots))
                frames.append(dict(seed=seed, x=bits, series=name, counts=counts.tolist()))
    return rows, frames


def _landscape(angles, grid, cuts):
    """Corte esperado al barrer γ₁ y β₁, fijando el resto de capas del punto seleccionado."""
    gamma = np.linspace(0, np.pi, grid)
    beta = np.linspace(0, np.pi/2, grid)
    values = np.array([[qaoa_distribution([g, b, *angles[2:]]) @ cuts
                        for g in gamma] for b in beta])
    return values.round(6).tolist()


def _budget(cfg):
    rows, frames = [], []
    cuts = cut_values()
    mask = cuts == cuts.max()
    for seed in cfg["seeds"]:
        initial = np.random.default_rng(seed).uniform(0, np.pi/2, 2*max(cfg["depths"]))
        for depth in cfg["depths"]:
            name = str(depth) + (" capa" if depth == 1 else " capas")
            trace = []
            start = perf_counter()

            def objective(params):
                probs = qaoa_distribution(params)
                mean = float(probs @ cuts)
                trace.append((mean, float(probs[mask].sum()), params.copy(), perf_counter()-start))
                return -mean

            minimize(objective, initial[:2*depth], method="COBYLA",
                     options={"maxiter": max(cfg["budgets"]), "tol": cfg["tolerance"]})
            for limit in cfg["budgets"]:
                part = trace[:limit]
                mean, probability, angles, _ = max(part, key=lambda t: t[0])
                rows.append(dict(seed=seed, x=limit, series=name, value=probability,
                                 seconds=part[-1][-1], cost=len(part), mean_cut=mean,
                                 uniform=mask.mean(), depth=depth))
                if seed == cfg["seeds"][0]:
                    frames.append(dict(seed=seed, x=limit, series=name, angles=angles.tolist(),
                                       surface=_landscape(angles, cfg["grid"], cuts)))
    return rows, frames


def run(lab, config, out):
    rows, frames = {"01": _noise, "02": _phase, "03": _budget}[lab](config)
    write_table(out, "runs", rows)
    (out/"frames.json").write_text(json.dumps(frames, allow_nan=False, separators=(",", ":")))
