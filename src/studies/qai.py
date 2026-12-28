"""Barridos del día 3. Cada semilla identifica una réplica completa."""
from time import perf_counter
import json

import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression

from . import late_gain
from ..common import write_table
from ..generative import BITS, bars_and_stripes, BornMachine, distribution_metrics, train_generator
from ..qcnn import pair_observables, state_dataset, StateClassifier
from ..qnn import fit_classifier, logits
from ..reinforcement import parallel_episodes, make_policy, train_policy


def _agents(config, seed):
    """Una trayectoria de entrenamiento por política y evaluaciones independientes."""
    runs, detail = [], []
    budgets = config["budgets"]
    scenarios = config["scenarios"]
    for kind, name in (("cuantica", "Cuántica"), ("mlp", "MLP"), ("uniforme", "Uniforme")):
        _, saved, resources = train_policy(
            kind, seed, budgets, gamma=config["gamma"], batch_episodes=config["batch_episodes"],
            lr=config["lr"], use_baseline=config["use_baseline"])
        for step in (0, *budgets):
            policy = make_policy(kind, seed)
            if step and policy is not None:
                policy.load_state_dict(saved[step])
            start = perf_counter()
            episodes = parallel_episodes(policy, scenarios)
            elapsed = perf_counter() - start
            train = resources.get(step, {})
            training_seconds = train.get("segundos_train", 0.)
            training_cost = train.get("estados_codificados_train", 0)
            evaluation_cost = getattr(policy, "encoded_states", 0)
            scores = [float(ep.rewards.sum()) for ep in episodes]
            runs.append(dict(seed=seed, x=step, series=name, value=float(np.mean(scores)),
                             seconds=training_seconds + elapsed, cost=training_cost + evaluation_cost,
                             train_seconds=training_seconds, eval_seconds=elapsed,
                             train_cost=training_cost, eval_cost=evaluation_cost,
                             scenario_sd=float(np.std(scores, ddof=1))))
            for scenario, score, ep in zip(scenarios, scores, episodes, strict=True):
                detail.append(dict(seed=seed, x=step, series=name, scenario=scenario,
                                   reward=score, terminated=ep.terminated, truncated=ep.truncated))
    return runs, detail


def _features(states):
    return pair_observables(states).reshape(len(states), -1)


def _robustness(config, seed):
    """Cambiar la escala de un mismo conjunto de rotaciones reservadas."""
    train = state_dataset(config["train_per_class"], seed=seed, spread=config["train_spread"])
    valid = state_dataset(config["val_per_class"], seed=seed + config["val_offset"],
                          spread=config["train_spread"])
    # La misma semilla mantiene tanto el orden de los ejemplos como los sorteos base.
    tests = [(s, *state_dataset(config["test_per_class"], seed=seed + config["test_offset"],
                                spread=s)) for s in config["spreads"]]
    runs = []
    for name in ("QCNN", "PQC plano", "Logística"):
        start = perf_counter()
        if name == "Logística":
            model = LogisticRegression(C=config["logistic_C"]).fit(_features(train[0]), train[1])
            epoch, fit_cost = None, 0
        else:
            torch.manual_seed(seed)
            model = StateClassifier(hierarchical=name == "QCNN")
            history, _, epoch, _ = fit_classifier(model, train, valid, seed=seed, epochs=config["epochs"],
                                             batch_size=config["batch_size"], lr=config["lr"],
                                             patience=config["patience"], min_delta=config["min_delta"])
            # Entrenamiento por lotes y dos diagnósticos por época con pesos fijos.
            fit_cost = len(history) * (2 * len(train[0]) + len(valid[0]))
        fit_seconds = perf_counter() - start
        for spread, x, y in tests:
            start = perf_counter()
            if name == "Logística":
                predictions = model.predict(_features(x))
                eval_cost = 0
            else:
                predictions = (logits(model, x) >= 0).astype(int)
                eval_cost = len(x)
            elapsed = perf_counter() - start
            hits = int((predictions == y).sum())
            runs.append(dict(seed=seed, x=spread, series=name, value=hits / len(y),
                             seconds=fit_seconds + elapsed, cost=fit_cost + eval_cost,
                             train_seconds=fit_seconds, eval_seconds=elapsed, train_cost=fit_cost,
                             eval_cost=eval_cost, hits=hits, n=len(y), selected_epoch=epoch,
                             epochs_run=None if epoch is None else len(history),
                             late_gain=None if epoch is None else late_gain(history, config["patience"])))
    return runs, None


def _generators(config, seed):
    """Sigue dos ajustes sobre el soporte completo y un producto de marginales."""
    target = bars_and_stripes()[2]
    runs, frames = [], {}
    models = ["QCBM", "QGAN", "Bernoulli"]
    if "schedule" in config:
        models.insert(1, "QGAN original")
    for name in models:
        gradients = [0.0]
        if name == "Bernoulli":
            start = perf_counter()
            means = target @ BITS
            p = np.where(BITS, means, 1 - means).prod(axis=1)
            timings = [perf_counter() - start] * (config["steps"] + 1)
            probabilities = [p] * len(timings)
        else:
            torch.manual_seed(seed)
            model = BornMachine(seed=seed)
            model.angles.register_hook(lambda g: gradients.append(float(g.norm())))
            discriminator = None
            if name.startswith("QGAN"):
                discriminator = nn.Sequential(nn.Linear(4, 12), nn.Tanh(), nn.Linear(12, 1)).double()
            # Cronometrar hasta la distribución posterior a cada actualización.
            timings = []

            def record(module, inputs, output):
                timings.append(perf_counter() - start)

            handle = model.register_forward_hook(record)
            start = perf_counter()
            try:
                _, snapshots, _ = train_generator(
                    model, target, steps=config["steps"], lr=config["lr"][name],
                    discriminator=discriminator, save_all=True,
                    schedule=config.get("schedule") if name == "QGAN" else None)
            finally:
                handle.remove()
            probabilities = list(snapshots.values())
        frames[name] = [p.tolist() for p in probabilities]
        for step, (p, seconds) in enumerate(zip(probabilities, timings, strict=True)):
            metrics = distribution_metrics(p, target, min_mode_mass=config["threshold"])
            runs.append(dict(seed=seed, x=step, series=name, value=float(metrics["tvd"]),
                             seconds=seconds, cost=step + 1 if name != "Bernoulli" else 0,
                             valid_mass=float(metrics["fraccion_valida"]),
                             gradient=gradients[step] if name != "Bernoulli" else 0.,
                             coverage=float(metrics["cobertura"])))
    return runs, frames


def _publish(lab, results, out):
    """Una fila por semilla, serie y valor de la variable independiente."""
    write_table(out, "runs", [row for runs, _ in results.values() for row in runs])
    if lab == "09":
        write_table(out, "episodes", [row for _, detail in results.values() for row in detail])
    if lab == "08":
        data = {str(seed): frames for seed, (_, frames) in results.items()}
        text = json.dumps(data, separators=(",", ":"), allow_nan=False)
        (out / "frames.json").write_text(text + "\n", encoding="utf-8")


def run(lab, config, out):
    """Ejecutar las réplicas independientes sin afectar al generador global de Torch."""
    study = {"07": _robustness, "08": _generators, "09": _agents}[lab]
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            # Resolver las importaciones diferidas de Adam antes de cronometrar la primera serie.
            torch.optim.Adam([nn.Parameter(torch.zeros(1))])
            results = {seed: study(config, seed) for seed in config["seeds"]}
        _publish(lab, results, out)
    finally:
        torch.set_num_threads(threads)
