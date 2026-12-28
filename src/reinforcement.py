"""CartPole y REINFORCE con políticas cuántica, MLP y uniforme."""
from dataclasses import dataclass
from time import perf_counter

import gymnasium as gym
import numpy as np
import pennylane as qml
import torch
from torch import nn

SCALES = np.array([2.4, 2., np.deg2rad(12), 2.], dtype=np.float32)


class QuantumPolicy(nn.Module):
    """Cuatro entradas, dos observables y una cabeza de dos acciones."""

    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(.20 * torch.randn(2, 4, 2))
        self.head = nn.Linear(2, 2)
        self.qnode_calls = self.encoded_states = 0
        device = qml.device("default.qubit", wires=4)

        @qml.qnode(device, interface="torch", diff_method="backprop")
        def observables(values, weights):
            # El desplazamiento pi/2 coloca la lectura Z en un punto de pendiente.
            qml.AngleEmbedding(values + torch.pi/2, wires=range(4), rotation="Y")
            for angles, edges in zip(weights, (((0, 2), (1, 3)), ((0, 3), (1, 2)))):
                for wire in range(4):
                    qml.RY(angles[wire, 0], wire)
                    qml.RX(angles[wire, 1], wire)
                for edge in edges:
                    qml.CZ(wires=edge)
            return qml.expval(qml.Z(2)), qml.expval(qml.Z(3))

        self.qnode = observables

    def forward(self, states):
        self.qnode_calls += 1
        self.encoded_states += states.numel() // states.shape[-1]
        axes = self.qnode(states, self.weights)
        features = torch.stack(axes, dim=-1).to(self.head.weight.dtype)
        return self.head(features)


def make_policy(kind, seed):
    """Inicializar una política reproducible; None representa la uniforme."""
    torch.manual_seed(seed)
    if kind == "cuantica":
        return QuantumPolicy()
    if kind == "mlp":
        return nn.Sequential(nn.Linear(4, 3), nn.Tanh(), nn.Linear(3, 2))
    if kind == "uniforme":
        return None
    raise ValueError(f"Política desconocida: {kind}")


def encode_states(states):
    """Escala fija y compresión suave, compartidas por la QNN y la MLP."""
    return torch.as_tensor(np.arctan(np.asarray(states) / SCALES), dtype=torch.float32)


def action_probabilities(policy, states):
    states = np.asarray(states)
    if policy is None:
        return np.full((*states.shape[:-1], 2), .5)
    with torch.no_grad():
        return torch.softmax(policy(encode_states(states)), dim=-1).numpy()


@dataclass
class Trajectory:
    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    terminated: bool
    truncated: bool
    budget_cut: bool


def collect_episode(env, policy, env_seed, rng, step_limit=500):
    """Recoger transiciones sin retener grafos de PyTorch durante el rollout."""
    if step_limit < 1:
        raise ValueError("El límite de transiciones debe ser positivo.")
    state, _ = env.reset(seed=env_seed)
    states, actions, rewards = [state], [], []
    for _ in range(step_limit):
        probs = action_probabilities(policy, state)
        action = int(rng.random() >= probs[0])
        state, reward, terminated, truncated, _ = env.step(action)
        states.append(state)
        actions.append(action)
        rewards.append(reward)
        if terminated or truncated:
            break
    # La observación final se conserva para visualizar la trayectoria completa.
    return Trajectory(np.stack(states), np.array(actions), np.array(rewards),
                      bool(terminated), bool(truncated), not (terminated or truncated))


def discounted_returns(rewards, gamma):
    """G_t = r_t + gamma G_{t+1}, recorrido desde el final del segmento."""
    returns = np.empty(len(rewards))
    next_return = 0.
    for t in range(len(rewards)-1, -1, -1):
        next_return = rewards[t] + gamma * next_return
        returns[t] = next_return
    return returns


def reinforce_loss(policy, trajectories, gamma, baseline):
    """Estimador por trayectoria, con baseline previo e independiente de la acción."""
    states = np.concatenate([episode.states[:-1] for episode in trajectories])
    actions = torch.as_tensor(np.concatenate([episode.actions for episode in trajectories]))
    returns = [discounted_returns(episode.rewards, gamma) for episode in trajectories]
    coefficients = np.concatenate([gamma**np.arange(len(g)) * (g-baseline) for g in returns])
    logits = policy(encode_states(states))
    chosen = logits.log_softmax(-1).gather(1, actions.long().unsqueeze(1)).squeeze(1)
    weights = torch.as_tensor(coefficients, dtype=chosen.dtype)
    return -(weights * chosen).sum() / len(trajectories), np.concatenate(returns).mean()


def train_policy(kind, seed, budgets, *, gamma=.99, batch_episodes=5, lr=.025,
                 use_baseline=True, snapshots=None):
    """Actualizar por lotes on-policy y guardar checkpoints en pasos idénticos.

    snapshots es opcional: si se pasa una lista, recibe tras cada actualización un diccionario
    con las interacciones acumuladas, la referencia usada en ese lote y una copia de los pesos.
    Es un observador pasivo: no altera los sorteos ni el resultado del entrenamiento.
    """
    budgets = tuple(budgets)
    if not budgets or budgets[0] <= 0 or any(a >= b for a, b in zip(budgets, budgets[1:])):
        raise ValueError("Los checkpoints deben tener presupuestos positivos y crecientes.")
    if batch_episodes < 1:
        raise ValueError("Se requiere al menos un episodio por lote.")
    policy = make_policy(kind, seed)
    optimizer = None if policy is None else torch.optim.Adam(policy.parameters(), lr=lr)
    acts = np.random.default_rng(seed)
    rng_env = np.random.default_rng(seed + 10_000)
    started = perf_counter()
    history, checkpoints, resources = [], {}, {}
    steps, baseline = 0, 0.
    env = gym.make("CartPole-v1")
    try:
        for budget in budgets:
            while steps < budget:
                episodes = []
                for _ in range(batch_episodes):
                    episode = collect_episode(env, policy, int(rng_env.integers(2**31)),
                                              acts, step_limit=budget-steps)
                    steps += len(episode.rewards)
                    episodes.append(episode)
                    history.append({"pasos": steps, "retorno": float(episode.rewards.sum()),
                                    "terminado": episode.terminated, "truncado": episode.truncated,
                                    "corte_presupuesto": episode.budget_cut})
                    if steps == budget:
                        break
                if optimizer is not None:
                    loss, mean_returns = reinforce_loss(policy, episodes, gamma, baseline)
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.)
                    optimizer.step()
                    if snapshots is not None:
                        snapshots.append({"pasos": steps, "referencia": float(baseline),
                                          "pesos": {key: value.detach().clone()
                                                    for key, value in policy.state_dict().items()}})
                    # Se usa solo en lotes futuros: no depende de acciones del lote al que se aplica.
                    if use_baseline:
                        baseline = .8 * baseline + .2 * mean_returns
            checkpoints[budget] = None if policy is None else {
                key: value.detach().clone() for key, value in policy.state_dict().items()}
            resources[budget] = {"segundos_train": perf_counter()-started,
                                 "llamadas_qnode_train": getattr(policy, "qnode_calls", 0),
                                 "estados_codificados_train": getattr(policy, "encoded_states", 0),
                                 "parametros": 0 if policy is None else sum(p.numel() for p in policy.parameters())}
    finally:
        env.close()
    return history, checkpoints, resources


def evaluate_policy(policy, seeds):
    """Evaluar una política fija con semillas de entorno y acción emparejadas."""
    env = gym.make("CartPole-v1")
    try:
        return [collect_episode(env, policy, seed, np.random.default_rng(seed + 20_000))
                for seed in seeds]
    finally:
        env.close()


def parallel_episodes(policy, seeds, *, greedy=False, step_limit=500):
    """Jugar varios escenarios a la vez con una sola llamada a la política por paso.

    Cada escenario usa la misma semilla de entorno y el mismo generador de acciones que
    evaluate_policy, de modo que con greedy=False reproduce sus trayectorias. Con greedy=True
    se elige siempre la acción más probable y el resultado deja de depender de los sorteos.
    """
    if step_limit < 1:
        raise ValueError("El límite de transiciones debe ser positivo.")
    seeds = [int(seed) for seed in seeds]
    envs = [gym.make("CartPole-v1") for _ in seeds]
    rngs = [np.random.default_rng(seed + 20_000) for seed in seeds]
    try:
        current = [env.reset(seed=seed)[0] for env, seed in zip(envs, seeds)]
        states = [[state] for state in current]
        actions, rewards = [[] for _ in seeds], [[] for _ in seeds]
        ended = [None] * len(seeds)
        for _ in range(step_limit):
            alive = [i for i, flags in enumerate(ended) if flags is None]
            if not alive:
                break
            # Una llamada vectorizada procesa los estados de todas las partidas en curso.
            probs = action_probabilities(policy, np.stack([current[i] for i in alive]))
            for row, i in zip(probs, alive):
                action = int(row[1] >= row[0]) if greedy else int(rngs[i].random() >= row[0])
                current[i], reward, terminated, truncated, _ = envs[i].step(action)
                states[i].append(current[i])
                actions[i].append(action)
                rewards[i].append(reward)
                if terminated or truncated:
                    ended[i] = (bool(terminated), bool(truncated))
    finally:
        for env in envs:
            env.close()
    return [Trajectory(np.stack(s), np.array(a), np.array(r), *(flags or (False, False)), flags is None)
            for s, a, r, flags in zip(states, actions, rewards, ended)]


def gradient_terms(policy, trajectory, gamma):
    """Separar el gradiente de REINFORCE de una trayectoria en sus dos sumandos.

    Devuelve (g0, h) como vectores sobre todos los parámetros, con
    g0 = suma_t gamma^t G_t grad log pi(a_t | s_t)  y  h = suma_t gamma^t grad log pi(a_t | s_t).
    El estimador con referencia B es g0 - B h: basta una pasada para estudiar cualquier B.
    """
    states = encode_states(trajectory.states[:-1])
    actions = torch.as_tensor(trajectory.actions).long().unsqueeze(1)
    chosen = policy(states).log_softmax(-1).gather(1, actions).squeeze(1)
    discount = torch.as_tensor(gamma**np.arange(len(chosen)), dtype=chosen.dtype)
    returns = torch.as_tensor(discounted_returns(trajectory.rewards, gamma), dtype=chosen.dtype)
    parameters = list(policy.parameters())

    def flat(scalar):
        grads = torch.autograd.grad(scalar, parameters, retain_graph=True, allow_unused=True)
        return torch.cat([torch.zeros_like(p).flatten() if g is None else g.flatten()
                          for p, g in zip(parameters, grads)]).numpy()

    return flat((discount * returns * chosen).sum()), flat((discount * chosen).sum())


def replay_animation(trajectories, names, gif_path):
    """Comparar rollouts con un dibujo de estado que funciona sin ventana ni Pygame."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(1, len(names), figsize=(3.3*len(names), 2.4), squeeze=False)
    actors = []
    for ax, name in zip(axes[0], names):
        ax.set(xlim=(-2.7, 2.7), ylim=(-.3, 1.3), aspect="equal", title=name, xlabel="Posición [m]")
        ax.axhline(0, color="gray")
        cart = Rectangle((0, 0), .4, .18, color="#0072B2")
        ax.add_patch(cart)
        rod, = ax.plot([], [], "o-", color="#D55E00", lw=2, ms=3)
        label = ax.text(.04, .87, "", transform=ax.transAxes)
        actors.append((cart, rod, label))

    # Submuestrear si un episodio de 500 pasos haría más pesado el GIF.
    stride = max(1, max(len(ep.states) for ep in trajectories)//90)
    frames = range(0, max(len(ep.states) for ep in trajectories) + stride - 1, stride)

    def update(t):
        for ep, (cart, rod, label) in zip(trajectories, actors):
            step = min(t, len(ep.states)-1)
            position, _, angle, _ = ep.states[step]
            cart.set_x(position-.2)
            rod.set_data([position, position+.75*np.sin(angle)],
                         [.18, .18+.75*np.cos(angle)])
            label.set_text(f"Paso {step}/{len(ep.rewards)}")

    animation = FuncAnimation(fig, update, frames=frames, interval=55, repeat=False)
    animation.save(gif_path, writer=PillowWriter(fps=18), dpi=85)
    plt.close(fig)
