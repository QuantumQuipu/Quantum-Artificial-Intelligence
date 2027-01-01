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


# Signos (z₂, z₃) de los resultados |00⟩, |01⟩, |10⟩ y |11⟩ al medir los cables [2, 3] en Z.
_Z_SIGNS = np.array([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])
_PROBS_DEVICE = qml.device("default.qubit", wires=4)


def _variational_layers(weights):
    """Bloque entrelazado posterior a la codificación angular, común a las lecturas en Z."""
    for angles, edges in zip(weights, (((0, 2), (1, 3)), ((0, 3), (1, 2)))):
        for wire in range(4):
            qml.RY(angles[wire, 0], wire)
            qml.RX(angles[wire, 1], wire)
        for edge in edges:
            qml.CZ(wires=edge)


@qml.qnode(_PROBS_DEVICE)
def _joint_probs_qnode(values, weights):
    qml.AngleEmbedding(values + np.pi/2, wires=range(4), rotation="Y")
    _variational_layers(weights)
    return qml.probs(wires=[2, 3])


def joint_probabilities(policy, states):
    """Distribución conjunta exacta P(b₂, b₃) de los observables que conmutan (Z₂, Z₃).

    Evalúa qml.probs(wires=[2, 3]) en default.qubit en doble precisión para que cada fila sume
    exactamente uno antes de extraer cuentas multinomiales. No altera qnode_calls.
    """
    if not isinstance(policy, QuantumPolicy):
        raise TypeError("La lectura conjunta en Z requiere una QuantumPolicy.")
    states = np.asarray(states)
    values = encode_states(states).double().numpy()
    weights = policy.weights.detach().double().numpy()
    probs = np.asarray(_joint_probs_qnode(values, weights), dtype=np.float64)
    probs = probs.reshape(*states.shape[:-1], 4)
    return probs / probs.sum(axis=-1, keepdims=True)


def verify_shot_sampling(policy, seed=42, *, shots=32, trials=1536):
    """Verificar frente a un QNode de PennyLane con shots=S la media y covarianza multinomiales."""
    if not isinstance(policy, QuantumPolicy):
        raise TypeError("La verificación de shots requiere una QuantumPolicy.")
    shots, trials = int(shots), int(trials)
    if shots < 1 or trials < 32:
        raise ValueError("Se requieren shots positivos y al menos 32 repeticiones.")
    rng = np.random.default_rng(seed)
    state = (rng.uniform(-.5, .5, size=4) * SCALES).astype(np.float32)
    values = encode_states(state).double().numpy()
    weights = policy.weights.detach().double().numpy()

    probs = joint_probabilities(policy, state)
    exact_mean = probs @ _Z_SIGNS
    with torch.no_grad():
        ref_expval = np.array([float(v) for v in policy.qnode(
            torch.as_tensor(values), torch.as_tensor(weights))])
    assert np.allclose(exact_mean, ref_expval, atol=1e-12)

    second = (probs[:, None, None] * (_Z_SIGNS[:, :, None] * _Z_SIGNS[:, None, :])).sum(axis=0)
    exact_cov = (second - np.outer(exact_mean, exact_mean)) / shots

    # Muestreo multinomial vectorizado sobre la distribución conjunta qml.probs(wires=[2, 3]).
    multi_samples = (rng.multinomial(shots, probs, size=trials) @ _Z_SIGNS) / shots
    multi_mean = multi_samples.mean(axis=0)
    multi_cov = np.cov(multi_samples, rowvar=False, ddof=1)

    # Contraste independiente con un QNode de PennyLane configurado con shots finitos.
    device = qml.device("default.qubit", wires=4, seed=int(rng.integers(2**31)))

    @qml.qnode(device)
    def measured_observables(v, w):
        qml.AngleEmbedding(v + np.pi/2, wires=range(4), rotation="Y")
        _variational_layers(w)
        return qml.expval(qml.Z(2)), qml.expval(qml.Z(3))

    one_step = np.asarray(qml.set_shots(measured_observables, shots=shots)(values, weights),
                          dtype=float)
    assert one_step.shape == (2,) and np.all(np.abs(one_step) <= 1. + 1e-12)
    qnode_samples = np.asarray(
        qml.set_shots(measured_observables, shots=[(shots, trials)])(values, weights), dtype=float)
    assert qnode_samples.shape == (trials, 2)
    qnode_mean = qnode_samples.mean(axis=0)
    qnode_cov = np.cov(qnode_samples, rowvar=False, ddof=1)

    mean_tol = 5.5 * np.sqrt(2. / (shots * trials))
    cov_tol = 10. / (shots * np.sqrt(trials))
    assert np.allclose(multi_mean, exact_mean, atol=mean_tol)
    assert np.allclose(qnode_mean, exact_mean, atol=mean_tol)
    assert np.allclose(multi_mean, qnode_mean, atol=mean_tol)
    assert np.allclose(multi_cov, exact_cov, atol=cov_tol)
    assert np.allclose(qnode_cov, exact_cov, atol=cov_tol)
    assert np.allclose(multi_cov, qnode_cov, atol=cov_tol)

    # Propagar por la cabeza lineal conserva también la media y covarianza de los logits.
    weight = policy.head.weight.detach().double().numpy()
    bias = policy.head.bias.detach().double().numpy()
    multi_logits = multi_samples @ weight.T + bias
    qnode_logits = qnode_samples @ weight.T + bias
    scale = max(1., float(np.linalg.norm(weight, ord=2)))
    assert np.allclose(multi_logits.mean(axis=0), qnode_logits.mean(axis=0), atol=scale * mean_tol)
    assert np.allclose(np.cov(multi_logits, rowvar=False, ddof=1),
                       np.cov(qnode_logits, rowvar=False, ddof=1), atol=scale**2 * cov_tol)
    return {"shots": shots, "ensayos": trials, "estado": state,
            "media_exacta": exact_mean, "media_multinomial": multi_mean, "media_qnode": qnode_mean,
            "cov_exacta": exact_cov, "cov_multinomial": multi_cov, "cov_qnode": qnode_cov}


def _compiled_readout_probs(policy):
    """Extraer con qml.matrix la unitaria fija del ansatz para simular lotes por paso en CPU."""
    weights = policy.weights.detach().double().numpy()
    unitary = qml.matrix(_variational_layers, wire_order=range(4))(weights)
    real_t = np.ascontiguousarray(unitary.real.T)
    imag_t = np.ascontiguousarray(unitary.imag.T)

    def probs_fn(states):
        values = np.arctan(np.asarray(states, dtype=np.float32) / SCALES).astype(np.float64)
        half = .5 * (values + np.pi/2)
        c, s = np.cos(half), np.sin(half)
        psi01 = np.stack((c[..., 0]*c[..., 1], c[..., 0]*s[..., 1],
                          s[..., 0]*c[..., 1], s[..., 0]*s[..., 1]), axis=-1)
        psi23 = np.stack((c[..., 2]*c[..., 3], c[..., 2]*s[..., 3],
                          s[..., 2]*c[..., 3], s[..., 2]*s[..., 3]), axis=-1)
        psi = (psi01[..., :, None] * psi23[..., None, :]).reshape(*values.shape[:-1], 16)
        re = (psi @ real_t).reshape(*values.shape[:-1], 4, 4)
        im = (psi @ imag_t).reshape(*values.shape[:-1], 4, 4)
        probs = (re*re + im*im).sum(axis=-2)
        return probs / probs.sum(axis=-1, keepdims=True)

    return probs_fn


def evaluate_policy_shots(policy, seeds, shots_list=(8, 32, 128, 512, None), *,
                          greedy=True, rng_seed=85_000, step_limit=500,
                          probe_states=None, logit_repeats=256):
    """Evaluar una QuantumPolicy fija estimando sus observables con un número finito de shots.

    Juega los escenarios seeds en paralelo para cada presupuesto de shots_list (None evalúa con las
    expectativas exactas del vector de estado) y mide sobre estados fijos de la trayectoria exacta la
    dispersión muestral del logit relativo z₁ − z₀ y la fracción de inversiones respecto de argmax exacto.
    """
    if not isinstance(policy, QuantumPolicy):
        raise TypeError("La evaluación con shots requiere una QuantumPolicy.")
    if step_limit < 1:
        raise ValueError("El límite de transiciones debe ser positivo.")
    if logit_repeats < 2:
        raise ValueError("Se requieren al menos dos repeticiones para estimar la desviación.")
    seeds = [int(seed) for seed in seeds]
    if not seeds:
        raise ValueError("Se requiere al menos un escenario de evaluación.")
    normalized_shots = []
    for item in shots_list:
        if item is not None and int(item) < 1:
            raise ValueError("Cada presupuesto de shots debe ser positivo o None.")
        normalized_shots.append(None if item is None else int(item))
    if not normalized_shots:
        raise ValueError("Se requiere al menos un nivel de shots.")

    run_shots = list(normalized_shots)
    if None not in run_shots and probe_states is None:
        run_shots.append(None)
    exact_group = run_shots.index(None) if None in run_shots else None

    probs_fn = _compiled_readout_probs(policy)
    weight_f64 = policy.head.weight.detach().double().numpy()
    bias_f64 = policy.head.bias.detach().double().numpy()
    weight_f32 = weight_f64.astype(np.float32)
    bias_f32 = bias_f64.astype(np.float32)

    # Inicializar cada escenario con el mismo estado inicial exacto que CartPole-v1.
    ref_env = gym.make("CartPole-v1", disable_env_checker=True)
    try:
        init_obs, init_states = [], []
        for seed in seeds:
            obs0, _ = ref_env.reset(seed=seed)
            init_obs.append(obs0)
            init_states.append(np.array(ref_env.unwrapped.state, dtype=np.float64))
    finally:
        ref_env.close()
    init_obs = np.stack(init_obs)
    init_states = np.stack(init_states)

    n_seeds = len(seeds)
    n_groups = len(run_shots)
    total = n_groups * n_seeds
    group_of = np.repeat(np.arange(n_groups), n_seeds)
    shot_rngs = [None if sh is None else np.random.default_rng([rng_seed, sh]) for sh in run_shots]
    act_rngs = (None if greedy else
                [[np.random.default_rng(seed + 20_000) for seed in seeds] for _ in run_shots])

    scores = np.zeros(total, dtype=int)
    terminated_flags = np.zeros(total, dtype=bool)
    truncated_flags = np.zeros(total, dtype=bool)
    exact_trajectories = [[] for _ in seeds]
    venv = gym.make_vec("CartPole-v1", num_envs=total)
    try:
        venv.reset(seed=0)
        venv.unwrapped.state = np.tile(init_states, (n_groups, 1)).T.copy()
        venv.unwrapped.steps = np.zeros(total, dtype=int)
        obs = np.tile(init_obs, (n_groups, 1))
        alive = np.arange(total)
        all_actions = np.zeros(total, dtype=int)
        for _ in range(step_limit):
            if not len(alive):
                break
            if exact_group is not None:
                exact_alive = alive[group_of[alive] == exact_group]
                for idx in exact_alive.tolist():
                    exact_trajectories[idx % n_seeds].append(obs[idx].copy())
            p_alive = probs_fn(obs[alive])
            groups = group_of[alive]
            feats = np.empty((len(alive), 2), dtype=np.float32)
            for g_idx, sh in enumerate(run_shots):
                sel = np.flatnonzero(groups == g_idx)
                if not len(sel):
                    continue
                if sh is None:
                    feats[sel] = (p_alive[sel] @ _Z_SIGNS).astype(np.float32)
                else:
                    counts = shot_rngs[g_idx].multinomial(sh, p_alive[sel])
                    feats[sel] = ((counts @ _Z_SIGNS) / sh).astype(np.float32)
            logits = feats @ weight_f32.T + bias_f32
            all_actions.fill(0)
            if greedy:
                all_actions[alive] = (logits[:, 1] >= logits[:, 0]).astype(int)
            else:
                shifted = logits - logits.max(axis=-1, keepdims=True)
                exp_logits = np.exp(shifted)
                prob_left = exp_logits[:, 0] / exp_logits.sum(axis=-1)
                for pos, idx in enumerate(alive.tolist()):
                    g_idx, s_idx = divmod(idx, n_seeds)
                    all_actions[idx] = int(act_rngs[g_idx][s_idx].random() >= prob_left[pos])
            obs, _, term, trunc, _ = venv.step(all_actions)
            scores[alive] += 1
            done = term[alive] | trunc[alive]
            if np.any(done):
                finished = alive[done]
                terminated_flags[finished] = term[finished]
                truncated_flags[finished] = trunc[finished]
            alive = alive[~done]
    finally:
        venv.close()

    # Estados fijos a lo largo de la trayectoria exacta (que oscila sobre la frontera z₁ = z₀).
    if probe_states is None:
        visited = np.concatenate(exact_trajectories, axis=0)
        stride = max(1, len(visited) // 256)
        probe = visited[::stride][:256]
    else:
        probe = np.asarray(probe_states, dtype=np.float32)
        if probe.ndim == 1:
            probe = probe[None, :]

    # Contrastar en los estados de sondeo la evolución compilada frente al QNode default.qubit.
    p_probe = joint_probabilities(policy, probe)
    assert np.allclose(p_probe, probs_fn(probe), atol=1e-12)
    exact_logits = (p_probe @ _Z_SIGNS).astype(np.float32) @ weight_f32.T + bias_f32
    exact_gap = exact_logits[:, 1] - exact_logits[:, 0]
    exact_actions = exact_gap >= 0

    delta_w = weight_f64[1] - weight_f64[0]
    outcome_shifts = _Z_SIGNS @ delta_w
    mean_shift = p_probe @ outcome_shifts
    var_single_shot = np.maximum(p_probe @ (outcome_shifts**2) - mean_shift**2, 0.)
    sigma_one_shot = float(np.sqrt(np.mean(var_single_shot)))

    summary_rows, episode_rows = [], []
    returns_by_shots, logit_samples, sd_theory = {}, {}, {}
    for g_idx, sh in enumerate(normalized_shots):
        sl = slice(g_idx * n_seeds, (g_idx + 1) * n_seeds)
        returns = scores[sl].astype(float)
        returns_by_shots[sh] = returns
        sd_ep = float(returns.std(ddof=1)) if len(returns) > 1 else 0.
        label = "Exacto" if sh is None else str(sh)
        for seed, ret, term_f, trunc_f in zip(seeds, returns, terminated_flags[sl],
                                              truncated_flags[sl]):
            episode_rows.append({"shots_label": label, "shots": sh, "seed_eval": seed,
                                 "retorno": float(ret), "terminado": bool(term_f),
                                 "truncado": bool(trunc_f)})
        if sh is None:
            sd_logit = 0.
            flip_rate = 0.
            sd_theory[None] = 0.
        else:
            probe_rng = np.random.default_rng([rng_seed, sh, 1])
            counts = probe_rng.multinomial(sh, p_probe, size=(logit_repeats, len(probe)))
            f_hat = ((counts @ _Z_SIGNS) / sh).astype(np.float32)
            sampled_logits = f_hat @ weight_f32.T + bias_f32
            gap_samples = sampled_logits[..., 1] - sampled_logits[..., 0]
            logit_samples[sh] = gap_samples
            sd_logit = float(np.sqrt(np.mean(np.var(gap_samples, axis=0, ddof=1))))
            flip_rate = float(np.mean((gap_samples >= 0) != exact_actions))
            sd_theory[sh] = float(sigma_one_shot / np.sqrt(sh))
        summary_rows.append({
            "shots_label": label,
            "shots": sh,
            "retorno_medio": float(returns.mean()),
            "sd_episodios": sd_ep,
            "sd_logit": sd_logit,
            "tasa_inversion": flip_rate,
        })

    details_dict = {
        "semillas": np.array(seeds, dtype=int),
        "shots_list": tuple(normalized_shots),
        "greedy": bool(greedy),
        "retornos": returns_by_shots,
        "episodios": episode_rows,
        "estados_prueba": probe,
        "logit_exacto": exact_gap,
        "muestras_logit": logit_samples,
        "sd_logit_teorica": sd_theory,
        "constante_raiz_shots": sigma_one_shot,
    }
    return summary_rows, details_dict
