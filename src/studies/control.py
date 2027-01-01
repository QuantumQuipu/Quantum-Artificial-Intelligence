"""Actor-crítico con GAE y objetivo recortado para comparar cuatro actores."""
import gymnasium as gym
import numpy as np
import torch
from torch import nn

ACTORES = ("Lineal", "MLP", "PQC puro", "Híbrido")
ACTION_RNG_OFFSET = 20_000


def make_circuit():
    """QNode de cuatro qubits con dos capas de recarga de datos en paralelo."""
    import pennylane as qml
    device = qml.device("default.qubit", wires=4)

    @qml.qnode(device, interface="torch", diff_method="backprop")
    def circuit(x, in_scales, angles):
        for layer in range(angles.shape[0]):
            t = (in_scales[layer] * x).atan()
            for j in range(4):
                qml.RY(t[..., j], wires=j)
                qml.RX(angles[layer, j], wires=j)
            for j in range(4):
                qml.CZ(wires=[j, (j + 1) % 4])
        return tuple(qml.expval(qml.X(j)) for j in range(4))

    return circuit


def make_critic():
    """Crear un crítico independiente por ajuste con la misma arquitectura 4→64→64→1."""
    return nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64),
                         nn.Tanh(), nn.Linear(64, 1))


class Actor(nn.Module):
    """Dos logits opuestos sin sesgos para preservar la simetría impar izquierda/derecha."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.qnode_calls = 0
        self.qnode_grad_calls = 0
        if kind == "Lineal":
            self.net = nn.Linear(4, 1, bias=False)
        elif kind == "MLP":
            self.net = nn.Sequential(nn.Linear(4, 4, bias=False), nn.Tanh(),
                                     nn.Linear(4, 1, bias=False))
        elif kind in ("PQC puro", "Híbrido"):
            self.circuit = make_circuit()
            self.in_scales = nn.Parameter(torch.ones(2, 4))
            self.angles = nn.Parameter(torch.ones(2, 4) * .5)
            in_features = 8 if kind == "Híbrido" else 4
            self.head = nn.Linear(in_features, 1, bias=False)
        else:
            raise ValueError(f"Actor desconocido: {kind}")

    def quantum_parameters(self):
        if self.kind in ("PQC puro", "Híbrido"):
            return (self.in_scales, self.angles)
        return ()

    def forward(self, x):
        if self.kind in ("Lineal", "MLP"):
            u = self.net(x)
        else:
            # Cada decisión y cada minibatch de PPO ejecutan el circuito multicapa de cuatro qubits.
            readings = self.circuit(x, self.in_scales, self.angles)
            features = torch.stack(readings, dim=-1).to(x.dtype)
            self.qnode_calls += 1
            self.qnode_grad_calls += int(torch.is_grad_enabled())
            inputs = torch.cat([x, features], dim=-1) if self.kind == "Híbrido" else features
            u = self.head(inputs)
        return torch.cat([-u, u], -1)


def architecture_table():
    """Resumen estructural y conteo exacto de parámetros de los cuatro actores."""
    specs = {
        "Lineal": ("x = obs / scales (4)", "—", "—", True),
        "MLP": ("x → Tanh (4→4)", "—", "—", False),
        "PQC puro": ("q(x) del circuito (4)", "4 qubits · 2 capas (RY, RX, anillo CZ)",
                     "⟨X₀⟩, ⟨X₁⟩, ⟨X₂⟩, ⟨X₃⟩", False),
        "Híbrido": ("[x, q(x)] concatenados (8)", "4 qubits · 2 capas (RY, RX, anillo CZ)",
                    "⟨X₀⟩, ⟨X₁⟩, ⟨X₂⟩, ⟨X₃⟩", True),
    }
    with torch.random.fork_rng(devices=[]):
        critic_params = sum(p.numel() for p in make_critic().parameters())
        rows = []
        for name in ACTORES:
            actor = Actor(name)
            entrada, circuito, observables, skip = specs[name]
            q_params = sum(p.numel() for p in actor.quantum_parameters())
            a_params = sum(p.numel() for p in actor.parameters())
            rows.append({
                "actor": name,
                "entrada_actor": entrada,
                "circuito": circuito,
                "observables": observables,
                "skip_connection": skip,
                "params_cuanticos": q_params,
                "params_actor": a_params,
                "params_critico": critic_params,
            })
    return rows


def draw_pqc():
    """Diagrama en texto del circuito cuántico evaluado en el equilibrio."""
    import pennylane as qml
    with torch.random.fork_rng(devices=[]):
        actor = Actor("PQC puro")
        with torch.no_grad():
            return qml.draw(actor.circuit)(torch.zeros(4), actor.in_scales, actor.angles)


def _reference_pqc(x, in_scales, angles):
    """Evolución independiente del vector de estado de cuatro qubits para verificación."""
    bits = torch.cartesian_prod(*([torch.tensor([0, 1], dtype=torch.long)] * 4))
    cz_ring = (-1.0) ** ((bits * bits.roll(-1, 1)).sum(-1)).to(x.dtype)
    cz_ring = cz_ring.reshape(1, 2, 2, 2, 2).to(torch.cdouble)
    state = torch.zeros((x.shape[0], 2, 2, 2, 2), dtype=torch.cdouble)
    state[:, 0, 0, 0, 0] = 1.0
    for layer in range(angles.shape[0]):
        t = (in_scales[layer] * x).atan()
        for j in range(4):
            cy, sy = (t[:, j] / 2).cos(), (t[:, j] / 2).sin()
            cx, sx = (angles[layer, j] / 2).cos(), (angles[layer, j] / 2).sin()
            s0, s1 = state.select(j + 1, 0), state.select(j + 1, 1)
            shape = (-1,) + tuple(1 for _ in range(3))
            y0 = cy.reshape(shape) * s0 - sy.reshape(shape) * s1
            y1 = sy.reshape(shape) * s0 + cy.reshape(shape) * s1
            u0 = cx * y0 - 1j * sx * y1
            u1 = -1j * sx * y0 + cx * y1
            state = torch.stack((u0, u1), dim=j + 1)
        state = state * cz_ring
    return torch.stack(
        [(state.conj() * state.flip(j + 1)).real.sum(dim=(1, 2, 3, 4)) for j in range(4)],
        dim=-1,
    )


def verify_circuit():
    """Contrastar la simetría y las derivadas en el equilibrio y en un lote aleatorio."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        x = torch.randn(32, 4, dtype=torch.double)
        zero = torch.zeros(1, 4, dtype=torch.double)
        weights = torch.linspace(.7, 1.3, len(x), dtype=torch.double).unsqueeze(-1)

        for name in ACTORES:
            model = Actor(name).double()
            is_quantum = name in ("PQC puro", "Híbrido")
            with torch.no_grad():
                preview = model(x)
                at_zero = model(zero)
            assert preview.shape == (len(x), 2)
            assert model.qnode_calls == (2 if is_quantum else 0)
            assert model.qnode_grad_calls == 0
            torch.testing.assert_close(preview[:, 0], -preview[:, 1])
            torch.testing.assert_close(at_zero, torch.zeros_like(at_zero))

            out = model(x)
            with torch.no_grad():
                mirror = model(-x)
            assert model.qnode_calls == (4 if is_quantum else 0)
            assert model.qnode_grad_calls == (1 if is_quantum else 0)
            torch.testing.assert_close(mirror, -out.detach())

            grads = torch.autograd.grad((out[:, 1:] * weights).sum(), tuple(model.parameters()))
            for g in grads:
                assert torch.isfinite(g).all()
                assert (g.abs() > 1e-7).all()

            if is_quantum:
                # En el origen la simetría fija ambos logits para cualquier valor de los pesos.
                zero_grads = torch.autograd.grad(model(zero)[0, 1], tuple(model.parameters()))
                for g in zero_grads:
                    torch.testing.assert_close(g, torch.zeros_like(g))

                q_ref = _reference_pqc(x, model.in_scales, model.angles)
                ref_in = torch.cat([x, q_ref], -1) if name == "Híbrido" else q_ref
                ref = model.head(ref_in)
                torch.testing.assert_close(out[:, 1:], ref)
                ref_grads = torch.autograd.grad((ref * weights).sum(), tuple(model.parameters()))
                for ga, gb in zip(grads, ref_grads):
                    torch.testing.assert_close(ga, gb)


def evaluate(actor, scenarios, scales, *, action_rng_offset=ACTION_RNG_OFFSET):
    """Repetir el estado inicial y los sorteos uniformes de cada escenario sin gradientes."""
    envs = [gym.make("CartPole-v1") for _ in scenarios]
    try:
        obs = np.stack([env.reset(seed=s)[0] for s, env in zip(scenarios, envs)])
        draws = np.stack([np.random.default_rng(s + action_rng_offset).random(500) for s in scenarios])
        scores = np.zeros(len(envs), dtype=int)
        active = list(range(len(envs)))
        with torch.no_grad():
            for j in range(500):
                p = actor(torch.from_numpy(obs) / scales).softmax(-1)[:, 0].numpy()
                keep = []
                for i in active:
                    obs[i], _, end, limit, _ = envs[i].step(int(draws[i, j] >= p[i]))
                    scores[i] += 1
                    if not (end or limit):
                        keep.append(i)
                active = keep
                if not active:
                    break
        return scores
    finally:
        for env in envs:
            env.close()


def actor_checkpoint(actor, seed, cfg, scores):
    """Conservar el actor final y los datos necesarios para repetir su prueba en CPU."""
    return {
        "kind": actor.kind,
        "seed": int(seed),
        "state_dict": {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()},
        "scales": torch.tensor(cfg["scales"]),
        "budget": int(cfg["budgets"][-1]),
        "validation": list(cfg["validation"]),
        "test": list(cfg["test"]),
        "action_rng_offset": ACTION_RNG_OFFSET,
        "test_returns": scores.tolist(),
    }


def load_actor(path, kind, seed):
    """Cargar una copia independiente del actor PPO y los metadatos de su prueba final."""
    data = torch.load(path, map_location="cpu", weights_only=True)[kind, seed]
    if (data["kind"], data["seed"]) != (kind, seed):
        raise ValueError("El actor o la semilla no coinciden con la entrada solicitada.")
    # La inicialización temporal de la red no debe afectar a los sorteos posteriores.
    with torch.random.fork_rng(devices=[]):
        actor = Actor(kind)
    actor.load_state_dict(data.pop("state_dict"))
    return actor.eval(), data


def train(kind, seed, cfg, *, return_checkpoint=False):
    """Ajustar un actor y, si se solicita, devolver también los pesos de la prueba final."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    actor = Actor(kind)
    critic = make_critic()
    opt = torch.optim.Adam(actor.parameters(), lr=cfg["lr"])
    fit = torch.optim.Adam(critic.parameters(), lr=cfg["critic_lr"])
    scales = torch.tensor(cfg["scales"])
    count, horizon = cfg["envs"], cfg["horizon"]
    size = count * horizon
    if return_checkpoint and (cfg["budgets"][-1] < size or cfg["budgets"][-1] % size):
        raise ValueError("El presupuesto final debe cubrir un número entero de lotes.")
    gamma = cfg["gamma"]
    envs = [gym.make("CartPole-v1") for _ in range(count)]
    rows, details = [], []
    try:
        obs = np.stack([env.reset(seed=100000 + seed*count+i)[0] for i, env in enumerate(envs)])
        for step in range(size, cfg["budgets"][-1]+1, size):
            # Las trayectorias continúan de un lote al siguiente, incluso al evaluar.
            states, next_states, actions, old, alive, carry = [], [], [], [], [], []
            with torch.no_grad():
                for _ in range(horizon):
                    x = torch.from_numpy(obs) / scales
                    logp = actor(x).log_softmax(-1)
                    action = torch.multinomial(logp.exp(), 1)
                    states.append(x)
                    actions.append(action)
                    old.append(logp.gather(1, action).flatten())
                    transitions = [env.step(a) for env, a in zip(envs, action.flatten().tolist())]
                    obs = np.stack([t[0] for t in transitions])
                    next_states.append(torch.from_numpy(obs) / scales)
                    alive.append([not t[2] for t in transitions])
                    carry.append([not (t[2] or t[3]) for t in transitions])
                    for i, keep in enumerate(carry[-1]):
                        if not keep:
                            obs[i] = envs[i].reset()[0]
                x, action, old = torch.cat(states), torch.cat(actions), torch.cat(old)
                v = critic(x).reshape(horizon, count)
                following = critic(torch.cat(next_states)).reshape_as(v)
                # CartPole paga +1 por transición. Solo el fallo físico anula el bootstrap.
                delta = 1 + gamma * torch.tensor(alive) * following - v
                continuation = torch.tensor(carry)
                adv = delta.clone()
                for j in range(horizon-2, -1, -1):
                    adv[j] += gamma * cfg["gae"] * continuation[j] * adv[j+1]
                target = (v + adv).flatten()
                advantage = ((adv - adv.mean()) / (adv.std() + 1e-8)).flatten()
            factor = max(cfg["floor"], 1 - (step-size)/cfg["budgets"][-1])
            opt.param_groups[0]["lr"] = cfg["lr"] * factor
            gradients, entropies = [], []
            for _ in range(cfg["epochs"]):
                for i in torch.randperm(size).split(cfg["batch"]):
                    lp = actor(x[i]).log_softmax(-1)
                    ratio = (lp.gather(1, action[i]).flatten() - old[i]).exp()
                    clipped = ratio.clamp(1-cfg["clip"], 1+cfg["clip"])
                    entropy = -(lp.exp()*lp).sum(-1).mean()
                    loss = -torch.minimum(ratio*advantage[i], clipped*advantage[i]).mean()
                    opt.zero_grad()
                    (loss - cfg["entropy"]*factor*entropy).backward()
                    gradients.append(float(nn.utils.clip_grad_norm_(actor.parameters(), 1.)))
                    entropies.append(entropy.item())
                    opt.step()
                    fit.zero_grad()
                    (critic(x[i]).flatten()-target[i]).square().mean().backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), 1.)
                    fit.step()
            if step in cfg["budgets"]:
                for split, scenarios in [("validación", cfg["validation"])] + (
                        [("prueba", cfg["test"])] if step == cfg["budgets"][-1] else []):
                    before_eval = actor.qnode_calls
                    scores = evaluate(actor, scenarios, scales)
                    eval_calls = actor.qnode_calls - before_eval
                    rows.append(dict(seed=seed, series=kind, x=step, split=split,
                                     qnode_calls=actor.qnode_calls,
                                     qnode_grad_calls=actor.qnode_grad_calls,
                                     eval_calls=eval_calls,
                                     value=scores.mean(), entropy=np.mean(entropies),
                                     gradient=np.mean(gradients), lr=cfg["lr"]*factor))
                    details.extend(dict(seed=seed, series=kind, x=step, split=split,
                                        scenario=s, reward=int(r)) for s, r in zip(scenarios, scores))
                    if split == "prueba" and return_checkpoint:
                        return rows, details, actor_checkpoint(actor, seed, cfg, scores)
        return rows, details
    finally:
        for env in envs:
            env.close()
