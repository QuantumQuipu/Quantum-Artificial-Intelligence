"""Actor-crítico con GAE y objetivo recortado. Las evaluaciones no reinician el entrenamiento."""
import gymnasium as gym
import numpy as np
import torch
from torch import nn


def make_circuit():
    """QNode por actor, con todas las entradas de un lote en paralelo."""
    import pennylane as qml
    device = qml.device("default.qubit", wires=4)

    @qml.qnode(device, interface="torch", diff_method="backprop")
    def circuit(t, w, reload):
        for j in range(4):
            qml.RY(t[..., j], j)
            qml.RX(w[j], j)
            if reload:
                qml.RY(t[..., j], j)
        for j in range(4):
            qml.CZ([j, (j+1) % 4])
        return tuple(qml.expval(qml.X(j)) for j in range(4))

    return circuit


class Actor(nn.Module):
    """Dos logits opuestos para preservar la simetría izquierda/derecha."""
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.qnode_calls = 0
        self.qnode_grad_calls = 0
        if kind == "MLP":
            self.net = nn.Sequential(nn.Linear(4, 16, bias=False), nn.Tanh(),
                                     nn.Linear(16, 1, bias=False))
        else:
            self.circuit = make_circuit()
            self.angles = nn.Parameter(torch.ones(4) * .5)
            self.head = nn.Linear(8, 1, bias=False)

    def forward(self, x):
        if self.kind == "MLP":
            u = self.net(x)
        else:
            # Cada decisión y cada minibatch de PPO ejecutan el circuito de cuatro qubits.
            readings = self.circuit(x.atan(), self.angles, self.kind == "Recarga")
            features = torch.stack(readings, dim=-1).to(x.dtype)
            self.qnode_calls += 1
            self.qnode_grad_calls += int(torch.is_grad_enabled())
            u = self.head(torch.cat([x, features], dim=-1))
        return torch.cat([-u, u], -1)


def verify_circuit():
    """Verificar la reducción analítica frente a los cuatro qubits de PennyLane."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        x = torch.randn(32, 4, dtype=torch.double)
        for name in ("Una carga", "Recarga"):
            model = Actor(name).double()
            # Solo aquí se usa la identidad analítica como control independiente.
            t = x.atan()
            a, b = t.sin(), t.cos()
            z = b * model.angles.cos()
            if name == "Recarga":
                a, z = a*b + z*a, z*b - a*a
            q = a * z.roll(1, -1) * z.roll(-1, -1)
            ref = model.head(torch.cat([x, q], -1))
            actual = model(x)[:, 1:]
            torch.testing.assert_close(actual, ref)
            for a, b in zip(torch.autograd.grad(actual.sum(), tuple(model.parameters())),
                            torch.autograd.grad(ref.sum(), tuple(model.parameters()))):
                torch.testing.assert_close(a, b)


def evaluate(actor, scenarios, scales):
    """Cada escenario tiene un estado inicial y un flujo de acciones independientes."""
    envs = [gym.make("CartPole-v1") for _ in scenarios]
    try:
        obs = np.stack([env.reset(seed=s)[0] for s, env in zip(scenarios, envs)])
        draws = np.stack([np.random.default_rng(s + 20000).random(500) for s in scenarios])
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


def train(kind, seed, cfg):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    actor = Actor(kind)
    critic = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64),
                           nn.Tanh(), nn.Linear(64, 1))
    opt = torch.optim.Adam(actor.parameters(), lr=cfg["lr"])
    fit = torch.optim.Adam(critic.parameters(), lr=cfg["critic_lr"])
    scales = torch.tensor(cfg["scales"])
    count, horizon = cfg["envs"], cfg["horizon"]
    size = count * horizon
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
        return rows, details
    finally:
        for env in envs:
            env.close()
