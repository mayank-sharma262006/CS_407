"""Deep Q-Network for the warehouse (Part II, Task 6).

The learning code here is written against a small environment interface so
that Part III can reuse it unchanged:

    env.reset() -> state
    env.step(action) -> next_state, reward, terminated, truncated, info

plus an `encode(state) -> np.ndarray` function giving the network input.

Run `python dqn.py` to train the single-robot DQN (12,000 environment steps,
seed 7) and evaluate its greedy route.
"""

import copy
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from warehouse_env import (GAMMA, N_ACTIONS, N_STATES, START, WarehouseEnv,
                           state_index)

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

# Handout settings (Task 6)
CONFIG = {
    "hidden": 64,
    "replay_capacity": 20_000,
    "batch_size": 64,
    "learning_starts": 500,     # transitions collected before the first update
    "train_every": 4,           # one optimizer update every 4 env steps
    "target_sync_every": 250,   # optimizer updates between target copies
    "lr": 1e-3,
    "gamma": GAMMA,
    "eps_start": 1.0,
    "eps_end": 0.05,
    "eps_decay_fraction": 0.8,  # of the total step budget
}


# ---------------------------------------------------------------- network

class QNetwork(nn.Module):
    """inputs -> 64 ReLU -> 64 ReLU -> one linear output per action.
    Outputs are Q-values (no softmax)."""

    def __init__(self, n_inputs, n_actions, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_inputs, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


def one_hot_position(pos):
    """Single robot: length-25 vector with a 1 at 5r + c."""
    x = np.zeros(N_STATES, dtype=np.float32)
    x[state_index(pos)] = 1.0
    return x


# ---------------------------------------------------------------- replay

class ReplayBuffer:
    """Fixed-capacity circular store of (s, a, r, s', terminated)."""

    def __init__(self, capacity, n_inputs):
        self.capacity = capacity
        self.s = np.zeros((capacity, n_inputs), dtype=np.float32)
        self.a = np.zeros(capacity, dtype=np.int64)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.s2 = np.zeros((capacity, n_inputs), dtype=np.float32)
        self.term = np.zeros(capacity, dtype=np.float32)
        self.next = 0
        self.size = 0

    def push(self, s, a, r, s2, terminated):
        i = self.next
        self.s[i], self.a[i], self.r[i] = s, a, r
        self.s2[i], self.term[i] = s2, float(terminated)
        self.next = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def __len__(self):
        return self.size

    def sample(self, batch_size, rng):
        """Uniform random batch (with replacement) from stored experience."""
        idx = rng.integers(0, self.size, size=batch_size)
        return tuple(torch.as_tensor(x[idx]) for x in
                     (self.s, self.a, self.r, self.s2, self.term))


# ---------------------------------------------------------------- loss

def dqn_targets(rewards, next_states, terminated, target_net, gamma):
    """y_i = r_i + gamma * (1 - d_i) * max_a' Q_target(s'_i, a').

    d_i is 1 only for true termination. Computed without gradient, so no
    gradient can reach the target network."""
    with torch.no_grad():
        next_max = target_net(next_states).max(dim=1).values
        return rewards + gamma * (1.0 - terminated) * next_max


def dqn_loss(online_net, target_net, batch, gamma):
    """Mean squared TD error. Returns (loss, Q(s, a_recorded), targets)."""
    s, a, r, s2, term = batch
    q_all = online_net(s)                                  # (B, n_actions)
    # The recorded action selects which output is compared with the target.
    q_sa = q_all.gather(1, a.unsqueeze(1)).squeeze(1)      # (B,)
    y = dqn_targets(r, s2, term, target_net, gamma)
    return F.mse_loss(q_sa, y), q_sa, y


# ---------------------------------------------------------------- agent

def epsilon_at(step, total_steps, cfg=CONFIG):
    decay_steps = cfg["eps_decay_fraction"] * total_steps
    frac = min(step / decay_steps, 1.0)
    return cfg["eps_start"] + frac * (cfg["eps_end"] - cfg["eps_start"])


def greedy_q_action(net, x):
    """Greedy action; numpy argmax gives the fixed lowest-index tie-break."""
    with torch.no_grad():
        q = net(torch.as_tensor(x).unsqueeze(0)).squeeze(0).numpy()
    return int(np.argmax(q))


def train_dqn(make_env, encode, n_inputs, n_actions, total_steps, seed,
              cfg=CONFIG, log_every=None):
    """Train a DQN. Returns (online_net, episode_log, info)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = make_env()

    online = QNetwork(n_inputs, n_actions, cfg["hidden"])
    target = copy.deepcopy(online)          # target initialised from online
    target.eval()
    for p in target.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.Adam(online.parameters(), lr=cfg["lr"])
    buffer = ReplayBuffer(cfg["replay_capacity"], n_inputs)

    log, losses = [], []
    n_updates = n_syncs = 0
    state = env.reset()
    ep_return, ep_invalid, ep_steps = 0.0, 0, 0

    for step in range(total_steps):
        eps = epsilon_at(step, total_steps, cfg)
        x = encode(state)
        if rng.random() < eps:
            action = int(rng.integers(n_actions))
        else:
            action = greedy_q_action(online, x)

        next_state, reward, terminated, truncated, info = env.step(action)
        # Store the true next state (before any reset) and the termination
        # flag only; truncation is not stored as terminal.
        buffer.push(x, action, reward, encode(next_state), terminated)
        ep_return += reward
        ep_invalid += info.get("invalid", 0)
        ep_steps += 1
        state = next_state

        if len(buffer) >= cfg["learning_starts"] and (step + 1) % cfg["train_every"] == 0:
            batch = buffer.sample(cfg["batch_size"], rng)
            loss, _, _ = dqn_loss(online, target, batch, cfg["gamma"])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            n_updates += 1
            losses.append(loss.item())
            if n_updates % cfg["target_sync_every"] == 0:
                target.load_state_dict(online.state_dict())
                n_syncs += 1

        if terminated or truncated:
            log.append({"episode": len(log), "env_step": step + 1,
                        "epsilon": eps, "return": ep_return,
                        "success": bool(info.get("success", terminated)),
                        "collision": bool(info.get("collision", False)),
                        "truncated": truncated, "steps": ep_steps,
                        "invalid": ep_invalid})
            if log_every and len(log) % log_every == 0:
                tail = log[-log_every:]
                print(f"  step {step + 1:>6}  eps {eps:.3f}  episodes {len(log)}  "
                      f"success {np.mean([e['success'] for e in tail]):.2f}  "
                      f"return {np.mean([e['return'] for e in tail]):.2f}")
            state = env.reset()
            ep_return, ep_invalid, ep_steps = 0.0, 0, 0

    online.eval()
    info = {"optimizer_updates": n_updates, "target_syncs": n_syncs,
            "losses": losses, "buffer": buffer}
    return online, log, info


# ---------------------------------------------------------------- single robot

def single_robot_greedy(net, start=START):
    from q_learning import rollout
    return rollout(lambda pos: greedy_q_action(net, one_hot_position(pos)), start)


def main():
    import plots
    from q_learning import describe, greedy_rollout
    torch.set_num_threads(1)
    os.makedirs(RESULTS, exist_ok=True)
    total_steps, seed = 12_000, 7
    net, log, info = train_dqn(WarehouseEnv, one_hot_position, N_STATES,
                               N_ACTIONS, total_steps, seed, log_every=100)
    torch.save(net.state_dict(), os.path.join(RESULTS, "dqn_single.pt"))
    plots.plot_training_episodes(
        log, 50, "DQN, one robot, seed 7, 12,000 environment steps",
        os.path.join(RESULTS, "dqn_single_training.png"),
        x_key="env_step", x_label="environment step")

    g = single_robot_greedy(net)
    plots.plot_single_trajectory(g["path"], "Greedy DQN policy from (2, 0)",
                                 os.path.join(RESULTS, "dqn_single_trajectory.png"))

    out = ["== DQN, one robot: 12000 env steps, seed 7 ==",
           f"episodes {len(log)}, optimizer updates {info['optimizer_updates']}, "
           f"target syncs {info['target_syncs']}"]
    tail = log[-50:]
    out.append(f"last 50 training episodes: success "
               f"{np.mean([e['success'] for e in tail]):.2f}, mean return "
               f"{np.mean([e['return'] for e in tail]):.2f}")
    out.append(f"mean loss, first 100 / last 100 updates: "
               f"{np.mean(info['losses'][:100]):.4f} / "
               f"{np.mean(info['losses'][-100:]):.4f}")
    out.append("\nGreedy evaluation (epsilon 0, no updates):")
    out.append(describe(g))

    q_path = os.path.join(RESULTS, "q_table.npy")
    if os.path.exists(q_path):
        qg = greedy_rollout(np.load(q_path))
        out.append(f"\nQ-table greedy route: {qg['path']}")
        out.append(f"DQN greedy route:     {g['path']}")
        out.append(f"same route: {qg['path'] == g['path']}")

    with torch.no_grad():
        x = torch.as_tensor(one_hot_position(START)).unsqueeze(0)
        out.append(f"\nDQN Q-values at start (2, 0), actions up/down/left/right/wait: "
                   f"{json.dumps([round(v, 3) for v in net(x).squeeze(0).tolist()])}")

    text = "\n".join(out)
    print(text)
    with open(os.path.join(RESULTS, "dqn_single_results.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
