"""Task 8: greedy evaluation of all saved controllers, learning disabled.

Loads the Q-table and DQN weights saved by q_learning.py, dqn.py and
dqn_two_robots.py, rolls each out greedily from the default start and from
one additional start (no retraining), and writes results/comparison.txt.
"""

import os

import numpy as np
import torch

import dqn
from dqn_two_robots import greedy_two_robot
from q_learning import describe, greedy_rollout
from two_robot_env import N_JOINT_ACTIONS
from warehouse_env import N_ACTIONS, N_STATES

RESULTS = dqn.RESULTS
TWO_ROBOT_RUNS = [(7, 60), (11, 60), (7, 120), (11, 120)]


def load_net(path, n_in, n_out):
    net = dqn.QNetwork(n_in, n_out)
    net.load_state_dict(torch.load(path))
    net.eval()
    return net


def fmt(r):
    steps = r["steps"] if r["outcome"] == "success" else "-"
    return f"{r['outcome']:<9}  steps {steps!s:<3}  invalid {r['invalid']}"


def main():
    out = ["Greedy evaluation, epsilon 0, no learning. Ties -> lowest action code.",
           "A deterministic policy from a fixed start gives one outcome; "
           "repeating it gives no new information.\n"]

    Q = np.load(os.path.join(RESULTS, "q_table.npy"))
    net1 = load_net(os.path.join(RESULTS, "dqn_single.pt"), N_STATES, N_ACTIONS)

    out.append("== One robot (goal (2, 4)) ==")
    out.append("controller                         start    result")
    single = {}
    for name, fn in [("Q-table, 1500 episodes, seed 7", lambda s: greedy_rollout(Q, s)),
                     ("DQN, 12000 steps, seed 7", lambda s: dqn.single_robot_greedy(net1, s))]:
        for start in [(2, 0), (0, 0)]:
            r = fn(start)
            single[(name, start)] = r
            out.append(f"{name:<34} {str(start):<8} {fmt(r)}")
    for (name, start), r in single.items():
        if start == (0, 0):
            out.append(f"\n{name}, from (0, 0):\n{describe(r)}")

    out.append("\n== Two robots (A: (2,0)->(2,4), B: (2,4)->(2,0)) ==")
    out.append("run                start A, B        result")
    for seed, k in TWO_ROBOT_RUNS:
        path = os.path.join(RESULTS, f"dqn_two_robots_seed{seed}_{k}k.pt")
        if not os.path.exists(path):
            out.append(f"seed {seed}, {k}k: not trained")
            continue
        net2 = load_net(path, 2 * N_STATES, N_JOINT_ACTIONS)
        for sa, sb in [((2, 0), (2, 4)), ((0, 0), (4, 4))]:
            r = greedy_two_robot(net2, sa, sb)
            out.append(f"seed {seed:<2}, {k:>3}k steps  {str(sa)}, {str(sb)}  "
                       f"{fmt(r)}")

    text = "\n".join(out)
    print(text)
    with open(os.path.join(RESULTS, "comparison.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
