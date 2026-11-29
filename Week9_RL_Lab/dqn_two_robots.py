"""DQN joint controller for two robots (Part III, Task 7).

Reuses the learning code in dqn.py unchanged; only the environment, the input
size (50) and the output size (25 joint actions) differ. No planner and no
action filter: the policy is evaluated on the joint actions it chooses.

    python dqn_two_robots.py [--seed 7] [--steps 60000]
"""

import argparse
import os

import numpy as np
import torch

import dqn
import plots
from two_robot_env import (N_JOINT_ACTIONS, TwoRobotEnv, decode_joint_action,
                           encode_state)
from warehouse_env import ACTION_NAMES, N_STATES

RESULTS = dqn.RESULTS


def greedy_two_robot(net, start_a=None, start_b=None):
    """One greedy rollout (epsilon 0, no learning). Returns the step table."""
    env = TwoRobotEnv()
    state = env.reset(start_a, start_b)
    rows = [{"t": 0, "a": None, "b": None, "pos": state, "reward": None, "note": ""}]
    ret, invalid = 0.0, 0
    terminated = truncated = False
    info = {}
    while not (terminated or truncated):
        j = dqn.greedy_q_action(net, encode_state(state))
        state, r, terminated, truncated, info = env.step(j)
        a_a, a_b = decode_joint_action(j)
        notes = []
        if info["collision"]:
            notes.append("COLLISION (" + ("swap" if info["swap"] else "same cell") + ")")
        if info["invalid"]:
            notes.append(f"{info['invalid']} invalid")
        if info["newly_arrived"]:
            notes.append(f"{info['newly_arrived']} arrived")
        rows.append({"t": env.steps, "a": ACTION_NAMES[a_a], "b": ACTION_NAMES[a_b],
                     "pos": state, "reward": r, "note": ", ".join(notes)})
        ret += r
        invalid += info["invalid"]
    if info.get("collision"):
        outcome = "collision"
    elif info.get("success"):
        outcome = "success"
    else:
        outcome = "timeout"
    return {"rows": rows, "outcome": outcome, "steps": env.steps,
            "invalid": invalid, "return": ret,
            "path_a": [row["pos"][0] for row in rows],
            "path_b": [row["pos"][1] for row in rows]}


def table(result):
    out = [f"outcome {result['outcome']}, joint steps {result['steps']}, "
           f"invalid moves {result['invalid']}, return {result['return']:.2f}",
           " t  A action  B action  A pos    B pos    reward  note"]
    for row in result["rows"]:
        pa, pb = row["pos"]
        r = "" if row["reward"] is None else f"{row['reward']:6.1f}"
        out.append(f"{row['t']:>2}  {row['a'] or '-':<8}  {row['b'] or '-':<8}  "
                   f"{str(pa):<7}  {str(pb):<7}  {r:>6}  {row['note']}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--steps", type=int, default=60_000)
    args = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(RESULTS, exist_ok=True)
    tag = f"seed{args.seed}_{args.steps // 1000}k"

    print(f"Training two-robot DQN, seed {args.seed}, {args.steps} steps")
    net, log, info = dqn.train_dqn(TwoRobotEnv, encode_state, 2 * N_STATES,
                                   N_JOINT_ACTIONS, args.steps, args.seed,
                                   log_every=250)
    torch.save(net.state_dict(), os.path.join(RESULTS, f"dqn_two_robots_{tag}.pt"))
    plots.plot_training_episodes(
        log, 50, f"DQN, two robots, seed {args.seed}, {args.steps:,} steps",
        os.path.join(RESULTS, f"dqn_two_robots_training_{tag}.png"),
        x_key="env_step", x_label="environment step")

    n = len(log)
    out = [f"== DQN, two robots: {args.steps} env steps, seed {args.seed} ==",
           f"episodes {n}, optimizer updates {info['optimizer_updates']}, "
           f"target syncs {info['target_syncs']}"]
    for lo, hi in [(0, n // 4), (n // 4, n // 2), (n // 2, 3 * n // 4), (3 * n // 4, n)]:
        part = log[lo:hi]
        out.append(f"training episodes {lo}-{hi - 1} (steps up to {part[-1]['env_step']}): "
                   f"success {np.mean([e['success'] for e in part]):.2f}, "
                   f"collision {np.mean([e['collision'] for e in part]):.2f}, "
                   f"timeout {np.mean([e['truncated'] for e in part]):.2f}")
    first = next((e for e in log if e["success"]), None)
    out.append(f"first successful training episode: "
               f"{'none' if first is None else first['episode']} "
               f"{'' if first is None else '(env step %d)' % first['env_step']}")

    for label, short, sa, sb, fname in [
            ("default start A (2, 0), B (2, 4)", "default start", None, None, "default"),
            ("additional start A (0, 0), B (4, 4), no retraining",
             "start A (0, 0), B (4, 4)", (0, 0), (4, 4), "extra_start")]:
        g = greedy_two_robot(net, sa, sb)
        out.append(f"\nGreedy evaluation, {label}:")
        out.append(table(g))
        plots.plot_two_robot_trajectory(
            g["path_a"], g["path_b"],
            f"Greedy joint policy, {short}\nseed {args.seed}, "
            f"{args.steps // 1000}k steps: {g['outcome']}",
            os.path.join(RESULTS, f"dqn_two_robots_{fname}_{tag}.png"))

    text = "\n".join(out)
    print(text)
    with open(os.path.join(RESULTS, f"dqn_two_robots_{tag}.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
