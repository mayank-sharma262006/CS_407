"""Tabular Q-learning for the single-robot warehouse (Part I, Tasks 2-5).

Run `python q_learning.py` to train with the handout settings, evaluate the
greedy policy, compare it with a random policy, and run the optional
no-exploration investigation. Output goes to results/.
"""

import json
import os

import numpy as np

from warehouse_env import (ACTION_NAMES, GAMMA, MAX_STEPS, N_ACTIONS,
                           N_STATES, START, WarehouseEnv, state_index)

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

ALPHA = 0.2
EPISODES = 1500
EPS_START, EPS_END, EPS_DECAY_EPISODES = 1.0, 0.05, 1200
SEED = 7
WINDOW = 50   # moving-average window for the training plots


# ---------------------------------------------------------------- policy

def linear_epsilon(episode, start=EPS_START, end=EPS_END,
                   decay_episodes=EPS_DECAY_EPISODES):
    """Episode 0 uses `start`; from episode `decay_episodes` on, `end`."""
    frac = min(episode / decay_episodes, 1.0)
    return start + frac * (end - start)


def epsilon_greedy(Q, s, epsilon, rng):
    """Training action choice. With prob. epsilon a uniform action from all
    five; otherwise a highest-valued action, ties broken at random."""
    if rng.random() < epsilon:
        return int(rng.integers(N_ACTIONS))
    row = Q[s]
    best = np.flatnonzero(row == row.max())
    return int(rng.choice(best))


def greedy_action(Q, s):
    """Evaluation action choice: fixed tie-break, lowest action code wins."""
    return int(np.argmax(Q[s]))


# ---------------------------------------------------------------- update

def td_target(reward, next_max, terminated, gamma=GAMMA):
    """y = r on true termination, r + gamma * max_a' Q(s', a') otherwise.
    Truncation is *not* termination, so it bootstraps."""
    return reward if terminated else reward + gamma * next_max


def q_update(Q, s, a, reward, s_next, terminated, alpha=ALPHA, gamma=GAMMA):
    """One Q-learning update of the single entry Q[s, a]. Returns the target."""
    y = td_target(reward, float(Q[s_next].max()), terminated, gamma)
    Q[s, a] += alpha * (y - Q[s, a])
    return y


# ---------------------------------------------------------------- training

def train(episodes=EPISODES, alpha=ALPHA, gamma=GAMMA, seed=SEED,
          explore=True, start=START):
    """Train a fresh, zero-initialised Q-table.

    explore=False sets epsilon to 0 throughout (optional investigation);
    ties are still broken at random. Returns (Q, log), one log row per
    episode.
    """
    rng = np.random.default_rng(seed)
    env = WarehouseEnv(start=start)
    Q = np.zeros((N_STATES, N_ACTIONS))
    log = []
    for ep in range(episodes):
        eps = linear_epsilon(ep) if explore else 0.0
        pos = env.reset()
        ret, invalid = 0.0, 0
        while True:
            s = state_index(pos)
            a = epsilon_greedy(Q, s, eps, rng)
            next_pos, r, terminated, truncated, info = env.step(a)
            # next_pos is the state reached by this step, from before any reset
            q_update(Q, s, a, r, state_index(next_pos), terminated, alpha, gamma)
            ret += r
            invalid += info["invalid"]
            pos = next_pos
            if terminated or truncated:
                break
        log.append({"episode": ep, "epsilon": eps, "return": ret,
                    "reached_goal": terminated, "truncated": truncated,
                    "steps": env.steps, "invalid": invalid})
    return Q, log


# ---------------------------------------------------------------- evaluation

def rollout(choose, start=START, max_steps=MAX_STEPS):
    """Run one episode with no learning. `choose(pos)` returns an action.

    Returns positions visited (including the start), actions, return,
    invalid-move count and the outcome.
    """
    env = WarehouseEnv(start=start, max_steps=max_steps)
    pos = env.reset()
    path, actions, ret, invalid = [pos], [], 0.0, 0
    terminated = truncated = False
    while not (terminated or truncated):
        a = choose(pos)
        pos, r, terminated, truncated, info = env.step(a)
        path.append(pos)
        actions.append(a)
        ret += r
        invalid += info["invalid"]
    outcome = "success" if terminated else "timeout"
    return {"path": path, "actions": actions, "return": ret,
            "invalid": invalid, "steps": len(actions), "outcome": outcome}


def greedy_rollout(Q, start=START):
    return rollout(lambda pos: greedy_action(Q, state_index(pos)), start)


def random_policy_eval(n=100, seed=SEED, start=START):
    rng = np.random.default_rng(seed)
    runs = [rollout(lambda pos: int(rng.integers(N_ACTIONS)), start)
            for _ in range(n)]
    ok = [r for r in runs if r["outcome"] == "success"]
    return {
        "runs": n,
        "success_frac": len(ok) / n,
        "timeout_frac": sum(r["outcome"] == "timeout" for r in runs) / n,
        "mean_steps_successful": (float(np.mean([r["steps"] for r in ok]))
                                  if ok else None),
        "mean_invalid_per_run": float(np.mean([r["invalid"] for r in runs])),
    }


def describe(result):
    lines = [f"outcome {result['outcome']}, steps {result['steps']}, "
             f"invalid moves {result['invalid']}, return {result['return']:.2f}"]
    lines.append("t  action  position")
    lines.append(f"0  -       {result['path'][0]}")
    for t, (a, p) in enumerate(zip(result["actions"], result["path"][1:]), 1):
        lines.append(f"{t:<2} {ACTION_NAMES[a]:<7} {p}")
    return "\n".join(lines)


def summarise_training(log, last=100):
    tail = log[-last:]
    return (f"last {last} episodes: success "
            f"{np.mean([e['reached_goal'] for e in tail]):.2f}, mean return "
            f"{np.mean([e['return'] for e in tail]):.2f}, first episode "
            f"reaching goal: "
            f"{next((e['episode'] for e in log if e['reached_goal']), None)}")


def main():
    import plots
    os.makedirs(RESULTS, exist_ok=True)
    out = []

    # Task 5: epsilon-greedy training
    Q, log = train()
    np.save(os.path.join(RESULTS, "q_table.npy"), Q)
    with open(os.path.join(RESULTS, "q_learning_log.csv"), "w") as f:
        f.write("episode,epsilon,return,reached_goal,truncated,steps,invalid\n")
        for e in log:
            f.write(f"{e['episode']},{e['epsilon']:.4f},{e['return']:.2f},"
                    f"{int(e['reached_goal'])},{int(e['truncated'])},"
                    f"{e['steps']},{e['invalid']}\n")
    plots.plot_training_episodes(
        log, WINDOW, "Tabular Q-learning, seed 7, 1,500 episodes",
        os.path.join(RESULTS, "q_learning_training.png"))

    g = greedy_rollout(Q)
    plots.plot_single_trajectory(g["path"], "Greedy Q-table policy from (2, 0)",
                                 os.path.join(RESULTS, "q_learning_trajectory.png"))
    out.append("== Q-learning: alpha 0.2, gamma 0.95, seed 7, 1500 episodes, "
               "epsilon 1 -> 0.05 linearly over episodes 0..1200 ==")
    out.append(summarise_training(log))
    out.append(f"epsilon at episodes 0, 600, 1200, 1499: "
               f"{[round(log[i]['epsilon'], 4) for i in (0, 600, 1200, 1499)]}")
    out.append("\nGreedy evaluation (epsilon 0, no updates, ties -> lowest code):")
    out.append(describe(g))

    # Task 5: random baseline
    rnd = random_policy_eval()
    out.append("\n== Uniform random policy, 100 episodes, seed 7 ==")
    out.append(json.dumps(rnd, indent=2))

    # Task 5: optional investigation, no exploration
    out.append("\n== Optional: no exploration (epsilon = 0 throughout) ==")
    for seed in (7, 11):
        Qn, logn = train(seed=seed, explore=False)
        gn = greedy_rollout(Qn)
        Qe, loge = train(seed=seed, explore=True)
        ge = greedy_rollout(Qe)
        out.append(f"seed {seed}, eps=0:      {summarise_training(logn)}; "
                   f"greedy {gn['outcome']} in {gn['steps']} steps, "
                   f"{gn['invalid']} invalid")
        out.append(f"seed {seed}, eps-greedy: {summarise_training(loge)}; "
                   f"greedy {ge['outcome']} in {ge['steps']} steps, "
                   f"{ge['invalid']} invalid")
        if seed == 7:
            plots.plot_training_episodes(
                logn, WINDOW, "Q-learning with no exploration, seed 7",
                os.path.join(RESULTS, "q_learning_no_exploration.png"))

    text = "\n".join(out)
    print(text)
    with open(os.path.join(RESULTS, "q_learning_results.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
