"""Tests for the environments and the learning updates (Tasks 4, 6 and 7).

Every expected value below was worked out by hand from the handout's rules
before the program was run; none is read back from the program under test.

Run `python run_tests.py`. Output is also written to results/test_results.txt.
"""

import os
from collections import deque

import numpy as np
import torch

import dqn
import q_learning as ql
from two_robot_env import (TwoRobotEnv, decode_joint_action,
                           encode_joint_action, encode_state)
from warehouse_env import (DOWN, LEFT, RIGHT, UP, WAIT, WarehouseEnv,
                           state_index)

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
lines = []
failures = 0


def check(name, got, expected, tol=1e-9):
    global failures
    if isinstance(expected, float):
        ok = abs(got - expected) <= tol
    else:
        ok = got == expected
    failures += not ok
    line = f"[{'PASS' if ok else 'FAIL'}] {name}: got {got!r}, expected {expected!r}"
    lines.append(line)
    print(line)


def section(title):
    lines.append(f"\n== {title} ==")
    print(lines[-1])


# ------------------------------------------------------------------ Task 4

section("Task 4: single-robot environment, one action from a set position")
env = WarehouseEnv()
cases = [  # position, action, expected (pos, reward, terminated)
    ((0, 0), UP, ((0, 0), -1.0, False)),     # boundary
    ((1, 1), RIGHT, ((1, 1), -1.0, False)),  # obstacle (1, 2)
    ((2, 1), RIGHT, ((2, 2), -0.1, False)),  # into the doorway
    ((2, 1), WAIT, ((2, 1), -0.1, False)),   # waiting is valid
    ((2, 3), RIGHT, ((2, 4), 10.0, True)),   # reach goal
    ((2, 3), DOWN, ((3, 3), -0.1, False)),   # extra: ordinary move
    ((2, 2), UP, ((2, 2), -1.0, False)),     # extra: wall above the doorway
    ((4, 4), DOWN, ((4, 4), -1.0, False)),   # extra: bottom boundary
]
for pos, a, (exp_pos, exp_r, exp_term) in cases:
    env.set_position(pos)
    got_pos, r, term, trunc, _ = env.step(a)
    check(f"{pos} {['up','down','left','right','wait'][a]}",
          (got_pos, r, term, trunc), (exp_pos, exp_r, exp_term, False))

section("Task 4: 40-step cutoff is truncation, not termination")
env.set_position((0, 0))
flags = []
for t in range(40):
    _, _, term, trunc, _ = env.step(WAIT)
    flags.append((term, trunc))
check("steps 1-39 neither terminated nor truncated",
      all(f == (False, False) for f in flags[:39]), True)
check("step 40 flags (terminated, truncated)", flags[39], (False, True))
env.set_position((2, 0))
for a in [WAIT] * 36 + [RIGHT, RIGHT, RIGHT, RIGHT]:
    _, _, term, trunc, _ = env.step(a)
check("goal reached exactly on step 40 is termination only", (term, trunc), (True, False))
r = ql.rollout(lambda pos: WAIT)
check("waiting rollout stops after 40 steps as a timeout",
      (r["steps"], r["outcome"]), (40, "timeout"))

section("Task 4: synthetic Q-learning updates (alpha 0.2, gamma 0.95)")
# Hand calculation:
#   non-terminal: y = 1 + 0.95 * 2 = 2.9; Q <- 0.4 + 0.2 * (2.9 - 0.4) = 0.9
#   terminal r=5: y = 5;                  Q <- 0.4 + 0.2 * (5 - 0.4)   = 1.32
#   truncated:    same as non-terminal (bootstrap): y = 2.9, Q = 0.9
s, a, s2 = 0, RIGHT, 7
for label, reward, terminated, exp_y, exp_q in [
        ("non-terminal", 1.0, False, 2.9, 0.9),
        ("terminal, r = 5", 5.0, True, 5.0, 1.32),
        ("truncated (terminated flag False)", 1.0, False, 2.9, 0.9)]:
    Q = np.zeros((25, 5))
    Q[s, a] = 0.4
    Q[s2] = [2.0, -1.0, 0.5, 1.0, 0.0]    # max_a' Q(s', a') = 2
    before = Q.copy()
    y = ql.q_update(Q, s, a, reward, s2, terminated, alpha=0.2, gamma=0.95)
    check(f"{label}: target", y, exp_y, 1e-12)
    check(f"{label}: updated Q(s, a)", Q[s, a], exp_q, 1e-12)
    changed = np.argwhere(Q != before).tolist()
    check(f"{label}: only entry (s, a) changed", changed, [[s, a]])

section("Task 4: action selection")
Q = np.zeros((25, 5))
Q[3] = [1.0, 5.0, 5.0, 0.0, 5.0]
rng = np.random.default_rng(0)
picks = [ql.epsilon_greedy(Q, 3, 0.0, rng) for _ in range(3000)]
check("eps = 0 picks only tied best actions {1, 2, 4}", sorted(set(picks)), [1, 2, 4])
check("eps = 0 random tie-break uses each tied action (each > 900 of 3000)",
      all(picks.count(k) > 900 for k in (1, 2, 4)), True)
picks = [ql.epsilon_greedy(Q, 3, 1.0, rng) for _ in range(5000)]
check("eps = 1 uses all five actions uniformly (each 800-1200 of 5000)",
      all(800 < picks.count(k) < 1200 for k in range(5)), True)
check("greedy evaluation fixed tie-break -> lowest code", ql.greedy_action(Q, 3), 1)
check("epsilon schedule at episodes 0, 600, 1200, 1499",
      [round(ql.linear_epsilon(e), 6) for e in (0, 600, 1200, 1499)],
      [1.0, 0.525, 0.05, 0.05])
check("state index of (r, c) is 5r + c", [state_index(p) for p in [(0, 0), (2, 4), (4, 3)]],
      [0, 14, 23])

# ------------------------------------------------------------------ Task 6

section("Task 6: DQN loss on a hand-calculable batch (gamma 0.95)")
torch.manual_seed(0)
online = dqn.QNetwork(25, 5)
target = dqn.QNetwork(25, 5)
with torch.no_grad():
    # Zero last-layer weights so the outputs equal the biases for any input.
    online.net[-1].weight.zero_()
    online.net[-1].bias.copy_(torch.tensor([0.4, 0.1, -0.3, 0.7, 0.0]))
    target.net[-1].weight.zero_()
    target.net[-1].bias.copy_(torch.tensor([2.0, 0.0, 1.0, -1.0, 0.5]))  # max = 2
for p in target.parameters():
    p.requires_grad_(False)
states = torch.stack([torch.as_tensor(dqn.one_hot_position(p))
                      for p in [(2, 0), (2, 3), (0, 0)]])
batch = (states,
         torch.tensor([0, 3, 2]),            # recorded actions
         torch.tensor([1.0, 5.0, 1.0]),      # rewards
         states.clone(),                     # next states (outputs ignore input)
         torch.tensor([0.0, 1.0, 0.0]))      # terminated: no, yes, no (truncated)
loss, q_sa, y = dqn.dqn_loss(online, target, batch, 0.95)
# Targets: 1 + 0.95*2 = 2.9 ; 5 ; 2.9 (truncation bootstraps)
check("targets [non-terminal, terminal, truncated]",
      [round(v, 6) for v in y.tolist()], [2.9, 5.0, 2.9])
check("Q(s, a) uses the recorded actions 0, 3, 2",
      [round(v, 6) for v in q_sa.tolist()], [0.4, 0.7, -0.3])
# Loss = ((0.4-2.9)^2 + (0.7-5)^2 + (-0.3-2.9)^2) / 3 = (6.25 + 18.49 + 10.24)/3
check("MSE loss (float32, tolerance 1e-5)", loss.item(), 34.98 / 3, 1e-5)
check("targets carry no gradient", y.requires_grad, False)
loss.backward()
check("no gradient reaches the target network",
      all(p.grad is None for p in target.parameters()), True)
# dL/d bias_k = (2/3) * sum over rows recording action k of (Q - y)
check("output-bias gradient nonzero only for recorded actions",
      [round(v, 4) for v in online.net[-1].bias.grad.tolist()],
      [round(2 / 3 * -2.5, 4), 0.0, round(2 / 3 * -3.2, 4), round(2 / 3 * -4.3, 4), 0.0])

section("Task 6: replay buffer and training-loop bookkeeping")
buf = dqn.ReplayBuffer(3, 2)
for i in range(5):
    buf.push([i, i], i, float(i), [i, i], i == 4)
check("capacity respected after 5 pushes into 3 slots", len(buf), 3)
check("oldest overwritten: stored actions", sorted(buf.a.tolist()), [2, 3, 4])

cfg = dict(dqn.CONFIG, target_sync_every=50)
_, log, info = dqn.train_dqn(lambda: WarehouseEnv(max_steps=10), dqn.one_hot_position,
                             25, 5, total_steps=1000, seed=3, cfg=cfg)
# Updates happen when the buffer holds >= 500 transitions and (step+1) % 4 == 0:
# steps 500, 504, ..., 1000 -> (1000 - 500)/4 + 1 = 126 updates, 2 syncs at 50 each.
check("optimizer updates in 1000 steps", info["optimizer_updates"], 126)
check("target syncs (every 50 updates)", info["target_syncs"], 2)
b = info["buffer"]
goal_x = dqn.one_hot_position((2, 4))
next_is_goal = np.all(b.s2[:b.size] == goal_x, axis=1)
check("terminal flag stored exactly when next state is the goal",
      bool(np.array_equal(b.term[:b.size] == 1.0, next_is_goal)), True)
check("number of stored terminal flags = successful episodes",
      int(b.term[:b.size].sum()), sum(e["success"] for e in log))
check("some episodes were truncated (and stored as non-terminal)",
      sum(e["truncated"] for e in log) > 0, True)

# ------------------------------------------------------------------ Task 7

section("Task 7: joint actions and state encoding")
check("25 joint actions round-trip", all(decode_joint_action(encode_joint_action(a, b)) == (a, b)
                                         for a in range(5) for b in range(5)), True)
check("j = 5*aA + aB for (right, left)", encode_joint_action(RIGHT, LEFT), 17)
x = encode_state(((2, 0), (2, 4)))
check("50-input encoding: ones at 10 and 25 + 14", np.flatnonzero(x).tolist(), [10, 39])

section("Task 7: two-robot collision and reward rules")
tenv = TwoRobotEnv()


def two(pa, pb, a_a, a_b):
    tenv.set_positions(pa, pb)
    pos, r, term, trunc, info = tenv.step(encode_joint_action(a_a, a_b))
    return pos, round(r, 6), term, info["collision"]


# Predictions written down before running:
check("(2,1),(2,3) right/left: same-cell collision at (2,2), old positions kept",
      two((2, 1), (2, 3), RIGHT, LEFT), (((2, 1), (2, 3)), -10.0, True, True))
check("(2,1),(2,2) right/left: swap collision",
      two((2, 1), (2, 2), RIGHT, LEFT), (((2, 1), (2, 2)), -10.0, True, True))
check("(2,1),(2,2) right/right: A follows B, allowed",
      two((2, 1), (2, 2), RIGHT, RIGHT), (((2, 2), (2, 3)), -0.1, False, False))
check("(2,1),(2,2) up/wait: A steps aside, no collision",
      two((2, 1), (2, 2), UP, WAIT), (((1, 1), (2, 2)), -0.1, False, False))
check("entering a waiting robot's cell is a collision",
      two((2, 1), (2, 2), RIGHT, WAIT), (((2, 1), (2, 2)), -10.0, True, True))
check("invalid move into a cell the other robot enters: same-cell collision",
      two((1, 1), (2, 1), RIGHT, UP), (((1, 1), (2, 1)), -10.0, True, True))
check("one invalid move: -0.1 - 1",
      two((0, 0), (4, 4), UP, WAIT), (((0, 0), (4, 4)), -1.1, False, False))
check("two invalid moves: -0.1 - 2",
      two((0, 0), (4, 4), UP, DOWN), (((0, 0), (4, 4)), -2.1, False, False))
check("A newly reaches goal: -0.1 + 5",
      two((2, 3), (0, 0), RIGHT, WAIT), (((2, 4), (0, 0)), 4.9, False, False))
check("both reach goals together: -0.1 + 10 + 5",
      two((2, 3), (2, 1), RIGHT, LEFT), (((2, 4), (2, 0)), 14.9, True, False))

section("Task 7: robot already at its goal")
check("A at goal told to move left: stays, no repeat reward, its invalid not counted",
      two((2, 4), (0, 0), LEFT, WAIT), (((2, 4), (0, 0)), -0.1, False, False))
check("A at goal told to move into a wall: no invalid penalty",
      two((2, 4), (0, 0), RIGHT, WAIT), (((2, 4), (0, 0)), -0.1, False, False))
tenv.set_positions((2, 4), (0, 0))
rs = [tenv.step(encode_joint_action(UP, WAIT))[1] for _ in range(5)]
check("five steps parked at goal give -0.1 each, never +5 again",
      [round(v, 6) for v in rs], [-0.1] * 5)
check("B moving into parked A's cell is a collision",
      two((2, 4), (2, 3), WAIT, RIGHT), (((2, 4), (2, 3)), -10.0, True, True))
check("B arrives while A already home: -0.1 + 5 + 5, terminates",
      two((2, 4), (2, 1), WAIT, LEFT), (((2, 4), (2, 0)), 9.9, True, False))

section("Task 7: two-robot truncation")
tenv.reset()
for t in range(40):
    _, _, term, trunc, _ = tenv.step(encode_joint_action(WAIT, WAIT))
check("both waiting for 40 joint steps: truncated, not terminated", (term, trunc), (False, True))

# ------------------------------------------------------------------ reference

section("Reference lengths by breadth-first search (analysis only; no learner uses this)")


def bfs_single(start, goal):
    """Independent movement rules written from the handout map."""
    grid = ["..#..", "..#..", ".....", "..#..", "..#.."]
    q, seen = deque([(start, 0)]), {start}
    while q:
        (r, c), d = q.popleft()
        if (r, c) == goal:
            return d
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < 5 and 0 <= nc < 5 and grid[nr][nc] == "." and (nr, nc) not in seen:
                seen.add((nr, nc))
                q.append(((nr, nc), d + 1))


def bfs_joint(pa, pb):
    """Fewest joint steps to success using the two-robot environment's step."""
    e = TwoRobotEnv(max_steps=10 ** 6)
    q, seen = deque([((pa, pb), 0)]), {(pa, pb)}
    while q:
        state, d = q.popleft()
        for j in range(25):
            e.set_positions(*state)
            nxt, _, term, _, info = e.step(j)
            if info["success"]:
                return d + 1
            if not term and nxt not in seen:
                seen.add(nxt)
                q.append((nxt, d + 1))


check("shortest single-robot route (2,0) -> (2,4)", bfs_single((2, 0), (2, 4)), 4)
check("shortest single-robot route (0,0) -> (2,4)", bfs_single((0, 0), (2, 4)), 6)
check("fewest collision-free joint steps, A (2,0), B (2,4)", bfs_joint((2, 0), (2, 4)), 7)
check("fewest collision-free joint steps, A (0,0), B (4,4)", bfs_joint((0, 0), (4, 4)), 9)

lines.append(f"\n{failures} failure(s)")
print(lines[-1])
os.makedirs(RESULTS, exist_ok=True)
with open(os.path.join(RESULTS, "test_results.txt"), "w") as f:
    f.write("\n".join(lines).lstrip() + "\n")
raise SystemExit(1 if failures else 0)
