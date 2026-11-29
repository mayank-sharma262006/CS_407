"""Two-robot warehouse with one joint controller (Part III, Task 7).

State: the ordered pair (pA, pB). Joint action j = 5 * aA + aB, 25 in all.

Movement is simultaneous: both proposed moves are computed from the same old
state. An obstacle or boundary move becomes a stay. A robot already at its
goal stays there, whatever it is told to do, and keeps occupying that cell.

Collisions (checked on the proposed positions):
  * same cell: pA' == pB'  (includes moving into a waiting robot's cell)
  * swap:      pA' == pB and pB' == pA
Following a robot into the cell it is leaving is allowed when the final cells
differ and there is no swap. On collision the old positions are kept and the
episode terminates.

Team reward:
  -10                      if a collision is attempted (overrides the rest)
  -0.1 - b + 5k + 5I       otherwise
b = invalid moves by robots not already at their goals, k = robots newly at
their goals this step, I = 1 if both robots are now at their goals.

Terminates on collision or when both robots are at their goals; truncated
after 40 joint steps otherwise.
"""

import numpy as np

from warehouse_env import (ACTION_NAMES, MAX_STEPS, N_ACTIONS, N_STATES,
                           is_free, propose_move, state_index)

START_A, GOAL_A = (2, 0), (2, 4)
START_B, GOAL_B = (2, 4), (2, 0)
N_JOINT_ACTIONS = N_ACTIONS ** 2   # 25

R_COLLISION = -10.0
R_STEP = -0.1
R_INVALID = -1.0
R_ARRIVAL = 5.0
R_BOTH = 5.0


def encode_joint_action(a_a, a_b):
    return N_ACTIONS * a_a + a_b


def decode_joint_action(j):
    return divmod(j, N_ACTIONS)


def encode_state(state):
    """Concatenate the two length-25 one-hot vectors -> 50 inputs."""
    pa, pb = state
    x = np.zeros(2 * N_STATES, dtype=np.float32)
    x[state_index(pa)] = 1.0
    x[N_STATES + state_index(pb)] = 1.0
    return x


class TwoRobotEnv:
    def __init__(self, start_a=START_A, start_b=START_B,
                 goal_a=GOAL_A, goal_b=GOAL_B, max_steps=MAX_STEPS):
        self.starts = (start_a, start_b)
        self.goals = (goal_a, goal_b)
        self.max_steps = max_steps
        self.pos = None
        self.steps = 0

    def reset(self, start_a=None, start_b=None):
        pa = self.starts[0] if start_a is None else start_a
        pb = self.starts[1] if start_b is None else start_b
        if not (is_free(pa) and is_free(pb)) or pa == pb:
            raise ValueError(f"bad start positions {pa}, {pb}")
        self.pos = (pa, pb)
        self.steps = 0
        return self.pos

    def set_positions(self, pa, pb):
        """Test mode: place both robots without training."""
        return self.reset(pa, pb)

    def at_goal(self, i, pos=None):
        pos = self.pos if pos is None else pos
        return pos[i] == self.goals[i]

    def step(self, joint_action):
        if self.pos is None:
            raise RuntimeError("call reset() before step()")
        actions = decode_joint_action(joint_action)
        old = self.pos
        was_home = [self.at_goal(0), self.at_goal(1)]

        proposed, invalid = [], 0
        for i in range(2):
            if was_home[i]:
                proposed.append(old[i])          # parked at its goal
                continue
            p, bad = propose_move(old[i], actions[i])
            proposed.append(p)
            invalid += bad                        # b counts only robots not home

        same_cell = proposed[0] == proposed[1]
        swap = proposed[0] == old[1] and proposed[1] == old[0]
        collision = same_cell or swap
        self.steps += 1

        if collision:
            reward = R_COLLISION
            terminated = True
            success = False
            new_pos = old                        # keep old positions
            newly = 0
        else:
            new_pos = (proposed[0], proposed[1])
            now_home = [new_pos[i] == self.goals[i] for i in range(2)]
            newly = sum(now_home[i] and not was_home[i] for i in range(2))
            both = all(now_home)
            reward = R_STEP + R_INVALID * invalid + R_ARRIVAL * newly + R_BOTH * both
            terminated = both
            success = both

        self.pos = new_pos
        truncated = (not terminated) and self.steps >= self.max_steps
        info = {"collision": collision, "same_cell": same_cell, "swap": swap,
                "invalid": invalid, "newly_arrived": newly, "success": success,
                "actions": tuple(ACTION_NAMES[a] for a in actions),
                "steps": self.steps}
        return self.pos, reward, terminated, truncated, info
