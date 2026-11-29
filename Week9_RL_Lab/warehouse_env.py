"""Single-robot warehouse environment (handout Section 4).

5 x 5 grid, positions (r, c), rows increase downwards. Two rooms joined by a
doorway at (2, 2). Movement is deterministic.

    step(action) -> next_pos, reward, terminated, truncated, info

`terminated` is True only when the robot reaches the goal (true end of the
task). `truncated` is True only when the 40-step collection cutoff is hit
without reaching the goal. The two are never both True.
"""

ROWS = 5
COLS = 5
OBSTACLES = frozenset({(0, 2), (1, 2), (3, 2), (4, 2)})
START = (2, 0)
GOAL = (2, 4)

# Action codes 0..4 in the handout's order.
UP, DOWN, LEFT, RIGHT, WAIT = 0, 1, 2, 3, 4
ACTION_NAMES = ("up", "down", "left", "right", "wait")
DELTAS = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1), WAIT: (0, 0)}

N_STATES = ROWS * COLS   # 25; obstacle rows of the Q-table stay unused
N_ACTIONS = 5
GAMMA = 0.95
MAX_STEPS = 40

R_GOAL = 10.0
R_INVALID = -1.0
R_STEP = -0.1


def state_index(pos):
    """Cell (r, c) -> 5r + c. Used as the Q-table row and the one-hot index."""
    r, c = pos
    return COLS * r + c


def index_to_pos(index):
    return divmod(index, COLS)


def is_free(pos):
    r, c = pos
    return 0 <= r < ROWS and 0 <= c < COLS and pos not in OBSTACLES


def propose_move(pos, action):
    """Where `action` would take a robot at `pos`, ignoring other robots.

    Returns (new_pos, invalid). A move into an obstacle or off the grid
    leaves the robot in place and is invalid. WAIT is always valid.
    """
    if action not in DELTAS:
        raise ValueError(f"unknown action {action!r}")
    dr, dc = DELTAS[action]
    target = (pos[0] + dr, pos[1] + dc)
    if is_free(target):
        return target, False
    return pos, True


class WarehouseEnv:
    def __init__(self, start=START, goal=GOAL, max_steps=MAX_STEPS):
        self.start = start
        self.goal = goal
        self.max_steps = max_steps
        self.pos = None
        self.steps = 0

    def reset(self, start=None):
        self.pos = self.start if start is None else start
        if not is_free(self.pos):
            raise ValueError(f"start {self.pos} is not a free cell")
        self.steps = 0
        return self.pos

    def set_position(self, pos):
        """Test mode: put the robot anywhere without training (Task 4)."""
        return self.reset(start=pos)

    def step(self, action):
        if self.pos is None:
            raise RuntimeError("call reset() before step()")
        new_pos, invalid = propose_move(self.pos, action)
        self.pos = new_pos
        self.steps += 1

        # Mutually exclusive rewards: goal, then invalid, then ordinary step.
        terminated = new_pos == self.goal
        if terminated:
            reward = R_GOAL
        elif invalid:
            reward = R_INVALID
        else:
            reward = R_STEP

        truncated = (not terminated) and self.steps >= self.max_steps
        info = {"invalid": invalid, "steps": self.steps}
        return new_pos, reward, terminated, truncated, info
