# RL lab: Q-learning, DQN, and two robots in a warehouse

| File | Contents |
|---|---|
| `RL_Lab.pdf` | Lab handout |
| `warehouse_env.py` | Single-robot environment: map, actions, rewards, termination and truncation |
| `q_learning.py` | Part I: tabular Q-learning, greedy evaluation, random baseline, no-exploration run |
| `dqn.py` | Part II: Q-network, replay buffer, TD loss, generic DQN training loop |
| `two_robot_env.py` | Part III: joint state and action, simultaneous moves, collisions, team reward |
| `dqn_two_robots.py` | Part III: the DQN code from `dqn.py` applied to the two-robot task |
| `evaluate.py` | Task 8: greedy evaluation of every saved controller from two starts |
| `run_tests.py` | Tasks 4, 6, 7: environment, TD-update, DQN-loss and collision tests |
| `plots.py` | Training curves and trajectory plots |
| `PROMPT.md` | How the LLM was used and the specifications it worked to |
| `results/` | All saved output: text results, CSV log, plots, Q-table, network weights |

### Reproducing

Python 3.13.9, NumPy 2.5.3, PyTorch 2.14.0 (CPU), Matplotlib 3.11.2. From
this folder, with the repository's virtual environment active:

```
python run_tests.py                              # 0 failures
python q_learning.py                             # Part I
python dqn.py                                    # Part II
python dqn_two_robots.py --seed 7  --steps 60000  # Part III, handout setting
python dqn_two_robots.py --seed 11 --steps 60000
python dqn_two_robots.py --seed 7  --steps 120000
python dqn_two_robots.py --seed 11 --steps 120000
python evaluate.py                               # Task 8
```

All runs are seeded (`numpy.random.default_rng(seed)`, `torch.manual_seed(seed)`,
one CPU thread). Re-running the scripts produced byte-identical text results.

---

## Part I: Q-learning

### Task 1: the MDP

| Component | Specification |
|---|---|
| State | Robot position `(r, c)`, one of the 21 free cells of the 5 x 5 grid |
| Actions | `0 up, 1 down, 2 left, 3 right, 4 wait` |
| Transition rule | Deterministic. Move one cell in the action's direction. A move into an obstacle `{(0,2),(1,2),(3,2),(4,2)}` or off the grid leaves the robot where it is. `wait` stays. |
| Reward | Mutually exclusive: `+10` on reaching the goal; otherwise `-1` for an obstacle or boundary move; otherwise `-0.1` (any other valid action, including `wait`). `gamma = 0.95`. |
| Initial state | `S = (2, 0)` |
| Terminal outcome | Reaching `G = (2, 4)`. Separately, rollouts are *truncated* after 40 steps; this cutoff is not part of the task. |

**(a) What information is needed for the state?** Only what the next
transition and reward depend on: the robot's current cell. The step count is
not part of the state because the 40-step cutoff is a data-collection rule,
not a task deadline.

**(b) Why is position enough?** The map, the goal and the reward rules never
change during an experiment. Given the position and the action, the next
position and the reward are fully determined. How the robot got there makes no
difference (the Markov property).

**(c) Deterministic?** Yes. Each state–action pair has exactly one next
state.

**(d) Shortest route.** `(2,0) → (2,1) → (2,2) → (2,3) → (2,4)`: four moves
right, through the doorway. Column 2 is blocked except at row 2, so every
route passes through `(2,2)`, and four is the Manhattan distance. A
breadth-first search in `run_tests.py`, written with its own copy of the map,
confirms 4.

**(e) Is search the same as learning action values?** No. Search uses a model
of the transitions (the map) to plan a path before acting. Q-learning has no
model: it only sees `(s, a, r, s')` samples from acting. It learns a value for
every state–action pair, including ones off the best route, and the route
falls out as "take the highest-valued action". Search returns one path.
Q-learning returns a policy for every state it has visited enough.

### Task 2: design

1. **Grid and position.** Constants for the size, the obstacle set, the start
   and the goal. Position is a tuple `(r, c)`. `propose_move` applies one
   action and reports whether it was invalid. The two-robot environment reuses
   it.
2. **`reset` and `step`.** `reset(start=None)` places the robot and zeroes the
   step counter. `set_position(pos)` is the test mode.
   `step(a) -> next_pos, reward, terminated, truncated, info`, where
   `info["invalid"]` flags an obstacle or boundary move.
3. **Q-table.** NumPy array of shape `25 x 5`, row index `5r + c`, all zeros
   at the start. Rows for obstacle cells are never visited.
4. **Epsilon-greedy.** With probability ε, pick uniformly from all five
   actions. Otherwise pick uniformly among the actions tied for the highest
   Q-value. ε falls linearly from 1 at episode 0 to 0.05 at episode 1200, then
   stays at 0.05.
5. **Terminal flag in the target.** `y = r` if `terminated`, else
   `y = r + γ max_a' Q(s', a')`. The `truncated` flag never enters the target.
   The update always uses the `s'` returned by `step`, before any reset.
6. **Stopping.** An episode stops on `terminated` (goal) or `truncated`
   (40 steps).
7. **Training against evaluation.** Training uses ε-greedy actions with random
   tie-breaks and updates after every step. Evaluation calls `rollout()`,
   which has no update code at all. It uses ε = 0 and a fixed tie-break,
   `argmax`, which picks the lowest action code.

Recorded per training episode (`results/q_learning_log.csv`): ε, return, goal
reached, truncated, steps, invalid moves. Recorded at evaluation: positions,
actions, return, invalid moves, outcome.

### Task 3: implementation

The prompt given to the LLM is in `PROMPT.md`. It is the handout's example
prompt, extended with the design above. The code is `warehouse_env.py` and
`q_learning.py`.

### Task 4: tests (`results/test_results.txt`, 0 failures)

**Environment, each from an explicitly set position:**

| Position | Action | Expected | Program |
|---|---|---|---|
| (0, 0) | up | stay (0, 0), −1, no termination | same |
| (1, 1) | right | stay (1, 1), −1, no termination | same |
| (2, 1) | right | move to (2, 2), −0.1 | same |
| (2, 1) | wait | stay (2, 1), −0.1 | same |
| (2, 3) | right | reach (2, 4), +10, terminate | same |

Three more cases also pass: `(2,3) down`, `(2,2) up` (the wall above the
doorway) and `(4,4) down`. The cutoff tests:

- Waiting 40 times from (0, 0) gives `(terminated, truncated) = (False, False)`
  for steps 1–39 and `(False, True)` at step 40.
- Reaching the goal on exactly step 40 gives `(True, False)`.
- Neither test relies on a random policy happening to find the goal.

**Synthetic Q-learning update**, with α = 0.2, γ = 0.95, Q(s, a) = 0.4 and
max Q(s′, ·) = 2:

| Case | Hand target | Hand new Q(s, a) | Program |
|---|---|---|---|
| Non-terminal, r = 1 | 1 + 0.95·2 = **2.9** | 0.4 + 0.2·(2.9 − 0.4) = **0.9** | 2.9, 0.9 |
| Terminal, r = 5 | **5** | 0.4 + 0.2·(5 − 0.4) = **1.32** | 5.0, 1.32 |
| Truncated, r = 1 | 1 + 0.95·2 = **2.9** | **0.9** | 2.9, 0.9 |

Only the **terminal** case ignores the next-state value. Truncation means the
data collection stopped, not that the task ended, so the future still has
value and the target bootstraps. Each test also checks that the update changed
only the entry `Q[s, a]`.

**Action selection:**

- With ε = 0 and three tied best actions, all three are chosen, each roughly a
  third of the time.
- With ε = 1, all five actions appear roughly uniformly.
- Greedy evaluation returns the lowest tied code.
- ε is 1.0, 0.525, 0.05 and 0.05 at episodes 0, 600, 1200 and 1499.

**Where the concepts live:**

| Concept | Location |
|---|---|
| State and action representation | `warehouse_env.py`: `state_index`, action constants, `DELTAS`, `propose_move` |
| Reward and termination | `WarehouseEnv.step` |
| Epsilon-greedy action choice | `q_learning.epsilon_greedy`; schedule in `linear_epsilon` |
| TD target and Q-table update | `q_learning.td_target`, `q_learning.q_update` |
| Training and greedy evaluation | `q_learning.train`; `q_learning.rollout` / `greedy_rollout` |

### Task 5: training, evaluation, exploration (`results/q_learning_results.txt`)

Settings: α = 0.2, γ = 0.95, seed 7, 1,500 episodes (18,687 environment
steps), ε from 1 to 0.05 over episodes 0–1200, zero-initialised table.

![Q-learning training](results/q_learning_training.png)

Moving-average window: **50 episodes**. The goal was first reached in episode
29. The 50-episode success rate first reaches 0.9 at episode 367 and stays at
1.0 from episode 642 on. In the last 100 episodes, success is 1.00 and the mean
return is 9.65.

**Greedy evaluation** (ε = 0, no updates): `(2,0) → (2,1) → (2,2) → (2,3) →
(2,4)`, four `right` moves, success, 0 invalid moves, return 9.70. This is
exactly the shortest route from Task 1.

![Q-table trajectory](results/q_learning_trajectory.png)

| Measure | Random policy (100 episodes, seed 7) | Greedy Q-policy |
|---|---|---|
| Goal reached | 18 / 100 (0.18) | yes |
| Steps to goal, if successful | mean 26.9 over the 18 successes | 4 |
| Timeouts | 82 / 100 (0.82) | no |
| Invalid moves | mean 9.86 per episode | 0 |

**(a) Why is the training curve still noisy after a good route is learned?**
Training returns come from the ε-greedy policy, not the greedy one. Until
episode 1200, ε is well above zero, so random actions keep adding detours and
wall bumps. A single bump costs 1, and wandering for 40 steps costs about 4
plus the lost +10. Even at ε = 0.05 the occasional random action shows up as a
dip. The Q-values themselves also keep changing.

**(b) Does high training return imply a good greedy policy?** Not
necessarily. Training return measures the ε-greedy behaviour, averaged over
episodes while the table was still changing. A greedy policy can be worse:
ties broken by lowest code can, for example, pick `up` into a wall in a
rarely-visited state and loop until timeout. It can also be better than the
noisy training return suggests. The greedy policy has to be checked by
running it, which is why evaluation is a separate step.

**(c) α against ε.** α is the step size of the update: how far `Q(s, a)` moves
toward the new target. It controls *learning*. ε is the probability of
ignoring the Q-values and acting at random. It controls which data is
*collected* (exploration). α changes the estimates without changing which
actions are tried. ε changes which actions are tried without changing how
estimates are updated.

**Optional: no exploration (ε = 0 throughout), other settings unchanged:**

| Seed | ε schedule | First goal | Last-100 success | Greedy route |
|---|---|---|---|---|
| 7 | ε = 0 | episode 2 | 1.00 | 4 steps, 0 invalid |
| 7 | 1 → 0.05 | episode 29 | 1.00 | 4 steps, 0 invalid |
| 11 | ε = 0 | episode 2 | 1.00 | 4 steps, 0 invalid |
| 11 | 1 → 0.05 | episode 7 | 1.00 | 4 steps, 0 invalid |

Without exploration the agent did not fail. It reached the goal sooner. The
reason is the zero initial table together with rewards that are negative
everywhere except the goal. Every action the agent tries gets a negative value
(−0.02 after one −0.1 step, −0.2 after a wall bump). Every untried action
still has value 0. So the greedy choice, with random tie-breaks, always prefers
an action it has not tried in that state. That is systematic exploration
("optimism" in the initial values) with no ε at all. This result depends on
the initial values: if the table started at, say, +10, or if step rewards were
positive, greedy-only learning could lock onto the first route it found.
(`results/q_learning_no_exploration.png`)

---

## Part II: DQN

### Task 6

**What changes and what stays the same.** The environment, rewards, start,
goal, γ, ε-greedy *behaviour*, the 40-step truncation and the
termination/truncation split all stay the same. What changes is the agent:

- the Q-table becomes a network (25 one-hot inputs → 64 ReLU → 64 ReLU → 5
  linear outputs, no softmax);
- learning moves from per-step updates to minibatch updates from a replay
  buffer;
- targets come from a separate target network.

Settings (`dqn.CONFIG`): replay capacity 20,000; batch 64; 500 transitions
collected before learning; one Adam update (lr 0.001) every 4 environment
steps; target copied from online every 250 updates; 12,000 environment steps;
seed 7; ε from 1 to 0.05 over the first 9,600 steps (80%), recomputed every
step.

**Loss test on a hand-calculable batch.** Both networks' last layers have
zero weights, so their outputs equal their biases: online
`[0.4, 0.1, −0.3, 0.7, 0.0]`, target `[2, 0, 1, −1, 0.5]`, so the maximum next
value is 2.

| Row | Recorded action | r | d | Hand target | Hand Q(s, a) | Program |
|---|---|---|---|---|---|---|
| Non-terminal | 0 | 1 | 0 | 1 + 0.95·2 = 2.9 | 0.4 | 2.9, 0.4 |
| Terminal | 3 | 5 | 1 | 5 | 0.7 | 5.0, 0.7 |
| Truncated | 2 | 1 | 0 | 2.9 | −0.3 | 2.9, −0.3 |

- **Loss.** By hand, ((0.4−2.9)² + (0.7−5)² + (−0.3−2.9)²)/3 = 34.98/3 =
  11.66. The program gives 11.6600008, which is float32.
- **Gradient flow.** The targets have `requires_grad = False`, and after
  `backward()` every target-network parameter has `grad is None`.
- **Recorded action.** The gradient on the online output bias is
  (2/3)(Q − y) for actions 0, 3 and 2: −1.667, −2.867, −2.133. It is exactly
  0 for actions 1 and 4. That shows the loss reads only the output of the
  action actually taken.

**Where the recorded action is selected:** `dqn_loss`, line
`q_sa = q_all.gather(1, a.unsqueeze(1))`. Of the 5 outputs per row, `gather`
keeps only the one at the stored action index.

**Bookkeeping checks:**

- With 1,000 steps and syncs every 50, the hand count is (1000−500)/4 + 1 =
  126 updates and 2 syncs. The program gives 126 and 2.
- In the buffer, `terminated` is 1 exactly for the transitions whose next
  state is the goal: 53, equal to the number of successful episodes.
- Truncated episodes occurred, and they were stored as non-terminal.

**Result** (`results/dqn_single_results.txt`): 1,266 episodes, 2,876 optimizer
updates (= (12000−500)/4 + 1), 11 target syncs. Mean loss fell from 0.50 over
the first 100 updates to 0.0064 over the last 100. In the last 50 training
episodes, success is 1.00 and the mean return is 9.64.

![DQN training](results/dqn_single_training.png)

**Greedy route:** `(2,0) → (2,1) → (2,2) → (2,3) → (2,4)`, success in 4 steps,
0 invalid moves. This is **the same route as the Q-table**. The network's Q-values
at the start are `[7.33, 6.97, 6.68, 8.30, 7.67]` for up/down/left/right/wait.
The true optimal value is
`−0.1 − 0.1·0.95 − 0.1·0.95² + 10·0.95³ = 8.2885`, and the learned
Q(start, right) = 8.298 is within 0.01 of it.

| DQN component | Location in `dqn.py` |
|---|---|
| Replay buffer | `class ReplayBuffer` (`push`, circular overwrite) |
| Batch sampling | `ReplayBuffer.sample`: uniform random indices with replacement |
| TD target | `dqn_targets`, inside `torch.no_grad()`, with `(1 − terminated)` |
| Optimizer step | `train_dqn`: `zero_grad`, `loss.backward`, `optimizer.step` |
| Target-network sync | `train_dqn`: `target.load_state_dict(online.state_dict())` every 250 updates; created by `copy.deepcopy(online)` |

The training budgets differ: 18,687 environment steps for the Q-table run,
12,000 for DQN. So these runs say nothing about which method is more
sample-efficient.

---

## Part III: two robots

### Task 7: design

**(a) Why A's position alone is not enough.** The reward and the episode's end
depend on B too. Whether A moving right is safe or a −10 collision depends on
where B is and what B does. Two situations with A in the same cell can need
opposite actions, so a policy of A's position alone cannot be optimal, and the
process would not be Markov in A's position.

**(b) Representation.** State `(pA, pB)`. Network input: two length-25
one-hot vectors concatenated (50 inputs), A's cell at `5r + c` and B's at
`25 + 5r + c`. "Has arrived" needs no separate flag: once a robot is at its
goal it cannot leave, so arrival is the same as `p == goal`.

**(c) Joint actions.** 5 × 5 = **25**, encoded `j = 5aA + aB`, decoded by
`divmod(j, 5)`.

**(d) One collision-free route** (7 joint steps). B steps aside into the top
of the right room and lets A through:

| t | A | B | Note |
|---|---|---|---|
| 0 | (2,0) | (2,4) | |
| 1 | (2,1) | (1,4) | B leaves A's goal cell |
| 2 | (2,2) | (1,3) | A in the doorway |
| 3 | (2,3) | (1,3) | B waits beside the corridor |
| 4 | (2,4) | (2,3) | A arrives; B follows into the cell A vacated |
| 5 | (2,4) | (2,2) | |
| 6 | (2,4) | (2,1) | |
| 7 | (2,4) | (2,0) | B arrives |

A breadth-first search over joint states using the environment's own step
function (`run_tests.py`, analysis only) confirms that **7** is the minimum
from the default starts. From A (0,0) and B (4,4) the minimum is **9**. The
learner never sees this search.

**(e) Where a robot must yield.** The corridor `(2,1)–(2,2)–(2,3)` is one cell
wide and the robots travel in opposite directions, so they cannot pass inside
it. One robot must wait in its own room off row 2: at `(1,x)` or `(3,x)` in
columns 0–1 on the left, or columns 3–4 on the right. It waits there until the
other has cleared the corridor cell next to it. Also, B starts on A's goal, so
B has to move off `(2,4)` before A can finish.

**Simultaneous movement.** Implemented in `TwoRobotEnv.step`, in this order:

1. Both proposals are computed from the old positions. Invalid moves become
   stays. A robot already at its goal stays.
2. Same-cell collision: `pA' == pB'`.
3. Swap collision: `pA' == pB and pB' == pA`.
4. On collision: reward −10, old positions kept, terminate.
5. Otherwise: reward `−0.1 − b + 5k + 5I`, where `b` counts only robots not
   already home.
6. Terminate when both robots are home, and truncate at 40 joint steps.

**Tests, with predictions written before running** (all pass):

| Old A, B | A | B | Prediction = program |
|---|---|---|---|
| (2,1), (2,3) | right | left | both propose (2,2): same-cell collision, −10, terminate, positions stay (2,1), (2,3) |
| (2,1), (2,2) | right | left | swap: collision, −10, terminate, positions stay |
| (2,1), (2,2) | right | right | A follows B: (2,2), (2,3), −0.1, continue |
| (2,1), (2,2) | up | wait | A steps aside: (1,1), (2,2), −0.1, continue |

More tests, all passing:

- `right` into a waiting B is a collision.
- A's invalid move (a stay) into a cell B is entering is a same-cell
  collision.
- One invalid move gives −1.1 and two give −2.1.
- A arriving alone gives +4.9. Both arriving together gives +14.9.
- B arriving while A is already home gives +9.9 and terminates.
- 40 joint waits truncate without terminating.
- 25 joint actions round-trip through encode and decode, and the 50-input
  encoding puts its ones at indices 10 and 39 for the default start.

**Robot already at its goal:**

- With A at (2,4), `left` and `right` (into the boundary) both leave A there.
  The reward is −0.1: no arrival bonus, and no invalid penalty, since a robot
  that is home is not counted in `b`.
- Five more parked steps give −0.1 each, never another +5.
- B moving into the parked A's cell is a collision.

### Task 7: results

Seed 7 with 60,000 steps (the handout setting) failed, so I kept it and also
ran seed 11, and both seeds with 120,000 steps. All four runs are reported.
Note that ε decays over 80% of *each* budget. The 120k runs are therefore not
the 60k runs continued: they explore for twice as long.

| Run | Training success by quarter of episodes | Greedy, default start | Greedy, A (0,0), B (4,4) |
|---|---|---|---|
| seed 7, 60k | 0.04 / 0.21 / 0.13 / 0.11 | **timeout**, 36 invalid | success, 20 steps, 1 invalid |
| seed 11, 60k | 0.08 / 0.27 / 0.12 / 0.04 | **timeout**, 0 invalid | **timeout**, 0 invalid |
| seed 7, 120k | 0.09 / 0.13 / 0.82 / 0.93 | **success, 9 steps**, 0 invalid | success, 11 steps, 0 invalid |
| seed 11, 120k | 0.04 / 0.19 / 0.14 / 0.19 | **success, 9 steps**, 0 invalid | success, 10 steps, 2 invalid |

Full step tables are in `results/dqn_two_robots_<seed>_<budget>.txt`. Plots
are in `results/dqn_two_robots_{training,default,extra_start}_<seed>_<budget>.png`.

**The failed runs.** Both fail the same way. A drives straight through and
parks at (2,4) after 4 steps (+4.9). B has stepped aside into the right room
and never learns to come back through the corridor:

- **Seed 7, 60k:** B pushes `up` into the top wall at (0,3) for 36 steps.
- **Seed 11, 60k:** B oscillates between (3,4) and (4,4) for 36 steps.

So the second half of the task, B leaving its yield position, had not been
learned. The seed 7 curve shows the success rate rising to about 0.6 in the
last few hundred episodes, so that run was cut off just as it began to
improve. The final greedy network still fails, because those episodes were
generated by slightly earlier networks plus ε = 0.05 noise.

![two-robot training, seed 7, 60k](results/dqn_two_robots_training_seed7_60k.png)

**Successful run, seed 7, 120k, default start** (`results/dqn_two_robots_seed7_120k.txt`):

```
 t  A action  B action  A pos    B pos    reward
 0  -         -         (2, 0)   (2, 4)
 1  right     left      (2, 1)   (2, 3)     -0.1
 2  wait      left      (2, 1)   (2, 2)     -0.1
 3  down      left      (3, 1)   (2, 1)     -0.1
 4  down      left      (4, 1)   (2, 0)      4.9   B arrived
 5  up        right     (3, 1)   (2, 0)     -0.1
 6  up        down      (2, 1)   (2, 0)     -0.1
 7  right     down      (2, 2)   (2, 0)     -0.1
 8  right     down      (2, 3)   (2, 0)     -0.1
 9  right     down      (2, 4)   (2, 0)      9.9   A arrived
```

![two-robot route, seed 7, 120k](results/dqn_two_robots_default_seed7_120k.png)

**(a) Who entered the passage first?** In both successful runs, **B** went
through the doorway (2,2) first, at t = 2.

**(b) Where did the other robot yield?**

- **Seed 7, 120k:** A moved to (2,1), waited one step facing B in the
  doorway, then stepped **down to (3,1)** just as B moved into (2,1). That is
  a legal "follow into the vacated cell", since neither robot is swapping. A
  then went one cell further to (4,1), came back up and went through.
- **Seed 11, 120k:** A yielded inside the left room. It went `wait`, `up` to
  (1,0), back to (2,0) and down to (3,0), clearing (2,0) just as B arrived
  there.

Both routes take 9 joint steps against the minimum of 7. The yields include 2
unnecessary moves: A going down to (4,1), and A's up-and-down shuffle.

**(c) Is avoiding collisions enough for success?** No. The seed 11, 60k
greedy run has **0 collisions and 0 invalid moves** and still fails: B shuffles
between two cells until the 40-step cutoff. Success means both robots reach
their goals. A policy that waits forever never collides and never delivers.

**(d) Three robots.** 5³ = **125** joint-action outputs, and 75 inputs with
three one-hots. The output layer grows as 5ⁿ in the number of robots, and the
joint state space as 21ⁿ.

---

## Task 8: evaluation and reflection

Greedy evaluation, learning disabled (`results/comparison.txt`):

| Measure | Q-table, one robot | DQN, one robot | DQN, two robots (handout: seed 7, 60k) | DQN, two robots (seed 7, 120k) |
|---|---|---|---|---|
| Budget and seed | 1,500 episodes (18,687 steps), seed 7 | 12,000 steps, seed 7 | 60,000 steps, seed 7 | 120,000 steps, seed 7 |
| Success / collision / timeout | success | success | timeout (no collision) | success |
| Steps, if successful | 4 (optimal 4) | 4 (optimal 4) | – | 9 (optimal 7) |
| Invalid moves | 0 | 0 | 36 | 0 |

The other two-robot runs are in the Task 7 table: seed 11, 60k timed out;
seed 11, 120k succeeded in 9 steps.

**Additional start, no retraining:**

| Controller | Start | Result |
|---|---|---|
| Q-table | (0, 0) | success, 6 steps (optimal 6), 0 invalid: down, down, right × 4 |
| DQN, one robot | (0, 0) | success, 6 steps, 0 invalid: down, right, down, right × 3 |
| DQN two robots, seed 7, 60k | A (0,0), B (4,4) | success, 20 steps (optimal 9), 1 invalid |
| DQN two robots, seed 11, 60k | A (0,0), B (4,4) | timeout, 0 invalid |
| DQN two robots, seed 7, 120k | A (0,0), B (4,4) | success, 11 steps, 0 invalid |
| DQN two robots, seed 11, 120k | A (0,0), B (4,4) | success, 10 steps, 2 invalid |

**One robot.** The single-robot policies work from (0,0) because ε-greedy
training visited most of the left room, so those states have learned values.
This is not guaranteed: a policy is only trained where its data went.

**Two robots.** The joint start (0,0)/(4,4) is far from the training start.
The results are mixed:

- **Seed 7, 120k:** reaches the goal in 11 steps from this start. From there
  it replays the same "B first, A steps down" pattern as from the default
  start.
- **Seed 7, 60k:** happens to succeed here, though slowly (20 steps), even
  though it fails from the default start.
- **Seed 11, 60k:** fails here as well.

Each entry is one deterministic rollout. Re-running it gives the same result,
so it is one test case per start, not a success rate.

The one-robot and two-robot returns use different reward definitions (+10
against +5/+5/+5, and a −10 collision penalty), so their raw returns are not
compared.

### Reflection on the LLM's contribution

The LLM is Claude, used through Claude Code. `PROMPT.md` has the
specifications it worked to.

**1. What was specified before code was requested.** The full MDP table,
reward ordering, action codes, the `5r + c` index, the
termination/truncation split, the ε schedules and every hyperparameter
(taken from the handout). Also the two-robot state and action encoding and
the collision and reward rules, plus the expected outcome of every Task 4 and
Task 7 test case. The tests were written from hand calculations, not from the
program's output.

**2. Did the LLM change any rules?** I found no changes to rewards, stopping
rules or algorithm details. Each was checked by a test against a hand value.
The handout left some details open, and these were decided as follows:

- ε for Q-learning is `1 − 0.95·min(ep/1200, 1)`.
- DQN ε is recomputed every environment step.
- Replay sampling is uniform *with* replacement.
- An invalid move requested by a robot that is already home is not counted in
  `b` (the handout's "robots not already at their goals").
- The ε decay length scales with the budget, so 120k runs explore longer.

**3. Errors the tests revealed.**

- **Test tolerance.** The first run of `run_tests.py` had one failure: the
  DQN loss check compared float32 `11.660001` with `11.66` after rounding to
  six places. The loss was right and the test was too strict, so it now uses
  a 1e-5 tolerance.
- **My own hand calculation.** My first estimate of the minimum joint steps
  from (0,0)/(4,4) was 7, copied from the default start. Working through when
  the second robot can enter the corridor gave 9, and the BFS agrees.
- **Plots.** The trajectory plots overlapped time labels when a robot waited
  in one cell, and the title was cut off. Times are now grouped per cell, for
  example `t=4-9`.

No defect was found in the environments or updates.

**4. Replay buffer and target network as requested?** Yes, and this is
checked in the code, not taken from the LLM's word:

- the buffer overwrites its oldest entries at capacity, as a test shows;
- the target net starts as a copy of the online net;
- the target gets no gradient;
- the sync count matches the hand count: 11 syncs for 2,876 updates, and 2
  for 126 in the small test.

**5. Functions that can be explained without the LLM.** All of them, but
especially:

- `WarehouseEnv.step` and `TwoRobotEnv.step`, the order of the
  proposal → collision → reward checks;
- `q_update` / `td_target`;
- `dqn_loss`, where `gather` selects the recorded action and `no_grad` builds
  the target;
- `ReplayBuffer`;
- the update and sync counters in `train_dqn`.

**6. Changes made, and the evidence they are correct.**

- **Loss-test tolerance:** the corrected test passes, and the hand value
  34.98/3 is unchanged.
- **Plot labels:** checked by viewing the regenerated figures and a unit
  check of the range formatter.
- **`train_dqn` returns its replay buffer:** this lets the tests verify that
  terminal flags are stored only for goal transitions.
- **Two-robot budget:** after the handout's 60k run failed, I ran a second
  seed and a 120k budget rather than editing anything in the learner. All
  four runs are reported, including both failures.

What the program was *asked* to do is in `PROMPT.md`. What it *implements* is
checked by `run_tests.py`. What the *experiments* show is the tables above.
Those tables come from saved runs, not from the LLM's description of them.

### Optional: connection to RLHF

1. **Feedback.** People would watch pairs of recorded two-robot trajectories
   and say which one they prefer, for example the one that keeps a cell of
   distance in the doorway, or the one that does not wait for no reason.
   They give comparisons, not numbers.
2. **Reward model.** A reward model `r_φ(s, a)` (or a trajectory score) is
   trained so that the preferred trajectory gets the higher total predicted
   reward. Typically this uses a Bradley–Terry model,
   `P(τ₁ ≻ τ₂) = σ(R_φ(τ₁) − R_φ(τ₂))`, fitted by maximum likelihood on the
   comparisons.
3. **Using it.** The RL agent (Q-learning, DQN or a policy-gradient method)
   is trained exactly as here, but each step's reward comes from `r_φ`
   instead of, or added to, the hand-written formula. In practice the agent
   is usually kept close to a reference policy, so that it does not exploit
   errors in the learned reward.

**Does editing the −10 collision penalty train a reward model?** No. Editing
the penalty changes a reward that a person *wrote down*: nothing is learned,
and the designer has to guess the right number. Learning from preferences
*fits* a reward function to data. Its parameters are estimated from many human
comparisons, it can capture things that are hard to write as a formula (such
as "close encounters"), and it is itself a model with errors that the agent
can exploit. In this lab every reward is hand-specified. No reward model is
trained.
