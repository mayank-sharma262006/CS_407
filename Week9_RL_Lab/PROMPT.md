# RL lab: how the LLM was used

**LLM:** Claude (Anthropic), used through Claude Code.

**What it was given:** the lab handout (`RL_Lab.pdf`) and a request to
complete the lab. The MDP and the agent design (REPORT.md, Tasks 1–2 and the
Task 7 design questions) were written first. The prompts below then hand that
design over. They are the handout's example prompts, extended with the design
decisions. The model wrote the code to these specifications and ran it. All
numbers in REPORT.md come from those runs.

Each specification also works as a standalone prompt.

## Prompt 1: environment and tabular Q-learning (Task 3)

Implement tabular Q-learning in Python using NumPy for this warehouse.

- 5 x 5 grid, positions `(r, c)` with rows increasing downwards. Obstacles
  `{(0,2), (1,2), (3,2), (4,2)}`. Start `(2,0)`, goal `(2,4)`.
- Action codes `0 up, 1 down, 2 left, 3 right, 4 wait`. A move into an
  obstacle or off the grid leaves the robot in place. Waiting is valid.
- Mutually exclusive rewards: `+10` on reaching the goal, else `-1` for an
  invalid move, else `-0.1` (including wait). `gamma = 0.95`.
- `step(action)` returns `next_pos, reward, terminated, truncated, info`.
  `terminated` is True only on reaching the goal. `truncated` is True only
  when 40 steps pass without reaching the goal. They are never both True.
  `info["invalid"]` flags an invalid move.
- Keep `propose_move(pos, action) -> (new_pos, invalid)` as a separate
  function so that a two-robot environment can reuse it.
- Q-table: shape `25 x 5`, row `5r + c`, zero-initialised.
- Epsilon-greedy for training: with probability epsilon a uniform action from
  all five, otherwise a highest-valued action with ties broken at random.
  Epsilon falls linearly from 1 at episode 0 to 0.05 at episode 1200 and stays
  there.
- One update: `y = r` if terminated, else `r + gamma * max_a' Q(s', a')`.
  Truncation bootstraps. Update only `Q[s, a]` with `alpha = 0.2`. Use the
  next state returned by `step`, before any reset.
- Train 1,500 episodes with seed 7. Log per episode: epsilon, return, goal
  reached, truncated, steps, invalid moves.
- Greedy evaluation must be a separate function with no update code, epsilon
  0 and a fixed tie-break (lowest action code). Return the positions, actions,
  return, invalid count and outcome.
- Provide a test mode that places the robot at a given position, takes one
  action and returns the outcome without training.
- Also: a uniformly random policy for 100 episodes with the same cutoff, and
  an option to train with epsilon 0 throughout.
- No path search and no RL library. Plot training return and success with a
  50-episode moving average, and plot the greedy trajectory on the grid.

## Prompt 2: tests (Task 4, and later Tasks 6 and 7)

Write `run_tests.py` with the expected values below. They were calculated by
hand, so do not derive them from the program.

- The five environment cases in the handout's Task 4 table, each from an
  explicitly set position, plus three extra wall and ordinary moves.
- A 40-step all-wait rollout must report truncation and stop. Reaching the
  goal on exactly step 40 is termination, not truncation.
- Synthetic update with `Q(s,a) = 0.4, r = 1, max Q(s',.) = 2, alpha = 0.2,
  gamma = 0.95`: target 2.9, new value 0.9. Terminal with `r = 5`: target 5,
  new value 1.32. Truncated: 2.9 and 0.9. Check that only `Q[s, a]` changed.
- Epsilon-greedy: with epsilon 0 it uses only tied best actions, and all of
  them. With epsilon 1, all five actions appear about uniformly. The greedy
  tie-break picks the lowest code.

## Prompt 3: DQN (Task 6)

Extend the program to DQN in PyTorch. Keep the environment, rewards, start,
goal, discount and the termination/truncation split unchanged.

- Input: one-hot of length 25 at `5r + c`. Network
  `25 -> 64 ReLU -> 64 ReLU -> 5` linear outputs, with no softmax.
- Replay buffer: capacity 20,000, circular, storing
  `(s, a, r, s', terminated)`. Do not store truncation as terminal. Sample
  uniform random batches of 64.
- Target network initialised as a copy of the online network.
- Learning begins once 500 transitions are stored. Do one Adam update
  (lr 0.001) every 4 environment steps, and copy online to target every 250
  updates.
- Loss: mean squared error between `Q_online(s, a_recorded)` (selected with
  `gather`) and `y = r + gamma * (1 - terminated) * max_a' Q_target(s', a')`,
  computed under `torch.no_grad()`.
- 12,000 environment steps, seed 7. Epsilon falls linearly from 1 to 0.05
  over the first 80% of steps.
- Write the training loop against a generic `env.reset()` / `env.step()`
  interface with an `encode(state)` function, so the two-robot task can reuse
  it with only the input and output sizes changed. Count optimizer updates
  and target syncs.

Loss tests: build a batch whose target values are known (set the last layers'
weights to zero so the outputs equal the biases). Check:

- the targets for the non-terminal, terminal and truncated rows are 2.9, 5
  and 2.9;
- the loss uses the recorded actions;
- no gradient reaches the target network;
- the output-bias gradient is nonzero only for the recorded actions;
- the update and sync counts match a hand count.

## Prompt 4: two robots (Task 7)

Add a two-robot environment and reuse the DQN code unchanged.

- Robot A goes `(2,0) -> (2,4)` and robot B goes `(2,4) -> (2,0)`. The state
  is `(pA, pB)`. The input is two concatenated one-hots (50). Joint action
  `j = 5*aA + aB`, decoded with `divmod(j, 5)`: 25 outputs.
- Simultaneous moves computed from the same old state. An invalid move
  becomes a stay. A robot already at its goal stays, whatever its action.
- Collisions: same-cell (`pA' == pB'`) or swap (`pA' == pB and pB' == pA`).
  On collision keep the old positions, give reward -10 (overriding
  everything else) and terminate.
- Otherwise the reward is `-0.1 - b + 5k + 5I`, where `b` = invalid moves by
  robots not already home, `k` = robots newly home, and `I` = 1 if both are
  home. Terminate when both are home, and truncate after 40 joint steps.
- No planner and no action filter. Evaluate the actions the policy chooses.
- 60,000 steps, seed 7, with the Task 6 settings. Accept `--seed` and
  `--steps` so failed runs can be repeated with another seed or budget, and
  keep every run's output.
- Print the positions after every greedy joint step. Plot both trajectories
  with time labels.

Tests: the handout's four prediction cases, plus moving into a waiting robot,
a parked robot that cannot move or earn a second arrival reward, the invalid
penalty counts, both arrival rewards, and truncation.

## Corrections requested during the work

1. **Loss test tolerance.** The first test run failed one check: float32
   `11.660001` against `11.66`. The loss was right and the test too strict.
   Changed to compare within 1e-5.
2. **Reference minimum for the extra start.** The expected minimum joint
   steps for A (0,0), B (4,4) was first written as 7. On working out when the
   second robot can enter the corridor, it was corrected to 9 before the test
   was run. The BFS agrees.
3. **Trajectory plots.** Time labels overlapped where a robot waited, and the
   title was cut off. Times are now grouped per cell (`t=4-9`) and the titles
   are short.
4. **Replay buffer exposed.** `train_dqn` now returns its replay buffer, so
   the tests can check which stored transitions are marked terminal.
5. **Two-robot budget.** The seed 7, 60k run failed. As the handout asks, I
   added runs with seed 11 and with 120k steps instead of changing the
   learner. All runs are kept and reported.
