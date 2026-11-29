"""Plotting helpers shared by the Q-learning and DQN scripts."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from warehouse_env import COLS, OBSTACLES, ROWS


def moving_average(values, window):
    values = np.asarray(values, dtype=float)
    if len(values) < window:
        return np.arange(len(values)), values
    kernel = np.ones(window) / window
    return np.arange(window - 1, len(values)), np.convolve(values, kernel, "valid")


def plot_training_episodes(log, window, title, path, x_key=None, x_label="episode"):
    """Return and success per episode, with a `window`-episode moving average.

    x_key: optional log field to use as the x axis (e.g. 'env_step' for DQN).
    """
    returns = [e["return"] for e in log]
    success = [float(e["reached_goal"] if "reached_goal" in e else e["success"])
               for e in log]
    xs = np.array([e[x_key] for e in log]) if x_key else np.arange(len(log))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    ax1.plot(xs, returns, color="0.8", lw=0.6, label="per episode")
    idx, ma = moving_average(returns, window)
    ax1.plot(xs[idx], ma, color="C0", label=f"{window}-episode moving average")
    ax1.set_ylabel("training return")
    ax1.legend(loc="lower right")
    idx, ma = moving_average(success, window)
    ax2.plot(xs[idx], ma, color="C2")
    ax2.set_ylabel(f"success rate ({window}-ep. MA)")
    ax2.set_ylim(-0.05, 1.05)
    ax2.set_xlabel(x_label)
    if "epsilon" in log[0]:
        ax3 = ax2.twinx()
        ax3.plot(xs, [e["epsilon"] for e in log], color="C3", ls="--", lw=1)
        ax3.set_ylabel("epsilon", color="C3")
        ax3.set_ylim(-0.05, 1.05)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _grid(ax):
    for r in range(ROWS):
        for c in range(COLS):
            color = "0.35" if (r, c) in OBSTACLES else "white"
            ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1,
                                       facecolor=color, edgecolor="0.6"))
    ax.set_xlim(-0.5, COLS - 0.5)
    ax.set_ylim(ROWS - 0.5, -0.5)   # rows increase downwards
    ax.set_xticks(range(COLS))
    ax.set_yticks(range(ROWS))
    ax.set_xlabel("column")
    ax.set_ylabel("row")
    ax.set_aspect("equal")


def _time_ranges(times):
    """[1, 2, 4, 5, 6] -> '1-2,4-6' so one label per cell stays readable."""
    parts, start = [], times[0]
    for prev, cur in zip(times, times[1:] + [None]):
        if cur != prev + 1 if cur is not None else True:
            parts.append(str(start) if start == prev else f"{start}-{prev}")
            start = cur
    return ",".join(parts)


def _draw_path(ax, path, color, label, offset=0.0, mark_start="S", label_dy=4):
    rs = [p[0] + offset for p in path]
    cs = [p[1] + offset for p in path]
    ax.plot(cs, rs, "-o", color=color, label=label, ms=4)
    times_at = {}
    for t, p in enumerate(path):
        times_at.setdefault(p, []).append(t)
    for (r, c), times in times_at.items():
        ax.annotate("t=" + _time_ranges(times), (c + offset, r + offset),
                    textcoords="offset points", xytext=(4, label_dy),
                    fontsize=7, color=color)
    ax.text(path[0][1], path[0][0] + 0.3, mark_start, ha="center", color=color,
            fontweight="bold")


def plot_single_trajectory(path, title, out, goal=(2, 4)):
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    _grid(ax)
    ax.text(goal[1], goal[0] + 0.3, "G", ha="center", fontweight="bold")
    _draw_path(ax, path, "C0", "robot")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_two_robot_trajectory(path_a, path_b, title, out,
                              goal_a=(2, 4), goal_b=(2, 0)):
    """Both robots on one grid, slightly offset, with time labels so that the
    simultaneous moves can be read step by step."""
    fig, ax = plt.subplots(figsize=(5, 5))
    _grid(ax)
    _draw_path(ax, path_a, "C0", "robot A", offset=-0.12, mark_start="A0", label_dy=4)
    _draw_path(ax, path_b, "C1", "robot B", offset=0.12, mark_start="B0", label_dy=-10)
    ax.text(goal_a[1] - 0.3, goal_a[0] - 0.3, "GA", color="C0", fontsize=8)
    ax.text(goal_b[1] + 0.15, goal_b[0] - 0.3, "GB", color="C1", fontsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
