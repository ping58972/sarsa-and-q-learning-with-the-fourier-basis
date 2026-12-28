"""Render training curves and the distribution of frozen policy scores."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


def trailing_mean(returns, window):
    totals = np.pad(returns.cumsum(axis=1), ((0, 0), (1, 0)))
    ends = np.arange(1, totals.shape[1])
    starts = np.maximum(ends - window, 0)
    return (totals[:, ends] - totals[:, starts]) / (ends - starts)


def save_figure(summary, curves, path):
    names = {"sarsa": "Sarsa", "q-learning": "Q-learning"}
    colors = {"sarsa": "#17638b", "q-learning": "#a64b13"}
    markers = {"sarsa": "o", "q-learning": "s"}
    fig, (learning, evaluation) = plt.subplots(
        1, 2, figsize=(10.6, 4.1), gridspec_kw={"width_ratios": [1.35, 1]},
        layout="constrained",
    )
    fig.suptitle("Fourier features for Mountain Car", x=0.08, ha="left", fontsize=16, weight="bold")

    for row, (method, (returns, policy_returns)) in enumerate(curves.items()):
        color = colors[method]
        trend = trailing_mean(returns, window=12)
        mean, spread = trend.mean(axis=0), trend.std(axis=0)
        episodes = np.arange(1, len(mean) + 1)
        learning.fill_between(episodes, mean - spread, mean + spread, color=color, alpha=0.13)
        learning.plot(
            episodes, mean, color=color, label=names[method],
            linestyle="-" if method == "sarsa" else "--", linewidth=1.9,
        )
        jitter = np.linspace(-0.13, 0.13, len(policy_returns)) if len(policy_returns) > 1 else [0]
        evaluation.scatter(
            policy_returns, row + np.asarray(jitter), marker=markers[method],
            color=color, s=25, alpha=0.52, edgecolors="none",
        )
        evaluation.scatter(
            policy_returns.mean(), row, marker="D", color=color, s=66,
            edgecolors="white", linewidths=1, zorder=4,
        )

    learning.set_title("Training return", loc="left", weight="bold")
    learning.set_xlabel("Training episode")
    learning.set_ylabel("12-episode trailing mean return")
    learning.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    learning.legend(frameon=False, loc="lower right")
    learning.grid(axis="y", color="#dde4e8")

    evaluation.axvline(
        summary["random"]["mean_return"], color="#5d6570", linewidth=1.2,
        linestyle=":", label="Random baseline",
    )
    evaluation.set_title("Frozen greedy policies", loc="left", weight="bold")
    evaluation.set_xlabel("Mean return over held-out starts")
    evaluation.set_yticks([0, 1], ["Sarsa", "Q-learning"])
    evaluation.set_ylim(1.65, -0.55)
    evaluation.legend(frameon=False, loc="lower right", fontsize=9)
    evaluation.grid(axis="x", color="#dde4e8")

    for axis in (learning, evaluation):
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)
