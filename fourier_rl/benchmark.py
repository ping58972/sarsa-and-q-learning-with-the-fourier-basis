"""Run a multi-seed benchmark on Gymnasium's MountainCar-v0."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import platform

import gymnasium as gym
import matplotlib
import numpy as np

from fourier_rl.core import FourierBasis, LinearAgent, evaluate_episode, train_episode


ENVIRONMENT = "MountainCar-v0"
METHODS = ("sarsa", "q-learning")


def run_trial(task):
    method, seed, evaluation_seeds, config = task
    env = gym.make(ENVIRONMENT, max_episode_steps=config["training_horizon"])
    evaluation_env = gym.make(ENVIRONMENT)
    try:
        basis = FourierBasis(env.observation_space.low, env.observation_space.high, config["order"])
        agent = LinearAgent(basis, env.action_space.n, config["alpha"])
        rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        episodes = []
        for episode in range(1, config["episodes"] + 1):
            episode_return, reached_goal = train_episode(
                env, agent, method, config["epsilon"], config["gamma"], rng,
                seed=seed if episode == 1 else None,
            )
            episodes.append(("train", method, seed, episode, "", episode_return, reached_goal))
        for episode, start_seed in enumerate(evaluation_seeds, 1):
            episode_return, reached_goal = evaluate_episode(evaluation_env, agent, start_seed)
            episodes.append(("greedy", method, seed, episode, start_seed, episode_return, reached_goal))
        return episodes
    finally:
        env.close()
        evaluation_env.close()


def random_baseline(evaluation_seeds):
    env = gym.make(ENVIRONMENT)
    try:
        rows = []
        for episode, seed in enumerate(evaluation_seeds, 1):
            episode_return, reached_goal = evaluate_episode(env, None, seed)
            rows.append(("random", "random", "", episode, seed, episode_return, reached_goal))
        return rows
    finally:
        env.close()


def summarize(random_rows, trials, config, training_seeds, evaluation_seeds):
    random_results = np.asarray([row[-2:] for row in random_rows])
    summary = {
        "environment": ENVIRONMENT,
        "versions": {
            "python": platform.python_version(),
            "gymnasium": gym.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "config": config,
        "training_seeds": training_seeds,
        "evaluation_seeds": evaluation_seeds,
        "random": {
            "episodes": len(random_rows),
            "mean_return": float(random_results[:, 0].mean()),
            "goal_rate": float(random_results[:, 1].mean()),
        },
        "agents": {},
    }
    curves = {}
    for method in METHODS:
        method_trials = [trial for trial in trials if trial[0][1] == method]
        training = np.array([[row[-2] for row in trial if row[0] == "train"] for trial in method_trials])
        evaluations = np.array([[row[-2:] for row in trial if row[0] == "greedy"] for trial in method_trials])
        policy_returns = evaluations[:, :, 0].mean(axis=1)
        summary["agents"][method] = {
            "evaluation_episodes": int(evaluations.shape[0] * evaluations.shape[1]),
            "greedy_mean_return": float(policy_returns.mean()),
            "greedy_sd_across_policy_means": float(policy_returns.std()),
            "goal_rate": float(evaluations[:, :, 1].mean()),
            "mean_training_return_first_20": float(training[:, :20].mean()),
            "mean_training_return_last_20": float(training[:, -20:].mean()),
        }
        curves[method] = (training, policy_returns)
    return summary, curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=240, help="training episodes per seed")
    parser.add_argument("--trials", type=int, default=16, help="independent training seeds per method")
    parser.add_argument("--eval-episodes", type=int, default=32, help="held-out starts per trained policy")
    parser.add_argument("--training-horizon", type=int, default=400)
    parser.add_argument("--order", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()

    if min(args.episodes, args.trials, args.eval_episodes, args.training_horizon, args.workers) < 1:
        parser.error("episode, trial, horizon and worker counts must be positive")
    if args.order < 0 or args.seed < 0:
        parser.error("order and seed must be nonnegative")
    if not np.isfinite(args.alpha) or args.alpha <= 0:
        parser.error("alpha must be finite and positive")
    if not 0 <= args.epsilon <= 1 or not 0 <= args.gamma <= 1:
        parser.error("epsilon and gamma must be between 0 and 1")

    config = vars(args).copy()
    config.pop("output")
    config.pop("workers")
    train_sequence, eval_sequence = np.random.SeedSequence(args.seed).spawn(2)
    training_seeds = train_sequence.generate_state(args.trials).tolist()
    evaluation_seeds = eval_sequence.generate_state(args.eval_episodes).tolist()
    tasks = [(method, seed, evaluation_seeds, config) for method in METHODS for seed in training_seeds]
    if args.workers == 1:
        trials = [run_trial(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            trials = list(pool.map(run_trial, tasks))

    random_rows = random_baseline(evaluation_seeds)
    summary, curves = summarize(random_rows, trials, config, training_seeds, evaluation_seeds)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "episodes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("phase", "policy", "training_seed", "episode", "evaluation_seed", "return", "reached_goal"))
        writer.writerows(random_rows)
        for trial in trials:
            writer.writerows(trial)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    from fourier_rl.plotting import save_figure

    save_figure(summary, curves, args.output / "learning_curves.png")
    print(json.dumps(summary["random"], indent=2))
    print(json.dumps(summary["agents"], indent=2))
    print(f"Saved episode data, metrics and a figure to {args.output}")


if __name__ == "__main__":
    main()
