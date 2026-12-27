"""Command-line runner for the EmotiSwarm-ML reproduction."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from .core import ExperimentConfig, run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare rational and emotional multi-agent Q-learning.")
    parser.add_argument("--episodes", type=int, default=240)
    parser.add_argument("--agents", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("results.csv"))
    args = parser.parse_args()
    config = ExperimentConfig(episodes=args.episodes, agents=args.agents, max_steps=args.max_steps, seed=args.seed)
    result = run_experiment(config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("episode", "model", "successes", "mean_steps", "mean_reward"))
        writer.writeheader()
        for row in result.records:
            writer.writerow(row.__dict__)
    print(f"Saved per-episode metrics to {args.output}")
    print("Final-window summary (last 40 episodes):")
    for model, metrics in result.summary().items():
        print(f"  {model:9} success={metrics['final_window_success_rate']:.1%} "
              f"steps={metrics['final_window_mean_steps']:.1f} "
              f"reward={metrics['final_window_mean_reward']:.3f}")


if __name__ == "__main__":
    main()
