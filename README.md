# EmotiSwarm-ML

An educational, reproducible grid-world experiment comparing a rational Q-learning baseline with an emotion-conditioned multi-agent Q-learning policy.

> **Implementation note:** a matching original source tree was not located in the local folders searched. This repository is a new reconstruction from the project description in the portfolio data; it is not represented as the original implementation or as a reproduction of previously reported benchmark results.

## What it models

- Multiple agents learn in an 8×8 world with a shared Q-table.
- The rational baseline conditions its policy on position.
- The emotional policy also tracks coarse fear, excitement, trust, and frustration states. These states adjust exploration and probabilistic use of successful swarm action hints.
- Both policies report per-episode goal successes, mean steps, and mean reward.

This is a small simulation for comparing behavior. It does not validate a real-world psychological model or establish the 10–15% speedup described in the portfolio.

## Run

Requires Python 3.10 or newer. The simulation uses only the Python standard library.

```bash
python -m emotiswarm --episodes 240 --agents 8 --seed 7 --output results.csv
```

The command prints a final-window summary and writes per-episode metrics to CSV. Change `--episodes`, `--agents`, `--max-steps`, `--seed`, and `--output` to explore other runs.

## Project layout

- `emotiswarm/core.py` — environment, emotion state, Q-learning, and experiment metrics.
- `emotiswarm/cli.py` — command-line interface and CSV output.

## Interpretation

Results depend on the configuration, random seed, and this reconstructed model. Compare multiple seeds and report the exact settings before drawing conclusions. Historical results from the original project are not included because the original source and raw results were not located.
