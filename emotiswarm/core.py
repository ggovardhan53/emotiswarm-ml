"""Grid-world experiment comparing rational and emotion-conditioned Q-learning.

This is a reproducible reconstruction from a project summary, not the original
student implementation. The model is intentionally small and dependency-free.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import random
from typing import DefaultDict, Hashable

Position = tuple[int, int]
Action = int
State = Hashable

WIDTH = 8
HEIGHT = 8
START: Position = (0, 0)
GOAL: Position = (7, 7)
ACTIONS: tuple[tuple[int, int], ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))
HAZARDS = {(2, 2), (2, 5), (4, 3), (5, 6), (6, 2)}
RESOURCES = {(1, 4), (3, 6), (5, 1)}


@dataclass(frozen=True)
class ExperimentConfig:
    episodes: int = 240
    agents: int = 8
    max_steps: int = 120
    alpha: float = 0.22
    gamma: float = 0.92
    epsilon_start: float = 0.38
    epsilon_floor: float = 0.06
    seed: int = 7


@dataclass
class Emotion:
    fear: int = 0
    excitement: int = 0
    trust: int = 0
    frustration: int = 0
    stale_steps: int = 0

    def state_key(self) -> tuple[int, int, int, int]:
        return self.fear, self.excitement, self.trust, self.frustration

    def update(self, event: str) -> None:
        self.fear = max(0, self.fear - 1)
        self.excitement = max(0, self.excitement - 1)
        self.trust = max(0, self.trust - 1)
        if event == "hazard":
            self.fear = min(3, self.fear + 2)
            self.frustration = min(3, self.frustration + 1)
            self.stale_steps += 1
        elif event == "resource":
            self.excitement = min(3, self.excitement + 2)
            self.frustration = max(0, self.frustration - 1)
            self.trust = min(3, self.trust + 1)
            self.stale_steps = 0
        elif event == "goal":
            self.excitement = min(3, self.excitement + 2)
            self.trust = min(3, self.trust + 1)
            self.stale_steps = 0
        else:
            self.stale_steps += 1
            if self.stale_steps >= 8:
                self.frustration = min(3, self.frustration + 1)
                self.stale_steps = 0


@dataclass
class EpisodeRecord:
    episode: int
    model: str
    successes: int
    mean_steps: float
    mean_reward: float


@dataclass
class ExperimentResult:
    records: list[EpisodeRecord]
    agents: int

    def summary(self, window: int = 40) -> dict[str, dict[str, float]]:
        result: dict[str, dict[str, float]] = {}
        for model in ("rational", "emotional"):
            rows = [r for r in self.records if r.model == model]
            tail = rows[-window:]
            if not tail:
                continue
            result[model] = {
                "episodes": float(len(rows)),
                "final_window_success_rate": sum(r.successes for r in tail) / (len(tail) * self.agents),
                "final_window_mean_steps": sum(r.mean_steps for r in tail) / len(tail),
                "final_window_mean_reward": sum(r.mean_reward for r in tail) / len(tail),
            }
        return result

def _move(pos: Position, action: Action) -> Position:
    dx, dy = ACTIONS[action]
    return min(WIDTH - 1, max(0, pos[0] + dx)), min(HEIGHT - 1, max(0, pos[1] + dy))


def _state(pos: Position, emotion: Emotion | None) -> State:
    return (pos, emotion.state_key()) if emotion is not None else pos


def _choose_action(
    q: DefaultDict[State, list[float]],
    state: State,
    rng: random.Random,
    epsilon: float,
    emotion: Emotion | None,
    hints: dict[Position, Action],
    pos: Position,
) -> Action:
    if emotion is not None:
        # Emotion affects exploration and social imitation, bounded so the
        # policy remains learnable and cannot become deterministic by itself.
        epsilon = min(0.85, epsilon + 0.04 * emotion.excitement + 0.035 * emotion.frustration)
        if pos in hints and rng.random() < 0.12 * emotion.trust:
            return hints[pos]
    if rng.random() < epsilon:
        return rng.randrange(len(ACTIONS))
    values = q[state]
    best = max(values)
    choices = [i for i, value in enumerate(values) if value == best]
    return rng.choice(choices)


def _train_model(config: ExperimentConfig, model: str, rng: random.Random) -> list[EpisodeRecord]:
    emotional = model == "emotional"
    q: DefaultDict[State, list[float]] = defaultdict(lambda: [0.0] * len(ACTIONS))
    hints: dict[Position, Action] = {}
    records: list[EpisodeRecord] = []

    for episode in range(config.episodes):
        epsilon = max(config.epsilon_floor, config.epsilon_start * (1 - episode / config.episodes))
        positions = [START for _ in range(config.agents)]
        emotions = [Emotion() for _ in range(config.agents)]
        consumed: set[Position] = set()
        rewards: list[float] = []
        steps_used: list[int] = []
        successes = 0

        for agent_id in range(config.agents):
            pos = positions[agent_id]
            emotion = emotions[agent_id] if emotional else None
            total_reward = 0.0
            first_actions: dict[Position, Action] = {}
            for step in range(1, config.max_steps + 1):
                state = _state(pos, emotion)
                action = _choose_action(q, state, rng, epsilon, emotion, hints, pos)
                first_actions.setdefault(pos, action)
                next_pos = _move(pos, action)
                event = "step"
                reward = -0.015
                if next_pos in HAZARDS:
                    reward -= 0.35
                    event = "hazard"
                if next_pos in RESOURCES and next_pos not in consumed:
                    reward += 0.22
                    consumed.add(next_pos)
                    event = "resource"
                done = next_pos == GOAL
                if done:
                    reward += 1.0
                    event = "goal"
                    successes += 1
                if emotion is not None:
                    emotion.update(event)
                next_state = _state(next_pos, emotion)
                old = q[state][action]
                future = 0.0 if done else max(q[next_state])
                q[state][action] = old + config.alpha * (reward + config.gamma * future - old)
                total_reward += reward
                pos = next_pos
                if done:
                    for hint_pos, hint_action in first_actions.items():
                        hints[hint_pos] = hint_action
                    steps_used.append(step)
                    break
            else:
                steps_used.append(config.max_steps)
            rewards.append(total_reward)
            positions[agent_id] = pos

        records.append(EpisodeRecord(
            episode=episode + 1,
            model=model,
            successes=successes,
            mean_steps=sum(steps_used) / len(steps_used),
            mean_reward=sum(rewards) / len(rewards),
        ))
    return records


def run_experiment(config: ExperimentConfig = ExperimentConfig()) -> ExperimentResult:
    """Run both policies using identical seeds and return per-episode metrics."""
    if config.episodes < 1 or config.agents < 1 or config.max_steps < 1:
        raise ValueError("episodes, agents, and max_steps must all be positive")
    records: list[EpisodeRecord] = []
    for offset, model in enumerate(("rational", "emotional")):
        records.extend(_train_model(config, model, random.Random(config.seed + offset)))
    return ExperimentResult(records, config.agents)
