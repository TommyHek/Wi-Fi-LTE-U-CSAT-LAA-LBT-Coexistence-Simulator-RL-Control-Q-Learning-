
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any


@dataclass
class QLearningAgent:
    actions: list[dict[str, Any]]
    alpha: float = 0.2
    gamma: float = 0.95
    epsilon: float = 0.2
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.999
    seed: int | None = 7

    # Q-table: state -> list[Q(action)]
    Q: dict[Any, list[float]] = field(default_factory=dict)

    def __post_init__(self):
        if self.seed is not None:
            random.seed(self.seed)

    def _ensure_state(self, state_key):
        if state_key not in self.Q:
            self.Q[state_key] = [0.0 for _ in range(len(self.actions))]

    def select_action(self, state_key) -> tuple[int, dict[str, Any]]:
        self._ensure_state(state_key)
        if random.random() < self.epsilon:
            a_idx = random.randrange(len(self.actions))
        else:
            qs = self.Q[state_key]
            max_q = max(qs)
            # tie-break randomly
            best = [i for i, q in enumerate(qs) if q == max_q]
            a_idx = random.choice(best)
        return a_idx, self.actions[a_idx]

    def update(self, s, a_idx: int, reward: float, s_next, done: bool):
        self._ensure_state(s)
        self._ensure_state(s_next)

        q_sa = self.Q[s][a_idx]
        target = reward
        if not done:
            target += self.gamma * max(self.Q[s_next])
        self.Q[s][a_idx] = q_sa + self.alpha * (target - q_sa)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
