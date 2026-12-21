"""Elo con ventaja de local y multiplicador por margen de victoria."""
from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Elo:
    k: float = 20.0
    home_adv: float = 60.0
    base: float = 1500.0
    ratings: dict = field(default_factory=dict)

    def rating(self, team: str) -> float:
        return self.ratings.get(team, self.base)

    def win_prob(self, home: str, away: str) -> float:
        """P(local gana) ignorando empates."""
        diff = self.rating(home) + self.home_adv - self.rating(away)
        return 1.0 / (1.0 + 10 ** (-diff / 400))

    def update(self, home: str, away: str, home_score: float, away_score: float) -> None:
        exp = self.win_prob(home, away)
        if home_score > away_score:
            actual = 1.0
        elif home_score < away_score:
            actual = 0.0
        else:
            actual = 0.5
        margin = abs(home_score - away_score)
        diff = self.rating(home) + self.home_adv - self.rating(away)
        mult = math.log(margin + 1) * (2.2 / (abs(diff) * 0.001 + 2.2)) if margin else 1.0
        delta = self.k * max(mult, 0.5) * (actual - exp)
        self.ratings[home] = self.rating(home) + delta
        self.ratings[away] = self.rating(away) - delta
