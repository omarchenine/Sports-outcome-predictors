"""Elo rating engine.

The engine is deliberately small and pure so that it can be unit-tested and
reused across all three sports. Ratings are always updated *after* a match is
recorded, and the pre-match snapshot is what any model or baseline is allowed
to see. This is the single most important leakage guard in the project.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from .config import SETTINGS, EloParams


def expected_score(rating_a: float, rating_b: float) -> float:
    """Classic Elo expectation for side A, in [0, 1].

    Draws are folded in as the 0.5 point they are worth in the rating update,
    which is the standard convention.
    """
    return 1.0 / (1.0 + 10.0 ** (-(rating_a - rating_b) / 400.0))


class EloBook:
    """Mutable book of ratings keyed by an arbitrary entity id."""

    def __init__(self, params: EloParams | None = None) -> None:
        self.params = params or SETTINGS.elo
        self._ratings: dict[str, float] = {}
        self._matches: dict[str, int] = {}

    def rating(self, entity: str) -> float:
        return self._ratings.get(entity, self.params.start_rating)

    def matches(self, entity: str) -> int:
        return self._matches.get(entity, 0)

    def expected(self, a: str, b: str, home_advantage: float = 0.0) -> float:
        """Expected score for A against B, including the home bonus for A."""
        return expected_score(
            self.rating(a) + home_advantage,
            self.rating(b),
        )

    def update(
        self,
        a: str,
        b: str,
        score_a: float,
        home_advantage: float = 0.0,
    ) -> None:
        """Apply a result. ``score_a`` is 1.0 win, 0.5 draw, 0.0 loss."""
        exp_a = self.expected(a, b, home_advantage=home_advantage)
        delta = self.params.k * (score_a - exp_a)
        self._ratings[a] = self.rating(a) + delta
        self._ratings[b] = self.rating(b) - delta
        self._matches[a] = self.matches(a) + 1
        self._matches[b] = self.matches(b) + 1

    def apply_regression(self, factor: float | None = None) -> None:
        """Regress ratings toward the start rating (used between seasons)."""
        factor = self.params.regression if factor is None else factor
        if factor <= 0:
            return
        start = self.params.start_rating
        for key, value in self._ratings.items():
            self._ratings[key] = value + (start - value) * factor

    def snapshot(self) -> dict[str, float]:
        return dict(self._ratings)


@dataclass
class EloResult:
    """A single match annotated with pre-match ratings for both sides."""

    match_id: str
    date: str
    home: str
    away: str
    home_rating: float
    away_rating: float
    home_matches: int
    away_matches: int
    neutral: bool


@dataclass
class Match:
    """Minimal chronologically-ordered match record fed to the Elo runner."""

    match_id: str
    date: str
    home: str
    away: str
    home_score: float
    away_score: float
    neutral: bool = False


@dataclass
class EloRunner:
    """Runs Elo over a chronological sequence and records pre-match snapshots.

    Entities can be rated in more than one dimension (for example a Formula 1
    driver and their constructor) by registering additional books.
    """

    params: EloParams = field(default_factory=lambda: SETTINGS.elo)
    books: dict[str, EloBook] = field(default_factory=dict)

    def book(self, name: str = "default") -> EloBook:
        if name not in self.books:
            self.books[name] = EloBook(self.params)
        return self.books[name]

    def run(
        self,
        matches: Iterable[Match],
        book_name: str = "default",
        home_advantage: float | None = None,
    ) -> list[EloResult]:
        """Attach pre-match ratings to every match, then update the book."""
        book = self.book(book_name)
        ha = self.params.home_advantage if home_advantage is None else home_advantage
        results: list[EloResult] = []

        for match in matches:
            bonus = 0.0 if match.neutral else ha
            results.append(
                EloResult(
                    match_id=match.match_id,
                    date=match.date,
                    home=match.home,
                    away=match.away,
                    home_rating=book.rating(match.home),
                    away_rating=book.rating(match.away),
                    home_matches=book.matches(match.home),
                    away_matches=book.matches(match.away),
                    neutral=match.neutral,
                )
            )
            if match.home_score > match.away_score:
                score = 1.0
            elif match.home_score < match.away_score:
                score = 0.0
            else:
                score = 0.5
            book.update(match.home, match.away, score, home_advantage=bonus)

        return results


def elo_probability(home_rating: float, away_rating: float, home_advantage: float = 0.0) -> float:
    """Elo baseline probability that the home side wins, ignoring draws.

    This is the honest expectation given only the rating difference; it is the
    very baseline the machine-learning models must beat.
    """
    return expected_score(home_rating + home_advantage, away_rating)


def elo_accuracy(pairs: Iterable[tuple[float, float, int]], home_advantage: float = 0.0) -> float:
    """Share of decisive matches where the higher-rated side actually won."""
    total = 0
    correct = 0
    for home_rating, away_rating, label in pairs:
        total += 1
        prob = elo_probability(home_rating, away_rating, home_advantage)
        predicted = 1 if prob >= 0.5 else 0
        correct += int(predicted == label)
    return correct / total if total else float("nan")
