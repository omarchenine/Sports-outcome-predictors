"""Leakage-safe chronological feature construction.

Every feature for a contest is read from state that only contains contests
that happened strictly earlier in time. The builder walks the full contest
history once, in date order, emitting a feature row *before* it updates any
rating or form buffer. There is no random split and no shuffle anywhere in
this module.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..config import SETTINGS, EloParams
from ..elo import EloBook, expected_score

FORM_WINDOW = 5
DEFAULT_REST_DAYS = 365.0


@dataclass
class Contest:
    """A single head-to-head contest used to build one feature row.

    ``result`` is the score awarded to side A for rating purposes
    (1.0 win, 0.5 draw, 0.0 loss). ``label`` is the binary modelling target and
    may be ``None`` when a contest should update the ratings but not appear as
    a modelling row — this is how football draws are handled.
    """

    contest_id: str
    date: pd.Timestamp
    a: str  # primary entity id for side A
    b: str  # primary entity id for side B
    label: int | None
    result: float | None = None
    entities_a: dict[str, str] = field(default_factory=dict)
    entities_b: dict[str, str] = field(default_factory=dict)
    neutral: bool = True
    home_advantage: float = 0.0
    extra: dict[str, float] = field(default_factory=dict)
    meta: dict[str, object] = field(default_factory=dict)
    #: Optional simultaneity key. Contests that share an event were played at
    #: the same moment, so they must all be scored from the state as it stood
    #: *before* the event, then applied together. Formula 1 uses this so that
    #: one pair inside a race cannot see another pair's result from that race.
    event: str | None = None


def _recent_score(history: list[float]) -> float:
    recent = history[-FORM_WINDOW:]
    if not recent:
        return 0.5
    return float(np.mean(recent))


def _rest_days(history: list[pd.Timestamp], date: pd.Timestamp) -> float:
    if not history:
        return DEFAULT_REST_DAYS
    delta = (date - history[-1]).days
    return float(max(delta, 0))


def build_features(
    contests: list[Contest],
    book_names: list[str],
    *,
    primary_book: str,
    k: float | None = None,
    params: EloParams | None = None,
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Return ``(feature_frame, final_state)`` computed from strictly past data.

    ``final_state`` exposes the last known rating, match count, recent form,
    and last-seen date for every primary entity, which the interactive
    predictor uses to score hypothetical matchups.

    ``params`` overrides every Elo parameter at once and takes precedence over
    ``k``. MMA uses it because it needs a sport-specific K and a zero home
    advantage, neither of which is expressible through ``k`` alone.
    """
    if params is None:
        params = SETTINGS.elo if k is None else EloParams(
            k=k,
            home_advantage=SETTINGS.elo.home_advantage,
            start_rating=SETTINGS.elo.start_rating,
        )
    books = {name: EloBook(params) for name in book_names}
    scores: dict[tuple, list[float]] = defaultdict(list)
    dates: dict[tuple, list[pd.Timestamp]] = defaultdict(list)

    rows: list[dict] = []

    def _score(contest: Contest) -> float:
        return float(contest.result) if contest.result is not None else float(contest.label)

    def emit(contest: Contest, result: float) -> None:
        row: dict[str, object] = {
            "contest_id": contest.contest_id,
            "date": contest.date,
            "a": contest.a,
            "b": contest.b,
            "label": contest.label,
            "neutral": int(contest.neutral),
            "home_advantage": contest.home_advantage,
        }
        for name in book_names:
            book = books[name]
            ra = book.rating(contest.entities_a[name])
            rb = book.rating(contest.entities_b[name])
            bonus = contest.home_advantage if name == primary_book else 0.0
            row[f"elo_{name}_a"] = ra
            row[f"elo_{name}_b"] = rb
            row[f"elo_{name}_diff"] = (ra + bonus) - rb
            row[f"elo_{name}_exp"] = expected_score(ra + bonus, rb)
            row[f"{name}_matches_a"] = book.matches(contest.entities_a[name])
            row[f"{name}_matches_b"] = book.matches(contest.entities_b[name])
            row[f"{name}_matches_diff"] = (
                book.matches(contest.entities_a[name]) - book.matches(contest.entities_b[name])
            )

        ka = (primary_book, contest.a)
        kb = (primary_book, contest.b)
        row["form_a"] = _recent_score(scores[ka])
        row["form_b"] = _recent_score(scores[kb])
        row["form_diff"] = row["form_a"] - row["form_b"]
        row["rest_a"] = float(np.log1p(_rest_days(dates[ka], contest.date)))
        row["rest_b"] = float(np.log1p(_rest_days(dates[kb], contest.date)))
        row["rest_diff"] = row["rest_a"] - row["rest_b"]
        row.update(contest.extra)
        for key, value in contest.meta.items():
            row[key] = value
        if contest.label is not None:
            rows.append(row)

    def apply(contest: Contest, result: float) -> None:
        for name in book_names:
            books[name].update(
                contest.entities_a[name],
                contest.entities_b[name],
                result,
                home_advantage=contest.home_advantage if name == primary_book else 0.0,
            )
        ka = (primary_book, contest.a)
        kb = (primary_book, contest.b)
        scores[ka].append(result)
        scores[kb].append(1.0 - result)
        dates[ka].append(contest.date)
        dates[kb].append(contest.date)

    # Walk the history in order. Contests sharing an ``event`` are scored from
    # the same frozen state and only then applied, so nothing from inside an
    # event can leak into another row of that same event.
    index = 0
    total = len(contests)
    while index < total:
        event = contests[index].event
        cursor = index + 1
        group = [contests[index]]
        if event is not None:
            while cursor < total and contests[cursor].event == event:
                group.append(contests[cursor])
                cursor += 1
        for contest in group:
            emit(contest, _score(contest))
        for contest in group:
            apply(contest, _score(contest))
        index = cursor

    frame = pd.DataFrame(rows)
    frame = frame.sort_values("date", kind="mergesort").reset_index(drop=True)

    book = books[primary_book]
    entities: dict[str, dict] = {}
    for (_, entity), history in dates.items():
        entities[entity] = {
            "id": entity,
            "elo": round(float(book.rating(entity)), 1),
            "matches": int(book.matches(entity)),
            "form": round(float(_recent_score(scores[(primary_book, entity)])), 3),
            "last_date": str(history[-1].date()),
        }
    state: dict[str, dict] = {
        "primary_book": primary_book,
        "entities": entities,
        "books": {
            name: {
                key: {"elo": round(float(value), 1), "matches": book_list.matches(key)}
                for key, value in book_list.snapshot().items()
            }
            for name, book_list in books.items()
        },
    }
    return frame, state


#: Model inputs are deliberately reduced to a non-redundant set of
#: *differences*. A level (``*_a``) and its partner (``*_b``) plus their
#: difference are perfectly collinear, and ``elo_*_diff`` is a monotone
#: transform of ``elo_*_exp``. Feeding all of them to a linear model produces
#: large, cancelling coefficients that fit the training distribution but are
#: meaningless for a single hypothetical matchup, so only the difference terms
#: survive here.
_DIFF_SUFFIX = "_diff"
_EXTRA_FEATURES = ("home_advantage",)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """The model input list: one difference term per signal.

    Difference columns are discovered automatically, so adding a rating book
    only requires emitting ``<book>_diff``. Identifiers, metadata, raw levels,
    and the ``*_exp`` transforms are excluded on purpose; ``neutral`` is
    excluded because it is perfectly collinear with ``home_advantage``.
    """
    names = [column for column in frame.columns if column.endswith(_DIFF_SUFFIX)]
    names += [column for column in _EXTRA_FEATURES if column in frame.columns]
    return sorted(names)


def chronological_split(
    frame: pd.DataFrame, cutoff: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by date: everything before ``cutoff`` trains, the rest tests."""
    cutoff_ts = pd.Timestamp(cutoff)
    train = frame[frame["date"] < cutoff_ts].reset_index(drop=True)
    test = frame[frame["date"] >= cutoff_ts].reset_index(drop=True)
    return train, test
