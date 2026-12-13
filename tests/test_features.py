import pandas as pd
import pytest

from sports_predictors.features.build import (
    Contest,
    build_features,
    chronological_split,
    feature_columns,
)


def _contest(cid, date, a, b, label, **kwargs):
    return Contest(
        contest_id=cid,
        date=pd.Timestamp(date),
        a=a,
        b=b,
        label=label,
        entities_a={"primary": a},
        entities_b={"primary": b},
        neutral=True,
        **kwargs,
    )


def test_first_match_uses_start_rating_only():
    """No rating may be visible before it has been earned — the leakage guard."""
    contests = [_contest("m1", "2020-01-01", "a", "b", 1)]
    frame, _ = build_features(contests, ["primary"], primary_book="primary")
    row = frame.iloc[0]
    assert row["elo_primary_a"] == pytest.approx(1500.0)
    assert row["elo_primary_b"] == pytest.approx(1500.0)
    assert row["elo_primary_exp"] == pytest.approx(0.5)
    assert row["primary_matches_a"] == 0


def test_second_match_sees_the_first_result():
    contests = [
        _contest("m1", "2020-01-01", "a", "b", 1),
        _contest("m2", "2020-02-01", "a", "b", 1),
    ]
    frame, _ = build_features(contests, ["primary"], primary_book="primary")
    second = frame.iloc[1]
    assert second["primary_matches_a"] == 1
    assert second["elo_primary_a"] > 1500.0
    assert second["elo_primary_exp"] > 0.5


def test_rows_are_chronological():
    contests = [
        _contest("m2", "2021-06-01", "a", "b", 1),
        _contest("m1", "2020-06-01", "c", "d", 0),
    ]
    frame, _ = build_features(contests, ["primary"], primary_book="primary")
    assert list(frame["date"]) == sorted(frame["date"])


def test_draw_updates_ratings_but_is_not_a_modelling_row():
    contests = [
        _contest("m1", "2020-01-01", "a", "b", 1),
        _contest("d1", "2020-02-01", "a", "b", None, result=0.5),
        _contest("m3", "2020-03-01", "a", "b", 1),
    ]
    frame, _ = build_features(contests, ["primary"], primary_book="primary")
    # The draw is scored by the ratings but must not appear as a training row.
    assert len(frame) == 2
    assert frame.iloc[1]["primary_matches_a"] == 2


def test_contests_in_one_event_are_scored_from_the_same_pre_event_state():
    """A pair inside a race must not see another pair's result from that race."""
    contests = [
        _contest("r1-p1", "2020-01-01", "a", "b", 1, event="r1"),
        _contest("r1-p2", "2020-01-01", "a", "c", 1, event="r1"),
    ]
    frame, _ = build_features(contests, ["primary"], primary_book="primary")
    # Both rows still read the neutral prior: a's win over b is not yet visible.
    assert frame.iloc[0]["form_a"] == pytest.approx(0.5)
    assert frame.iloc[1]["form_a"] == pytest.approx(0.5)
    assert frame.iloc[1]["elo_primary_a"] == pytest.approx(1500.0)
    assert frame.iloc[1]["primary_matches_a"] == 0


def test_feature_columns_excludes_identifiers_and_target():
    contests = [
        _contest("m1", "2020-01-01", "a", "b", 1, meta={"a_name": "A", "b_name": "B", "event_id": "X"})
    ]
    frame, _ = build_features(contests, ["primary"], primary_book="primary")
    columns = feature_columns(frame)
    for forbidden in ("label", "date", "a", "b", "contest_id", "a_name", "b_name", "event_id"):
        assert forbidden not in columns
    assert "elo_primary_diff" in columns
    assert "form_diff" in columns
    assert "elo_primary_exp" not in columns
    assert "neutral" not in columns


def test_chronological_split_is_strict():
    contests = [_contest(f"m{i}", f"20{10 + i}-01-01", "a", "b", 1) for i in range(5)]
    frame, _ = build_features(contests, ["primary"], primary_book="primary")
    train, test = chronological_split(frame, "2013-01-01")
    assert train["date"].max() < pd.Timestamp("2013-01-01")
    assert test["date"].min() >= pd.Timestamp("2013-01-01")
    assert len(train) + len(test) == len(frame)


def test_state_exposes_final_ratings_for_interactive_use():
    contests = [
        _contest("m1", "2020-01-01", "a", "b", 1),
        _contest("m2", "2020-02-01", "b", "a", 1),
    ]
    _, state = build_features(contests, ["primary"], primary_book="primary")
    assert set(state["entities"]) == {"a", "b"}
    assert state["entities"]["a"]["matches"] == 2
    assert state["entities"]["a"]["last_date"] == "2020-02-01"
