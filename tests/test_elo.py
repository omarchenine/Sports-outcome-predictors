import pytest

from sports_predictors.elo import EloBook, elo_probability, expected_score


def test_expected_score_is_symmetric_complement():
    assert expected_score(1500, 1500) == pytest.approx(0.5)
    assert expected_score(1700, 1500) + expected_score(1500, 1700) == pytest.approx(1.0)


def test_expected_score_is_monotonic():
    assert expected_score(1800, 1500) > expected_score(1600, 1500) > 0.5


def test_update_is_zero_sum_and_moves_ratings():
    book = EloBook()
    book.update("a", "b", 1.0)
    assert book.rating("a") > 1500 > book.rating("b")
    assert book.rating("a") + book.rating("b") == pytest.approx(3000.0)
    assert book.matches("a") == 1 and book.matches("b") == 1


def test_draw_moves_the_favourite_down():
    book = EloBook()
    book.update("a", "b", 1.0)  # a becomes the favourite
    favourite = book.rating("a")
    book.update("a", "b", 0.5)  # draw should cost the favourite points
    assert book.rating("a") < favourite


def test_home_advantage_shifts_expectation():
    neutral = elo_probability(1600, 1600, home_advantage=0.0)
    at_home = elo_probability(1600, 1600, home_advantage=60.0)
    assert at_home > neutral


def test_unseen_entity_returns_start_rating():
    book = EloBook()
    assert book.rating("never-seen") == 1500.0
    assert book.matches("never-seen") == 0
