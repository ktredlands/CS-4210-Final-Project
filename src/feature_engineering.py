"""Create leakage-safe pre-game features for NBA matchup prediction."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd



MODEL_FEATURES = [
    "home_win_pct",
    "away_win_pct",
    "home_recent_win_pct_5",
    "away_recent_win_pct_5",
    "home_recent_win_pct_10",
    "away_recent_win_pct_10",
    "home_avg_points_for_10",
    "away_avg_points_for_10",
    "home_avg_points_against_10",
    "away_avg_points_against_10",
    "home_point_diff_10",
    "away_point_diff_10",
    "home_games_played",
    "away_games_played",
    "home_rest_days",
    "away_rest_days",
    "win_pct_diff",
    "recent_win_pct_diff_5",
    "recent_win_pct_diff_10",
    "point_diff_diff_10",
    "rest_days_diff",
]


@dataclass
class TeamState:
    """
    Statistics known about one team before its next game.

    The deques intentionally retain only recent history. This keeps the model
    focused on current form while still preserving the team's overall record.
    """

    games_played: int = 0
    wins: int = 0
    points_for: deque[float] = field(default_factory=lambda: deque(maxlen=10))
    points_against: deque[float] = field(default_factory=lambda: deque(maxlen=10))
    outcomes: deque[int] = field(default_factory=lambda: deque(maxlen=10))
    last_game_date: pd.Timestamp | None = None

    def update(
        self,
        game_date: pd.Timestamp,
        points_for: float,
        points_against: float,
        won: int,
    ) -> None:
        """Update the state after a completed game."""

        self.games_played += 1
        self.wins += int(won)
        self.points_for.append(float(points_for))
        self.points_against.append(float(points_against))
        self.outcomes.append(int(won))
        self.last_game_date = game_date


def _average(values: deque[float] | list[float]) -> float:
    """Return zero when no previous observations exist."""

    return float(np.mean(values)) if values else 0.0


def _recent_win_percentage(outcomes: deque[int], window: int) -> float:
    """Return a neutral 0.5 value for a team with no previous games."""

    recent_outcomes = list(outcomes)[-window:]
    return float(np.mean(recent_outcomes)) if recent_outcomes else 0.5


def _team_snapshot(
    state: TeamState,
    game_date: pd.Timestamp,
    prefix: str,
) -> dict[str, float]:
    """Create statistics available immediately before a game."""

    win_percentage = (
        state.wins / state.games_played if state.games_played else 0.5
    )
    average_points_for = _average(state.points_for)
    average_points_against = _average(state.points_against)

    if state.last_game_date is None:
        rest_days = 0.0
    else:
        rest_days = float((game_date - state.last_game_date).days)

    return {
        f"{prefix}_win_pct": float(win_percentage),
        f"{prefix}_recent_win_pct_5": _recent_win_percentage(state.outcomes, 5),
        f"{prefix}_recent_win_pct_10": _recent_win_percentage(state.outcomes, 10),
        f"{prefix}_avg_points_for_10": average_points_for,
        f"{prefix}_avg_points_against_10": average_points_against,
        f"{prefix}_point_diff_10": average_points_for - average_points_against,
        f"{prefix}_games_played": float(state.games_played),
        f"{prefix}_rest_days": rest_days,
    }


def _matchup_feature_row(
    home_state: TeamState,
    away_state: TeamState,
    game_date: pd.Timestamp,
) -> dict[str, float]:
    """Build one numeric feature row without changing either team state."""

    home_features = _team_snapshot(home_state, game_date, "home")
    away_features = _team_snapshot(away_state, game_date, "away")

    features = {**home_features, **away_features}
    features.update(
        {
            "win_pct_diff": features["home_win_pct"] - features["away_win_pct"],
            "recent_win_pct_diff_5": (
                features["home_recent_win_pct_5"]
                - features["away_recent_win_pct_5"]
            ),
            "recent_win_pct_diff_10": (
                features["home_recent_win_pct_10"]
                - features["away_recent_win_pct_10"]
            ),
            "point_diff_diff_10": (
                features["home_point_diff_10"]
                - features["away_point_diff_10"]
            ),
            "rest_days_diff": (
                features["home_rest_days"] - features["away_rest_days"]
            ),
        }
    )

    return {feature: float(features[feature]) for feature in MODEL_FEATURES}


def build_features(
    games: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, TeamState]]:
    """
    Create one pre-game feature row for every completed game.

    The function creates the features first and updates team histories only
    after using the game outcome. Therefore, the current game's score can never
    influence its own features.

    Returns
    -------
    features:
        A dataframe containing identifiers, target values, and model features.
    final_states:
        Team histories after the final game. These histories are used when
        making a prediction for a future matchup.
    """

    required_columns = {
        "game_date",
        "home_team",
        "away_team",
        "home_score",
        "away_score",
        "target",
    }
    # Retain compatibility with older locally processed files that used the
    # previous target name.
    target_column = "target" if "target" in games.columns else "home_team_won"
    required_columns.discard("target")
    required_columns.add(target_column)
    missing = required_columns.difference(games.columns)

    if missing:
        raise ValueError(
            "The games dataframe is missing required columns: "
            + ", ".join(sorted(missing))
        )

    if "neutral" in games.columns and games["neutral"].astype(bool).any():
        raise ValueError(
            "Neutral-site games must be excluded before feature engineering "
            "for the default home-court model."
        )

    ordered_games = games.sort_values("game_date").reset_index(drop=True)
    team_states: dict[str, TeamState] = {}
    rows: list[dict[str, Any]] = []

    for _, game in ordered_games.iterrows():
        game_date = pd.Timestamp(game["game_date"])
        home_team = str(game["home_team"])
        away_team = str(game["away_team"])

        home_state = team_states.setdefault(home_team, TeamState())
        away_state = team_states.setdefault(away_team, TeamState())

        row = {
            "game_date": game_date,
            "home_team": home_team,
            "away_team": away_team,
            "home_score": float(game["home_score"]),
            "away_score": float(game["away_score"]),
            "target": int(game[target_column]),
            "home_team_won": int(game[target_column]),
        }
        row.update(_matchup_feature_row(home_state, away_state, game_date))
        rows.append(row)

        # Update histories only after the features and target have been stored.
        home_state.update(
            game_date,
            points_for=float(game["home_score"]),
            points_against=float(game["away_score"]),
            won=int(game[target_column]),
        )
        away_state.update(
            game_date,
            points_for=float(game["away_score"]),
            points_against=float(game["home_score"]),
            won=1 - int(game[target_column]),
        )

    return pd.DataFrame(rows), team_states


def build_future_matchup_features(
    home_team: str,
    away_team: str,
    game_date: pd.Timestamp,
    team_states: dict[str, TeamState],
) -> pd.DataFrame:
    """Build the same feature format for a future game prediction."""

    if home_team not in team_states:
        raise ValueError(
            f"Unknown home team '{home_team}'. The team does not appear in the training data."
        )
    if away_team not in team_states:
        raise ValueError(
            f"Unknown away team '{away_team}'. The team does not appear in the training data."
        )

    row = _matchup_feature_row(
        team_states[home_team],
        team_states[away_team],
        pd.Timestamp(game_date),
    )
    return pd.DataFrame([row], columns=MODEL_FEATURES)
