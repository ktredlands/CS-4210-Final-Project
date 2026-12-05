"""Predict the outcome of one future NBA matchup from the command line.""" 

from __future__ import annotations

import argparse
from datetime import timedelta

import joblib
import pandas as pd

try:
    from .feature_engineering import build_future_matchup_features
except ImportError:
    from feature_engineering import build_future_matchup_features


def parse_arguments() -> argparse.Namespace:
    """Define command-line options for a single matchup prediction."""

    parser = argparse.ArgumentParser(
        description="Predict the winner of an NBA matchup."
    )
    parser.add_argument(
        "--model",
        default="outputs/nba_model.joblib",
        help="Path to the saved model bundle.",
    )
    parser.add_argument(
        "--home-team",
        required=True,
        help="Home team name exactly as represented in the training data.",
    )
    parser.add_argument(
        "--away-team",
        required=True,
        help="Away team name exactly as represented in the training data.",
    )
    parser.add_argument(
        "--date",
        default=None,
        help="Optional matchup date in YYYY-MM-DD format.",
    )
    return parser.parse_args()


def _find_team_name(requested_name: str, available_names: list[str]) -> str:
    """Match user input to a team name while ignoring capitalization."""

    normalized_requested = requested_name.strip().casefold()
    matches = [
        name for name in available_names if name.strip().casefold() == normalized_requested
    ]

    if not matches:
        available_preview = ", ".join(sorted(available_names)[:30])
        raise ValueError(
            f"Could not find '{requested_name}' in the training data. "
            f"Available teams include: {available_preview}"
        )

    return matches[0]


def predict_matchup(
    model_path: str,
    home_team: str,
    away_team: str,
    game_date: str | None = None,
) -> dict[str, object]:
    """Load a trained model and return a prediction for one matchup."""

    model_bundle = joblib.load(model_path)
    team_states = model_bundle["team_states"]
    available_names = list(team_states.keys())

    home_team = _find_team_name(home_team, available_names)
    away_team = _find_team_name(away_team, available_names)

    if home_team == away_team:
        raise ValueError("The home and away teams must be different.")

    if game_date is None:
        # If no date is supplied, predict for the day after the latest game in
        # the training dataset so the default rest-day calculation is sensible.
        prediction_date = pd.Timestamp(model_bundle["last_data_date"]) + timedelta(days=1)
    else:
        prediction_date = pd.Timestamp(game_date)

    feature_row = build_future_matchup_features(
        home_team=home_team,
        away_team=away_team,
        game_date=prediction_date,
        team_states=team_states,
    )

    model = model_bundle["model"]
    away_win_probability = float(model.predict_proba(feature_row)[0, 0])
    home_win_probability = float(model.predict_proba(feature_row)[0, 1])
    predicted_winner = (
        home_team if home_win_probability >= away_win_probability else away_team
    )

    result = {
        "date": prediction_date.strftime("%Y-%m-%d"),
        "home_team": home_team,
        "away_team": away_team,
        "predicted_winner": predicted_winner,
        "home_win_probability": home_win_probability,
        "away_win_probability": away_win_probability,
        "model": model_bundle["model_name"],
    }

    print(f"Matchup date: {result['date']}")
    print(f"{away_team} at {home_team}")
    print(f"Predicted winner: {predicted_winner}")
    print(f"Home-team win probability: {home_win_probability:.1%}")
    print(f"Away-team win probability: {away_win_probability:.1%}")
    print(f"Model: {model_bundle['model_name']}")

    return result


def main() -> None:
    """Run one prediction from the command line."""

    arguments = parse_arguments()
    predict_matchup(
        model_path=arguments.model,
        home_team=arguments.home_team,
        away_team=arguments.away_team,
        game_date=arguments.date,
    )


if __name__ == "__main__":
    main()
