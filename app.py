"""Streamlit interface for the NBA game prediction project.""" 

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
import sys

import joblib
import pandas as pd
import streamlit as st

# Models trained by ``python src/train_model.py`` serialize TeamState under the
# top-level module name ``feature_engineering``. Registering the package import
# under that same name lets the GUI load models created by either launch style.
from src import feature_engineering as feature_engineering_module

sys.modules.setdefault("feature_engineering", feature_engineering_module)

from src.predict_game import predict_matchup


MODEL_PATH = Path("outputs/nba_model.joblib")


@st.cache_resource
def load_model_bundle() -> dict:
    """Load the trained model once and reuse it during the Streamlit session."""

    return joblib.load(MODEL_PATH)


def _default_team(available_teams: list[str], preferred_name: str) -> str:
    """Use a familiar team when available, otherwise use the first team."""

    if preferred_name in available_teams:
        return preferred_name
    return available_teams[0]


def main() -> None:
    """Render the interactive prediction application."""

    st.set_page_config(
        page_title="NBA Game Prediction",
        page_icon="🏀",
        layout="centered",
    )

    st.title("🏀 NBA Game Prediction")
    st.write(
        "Select two teams and a matchup date to estimate which team is more likely "
        "to win. The prediction uses the trained historical-performance model."
    )

    if not MODEL_PATH.exists():
        st.error("No trained model was found.")
        st.info("Run the following command from the project root before opening the app:")
        st.code("python src/train_model.py", language="bash")
        return

    try:
        model_bundle = load_model_bundle()
    except Exception as error:
        st.error(f"The saved model could not be loaded: {error}")
        return

    available_teams = sorted(model_bundle["team_states"].keys())
    if len(available_teams) < 2:
        st.error("The trained model does not contain at least two teams.")
        return

    st.subheader("Choose a matchup")
    home_column, away_column = st.columns(2)

    with home_column:
        home_team = st.selectbox(
            "Home team",
            available_teams,
            index=available_teams.index(
                _default_team(available_teams, "Los Angeles Lakers")
            ),
        )

    with away_column:
        away_team = st.selectbox(
            "Away team",
            available_teams,
            index=available_teams.index(
                _default_team(available_teams, "Boston Celtics")
            ),
        )

    last_data_date = pd.Timestamp(model_bundle["last_data_date"]).date()
    default_date = last_data_date + timedelta(days=1)
    selected_date = st.date_input(
        "Matchup date",
        value=default_date,
        help="The date is used to calculate each team's available rest time.",
    )

    if st.button("Predict game", type="primary", use_container_width=True):
        if home_team == away_team:
            st.warning("Choose two different teams.")
            return

        try:
            prediction = predict_matchup(
                model_path=str(MODEL_PATH),
                home_team=home_team,
                away_team=away_team,
                game_date=selected_date.isoformat(),
            )
        except Exception as error:
            st.error(f"The prediction could not be generated: {error}")
            return

        home_probability = prediction["home_win_probability"]
        away_probability = prediction["away_win_probability"]

        st.divider()
        st.subheader("Prediction")
        st.success(f"Predicted winner: {prediction['predicted_winner']}")

        probability_home_column, probability_away_column = st.columns(2)
        with probability_home_column:
            st.metric("Home-team win probability", f"{home_probability:.1%}")
            st.progress(
                int(round(home_probability * 100)),
                text=f"{home_team}: {home_probability:.1%}",
            )

        with probability_away_column:
            st.metric("Away-team win probability", f"{away_probability:.1%}")
            st.progress(
                int(round(away_probability * 100)),
                text=f"{away_team}: {away_probability:.1%}",
            )

        with st.expander("Model information"):
            st.write(f"Model: `{model_bundle['model_name']}`")
            st.write(f"Latest historical game: `{model_bundle['last_data_date']}`")
            st.write(f"Training rows: `{model_bundle['training_rows']:,}`")
            st.write(f"Test rows: `{model_bundle['test_rows']:,}`")
            st.write(
                "Neutral-site games excluded: "
                f"`{model_bundle['neutral_games_excluded']:,}`"
            )

    st.caption(
        "This project is for educational and analytical use. Predictions are not "
        "guaranteed outcomes or betting advice."
    )


if __name__ == "__main__":
    main()
