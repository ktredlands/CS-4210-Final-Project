"""Train and save NBA game-outcome prediction models.""" 

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:  # Supports both ``python src/train_model.py`` and ``python -m src.train_model``.
    from .data_processing import DEFAULT_KAGGLE_CACHE_PATH, load_games
    from .feature_engineering import MODEL_FEATURES, build_features
except ImportError:
    from data_processing import DEFAULT_KAGGLE_CACHE_PATH, load_games
    from feature_engineering import MODEL_FEATURES, build_features


def parse_arguments() -> argparse.Namespace:
    """Define command-line options for model training."""

    parser = argparse.ArgumentParser(
        description="Train models that predict the winner of NBA games."
    )
    parser.add_argument(
        "--data",
        default=None,
        help="Optional local CSV override. By default, the Kaggle dataset is downloaded.",
    )
    parser.add_argument(
        "--cache-path",
        default=str(DEFAULT_KAGGLE_CACHE_PATH),
        help="Path for the downloaded CSV cache used when Kaggle is unavailable.",
    )
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Force an explicit Kaggle refresh attempt before using the cache.",
    )
    parser.add_argument(
        "--model-output",
        default="outputs/nba_model.joblib",
        help="Where to save the selected model and metadata.",
    )
    parser.add_argument(
        "--processed-output",
        default="outputs/processed_games.csv",
        help="Where to save the engineered feature table.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.20,
        help="Fraction of the latest games reserved for testing.",
    )
    return parser.parse_args()


def make_models() -> dict[str, Pipeline]:
    """Return the models used in the comparison."""

    return {
        "logistic_regression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(max_iter=2_000, random_state=42),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=3,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "gradient_boosting": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    GradientBoostingClassifier(random_state=42),
                ),
            ]
        ),
    }


def evaluate_candidate(
    model: Pipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    """Fit one candidate and calculate basic validation metrics."""

    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "log_loss": float(log_loss(y_test, probabilities, labels=[0, 1])),
    }


def train_and_save(
    data_path: str | None,
    cache_path: str,
    refresh_data: bool,
    model_output: str,
    processed_output: str,
    test_size: float,
) -> dict[str, Any]:
    """Run the complete training workflow and save its outputs."""

    if not 0.05 <= test_size < 0.50:
        raise ValueError("--test-size must be at least 0.05 and less than 0.50.")

    games, data_metadata = load_games(
        data_path=data_path,
        refresh_data=refresh_data,
        cache_path=cache_path,
        return_metadata=True,
    )
    features, final_states = build_features(games)

    if len(features) < 20:
        raise ValueError("At least 20 feature rows are required for training.")

    test_start_index = max(1, int(len(features) * (1 - test_size)))
    if test_start_index >= len(features):
        test_start_index = len(features) - 1

    # Use three chronological sections: an earlier training section for model
    # selection, a validation section for comparing candidates, and a final
    # untouched test section for the evaluation script.
    validation_start_index = max(1, int(test_start_index * 0.80))

    x_train = features.loc[: validation_start_index - 1, MODEL_FEATURES]
    y_train = features.loc[: validation_start_index - 1, "target"]
    x_validation = features.loc[validation_start_index : test_start_index - 1, MODEL_FEATURES]
    y_validation = features.loc[validation_start_index : test_start_index - 1, "target"]
    x_test = features.loc[test_start_index:, MODEL_FEATURES]
    y_test = features.loc[test_start_index:, "target"]

    if y_train.nunique() < 2:
        raise ValueError(
            "The training portion contains only one class. Use a larger or more "
            "varied dataset."
        )

    candidate_results: dict[str, dict[str, float]] = {}

    for model_name, model in make_models().items():
        candidate_results[model_name] = evaluate_candidate(model, x_train, y_train, x_validation, y_validation)

    # Lower log loss rewards probabilities that are both accurate and well
    # calibrated, so it is used as the primary selection criterion.
    best_model_name = min(
        candidate_results,
        key=lambda name: (
            candidate_results[name]["log_loss"],
            -candidate_results[name]["accuracy"],
        ),
    )
    # Refit the selected model on both the training and validation sections
    # before measuring performance on the untouched test section.
    selected_model = make_models()[best_model_name]
    x_train_full = pd.concat([x_train, x_validation])
    y_train_full = pd.concat([y_train, y_validation])
    selected_model.fit(x_train_full, y_train_full)
    test_probabilities = selected_model.predict_proba(x_test)[:, 1]
    test_predictions = (test_probabilities >= 0.5).astype(int)
    test_results = {
        "accuracy": float(accuracy_score(y_test, test_predictions)),
        "log_loss": float(log_loss(y_test, test_probabilities, labels=[0, 1])),
    }

    processed_output_path = Path(processed_output)
    processed_output_path.parent.mkdir(parents=True, exist_ok=True)
    processed_to_save = features.copy()
    processed_to_save["game_date"] = processed_to_save["game_date"].dt.strftime(
        "%Y-%m-%d"
    )
    processed_to_save.to_csv(processed_output_path, index=False)

    model_output_path = Path(model_output)
    model_output_path.parent.mkdir(parents=True, exist_ok=True)

    bundle = {
        "model": selected_model,
        "model_name": best_model_name,
        "feature_columns": MODEL_FEATURES,
        "team_states": final_states,
        "training_rows": int(len(x_train_full)),
        "validation_rows": int(len(x_validation)),
        "test_rows": int(len(x_test)),
        "validation_start_index": int(validation_start_index),
        "test_start_index": int(test_start_index),
        "test_start_date": str(features.loc[test_start_index, "game_date"].date()),
        "last_data_date": str(features["game_date"].max().date()),
        "data_source": data_metadata["data_source"],
        "dataset_url": data_metadata["dataset_url"],
        "dataset_page_url": data_metadata["dataset_page_url"],
        "cache_path": data_metadata["cache_path"],
        "neutral_games_excluded": data_metadata["neutral_games_excluded"],
        "candidate_validation_results": candidate_results,
        "test_results": test_results,
    }
    joblib.dump(bundle, model_output_path)

    print(f"Data source: {data_metadata['data_source']}")
    print(
        "Neutral-site games excluded: "
        f"{data_metadata['neutral_games_excluded']:,}"
    )
    print(f"Loaded {len(games):,} completed non-neutral games.")
    print(
        f"Training rows: {len(x_train_full):,}; "
        f"validation rows: {len(x_validation):,}; "
        f"test rows: {len(x_test):,}"
    )
    print("\nCandidate validation results:")
    for model_name, results in candidate_results.items():
        print(
            f"  {model_name}: accuracy={results['accuracy']:.3f}, "
            f"log_loss={results['log_loss']:.3f}"
        )
    print(
        "\nFinal test results: "
        f"accuracy={test_results['accuracy']:.3f}, "
        f"log_loss={test_results['log_loss']:.3f}"
    )
    print(f"\nSelected model: {best_model_name}")
    print(f"Saved model to: {model_output_path}")
    print(f"Saved features to: {processed_output_path}")

    return bundle


def main() -> None:
    """Run training from the command line."""

    arguments = parse_arguments()
    train_and_save(
        data_path=arguments.data,
        cache_path=arguments.cache_path,
        refresh_data=arguments.refresh_data,
        model_output=arguments.model_output,
        processed_output=arguments.processed_output,
        test_size=arguments.test_size,
    )


if __name__ == "__main__":
    main()
