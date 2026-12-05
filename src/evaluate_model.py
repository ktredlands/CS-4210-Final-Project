"""Evaluate a saved NBA game prediction model on its chronological test set.""" 

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)

try:
    from .feature_engineering import MODEL_FEATURES
except ImportError:
    from feature_engineering import MODEL_FEATURES


def parse_arguments() -> argparse.Namespace:
    """Define command-line options for evaluation."""

    parser = argparse.ArgumentParser(
        description="Evaluate a saved NBA game prediction model."
    )
    parser.add_argument(
        "--model",
        default="outputs/nba_model.joblib",
        help="Path to the saved model bundle.",
    )
    parser.add_argument(
        "--processed-data",
        default="outputs/processed_games.csv",
        help="Path to the engineered feature CSV created during training.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory for metrics and the confusion-matrix image.",
    )
    return parser.parse_args()


def evaluate_saved_model(
    model_path: str,
    processed_data_path: str,
    output_dir: str,
) -> dict[str, float]:
    """Evaluate only the held-out chronological portion of the dataset."""

    model_bundle = joblib.load(model_path)
    features = pd.read_csv(processed_data_path)

    missing_features = set(MODEL_FEATURES).difference(features.columns)
    if missing_features:
        raise ValueError(
            "The processed dataset is missing model features: "
            + ", ".join(sorted(missing_features))
        )

    test_start_index = int(model_bundle["test_start_index"])
    test_data = features.iloc[test_start_index:].copy()

    if test_data.empty:
        raise ValueError("The processed dataset contains no held-out test rows.")

    target_column = "target" if "target" in test_data.columns else "home_team_won"
    x_test = test_data[MODEL_FEATURES]
    y_test = test_data[target_column].astype(int)
    model = model_bundle["model"]

    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "model": model_bundle["model_name"],
        "test_rows": int(len(test_data)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "log_loss": float(log_loss(y_test, probabilities, labels=[0, 1])),
    }

    # A simple baseline always predicts that the home team wins. This provides
    # a useful reference point for judging whether the model adds value.
    home_team_baseline = pd.Series(1, index=y_test.index)
    metrics["home_team_baseline_accuracy"] = float(
        accuracy_score(y_test, home_team_baseline)
    )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    metrics_path = output_path / "evaluation_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Away team won", "Home team won"],
        yticklabels=["Away team won", "Home team won"],
    )
    plt.xlabel("Predicted outcome")
    plt.ylabel("Actual outcome")
    plt.title("NBA Game Prediction Confusion Matrix")
    plt.tight_layout()
    confusion_matrix_path = output_path / "confusion_matrix.png"
    plt.savefig(confusion_matrix_path, dpi=160)
    plt.close()

    print(f"Model: {metrics['model']}")
    print(f"Test rows: {metrics['test_rows']}")
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print(f"Precision: {metrics['precision']:.3f}")
    print(f"Recall: {metrics['recall']:.3f}")
    print(f"F1-score: {metrics['f1_score']:.3f}")
    print(f"Log loss: {metrics['log_loss']:.3f}")
    print(
        "Home-team baseline accuracy: "
        f"{metrics['home_team_baseline_accuracy']:.3f}"
    )
    print(f"Saved metrics to: {metrics_path}")
    print(f"Saved confusion matrix to: {confusion_matrix_path}")

    return metrics


def main() -> None:
    """Run evaluation from the command line."""

    arguments = parse_arguments()
    evaluate_saved_model(
        model_path=arguments.model,
        processed_data_path=arguments.processed_data,
        output_dir=arguments.output_dir,
    )


if __name__ == "__main__":
    main()
