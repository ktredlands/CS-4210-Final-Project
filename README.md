# NBA Game Prediction

An applied machine-learning project that predicts the winner of an NBA game using historical team performance and game context.

## Overview

This project processes historical NBA games, creates leakage-safe team statistics, trains multiple machine-learning models, and predicts the likely winner of a future matchup.

The project includes:

- Chronological feature engineering
- Team win percentages and recent performance
- Average points scored and allowed
- Point differentials
- Rest-day information
- Logistic regression, random forest, and gradient boosting models
- Command-line predictions
- An interactive Streamlit graphical interface
- Automatic Kaggle data downloading and local caching

## Project Structure

```text
nba-game-prediction/
├── README.md
├── requirements.txt
├── .gitignore
├── app.py
├── run_project.py
└── src/
    ├── data_processing.py
    ├── feature_engineering.py
    ├── train_model.py
    ├── evaluate_model.py
    └── predict_game.py
```

The `data/` and `outputs/` directories are generated locally when the project runs. They are excluded from version control.

## Technologies

- Python
- pandas
- NumPy
- scikit-learn
- joblib
- matplotlib
- seaborn
- Streamlit

## Quick Start

Python 3.10 or newer is recommended.

The easiest way to run the complete project is:

### Windows

```powershell
py run_project.py
```

### macOS/Linux

```bash
python3 run_project.py
```

The runner automatically:

1. Creates a virtual environment.
2. Installs the required packages.
3. Checks the project files for syntax errors.
4. Downloads the latest dataset.
5. Trains the prediction models.
6. Evaluates the selected model.
7. Launches the Streamlit application.

After the runner starts, open:

```text
http://localhost:8501
```

Press `Ctrl+C` in the terminal to stop the application.

## Manual Usage

To run each stage separately, install the dependencies:

```bash
pip install -r requirements.txt
```

Train the models:

```bash
python src/train_model.py
```

Force a fresh dataset download:

```bash
python src/train_model.py --refresh-data
```

Evaluate the trained model:

```bash
python src/evaluate_model.py
```

Generate a command-line prediction:

```bash
python src/predict_game.py \
  --home-team "Los Angeles Lakers" \
  --away-team "Boston Celtics"
```

Launch the graphical interface:

```bash
python -m streamlit run app.py
```

## Dataset

The primary dataset is [Historical NBA Data and Player Box Scores](https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores).

The project downloads the dataset archive from Kaggle and uses its `Games.csv` file. The data is normalized into fields for game date, home team, away team, scores, and game outcome.

The downloaded data is cached locally at:

```text
data/kaggle-games.csv
```

Training attempts to retrieve the latest Kaggle dataset by default. If Kaggle is temporarily unavailable, the most recent valid local cache is used instead. Because the upstream dataset may change, retraining can produce different results over time.

## Machine-Learning Pipeline

Games are sorted chronologically before feature engineering. Team statistics for each game are calculated only from games that occurred earlier, preventing information from the game being predicted from entering its own features.

The project compares logistic regression, random forest, and gradient boosting. The data is divided chronologically into training, validation, and testing sections instead of using a random split.

The model is evaluated using accuracy, precision, recall, F1 score, log loss, and comparison with a home-team baseline.

## Neutral-Site Games

The Kaggle `Games.csv` file does not contain a separate neutral-site column. Therefore, its games are treated as standard home and away games.

If a local dataset includes a `neutral` column, neutral-site games are excluded from the default home-court model. This prevents neutral games from being incorrectly treated as ordinary home games.

## Generated Files

After training and evaluation, the project creates:

```text
data/kaggle-games.csv
outputs/nba_model.joblib
outputs/processed_games.csv
outputs/evaluation_metrics.json
outputs/confusion_matrix.png
```

These generated files are ignored by Git and do not need to be committed to the repository.

## Limitations

The model does not fully account for injuries, starting lineups, trades, coaching changes, travel conditions, or unexpected player performances. NBA games are uncertain, so the model will sometimes make incorrect predictions.

## Related Work

- Loeffelholz, B., Bednar, E., & Bauer, K. W. (2009). *Predicting NBA games using neural networks*. Journal of Quantitative Analysis in Sports, 5(1). https://doi.org/10.2202/1559-0410.1156
- Bunker, R. P., & Thabtah, F. (2019). *A machine learning framework for sport result prediction*. Applied Computing and Informatics, 15(1), 27–33. https://doi.org/10.1016/j.aci.2017.09.005
