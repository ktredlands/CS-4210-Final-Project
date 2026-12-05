"""
Download, cache, normalize, and validate the project's NBA dataset.

The default source is the Kaggle dataset supplied for this project. Training
tries to download the latest archive on every run. If Kaggle is unavailable, a
previously downloaded cache is used when one exists.
"""

from __future__ import annotations

import io
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd


KAGGLE_DATASET_URL = ("https://www.kaggle.com/api/v1/datasets/download/eoinamoore/historical-nba-data-and-player-box-scores")
KAGGLE_DATASET_PAGE_URL = ("https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores")
DEFAULT_KAGGLE_CACHE_PATH = Path("data/kaggle-games.csv")
KAGGLE_DOWNLOAD_TIMEOUT = 300


# These are the required normalized fields produced from the Kaggle Games.csv
# file. A small set of aliases is retained for local files with similar names.
RAW_COLUMN_ALIASES = {
    "date": ["date", "game_date", "game_date_est"],
    "home_team": ["home_team", "home_team_name", "home_team_abbreviation"],
    "away_team": [
        "away_team",
        "away_team_name",
        "away_team_abbreviation",
        "visitor_team",
        "visitor_team_name",
    ],
    "home_pts": ["home_pts", "home_score", "home_team_score"],
    "away_pts": ["away_pts", "away_score", "away_team_score", "visitor_team_score"],
    "home_win": ["home_win", "home_team_won"],
    "neutral": ["neutral", "neutral_site", "is_neutral"],
}
REQUIRED_RAW_COLUMNS = list(RAW_COLUMN_ALIASES)

KAGGLE_COLUMN_ALIASES = {
    "date": ["gameDate", "gameDateTimeEst"],
    "home_city": ["hometeamCity"],
    "home_name": ["hometeamName"],
    "away_city": ["awayteamCity"],
    "away_name": ["awayteamName"],
    "home_pts": ["homeScore"],
    "away_pts": ["awayScore"],
}


def _normalize_column_name(column_name: object) -> str:
    """Return a comparison key that ignores capitalization and punctuation."""

    return re.sub(r"[^a-z0-9]", "", str(column_name).lower())


def _find_column(columns: list[object], aliases: list[str]) -> object | None:
    """Find the first source column matching one of the supplied aliases."""

    normalized_columns = {
        _normalize_column_name(column): column for column in columns
    }

    for alias in aliases:
        match = normalized_columns.get(_normalize_column_name(alias))
        if match is not None:
            return match

    return None


def _resolve_columns(dataframe: pd.DataFrame) -> dict[str, object]:
    """Map canonical raw names to columns in a dataframe."""

    resolved = {}
    missing = []

    for canonical_name, aliases in RAW_COLUMN_ALIASES.items():
        source_column = _find_column(list(dataframe.columns), aliases)
        if source_column is None:
            missing.append(canonical_name)
        else:
            resolved[canonical_name] = source_column

    if missing:
        available = ", ".join(str(column) for column in dataframe.columns)
        missing_text = ", ".join(missing)
        raise ValueError(
            "The NBA dataset is missing required columns: "
            f"{missing_text}. Available columns: {available}"
        )

    return resolved


def _parse_binary_value(value: object, field_name: str) -> int:
    """Convert common boolean, numeric, and text values into 0 or 1."""

    if pd.isna(value):
        raise ValueError(f"The '{field_name}' column contains a missing value.")

    if isinstance(value, bool):
        return int(value)

    normalized = str(value).strip().lower()
    if normalized in {"1", "1.0", "true", "t", "yes", "y", "win", "w"}:
        return 1
    if normalized in {"0", "0.0", "false", "f", "no", "n", "loss", "l"}:
        return 0

    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"The '{field_name}' column contains an unsupported value: {value!r}."
        ) from error

    if numeric_value in {0.0, 1.0}:
        return int(numeric_value)

    raise ValueError(
        f"The '{field_name}' column must contain boolean or 0/1 values; "
        f"received {value!r}."
    )


def _read_and_validate_raw_csv(csv_bytes: bytes, source_label: str) -> pd.DataFrame:
    """Read CSV bytes and validate the required source columns."""

    try:
        dataframe = pd.read_csv(io.BytesIO(csv_bytes), low_memory=False)
    except Exception as error:
        raise ValueError(f"Could not parse CSV data from {source_label}: {error}") from error

    try:
        resolved_columns = _resolve_columns(dataframe)
    except ValueError as error:
        raise ValueError(f"Invalid NBA dataset from {source_label}: {error}") from error

    # Copy only the source fields that the project understands. This prevents
    # unrelated columns from silently affecting the modeling pipeline.
    standardized = dataframe[
        [resolved_columns[field] for field in REQUIRED_RAW_COLUMNS]
    ].copy()
    standardized.columns = REQUIRED_RAW_COLUMNS
    return standardized


def _resolve_kaggle_columns(dataframe: pd.DataFrame) -> dict[str, object]:
    """Resolve the columns used by the Kaggle ``Games.csv`` file."""

    resolved_columns = {}
    missing = []

    for canonical_name, aliases in KAGGLE_COLUMN_ALIASES.items():
        source_column = _find_column(list(dataframe.columns), aliases)
        if source_column is None:
            missing.append(canonical_name)
        else:
            resolved_columns[canonical_name] = source_column

    if missing:
        available = ", ".join(str(column) for column in dataframe.columns)
        raise ValueError(
            "Kaggle Games.csv is missing required columns: "
            f"{', '.join(missing)}. Available columns: {available}"
        )

    return resolved_columns


def _convert_kaggle_games(
    games: pd.DataFrame,
    resolved_columns: dict[str, object],
) -> pd.DataFrame:
    """Convert Kaggle's Games.csv columns to the project's raw schema."""

    def combine_team_name(city_column: object, name_column: object) -> pd.Series:
        """Create stable labels such as ``Portland Trail Blazers``."""

        city = games[city_column].fillna("").astype(str).str.strip()
        name = games[name_column].fillna("").astype(str).str.strip()
        return (city + " " + name).str.replace(r"\s+", " ", regex=True).str.strip()

    home_points = pd.to_numeric(games[resolved_columns["home_pts"]], errors="coerce")
    away_points = pd.to_numeric(games[resolved_columns["away_pts"]], errors="coerce")

    # Games.csv does not expose a separate neutral-site field. The Kaggle game
    # records are therefore marked as non-neutral for this home-court model.
    return pd.DataFrame(
        {
            "date": games[resolved_columns["date"]],
            "home_team": combine_team_name(
                resolved_columns["home_city"], resolved_columns["home_name"]
            ),
            "away_team": combine_team_name(
                resolved_columns["away_city"], resolved_columns["away_name"]
            ),
            "home_pts": home_points,
            "away_pts": away_points,
            "home_win": (home_points > away_points).astype(int),
            "neutral": False,
        }
    )


def _download_kaggle_games(timeout: int = KAGGLE_DOWNLOAD_TIMEOUT) -> pd.DataFrame:
    """Download and adapt ``Games.csv`` from the Kaggle dataset."""

    request = Request(
        KAGGLE_DATASET_URL,
        headers={
            "User-Agent": "nba-game-prediction/1.0",
            "Accept": "application/zip,application/octet-stream,*/*;q=0.8",
        },
    )
    temporary_zip_path: Path | None = None

    try:
        with urlopen(request, timeout=timeout) as response:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                suffix=".zip",
                delete=False,
            ) as temporary_zip:
                temporary_zip_path = Path(temporary_zip.name)
                shutil.copyfileobj(response, temporary_zip, length=1024 * 1024)
    except HTTPError as error:
        raise RuntimeError(
            f"Kaggle returned HTTP {error.code} while downloading {KAGGLE_DATASET_URL}."
        ) from error
    except (URLError, TimeoutError, OSError) as error:
        raise RuntimeError(f"Could not download the Kaggle dataset: {error}.") from error

    try:
        with zipfile.ZipFile(temporary_zip_path) as archive:
            games_member = next(
                (
                    name
                    for name in archive.namelist()
                    if Path(name).name.casefold() == "games.csv"
                ),
                None,
            )
            if games_member is None:
                raise ValueError("The Kaggle archive does not contain Games.csv.")

            with archive.open(games_member) as games_file:
                header = pd.read_csv(games_file, nrows=0)

            resolved_columns = _resolve_kaggle_columns(header)

            with archive.open(games_member) as games_file:
                games = pd.read_csv(
                    games_file,
                    usecols=list(resolved_columns.values()),
                    low_memory=False,
                )

        return _convert_kaggle_games(games, resolved_columns)
    except zipfile.BadZipFile as error:
        raise RuntimeError("The downloaded Kaggle file is not a valid ZIP archive.") from error
    finally:
        if temporary_zip_path is not None and temporary_zip_path.exists():
            temporary_zip_path.unlink()


def _load_cache(cache_path: Path) -> pd.DataFrame:
    """Read and validate a previously downloaded raw CSV cache."""

    try:
        csv_bytes = cache_path.read_bytes()
    except OSError as error:
        raise RuntimeError(f"Could not read the cache file {cache_path}: {error}") from error

    return _read_and_validate_raw_csv(csv_bytes, f"local cache {cache_path}")


def _save_cache(dataframe: pd.DataFrame, cache_path: Path) -> None:
    """Save a downloaded raw dataframe atomically as the local cache."""

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = cache_path.with_suffix(cache_path.suffix + ".tmp")

    try:
        dataframe.to_csv(temporary_path, index=False)
        temporary_path.replace(cache_path)
    except OSError as error:
        if temporary_path.exists():
            temporary_path.unlink()
        raise RuntimeError(f"Could not save the dataset cache {cache_path}: {error}") from error


def _load_raw_data(
    data_path: str | Path | None,
    refresh_data: bool,
    cache_path: str | Path,
    timeout: int,
) -> tuple[pd.DataFrame, str]:
    """Choose a local override, fresh Kaggle data, or a cached download."""

    if data_path is not None:
        if refresh_data:
            raise ValueError("--refresh-data cannot be combined with --data.")

        local_path = Path(data_path)
        if not local_path.exists():
            raise FileNotFoundError(f"Could not find the local dataset: {local_path}")
        raw_bytes = local_path.read_bytes()
        try:
            local_data = _read_and_validate_raw_csv(
                raw_bytes, f"local file {local_path}"
            )
            return local_data, f"local file: {local_path}"
        except ValueError as normalized_error:
            # Also allow users to pass Kaggle's unmodified Games.csv directly.
            try:
                kaggle_data = pd.read_csv(local_path, low_memory=False)
                kaggle_columns = _resolve_kaggle_columns(kaggle_data)
                return (
                    _convert_kaggle_games(kaggle_data, kaggle_columns),
                    f"local Kaggle Games.csv: {local_path}",
                )
            except Exception as kaggle_error:
                raise ValueError(
                    f"Could not interpret {local_path} as the project's normalized "
                    f"CSV or as Kaggle Games.csv. Original error: {normalized_error}; "
                    f"Kaggle-format error: {kaggle_error}"
                ) from kaggle_error

    cache_path = Path(cache_path)

    # The latest Kaggle archive is attempted first on every training run. This
    # keeps the model current while preserving the cache as an offline fallback.
    try:
        dataframe = _download_kaggle_games(timeout=timeout)
        _save_cache(dataframe, cache_path)
        source_label = "Kaggle: fresh download"
        if refresh_data:
            source_label += " (forced refresh)"
        return dataframe, source_label
    except Exception as download_error:
        if cache_path.exists():
            try:
                cached_data = _load_cache(cache_path)
                print(
                    "WARNING: Kaggle download failed. "
                    f"Using local cache at {cache_path}. Details: {download_error}"
                )
                return cached_data, f"local cache: {cache_path}"
            except Exception as cache_error:
                raise RuntimeError(
                    "The Kaggle download failed and the local cache is invalid. "
                    f"Download error: {download_error}; cache error: {cache_error}"
                ) from cache_error

        raise RuntimeError(
            "Could not download the NBA dataset from Kaggle and no usable local "
            f"cache exists at {cache_path}. Download error: {download_error}"
        ) from download_error


def normalize_games(
    raw_data: pd.DataFrame,
    *,
    exclude_neutral: bool = True,
) -> tuple[pd.DataFrame, int]:
    """
    Normalize source columns and optionally exclude neutral-site games.

    The default model is specifically a home-court model. Neutral-site games
    are therefore removed instead of being treated as ordinary home games.
    """

    resolved_columns = _resolve_columns(raw_data)
    standardized = raw_data[
        [resolved_columns[field] for field in REQUIRED_RAW_COLUMNS]
    ].copy()
    standardized.columns = REQUIRED_RAW_COLUMNS

    standardized["game_date"] = pd.to_datetime(
        standardized.pop("date"), errors="coerce"
    )
    standardized["home_team"] = standardized["home_team"].astype("string").str.strip()
    standardized["away_team"] = standardized["away_team"].astype("string").str.strip()
    standardized["home_score"] = pd.to_numeric(
        standardized.pop("home_pts"), errors="coerce"
    )
    standardized["away_score"] = pd.to_numeric(
        standardized.pop("away_pts"), errors="coerce"
    )
    standardized["home_win"] = standardized["home_win"].map(
        lambda value: _parse_binary_value(value, "home_win")
    )
    standardized["neutral"] = standardized["neutral"].map(
        lambda value: _parse_binary_value(value, "neutral")
    )

    standardized = standardized.dropna(
        subset=[
            "game_date",
            "home_team",
            "away_team",
            "home_score",
            "away_score",
            "home_win",
            "neutral",
        ]
    )
    standardized = standardized[
        (standardized["home_team"] != "")
        & (standardized["away_team"] != "")
    ].copy()

    # The source target must agree with the final score. A mismatch indicates a
    # corrupted or incorrectly interpreted dataset, so fail loudly.
    score_target = (standardized["home_score"] > standardized["away_score"]).astype(int)
    target_mismatch = standardized["home_win"].astype(int) != score_target
    if target_mismatch.any():
        mismatch_count = int(target_mismatch.sum())
        raise ValueError(
            "The normalized home_win target disagrees with the scores in "
            f"{mismatch_count} row(s)."
        )

    # NBA games should not be ties. Remove invalid ties before deduplication.
    standardized = standardized[
        standardized["home_score"] != standardized["away_score"]
    ].copy()

    neutral_games_excluded = int(standardized["neutral"].sum()) if exclude_neutral else 0
    if exclude_neutral:
        standardized = standardized[~standardized["neutral"].astype(bool)].copy()

    standardized = standardized.sort_values(
        ["game_date", "home_team", "away_team"]
    ).drop_duplicates(
        subset=["game_date", "home_team", "away_team"], keep="first"
    )
    standardized["home_win"] = standardized["home_win"].astype(int)
    standardized["target"] = standardized["home_win"]
    # Keep the old name as a compatibility alias for existing project code.
    standardized["home_team_won"] = standardized["home_win"]
    standardized = standardized.reset_index(drop=True)

    if len(standardized) < 20:
        raise ValueError(
            "The dataset contains fewer than 20 valid non-neutral games. "
            "A larger historical dataset is needed for training."
        )

    return standardized[
        [
            "game_date",
            "home_team",
            "away_team",
            "home_score",
            "away_score",
            "home_win",
            "target",
            "home_team_won",
            "neutral",
        ]
    ], neutral_games_excluded


def load_games(
    data_path: str | Path | None = None,
    *,
    refresh_data: bool = False,
    cache_path: str | Path = DEFAULT_KAGGLE_CACHE_PATH,
    timeout: int = KAGGLE_DOWNLOAD_TIMEOUT,
    exclude_neutral: bool = True,
    return_metadata: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, object]]:
    """
    Load the latest normalized games, using the cache only as fallback.

    With no ``data_path``, Kaggle is always attempted first. A local ``data_path``
    is available as an explicit testing or experimentation override.
    """

    raw_data, source = _load_raw_data(
        data_path=data_path,
        refresh_data=refresh_data,
        cache_path=cache_path,
        timeout=timeout,
    )
    games, neutral_games_excluded = normalize_games(
        raw_data,
        exclude_neutral=exclude_neutral,
    )

    metadata = {
        "data_source": source,
        "dataset_url": KAGGLE_DATASET_URL,
        "dataset_page_url": KAGGLE_DATASET_PAGE_URL,
        "cache_path": str(cache_path),
        "neutral_games_excluded": neutral_games_excluded,
        "rows_after_normalization": int(len(games)),
    }

    if return_metadata:
        return games, metadata
    return games


def save_clean_games(games: pd.DataFrame, output_path: str | Path) -> None:
    """Save normalized games as a CSV file for inspection."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    games_to_save = games.copy()
    if pd.api.types.is_datetime64_any_dtype(games_to_save["game_date"]):
        games_to_save["game_date"] = games_to_save["game_date"].dt.strftime("%Y-%m-%d")
    games_to_save.to_csv(output_path, index=False)
