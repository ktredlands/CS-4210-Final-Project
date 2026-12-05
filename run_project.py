"""
Run the complete NBA prediction project with one command.

This script creates the project's virtual environment when needed, installs the
dependencies, trains the model, evaluates it, and starts the Streamlit
graphical interface.

Run it from any directory with:

    python run_project.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
VENV_DIRECTORY = PROJECT_ROOT / ".venv"
REQUIREMENTS_FILE = PROJECT_ROOT / "requirements.txt"


def virtual_environment_python() -> Path:
    """Return the Python executable inside the project virtual environment."""

    if sys.platform == "win32":
        return VENV_DIRECTORY / "Scripts" / "python.exe"
    return VENV_DIRECTORY / "bin" / "python"


def run_command(command: list[str], description: str) -> None:
    """Run a command from the project root and stop if it fails."""

    print(f"\n=== {description} ===", flush=True)
    completed = subprocess.run(command, cwd=PROJECT_ROOT)

    if completed.returncode != 0:
        command_text = " ".join(command)
        raise SystemExit(
            f"\nThe following step failed with exit code "
            f"{completed.returncode}:\n{command_text}"
        )


def create_virtual_environment() -> Path:
    """Create the virtual environment if it does not already exist."""

    environment_python = virtual_environment_python()

    if not environment_python.exists():
        run_command(
            [sys.executable, "-m", "venv", str(VENV_DIRECTORY)],
            "Creating the project virtual environment",
        )

    return environment_python


def main() -> None:
    """Execute the complete train, evaluate, and GUI workflow."""

    if not REQUIREMENTS_FILE.exists():
        raise SystemExit(
            f"Could not find requirements.txt in {PROJECT_ROOT}. "
            "Run this script from inside the project folder."
        )

    environment_python = create_virtual_environment()

    # This is safe to run repeatedly: pip installs missing packages while
    # leaving already-installed compatible packages in place. Avoiding a
    # forced pip upgrade also lets later runs use the cached dataset when the
    # internet is temporarily unavailable.
    run_command(
        [
            str(environment_python),
            "-m",
            "pip",
            "install",
            "-r",
            str(REQUIREMENTS_FILE),
        ],
        "Installing project dependencies",
    )

    run_command(
        [
            str(environment_python),
            "-m",
            "compileall",
            "-q",
            "src",
            "app.py",
            "run_project.py",
        ],
        "Checking Python syntax",
    )
    run_command(
        [
            str(environment_python),
            "src/train_model.py",
            "--refresh-data",
        ],
        "Downloading data and training the models",
    )
    run_command(
        [str(environment_python), "src/evaluate_model.py"],
        "Evaluating the selected model",
    )
    print(
        "\n=== Starting the graphical interface ===\n"
        "Choose the home team, away team, and date in the browser.\n"
        "The browser should open at http://localhost:8501.\n"
        "Press Ctrl+C in this terminal to stop Streamlit.",
        flush=True,
    )
    run_command(
        [str(environment_python), "-m", "streamlit", "run", "app.py"],
        "Launching Streamlit",
    )


if __name__ == "__main__":
    main()
