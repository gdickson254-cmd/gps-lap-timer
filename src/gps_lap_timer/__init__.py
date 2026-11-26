"""GPS lap timer: turn a Garmin GPS activity into motocross-style lap timing."""

from pathlib import Path


def main() -> None:
    """Launch the browser app (`uv run gps-lap-timer`)."""
    import sys

    from streamlit.web import cli

    app = Path(__file__).with_name("app.py")
    sys.argv = ["streamlit", "run", str(app), *sys.argv[1:]]
    sys.exit(cli.main())
