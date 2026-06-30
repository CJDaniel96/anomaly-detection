"""Convenience entry point so the CLI also runs via ``uv run main.py ...``.

The real implementation lives in :mod:`anomaly_cli`. Prefer the installed
``anomaly-detect`` console script or ``python -m anomaly_cli`` in normal use.
"""

from anomaly_cli.cli import main

if __name__ == "__main__":
    main()
