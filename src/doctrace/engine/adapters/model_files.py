"""Model files are downloaded once by `make models`; loading never falls back to the network."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

DOWNLOAD_HINT = "run `make models` to download them"


def require_downloaded(directory: Path) -> None:
    """Raise a `FileNotFoundError` that says how to fix it when `directory` is missing."""
    if not directory.is_dir():
        msg = f"model files not found in {directory}: {DOWNLOAD_HINT}"
        raise FileNotFoundError(msg)
