"""Finds the stocks, strategy and thesis: the private folder, the droids' own files, or examples.

In order: the folder that ``T2_CONFIG_DIR`` names; or else the files in t2-d2's and t2-k2's
``config/`` with this app's macro thesis, while either droid still has them; or else the made-up
files in ``examples/``. ``t2config.py`` finds the folder.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .config import Settings
from .configs import D2_STOCKS_FILE, D2_STRATEGY_FILE, K2_STRATEGY_FILE, ConfigReadError
from .t2config import (
    SETTING,
    STOCKS,
    STRATEGY,
    THESIS,
    ConfigFolder,
    ConfigFolderError,
    find_config,
)

# This app's own folder: the checkout that holds src/ and examples/.
APP_DIR = Path(__file__).resolve().parents[2]
OWN_THESIS = Path("theses/macro/core.md")


@dataclass(frozen=True)
class Source:
    """Where a run's configuration comes from.

    Attributes:
        stocks: The stocks file.
        thesis: The macro thesis.
        d2: What ``load_d2`` reads: the folder, or t2-d2's directory.
        k2: What ``load_k2`` reads: the folder, or t2-k2's directory.
        folder: The configuration folder, or ``None`` for the droids' own files.
        notes: Anything the operator should be told.
    """

    stocks: Path
    thesis: Path
    d2: Path | ConfigFolder
    k2: Path | ConfigFolder
    folder: ConfigFolder | None = None
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, object]:
        """What the run report records."""
        if self.folder is None:
            return {"folder": "config", "example": False, "commit": None}
        return self.folder.summary()


def find_source(settings: Settings, app_dir: Path = APP_DIR) -> Source:
    """Find the configuration for a run.

    Raises:
        ConfigReadError: If the folder that was asked for, or a file in it, is missing, or if two
            settings name the same thing.
    """
    single = {"STOCKS_FILE": settings.stocks_file, "MACRO_THESIS_FILE": settings.macro_thesis_file}
    if settings.t2_config_dir:
        clash = [name for name, value in single.items() if value is not None]
        if clash:
            raise ConfigReadError(f"set {SETTING} or {' and '.join(clash)}, not both")
    else:
        d2_dir, k2_dir = settings.d2_dir, settings.k2_dir
        own = (d2_dir / D2_STOCKS_FILE, d2_dir / D2_STRATEGY_FILE, k2_dir / K2_STRATEGY_FILE)
        if any(single.values()) or any(path.exists() for path in own):
            return Source(
                stocks=settings.stocks_file or d2_dir / D2_STOCKS_FILE,
                thesis=settings.macro_thesis_file or OWN_THESIS,
                d2=d2_dir,
                k2=k2_dir,
            )

    try:
        folder = find_config(app_dir, settings.t2_config_dir, (STOCKS, STRATEGY, THESIS))
    except ConfigFolderError as exc:
        raise ConfigReadError(str(exc)) from exc
    notes = []
    if folder.is_example:
        notes.append("These are the made-up example stocks, strategy and thesis, not yours.")
    if folder.unused:
        notes.append(f"A {folder.unused.name} folder exists but isn't used; set {SETTING}.")
    return Source(folder.file(STOCKS), folder.file(THESIS), folder, folder, folder, notes)
