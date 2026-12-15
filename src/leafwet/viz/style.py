"""Figure style shared by the EDA and the report (validated palette, recessive chrome).

Colour follows the entity, never its rank: each climate group always gets the same hue
(:data:`CLIMATE_COLORS`, slots 1–7 of the validated categorical palette in fixed order, grey for
stations outside the typology). The 7-hue set passes the colour-vision checks on adjacent pairs;
four hues are below 3:1 contrast on white, so every per-climate figure is paired with a table or
direct labels. Magnitudes use one blue ramp (:data:`SEQUENTIAL_CMAP`); signed values use the
blue ↔ red diverging map with a grey midpoint (:data:`DIVERGING_CMAP`).

Figures are saved as PDF (vector, for LaTeX) under ``report/figures/<topic>/``.
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from leafwet.utils.paths import resolve_repo_path

CATEGORICAL = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#f2a600",
    "#ee7fac",
    "#008a17",
    "#6a4ce2",
    "#ec4647",
)
"""Validated categorical palette (light mode), fixed order: blue, orange, aqua, yellow, magenta,
green, violet, red."""

OUTSIDE_COLOR = "#9c9c9c"
"""Neutral grey for stations outside the climate typology."""

CLIMATE_ORDER = ("1", "2", "3", "4", "5", "7", "8", "outside")
"""Display order of the climate groups."""

CLIMATE_NAMES = {
    "1": "1 Montagne",
    "2": "2 Semi-continental",
    "3": "3 Océanique dégradé",
    "4": "4 Océanique altéré",
    "5": "5 Océanique franc",
    "7": "7 Sud-Ouest",
    "8": "8 Méditerranéen",
    "outside": "Outside (overseas, Corsica)",
}
"""Readable labels of the climate groups."""

CLIMATE_COLORS = {
    **{group: CATEGORICAL[i] for i, group in enumerate(CLIMATE_ORDER[:-1])},
    "outside": OUTSIDE_COLOR,
}
"""Fixed hue of each climate group."""

INK = "#191919"
"""Primary text colour."""

INK_SECONDARY = "#666666"
"""Axis ticks, axis titles, legends."""

GRID = "#e7e7e7"
"""Hairline gridlines."""

AXIS = "#c2c2c2"
"""Baseline and axis lines."""

SEQUENTIAL_STEPS = ("#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e")
"""Blue ramp, light → dark."""

SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list("leafwet_blue", SEQUENTIAL_STEPS)
"""Sequential colour map for magnitudes (heatmaps)."""

DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "leafwet_diverging", ("#1757ac", "#84b9f3", "#efefef", "#f08a8b", "#b3262a")
)
"""Blue ↔ red diverging map with a neutral grey midpoint (signed values, correlations)."""

LINE_WIDTH = 2.0
"""Width of data lines."""

MARKER_SIZE = 8.0
"""Area of scatter markers (points squared)."""

FIGURE_DIR = Path("report/figures")
"""Root of the generated figures (relative to the repository root)."""

FIGURE_FORMAT = "pdf"
"""File format of saved figures (vector, for LaTeX)."""


def apply_style() -> None:
    """Set the matplotlib defaults: sans text, hairline solid grid, thin marks, no top/right box."""
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelcolor": INK_SECONDARY,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.prop_cycle": mpl.cycler(color=list(CATEGORICAL)),
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "text.color": INK,
            "legend.frameon": False,
            "legend.labelcolor": INK_SECONDARY,
            "lines.linewidth": LINE_WIDTH,
            "figure.dpi": 110,
            "figure.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def climate_color(group: str) -> str:
    """Hue of a climate group.

    Args:
        group: Climate group (``"1"`` … ``"8"`` or ``"outside"``).

    Returns:
        Hex colour.
    """
    return CLIMATE_COLORS.get(str(group), OUTSIDE_COLOR)


def save_figure(fig: Figure, name: str, topic: str = "eda") -> Path:
    """Save a figure under ``report/figures/<topic>/<name>.pdf`` (generated, never edited).

    Args:
        fig: Figure to save.
        name: File name without extension (e.g. ``"04_target_distribution"``).
        topic: Sub-folder of ``report/figures``.

    Returns:
        Path of the saved file.
    """
    folder = resolve_repo_path(FIGURE_DIR) / topic
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.{FIGURE_FORMAT}"
    fig.savefig(path)
    return path


def new_figure(width: float = 8.0, height: float = 4.0, **kwargs: object) -> tuple:
    """Create a figure with the project style applied.

    Args:
        width: Width in inches.
        height: Height in inches.
        **kwargs: Passed to ``plt.subplots`` (e.g. ``nrows``, ``ncols``, ``sharex``).

    Returns:
        ``(figure, axes)`` as returned by ``plt.subplots``.
    """
    apply_style()
    return plt.subplots(figsize=(width, height), **kwargs)


__all__ = [
    "CATEGORICAL",
    "CLIMATE_COLORS",
    "CLIMATE_NAMES",
    "CLIMATE_ORDER",
    "DIVERGING_CMAP",
    "SEQUENTIAL_CMAP",
    "apply_style",
    "climate_color",
    "new_figure",
    "save_figure",
]
