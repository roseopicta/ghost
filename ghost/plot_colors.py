"""
Author: Emilie Gillet (emilie.gillet@lkb.upmc.fr)
License: MIT
Description: Colors, color cycle and colormaps for plots
"""

import matplotlib as mpl
from cycler import cycler

PURPLE = "#540D8C"
FUCHSIA = "#B82370"
PURPLE_DARK = "#3F0669"
FUCHSIA_DARK = "#8A1254"
BLUE = "#1247b3"
BLUE_DARK = "#224fa8"
PINK = "#ff006a"
PINK_DARK = "#801944"

_tab10 = mpl.colormaps["tab10"].colors

PALETTE = [PURPLE, FUCHSIA, *(_tab10[i] for i in (3, 1, 0, 9, 2, 8, 7))]
CYCLER = cycler(color=PALETTE)


def _colormap(name, colors):
    return mpl.colors.LinearSegmentedColormap.from_list(name, colors, N=256)


DIVERGING_COLORMAP_BLUE_PINK = _colormap(
    "diverging_blue_pink", [BLUE_DARK, BLUE, "#ffffff", PINK, PINK_DARK]
)
FIRE_COLORMAP = _colormap("fire", [PURPLE, FUCHSIA, "#ff0000", "#ff8000"])
