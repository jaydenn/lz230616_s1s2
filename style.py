"""Shared matplotlib style for the figures (non-interactive backend, serif fonts, inward ticks)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 15,
    "axes.labelsize": 17,
    "legend.fontsize": 12,
    "axes.linewidth": 1.1,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 7, "ytick.major.size": 7,
    "xtick.minor.size": 3.5, "ytick.minor.size": 3.5,
    "xtick.minor.visible": True, "ytick.minor.visible": True,
    "xtick.major.pad": 7, "ytick.major.pad": 6,
})
BLUE, RED, ORANGE, GREEN = "#2a5cc4", "#c0282d", "#e08a1e", "#2e8b57"
