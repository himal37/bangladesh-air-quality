"""Colour themes for every chart. To switch the whole project, change DEFAULT.

Each set of three main colours was checked for red-green and blue-yellow colour blindness.
"""
DEFAULT = "violet"

LIGHT = {"paper": "#ffffff", "ink": "#191919", "muted": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2"}
ORANGES = ["#fff5ea", "#fbd9b0", "#f0a757", "#d97706", "#98500a", "#5a2d08"]
THEMES = {
    # first: PM2.5 and forecasts. second: NO2 and ground stations. third: the other group. pale: ranges.
    # first_map and second_map run from low to high values.
    "violet": {**LIGHT, "first": "#5b4bc4", "second": "#d97706", "third": "#0e9f8e", "pale": "#d6d0f5",
               "first_map": ["#f4f2fd", "#d6d0f5", "#a99de6", "#7868d3", "#4a3ba8", "#271c6b"], "second_map": ORANGES},
    "teal": {**LIGHT, "first": "#008a79", "second": "#c2410c", "third": "#7c5cc4", "pale": "#bfe5df",
             "first_map": ["#edf8f6", "#bfe5df", "#74c4b8", "#1f9e90", "#04695e", "#033c36"],
             "second_map": ["#fdf1ec", "#f6cdbb", "#e8936f", "#c2410c", "#842b08", "#4c1805"]},
    "blue": {**LIGHT, "first": "#257de0", "second": "#f47230", "third": "#00b894", "pale": "#cce3fd",
             "first_map": ["#eef5fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"],
             "second_map": ["#fff4ee", "#fcd3bf", "#f8a277", "#f47230", "#b64a12", "#6b2a08"]},
    "dark": {"paper": "#15191f", "ink": "#f2f2f2", "muted": "#a9b0ba", "grid": "#2b313a", "axis": "#4a525e",
             "first": "#1fa295", "second": "#dd6b45", "third": "#9a80e6", "pale": "#1d4a48",
             "first_map": ["#1c2a2e", "#1d4a48", "#1d7a71", "#1fa295", "#6fd0c4", "#d3f5ef"],
             "second_map": ["#2a2322", "#55301f", "#96482d", "#dd6b45", "#f2a98e", "#fde5db"]},
}


def style(name=DEFAULT):
    """Matplotlib settings for a theme."""
    t = THEMES[name]
    return {"font.family": "DejaVu Sans", "font.size": 10, "text.color": t["ink"], "axes.labelcolor": t["muted"], "axes.titlecolor": t["ink"],
            "xtick.color": t["muted"], "ytick.color": t["muted"], "axes.edgecolor": t["axis"], "axes.facecolor": t["paper"],
            "figure.facecolor": t["paper"], "savefig.facecolor": t["paper"], "grid.color": t["grid"], "grid.linewidth": 0.8,
            "axes.grid": True, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
            "xtick.major.size": 0, "ytick.major.size": 0}
