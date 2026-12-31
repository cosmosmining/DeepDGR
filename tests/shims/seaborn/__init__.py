"""Test-only stand-in for seaborn, used by tests/ when the real package is missing (see README, "Tests").

util.py imports seaborn at module level but only its plotting helpers call it, and no test calls
them. Every function here raises, so a test that reaches real plotting code fails loudly instead of
drawing nothing. Install the real package (requirements.txt) for plotting."""


def _missing(*args, **kwargs):
    raise RuntimeError("seaborn stand-in from tests/shims: install seaborn to plot")


heatmap = set_style = set_theme = set_context = scatterplot = lineplot = _missing
