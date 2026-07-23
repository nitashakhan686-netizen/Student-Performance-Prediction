"""Shared helpers used across the pipeline — currently just plotting conventions."""

import matplotlib.pyplot as plt
import seaborn as sns

# Two-category palette for Pass/Fail: blue vs red (opposite poles on a diverging
# scale), chosen over a green/red "status" pairing to avoid the red-green
# colorblindness confusion that pairing risks. Always shown with text labels/
# legends alongside color, never color alone.
PASS_COLOR = "#2a78d6"
FAIL_COLOR = "#e34948"
RESULT_PALETTE = {0: FAIL_COLOR, 1: PASS_COLOR}
RESULT_LABELS = {0: "Fail", 1: "Pass"}

# Correlations range [-1, 1] with a meaningful zero midpoint — a diverging
# colormap (not sequential) is the correct choice.
DIVERGING_CMAP = "coolwarm"

# Confusion matrices are non-negative counts (no meaningful "negative" side),
# so a single-hue sequential colormap is correct here, not diverging.
SEQUENTIAL_CMAP = "Blues"

# Three well-separated hues for overlaying the 3 models' ROC curves — blue,
# orange, violet are distinguishable under common colorblindness types
# (unlike e.g. red/green), and stay fixed per model name rather than cycling.
MODEL_PALETTE = {
    "Decision Tree": "#eb6834",
    "Random Forest": "#4a3aa7",
    "Logistic Regression": "#2a78d6",
}


def set_plot_style() -> None:
    """Apply one consistent, minimal style to every notebook figure."""
    sns.set_style("whitegrid")
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["figure.dpi"] = 100
