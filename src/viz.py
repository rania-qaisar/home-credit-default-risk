import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from .config import FIG_DIR

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 140, "axes.titleweight": "bold"})


def save(fig, name):
    """Save a figure into reports/figures (used by the PDF report) and show it."""
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight")
    plt.show()
