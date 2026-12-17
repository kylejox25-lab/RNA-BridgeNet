"""Plot OOF scores and model error correlations."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save(fig, path):
    fig.savefig(path, dpi=170, bbox_inches="tight")
    plt.close(fig)


def plot_analysis(out, scores, corr):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), layout="constrained",
                             gridspec_kw={"width_ratios": [1.35, 1, 1, 1]})
    ax = axes[0]
    values = scores.MCRMSE
    colors = dict(mean="#999999", ridge="#0a8171", ridge_xgb="#df843b", kmeans_ridge="#754898",
                  kmeans_ridge_xgb="#af485e")
    ax.barh(scores.index, values, color=[colors.get(name, "#6389ac") for name in scores.index])
    ax.invert_yaxis()
    ax.set_title("Clean MCRMSE (lower is better)")
    ax.set_xlim(0, max(values.max() * 1.4, .001))
    for i, value in enumerate(values):
        ax.text(value, i, f" {value:.4f}", va="center", fontsize=9)
    for ax, (name, data) in zip(axes[1:], corr.items()):
        ax.imshow(data, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set(xticks=range(len(data)), xticklabels=data.columns, yticks=range(len(data)),
               yticklabels=data.index, title=f"{name}\nError correlation")
        for (i, j), value in np.ndenumerate(data.values):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                    color="white" if abs(value) > .55 else "#162637")
    save(fig, out / "analysis.png")
