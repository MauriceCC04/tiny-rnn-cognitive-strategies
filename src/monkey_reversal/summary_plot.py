"""Held-out model comparison; can also plot when PyTorch is unavailable."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_scores(metrics: dict, destination: str | Path, label: str) -> None:
    names = list(metrics)
    values = [metrics[n]["test"]["nll"] for n in names]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(names, values, color=["#595959" if n == "q" else "#3978b5" for n in names])
    ax.set_ylabel("Held-out negative log-likelihood / trial")
    ax.set_title(f"{label}: one train/validation/test split")
    ax.set_ylim(0, max(values) * 1.18)
    for i, value in enumerate(values):
        ax.text(i, value, f"{value:.3f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def plot_reversal(curve: dict, destination: str | Path,
                  label: str, model_name: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 3.8))
    x = curve["offsets"]
    for key, color, caption in (("observed", "#262626", "Observed choices"),
                                ("simulated", "#3978b5", f"Simulated {model_name}")):
        series = curve[key]
        ax.plot(x, series["mean"], color=color, label=caption, linewidth=2)
        ax.fill_between(x, series["ci_low"], series["ci_high"],
                        color=color, alpha=0.16)
    ax.axvline(0, linestyle="--", color="gray", linewidth=1)
    ax.set(xlabel="Trials relative to reward reversal",
           ylabel="P(choose initially better action)", ylim=(0, 1),
           title=f"{label}: {curve['n_test_blocks']} held-out blocks")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(destination, dpi=180)
    plt.close(fig)
