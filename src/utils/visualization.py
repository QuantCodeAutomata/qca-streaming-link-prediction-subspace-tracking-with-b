"""
Visualization utilities for streaming BGU experiments.

All plots use matplotlib + seaborn for a consistent publication-quality style.
Every figure is saved to results/{exp_id}/ before display.
"""

from __future__ import annotations
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless execution
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path
from typing import Optional


sns.set_theme(style="whitegrid", palette="deep")
_COLORS = sns.color_palette("deep")
_METHOD_COLOR = {"BGU": _COLORS[0], "RPI": _COLORS[1],
                 "Brand": _COLORS[2], "BHU": _COLORS[3],
                 "zgebrd": _COLORS[4]}


def _save(fig: plt.Figure, path: Path, dpi: int = 150) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz] saved → {path}")


# ---------------------------------------------------------------------------
# Experiment 1: Figure-4-style plots
# ---------------------------------------------------------------------------

def plot_exp1_runtime(
    ranks: list[int],
    runtimes: dict[str, list[float]],
    dataset: str,
    out_dir: Path,
) -> None:
    """
    Figure-4 (left): Total runtime vs rank for BGU and RPI.

    Parameters
    ----------
    ranks    : list of rank values tested
    runtimes : {'BGU': [...], 'RPI': [...]} total runtime (seconds) per rank
    dataset  : 'Flickr' or 'Slashdot'
    out_dir  : directory for saving the figure
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    for method, rt in runtimes.items():
        ax.plot(ranks, rt, marker="o", label=method,
                color=_METHOD_COLOR.get(method))
    ax.set_xlabel("Rank r", fontsize=12)
    ax.set_ylabel("Total runtime (s)", fontsize=12)
    ax.set_title(f"Exp 1 — Runtime vs Rank ({dataset})", fontsize=13)
    ax.legend()
    _save(fig, out_dir / f"exp1_runtime_{dataset.lower()}.png")


def plot_exp1_error(
    ranks: list[int],
    errors: dict[str, list[float]],
    dataset: str,
    out_dir: Path,
) -> None:
    """
    Figure-4 (right): Cumulative tracking error vs rank for BGU and RPI.
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    for method, err in errors.items():
        ax.semilogy(ranks, err, marker="s", label=method,
                    color=_METHOD_COLOR.get(method))
    ax.set_xlabel("Rank r", fontsize=12)
    ax.set_ylabel("Cumulative |‖A‖_F − ‖B‖_F|", fontsize=12)
    ax.set_title(f"Exp 1 — Tracking Error vs Rank ({dataset})", fontsize=13)
    ax.legend()
    _save(fig, out_dir / f"exp1_error_{dataset.lower()}.png")


def plot_exp1_combined(
    ranks: list[int],
    runtimes: dict[str, list[float]],
    errors: dict[str, list[float]],
    dataset: str,
    out_dir: Path,
) -> None:
    """Combined Figure-4 style: two subplots side-by-side."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    for method in runtimes:
        ax1.plot(ranks, runtimes[method], marker="o", label=method,
                 color=_METHOD_COLOR.get(method))
    ax1.set_xlabel("Rank r")
    ax1.set_ylabel("Total runtime (s)")
    ax1.set_title(f"Runtime — {dataset}")
    ax1.legend()

    for method in errors:
        ax2.semilogy(ranks, errors[method], marker="s", label=method,
                     color=_METHOD_COLOR.get(method))
    ax2.set_xlabel("Rank r")
    ax2.set_ylabel("|‖A‖_F − ‖B‖_F| (cumulative)")
    ax2.set_title(f"Tracking Error — {dataset}")
    ax2.legend()

    fig.suptitle(f"Experiment 1: BGU vs RPI ({dataset})", fontsize=14)
    fig.tight_layout()
    _save(fig, out_dir / f"exp1_combined_{dataset.lower()}.png")


# ---------------------------------------------------------------------------
# Experiment 2: Figure-5-style plots
# ---------------------------------------------------------------------------

def plot_exp2_residual_trace(
    steps: list[int],
    residuals: dict[str, list[float]],
    out_dir: Path,
) -> None:
    """
    Figure-5 (top): Residual trace over 2000 updates for BGU and Brand SVD.
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    for method, res in residuals.items():
        ax.plot(steps, res, label=method, alpha=0.8,
                color=_METHOD_COLOR.get(method))
    ax.set_xlabel("Update step h", fontsize=12)
    ax.set_ylabel("|‖A_h‖_F − ‖B_h‖_F|", fontsize=12)
    ax.set_title("Exp 2 — Residual Trace: BGU vs Brand SVD (MovieLens 32M)", fontsize=13)
    ax.legend()
    _save(fig, out_dir / "exp2_residual_trace.png")


def plot_exp2_runtime_bar(
    runtimes: dict[str, float],
    out_dir: Path,
) -> None:
    """
    Figure-5 (bottom): Bar chart of total runtime for BGU vs Brand.
    """
    fig, ax = plt.subplots(figsize=(5, 4))
    methods = list(runtimes.keys())
    times = [runtimes[m] for m in methods]
    bars = ax.bar(methods, times,
                  color=[_METHOD_COLOR.get(m, "gray") for m in methods])
    ax.set_ylabel("Total runtime (s)", fontsize=12)
    ax.set_title("Exp 2 — Total Runtime: BGU vs Brand SVD", fontsize=13)
    for bar, t in zip(bars, times):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{t:.2f}s", ha="center", va="bottom", fontsize=10)
    _save(fig, out_dir / "exp2_runtime_bar.png")


def plot_exp2_per_update_runtime(
    steps: list[int],
    per_update_times: dict[str, list[float]],
    out_dir: Path,
) -> None:
    """Per-update runtime trace for BGU vs Brand SVD."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for method, times in per_update_times.items():
        ax.plot(steps, times, label=method, alpha=0.7,
                color=_METHOD_COLOR.get(method))
    ax.set_xlabel("Update step h")
    ax.set_ylabel("Per-update runtime (s)")
    ax.set_title("Exp 2 — Per-update Runtime: BGU vs Brand SVD")
    ax.legend()
    _save(fig, out_dir / "exp2_per_update_runtime.png")


# ---------------------------------------------------------------------------
# Experiment 3: Figure-6-style Dolan-Moré performance profile
# ---------------------------------------------------------------------------

def plot_exp3_dolan_more(
    profiles: dict[str, np.ndarray],
    out_dir: Path,
) -> None:
    """
    Figure-6: Dolan-Moré performance profile for BHU, BGU, zgebrd.

    Parameters
    ----------
    profiles : output of metrics.dolan_more_profile — dict with 'tau' key
               and per-solver arrays of rho(τ) values.
    out_dir  : output directory.
    """
    tau = profiles["tau"]
    fig, ax = plt.subplots(figsize=(7, 5))
    for method in ("BGU", "BHU", "zgebrd"):
        if method in profiles:
            ax.semilogx(tau, profiles[method], label=method,
                        color=_METHOD_COLOR.get(method), lw=2)
    ax.set_xlabel("Performance ratio τ", fontsize=12)
    ax.set_ylabel("Fraction of problems ρ(τ)", fontsize=12)
    ax.set_title("Exp 3 — Dolan-Moré Performance Profile", fontsize=13)
    ax.set_ylim(0, 1.05)
    ax.legend()
    _save(fig, out_dir / "exp3_dolan_more.png")


def plot_exp3_runtime_scatter(
    matrix_names: list[str],
    runtimes: dict[str, list[float]],
    out_dir: Path,
) -> None:
    """
    Scatter plot of per-matrix runtimes for BHU, BGU, and zgebrd.
    """
    x = list(range(len(matrix_names)))
    fig, ax = plt.subplots(figsize=(12, 5))
    for method in ("BGU", "BHU", "zgebrd"):
        if method in runtimes:
            ax.scatter(x, runtimes[method], label=method, s=40,
                       color=_METHOD_COLOR.get(method), zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(matrix_names, rotation=90, fontsize=7)
    ax.set_ylabel("Runtime (s)")
    ax.set_title("Exp 3 — Per-matrix Runtime: BGU vs BHU vs zgebrd")
    ax.set_yscale("log")
    ax.legend()
    fig.tight_layout()
    _save(fig, out_dir / "exp3_runtime_scatter.png")


def plot_exp3_residual_scatter(
    matrix_names: list[str],
    residuals: dict[str, list[float]],
    out_dir: Path,
) -> None:
    """
    Scatter plot of per-matrix residuals for BHU, BGU, and zgebrd.
    """
    x = list(range(len(matrix_names)))
    fig, ax = plt.subplots(figsize=(12, 5))
    for method in ("BGU", "BHU", "zgebrd"):
        if method in residuals:
            ax.scatter(x, residuals[method], label=method, s=40,
                       color=_METHOD_COLOR.get(method), zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(matrix_names, rotation=90, fontsize=7)
    ax.set_ylabel("|‖A^+‖_F − ‖B^+‖_F|")
    ax.set_title("Exp 3 — Per-matrix Residual: BGU vs BHU vs zgebrd")
    ax.set_yscale("symlog", linthresh=1e-16)
    ax.legend()
    fig.tight_layout()
    _save(fig, out_dir / "exp3_residual_scatter.png")
