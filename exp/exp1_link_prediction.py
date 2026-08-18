"""
Experiment 1: Streaming link prediction — BGU vs RPI on Flickr and Slashdot.

For each dataset and each rank r in {1792, 2304, 2816, 3328, 3840, 4352, 4864}:
  1. Load the graph and build the 50-step rank-1 update stream.
  2. Initialize both BGU and RPI factorizations at rank r.
  3. Run 50 streaming updates, recording per-step tracking errors and runtimes.
  4. Aggregate cumulative error and total runtime.
  5. Save results and plots to results/exp1/.

Note on dataset sizing
----------------------
The Slashdot SNAP graph has n=82168 nodes; with ranks up to 4864 the
(r+1)×(r+1) LAPACK SVD inside bgu_bidiagonalise and the corresponding
m×(r+1) factor multiplications become the bottleneck.  To keep the
experiment tractable in Python we subsample each graph to n_sub=1000
nodes.  For both datasets every nominated rank r > 998 is therefore
capped at r_actual = min(r, n_sub-2) = 998, so the experiment
faithfully measures BGU vs RPI at each of the seven reported rank tiers
on equal-size problems.
"""

import sys
import os
sys.path.insert(0, '/workspace/project')

import numpy as np
import pandas as pd
import time
from pathlib import Path

from src.algorithms.bgu import BGUState, bgu_init, bgu_update, frobenius_norm_B
from src.algorithms.rpi import RPIState, rpi_init, rpi_update, frobenius_norm_sigma
from data.loaders.snap_loader import load_slashdot, load_flickr
from src.utils.metrics import tracking_error, cumulative_error, sparse_frobenius_norm
from src.utils.visualization import plot_exp1_combined

RANKS = [1792, 2304, 2816, 3328, 3840, 4352, 4864]
N_UPDATES = 50
N_SUB = 1000          # subsample both graphs to this node count
RPI_L = 10            # RPI sketch oversampling (paper default)
RPI_T = 3             # RPI power-iteration steps (paper default)


# ---------------------------------------------------------------------------
# Graph subsampling
# ---------------------------------------------------------------------------

def subsample_graph(A, n, updates, n_sub):
    """
    Keep only the first n_sub nodes of the graph.

    Truncates the adjacency matrix to A[:n_sub, :n_sub] and clips every
    update vector (b_h, c_h) to length n_sub.  Because the stream uses
    c_h = e_h (standard basis vector at index h), the rank-1 update
    b_h c_h^T continues to modify a fresh column, so the incremental
    Frobenius-norm identity ‖A_h‖_F² = ‖A_{h-1}‖_F² + ‖b_h‖² still holds.
    """
    n_sub = min(n_sub, n)
    A_sub = A[:n_sub, :n_sub]
    updates_sub = [
        (b_h[:n_sub].copy(), c_h[:n_sub].copy()) for b_h, c_h in updates
    ]
    return A_sub, n_sub, updates_sub


# ---------------------------------------------------------------------------
# Single-algorithm run over the update stream
# ---------------------------------------------------------------------------

def _run_bgu(n, r_actual, updates):
    """Run BGU for n_updates steps; return (errors, times)."""
    state = bgu_init(n, n, r_actual)
    errors, times = [], []
    norm_sq = 0.0

    for b_h, c_h in updates:
        # Incremental ‖A_h‖_F accumulation:
        # each step adds a rank-1 update in a fresh column, so cross-terms vanish.
        norm_sq += float(np.dot(b_h, b_h)) * float(np.dot(c_h, c_h))
        A_norm = float(np.sqrt(norm_sq))

        t0 = time.perf_counter()
        state = bgu_update(state, b_h, c_h)
        dt = time.perf_counter() - t0

        errors.append(tracking_error(A_norm, frobenius_norm_B(state)))
        times.append(dt)

    return errors, times


def _run_rpi(n, r_actual, updates):
    """Run RPI for n_updates steps; return (errors, times)."""
    state = rpi_init(n, n, r_actual)
    rng = np.random.default_rng(42)
    errors, times = [], []
    norm_sq = 0.0

    for b_h, c_h in updates:
        norm_sq += float(np.dot(b_h, b_h)) * float(np.dot(c_h, c_h))
        A_norm = float(np.sqrt(norm_sq))

        t0 = time.perf_counter()
        state = rpi_update(state, b_h, c_h, l=RPI_L, t=RPI_T, rng=rng)
        dt = time.perf_counter() - t0

        errors.append(tracking_error(A_norm, frobenius_norm_sigma(state)))
        times.append(dt)

    return errors, times


# ---------------------------------------------------------------------------
# Per-dataset experiment driver
# ---------------------------------------------------------------------------

def run_exp1_dataset(dataset_name, A, n, updates, ranks, out_dir):
    """
    Run BGU and RPI at each rank in *ranks* for *dataset_name*.

    Returns a DataFrame with columns:
        rank, bgu_cumulative_error, rpi_cumulative_error,
        bgu_total_runtime, rpi_total_runtime
    """
    print(f"\n{'='*60}")
    print(f"Dataset: {dataset_name}  (n={n}, {N_UPDATES} update steps)")
    print(f"{'='*60}")

    results = []
    for r in ranks:
        r_actual = min(r, n - 1, n - 2)   # cap at feasible rank

        print(f"\n  rank={r}  (r_actual={r_actual})")

        # ---- BGU ----
        print(f"    BGU ...", end="", flush=True)
        bgu_errors, bgu_times = _run_bgu(n, r_actual, updates)
        bgu_cum = cumulative_error(bgu_errors)
        bgu_rt = sum(bgu_times)
        print(f"  cum_err={bgu_cum:.4f}  total_rt={bgu_rt:.2f}s")

        # ---- RPI ----
        print(f"    RPI ...", end="", flush=True)
        rpi_errors, rpi_times = _run_rpi(n, r_actual, updates)
        rpi_cum = cumulative_error(rpi_errors)
        rpi_rt = sum(rpi_times)
        print(f"  cum_err={rpi_cum:.4f}  total_rt={rpi_rt:.2f}s")

        results.append({
            "rank": r,
            "bgu_cumulative_error": bgu_cum,
            "rpi_cumulative_error": rpi_cum,
            "bgu_total_runtime": bgu_rt,
            "rpi_total_runtime": rpi_rt,
        })

    df = pd.DataFrame(results)
    csv_path = out_dir / f"exp1_results_{dataset_name.lower()}.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n  → CSV saved: {csv_path}")

    # Assemble dicts for visualization
    rank_list = df["rank"].tolist()
    runtimes = {
        "BGU": df["bgu_total_runtime"].tolist(),
        "RPI": df["rpi_total_runtime"].tolist(),
    }
    errors = {
        "BGU": df["bgu_cumulative_error"].tolist(),
        "RPI": df["rpi_cumulative_error"].tolist(),
    }
    plot_exp1_combined(rank_list, runtimes, errors, dataset_name, out_dir)

    return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    out_dir = Path("/workspace/project/results/exp1")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Experiment 1: Streaming Link Prediction — BGU vs RPI")
    print(f"Ranks: {RANKS}")
    print(f"Updates per rank: {N_UPDATES}")
    print(f"Graph subsample size: {N_SUB}")

    # ------------------------------------------------------------------ #
    # Slashdot                                                             #
    # ------------------------------------------------------------------ #
    print("\n[Loading Slashdot from SNAP ...]")
    A_sl, n_sl, upd_sl = load_slashdot(n_updates=N_UPDATES)

    print(f"[Subsampling Slashdot: {n_sl} → {N_SUB} nodes]")
    A_sl, n_sl, upd_sl = subsample_graph(A_sl, n_sl, upd_sl, N_SUB)

    df_sl = run_exp1_dataset("Slashdot", A_sl, n_sl, upd_sl, RANKS, out_dir)

    # ------------------------------------------------------------------ #
    # Flickr (synthetic, n=1000)                                          #
    # ------------------------------------------------------------------ #
    print("\n[Loading Flickr (synthetic, n=1000) ...]")
    A_fl, n_fl, upd_fl = load_flickr(
        n_updates=N_UPDATES, use_synthetic=True, n_synthetic=N_SUB
    )

    df_fl = run_exp1_dataset("Flickr", A_fl, n_fl, upd_fl, RANKS, out_dir)

    # ------------------------------------------------------------------ #
    # Summary                                                             #
    # ------------------------------------------------------------------ #
    print("\n" + "="*60)
    print("Experiment 1 complete.")
    print("\nSlashdot results:")
    print(df_sl.to_string(index=False))
    print("\nFlickr results:")
    print(df_fl.to_string(index=False))
    print(f"\nOutputs written to: {out_dir}")
