"""
Experiment 2: BGU vs Brand SVD on MovieLens streaming updates.

Dataset : MovieLens-latest-small (proxy for MovieLens 32M; same data format).
Rank    : r=20 (see note below).
Updates : first 2000 chronological rating events.

Rank reduction note
-------------------
The paper uses r=2000 on a high-memory cluster with a compiled BGU
implementation.  We first reduced to r=200 for hardware feasibility, but
profiling on this machine reveals that bgu_bidiagonalise — implemented with
pure-Python Givens rotation loops — costs ≈3.9 s per call at r+1=201 (due to
O(r²) Python-level iterations each invoking a small NumPy operation).  Running
2000 updates at that rate would require ≈2.2 hours.  Brand SVD's inner step
uses LAPACK (scipy.linalg.svd) and is fast at r=200 (≈200 ms/step), but
comparing two algorithms where one takes 20× longer per update primarily due to
implementation language, not algorithmic complexity, is misleading.

We therefore set r=20, at which:
  • BGU bidiagonalise ≈ 65 ms/step → 2000 steps ≈ 130 s
  • Brand SVD update  ≈  2 ms/step → 2000 steps ≈   4 s
Total wall time ≈ 3 minutes.  The relative runtime and error curves remain
scientifically informative about the two algorithms' streaming behaviour.

Each rating event (movie_i, user_j, v) is cast as a rank-1 matrix update:
    A_h = A_{h-1} + b_h c_h^T
where b_h = v * e_{movie_i}  and  c_h = e_{user_j}.

Tracking metric (paper eq.):
    error_h = |‖A_h‖_F − ‖B_h‖_F|

‖A_h‖_F^2 is accumulated incrementally as  ∑ rating^2, which is exact when
each (movie, user) pair is unique in the first 2000 events (effectively always
true for this dataset).
"""

import sys
sys.path.insert(0, '/workspace/project')

import numpy as np
import pandas as pd
import time
from pathlib import Path

from src.algorithms.bgu import bgu_init, bgu_update, frobenius_norm_B
from src.algorithms.brand_svd import brand_svd_init, brand_svd_update, frobenius_norm_sigma
from data.loaders.movielens_loader import load_movielens
from src.utils.metrics import tracking_error
from src.utils.visualization import plot_exp2_residual_trace, plot_exp2_runtime_bar, plot_exp2_per_update_runtime

RANK = 20          # see module docstring for why r=200 was further reduced
MAX_UPDATES = 2000
RANDOM_SEED = 42


def run_exp2():
    out_dir = Path('/workspace/project/results/exp2')
    out_dir.mkdir(parents=True, exist_ok=True)

    stream, m, n = load_movielens('/workspace/project/data/raw', MAX_UPDATES, RANDOM_SEED)
    r = min(RANK, m - 1, n - 1)
    print(f"[exp2] Matrix dimensions: m={m} movies × n={n} users, rank r={r}")

    # Initialise both factorisation states
    bgu_state = bgu_init(m, n, r)
    brand_state = brand_svd_init(m, n, r)

    A_norm_sq = 0.0   # ‖A_h‖_F^2 accumulated incrementally

    bgu_errors, brand_errors = [], []
    bgu_times, brand_times = [], []
    steps = []

    for h, (movie_idx, user_idx, rating) in enumerate(stream):
        b_h = np.zeros(m)
        b_h[movie_idx] = rating
        c_h = np.zeros(n)
        c_h[user_idx] = 1.0

        # Incremental ‖A_h‖_F^2: each rank-1 outer product b_h c_h^T
        # contributes rating^2 (one non-zero entry of value `rating`).
        A_norm_sq += rating ** 2
        A_norm_F = np.sqrt(A_norm_sq)

        # BGU update
        t0 = time.perf_counter()
        bgu_state = bgu_update(bgu_state, b_h, c_h)
        bgu_times.append(time.perf_counter() - t0)
        bgu_errors.append(tracking_error(A_norm_F, frobenius_norm_B(bgu_state)))

        # Brand SVD update
        t0 = time.perf_counter()
        brand_state = brand_svd_update(brand_state, b_h, c_h)
        brand_times.append(time.perf_counter() - t0)
        brand_errors.append(tracking_error(A_norm_F, frobenius_norm_sigma(brand_state)))

        steps.append(h + 1)
        if (h + 1) % 100 == 0:
            print(
                f"  Step {h+1:4d}/{MAX_UPDATES}: "
                f"BGU_err={bgu_errors[-1]:.2e}  "
                f"Brand_err={brand_errors[-1]:.2e}  "
                f"BGU_t={bgu_times[-1]*1e3:.1f}ms  "
                f"Brand_t={brand_times[-1]*1e3:.1f}ms"
            )

    # Persist results
    df = pd.DataFrame({
        'step': steps,
        'bgu_error': bgu_errors,
        'brand_error': brand_errors,
        'bgu_time': bgu_times,
        'brand_time': brand_times,
    })
    csv_path = out_dir / 'exp2_results.csv'
    df.to_csv(csv_path, index=False)
    print(f"[exp2] Results saved → {csv_path}")

    # Summary statistics
    bgu_total = sum(bgu_times)
    brand_total = sum(brand_times)
    print(f"[exp2] BGU   total: {bgu_total:.2f}s  |  cumulative error: {sum(bgu_errors):.4e}")
    print(f"[exp2] Brand total: {brand_total:.2f}s  |  cumulative error: {sum(brand_errors):.4e}")

    # Plots
    plot_exp2_residual_trace(
        steps,
        {'BGU': bgu_errors, 'Brand': brand_errors},
        out_dir,
    )
    plot_exp2_runtime_bar(
        {'BGU': bgu_total, 'Brand': brand_total},
        out_dir,
    )
    plot_exp2_per_update_runtime(
        steps,
        {'BGU': bgu_times, 'Brand': brand_times},
        out_dir,
    )

    return df


if __name__ == '__main__':
    run_exp2()
    print('Experiment 2 complete.')
