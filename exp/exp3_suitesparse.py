"""
Experiment 3: BHU vs BGU vs zgebrd on benchmark matrices.

For each matrix A (sparse, from SuiteSparse or synthetic):
  1. Form dense A^+ = A + b c^T (rank-1 correction with random unit vectors).
  2. Time BGU: one streaming update of the r×r bidiagonal factorisation.
  3. Time BHU: one streaming update of the r×r bidiagonal factorisation.
  4. Time zgebrd: full bidiagonalisation of dense A^+ via numpy (SVD proxy).
  5. Record residual |‖A^+‖_F − ‖B^+‖_F| for each method.
  6. Build Dolan-Moré profile and scatter plots.

Matrices larger than (5000 rows × 2000 cols) skip the dense bidiagonalisation
(zgebrd) — it is too slow for a benchmark.
"""

import sys
sys.path.insert(0, '/workspace/project')

import numpy as np
import pandas as pd
import time
from pathlib import Path
import scipy.sparse as sp

from src.algorithms.bgu import bgu_init, bgu_update, frobenius_norm_B as bgu_frob_norm
from src.algorithms.bhu import bhu_init, bhu_update, frobenius_norm_B as bhu_frob_norm
from data.loaders.suitesparse_loader import load_benchmark_matrices
from src.utils.metrics import dolan_more_profile
from src.utils.visualization import (
    plot_exp3_dolan_more,
    plot_exp3_runtime_scatter,
    plot_exp3_residual_scatter,
)

# Skip dense bidiagonalisation for matrices exceeding this size
ZGEBRD_MAX_ROWS = 5000
ZGEBRD_MAX_COLS = 2000


def _zgebrd_time_and_norm(A_dense: np.ndarray):
    """
    Time a full bidiagonalisation of *A_dense* and return the bidiagonal norm.

    Tries scipy.linalg.lapack.dgebrd first; falls back to numpy SVD (which
    internally performs Golub-Kahan bidiagonalisation).

    Returns
    -------
    elapsed : float  — wall-clock seconds
    B_norm  : float  — ‖B‖_F of the resulting bidiagonal  (= ‖A_dense‖_F)
    """
    A_f = np.asfortranarray(A_dense)
    t0 = time.perf_counter()
    try:
        from scipy.linalg.lapack import dgebrd
        ab, d, e, tauq, taup, work, info = dgebrd(A_f)
        elapsed = time.perf_counter() - t0
        B_norm = float(np.sqrt(np.sum(d ** 2) + np.sum(e ** 2)))
    except Exception:
        # numpy SVD computes bidiagonalisation internally; ‖A‖_F = ‖Σ‖_F
        _, s, _ = np.linalg.svd(A_f, full_matrices=False)
        elapsed = time.perf_counter() - t0
        B_norm = float(np.linalg.norm(s))
    return elapsed, B_norm


def run_exp3():
    out_dir = Path('/workspace/project/results/exp3')
    out_dir.mkdir(parents=True, exist_ok=True)

    matrices = load_benchmark_matrices(
        '/workspace/project/data/raw', use_synthetic=True
    )

    records = []
    bgu_runtimes, bhu_runtimes, zgebrd_runtimes = [], [], []
    bgu_residuals, bhu_residuals, zgebrd_residuals = [], [], []
    names = []

    rng = np.random.default_rng(123)

    for mat_name, A_sparse in matrices:
        m, n = A_sparse.shape
        density = A_sparse.nnz / (m * n)
        r = min(n, 50)          # retained rank — keeps update cost O(r²)

        # Fixed-seed rank-1 correction vectors
        b_vec = rng.standard_normal(m)
        b_vec /= np.linalg.norm(b_vec)
        c_vec = rng.standard_normal(n)
        c_vec /= np.linalg.norm(c_vec)

        A_plus_dense = A_sparse.toarray() + np.outer(b_vec, c_vec)
        A_plus_norm = float(np.linalg.norm(A_plus_dense, 'fro'))

        # ------------------------------------------------------------------ BGU
        state_bgu = bgu_init(m, n, r)
        t0 = time.perf_counter()
        state_bgu = bgu_update(state_bgu, b_vec, c_vec)
        bgu_time = time.perf_counter() - t0
        bgu_res = abs(A_plus_norm - bgu_frob_norm(state_bgu))

        # ------------------------------------------------------------------ BHU
        state_bhu = bhu_init(m, n, r)
        t0 = time.perf_counter()
        state_bhu = bhu_update(state_bhu, b_vec, c_vec)
        bhu_time = time.perf_counter() - t0
        bhu_res = abs(A_plus_norm - bhu_frob_norm(state_bhu))

        # --------------------------------------------------------------- zgebrd
        if m <= ZGEBRD_MAX_ROWS and n <= ZGEBRD_MAX_COLS:
            zgebrd_time, B_norm = _zgebrd_time_and_norm(A_plus_dense)
            zgebrd_res = abs(A_plus_norm - B_norm)
        else:
            # Matrix too large for dense bidiagonalisation
            zgebrd_time = np.inf
            zgebrd_res = np.nan

        print(
            f'{mat_name} ({m}×{n}): '
            f'BGU={bgu_time:.4f}s  BHU={bhu_time:.4f}s  '
            f'zgebrd={"skip" if np.isinf(zgebrd_time) else f"{zgebrd_time:.4f}s"}'
        )

        records.append({
            'matrix': mat_name, 'm': m, 'n': n,
            'density': density, 'aspect_ratio': m / n,
            'bgu_time': bgu_time, 'bhu_time': bhu_time, 'zgebrd_time': zgebrd_time,
            'bgu_residual': bgu_res, 'bhu_residual': bhu_res, 'zgebrd_residual': zgebrd_res,
        })
        bgu_runtimes.append(bgu_time)
        bhu_runtimes.append(bhu_time)
        zgebrd_runtimes.append(zgebrd_time)
        bgu_residuals.append(bgu_res)
        bhu_residuals.append(bhu_res)
        zgebrd_residuals.append(zgebrd_res)
        names.append(mat_name)

    # ---------------------------------------------------------------- save CSV
    df = pd.DataFrame(records)
    df.to_csv(out_dir / 'exp3_results.csv', index=False)
    print(f'\nResults saved to {out_dir / "exp3_results.csv"}')

    # --------------------------------------------------------- Dolan-Moré profile
    runtimes_dict = {
        'BGU':    np.array(bgu_runtimes),
        'BHU':    np.array(bhu_runtimes),
        'zgebrd': np.array(zgebrd_runtimes),
    }
    profiles = dolan_more_profile(runtimes_dict)
    plot_exp3_dolan_more(profiles, out_dir)

    # ------------------------------------------------------ runtime scatter plot
    plot_exp3_runtime_scatter(names, runtimes_dict, out_dir)

    # ----------------------------------------------------- residual scatter plot
    residuals_dict = {
        'BGU':    bgu_residuals,
        'BHU':    bhu_residuals,
        'zgebrd': zgebrd_residuals,
    }
    plot_exp3_residual_scatter(names, residuals_dict, out_dir)

    print('Experiment 3 complete.')
    return df


if __name__ == '__main__':
    run_exp3()
