"""
Evaluation metrics for streaming low-rank factorisation experiments.

Paper metric (all experiments):
  error_h = | ‖A_h‖_F − ‖B_h‖_F |

where A_h is the exact sparse matrix at step h and B_h (or Σ_h) is the
tracked bidiagonal / diagonal core of the factorisation.

Additional diagnostics:
  - Orthogonality drift: ‖Q^T Q − I‖_F, ‖P^T P − I‖_F
  - Cumulative error: sum of error_h over all steps
  - Runtime per update

Custom — Context7 found no library equivalent for this specific
bidiagonal-norm tracking metric.  numpy.linalg.norm is used throughout.
"""

from __future__ import annotations
import numpy as np
import scipy.sparse as sp
from typing import Union, Optional


# ---------------------------------------------------------------------------
# Exact sparse matrix Frobenius norm
# ---------------------------------------------------------------------------

def sparse_frobenius_norm(A: sp.spmatrix) -> float:
    """
    Compute the Frobenius norm of a scipy sparse matrix.

    Parameters
    ----------
    A : scipy.sparse matrix

    Returns
    -------
    ‖A‖_F as a float.
    """
    return float(sp.linalg.norm(A, "fro"))


def dense_frobenius_norm(A: np.ndarray) -> float:
    """Frobenius norm of a dense matrix."""
    return float(np.linalg.norm(A, "fro"))


# ---------------------------------------------------------------------------
# Paper-specified tracking error metric
# ---------------------------------------------------------------------------

def tracking_error(
    A_norm_F: float,
    B_or_sigma_norm_F: float,
) -> float:
    """
    Compute the paper's norm-based tracking residual:
        error = | ‖A_h‖_F − ‖B_h‖_F |

    Parameters
    ----------
    A_norm_F            : Frobenius norm of the exact sparse matrix A_h
    B_or_sigma_norm_F   : Frobenius norm of the tracked bidiagonal/sigma core

    Returns
    -------
    Absolute difference between the two norms.
    """
    return abs(A_norm_F - B_or_sigma_norm_F)


def cumulative_error(errors: list[float]) -> float:
    """Sum of per-step tracking errors over all streaming steps."""
    return float(sum(errors))


# ---------------------------------------------------------------------------
# Orthogonality diagnostics
# ---------------------------------------------------------------------------

def orthogonality_drift(M: np.ndarray) -> float:
    """
    Compute ‖M^T M − I‖_F as a measure of orthogonality drift.

    Parameters
    ----------
    M : (m, r) ndarray — matrix whose columns should be orthonormal

    Returns
    -------
    Frobenius norm of the deviation from identity.
    """
    r = M.shape[1]
    return float(np.linalg.norm(M.T @ M - np.eye(r), "fro"))


# ---------------------------------------------------------------------------
# Dolan-Moré performance profile
# ---------------------------------------------------------------------------

def dolan_more_profile(
    runtimes: dict[str, np.ndarray],
    tau_values: Optional[np.ndarray] = None,
) -> dict[str, np.ndarray]:
    """
    Compute Dolan-Moré performance profiles for a set of solvers.

    Parameters
    ----------
    runtimes : dict mapping solver name → (n_problems,) array of runtimes
    tau_values : optional array of τ values; defaults to log-scale from 1 to
                 1.05 × max_ratio

    Returns
    -------
    dict mapping solver name → (len(tau_values),) array of rho(τ) values,
    plus 'tau' key for the shared τ axis.
    """
    solver_names = list(runtimes.keys())
    n_problems = len(next(iter(runtimes.values())))

    # Compute best runtime per problem
    all_times = np.array([runtimes[s] for s in solver_names])  # (n_solvers, n_problems)
    best_times = np.min(all_times, axis=0)   # (n_problems,)

    # Performance ratios r_{p,s} = t_{p,s} / best_t_p
    ratios = {}
    for s in solver_names:
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(best_times > 0, runtimes[s] / best_times, np.inf)
        ratios[s] = r

    max_ratio = max(np.nanmax(v[np.isfinite(v)]) for v in ratios.values()
                    if np.any(np.isfinite(v)))

    if tau_values is None:
        tau_values = np.logspace(0, np.log10(max_ratio * 1.05), 200)

    profiles: dict[str, np.ndarray] = {"tau": tau_values}
    for s in solver_names:
        rho = np.array([
            np.mean(ratios[s] <= tau) for tau in tau_values
        ])
        profiles[s] = rho

    return profiles


# ---------------------------------------------------------------------------
# Incremental Frobenius norm update (for sparse matrices)
# ---------------------------------------------------------------------------

def incremental_frob_norm_sq(
    prev_norm_sq: float,
    b_h: np.ndarray,
    c_h: np.ndarray,
    existing_col: Optional[np.ndarray] = None,
) -> float:
    """
    Update ‖A_h‖_F^2 incrementally after  A_h = A_{h-1} + b_h c_h^T.

    Uses the identity:
      ‖A + u v^T‖_F^2 = ‖A‖_F^2 + 2 v^T A^T u + ‖u‖^2 ‖v‖^2

    For the link-prediction experiment where b_h = theta_h e_{i_h} and
    c_h = e_{j_h}, the inner product term is simply 2 theta_h * A[i_h, j_h].

    Parameters
    ----------
    prev_norm_sq : float         — ‖A_{h-1}‖_F^2
    b_h          : (m,) ndarray  — left update vector
    c_h          : (n,) ndarray  — right update vector
    existing_col : optional (m,) ndarray — current column j of A (for cross term)
                   Pass None if the update location was previously zero.

    Returns
    -------
    Updated ‖A_h‖_F^2.
    """
    norm_u_sq = float(np.dot(b_h, b_h))
    norm_v_sq = float(np.dot(c_h, c_h))
    rank1_sq = norm_u_sq * norm_v_sq

    cross = 0.0
    if existing_col is not None:
        # 2 * v^T * A_{prev}^T * u = 2 * (c_h . (A_col)) where A_col = A[:,j] projected by u
        # General: 2 * sum_{i,j} b_h[i] c_h[j] A[i,j]
        cross = 2.0 * float(np.dot(b_h, existing_col))

    return prev_norm_sq + rank1_sq + cross
