"""
RPI (Randomized Power Iteration) comparator — Deng et al. streaming SVD.

RPI is the comparator used in Experiment 1 (link prediction).  It maintains a
rank-r streaming SVD approximation using a sketch with l sketch columns and
t power-iteration steps.  This follows the Deng et al. (2022) description of
the comparator used alongside BGU.

Parameters (paper-specified, §experiment setup):
  l = 10   — sketch oversampling factor
  t = 3    — number of power-iteration steps
  sparse_flag = False

Custom — Context7 found no library equivalent for Deng et al.'s RPI variant
with the exact (l, t) parameterisation.  scipy.linalg.svd and numpy.random
are used for the randomised SVD core.
"""

from __future__ import annotations
import numpy as np
from scipy.linalg import svd, qr
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class RPIState:
    """Holds the RPI streaming factorisation  A ≈ U Σ V^T."""
    U: np.ndarray      # (m, r)
    sigma: np.ndarray  # (r,)
    Vt: np.ndarray     # (r, n)
    step: int = 0
    # Accumulation of the exact sparse matrix (for small problems)
    A_rows: list = field(default_factory=list)  # sparse row indices
    A_cols: list = field(default_factory=list)  # sparse col indices
    A_vals: list = field(default_factory=list)  # sparse values

    @property
    def r(self) -> int:
        return self.sigma.shape[0]


def rpi_init(m: int, n: int, r: int) -> RPIState:
    """Initialise RPI state with A_0=0, U=I_m(:,1:r), Sigma=0, Vt=I(:,1:r)^T."""
    return RPIState(
        U=np.eye(m, r),
        sigma=np.zeros(r),
        Vt=np.eye(r, n),
        step=0,
    )


def _randomised_svd(A_apply, A_T_apply, m: int, n: int,
                    r: int, l: int, t: int,
                    rng: np.random.Generator) -> tuple:
    """
    Randomised SVD via power iteration on operator A.

    Parameters
    ----------
    A_apply   : callable (x: (n,k)) → (m,k)  — multiply by A
    A_T_apply : callable (x: (m,k)) → (n,k)  — multiply by A^T
    m, n      : matrix dimensions
    r         : target rank
    l         : oversampling parameter (sketch dimension = r + l)
    t         : power-iteration steps
    rng       : numpy random Generator for reproducibility

    Returns (U, sigma, Vt) of approximate rank-r SVD.
    """
    k = r + l
    Omega = rng.standard_normal((n, k))

    Y = A_apply(Omega)              # (m, k)
    for _ in range(t):
        Y = A_apply(A_T_apply(Y))   # power iteration

    Q_sketch, _ = qr(Y, mode="economic")   # (m, k)
    B = A_T_apply(Q_sketch)                # (n, k)

    # SVD of small (n × k) B  →  B = U_b S_b V_b^T
    U_b, S_b, Vbt = svd(B.T, full_matrices=False)
    U_full = Q_sketch @ U_b               # (m, k)

    return U_full[:, :r], S_b[:r], Vbt[:r, :]


def rpi_update(
    state: RPIState,
    b_h: np.ndarray,
    c_h: np.ndarray,
    l: int = 10,
    t: int = 3,
    rng: Optional[np.random.Generator] = None,
) -> RPIState:
    """
    Perform one RPI streaming update via randomised low-rank approximation.

    The approach rebuilds the randomised SVD of the updated matrix  A_{h+1}
    using the power-iteration sketch.  The exact matrix is accumulated in
    sparse form (lists of rows/cols/vals) for the operator application.

    Parameters
    ----------
    state : RPIState
    b_h   : (m,) ndarray  — left update vector
    c_h   : (n,) ndarray  — right update vector
    l     : int  — sketch oversampling (paper default: 10)
    t     : int  — power-iteration steps (paper default: 3)
    rng   : numpy Generator (defaults to default_rng(42))

    Returns
    -------
    Updated RPIState.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    b_h = b_h.astype(np.float64).ravel()
    c_h = c_h.astype(np.float64).ravel()

    m = state.U.shape[0]
    n = state.Vt.shape[1]
    r = state.r

    # Accumulate the sparse structure of A_h
    # (for small-scale problems; for large-scale use scipy.sparse)
    rows = state.A_rows.copy()
    cols = state.A_cols.copy()
    vals = state.A_vals.copy()

    # Add non-zero entries from b_h * c_h^T (rank-1 update)
    bi = np.nonzero(b_h)[0]
    cj = np.nonzero(c_h)[0]
    for i in bi:
        for j in cj:
            rows.append(int(i))
            cols.append(int(j))
            vals.append(float(b_h[i] * c_h[j]))

    # Build operator functions
    def A_apply(X: np.ndarray) -> np.ndarray:
        """Multiply (accumulated A) by X: (n, k) → (m, k)."""
        # Previous SVD approximation contribution: U Sigma (Vt X)
        result = (state.U * state.sigma) @ (state.Vt @ X)
        # Rank-1 update from this step
        result += np.outer(b_h, c_h @ X)
        return result

    def A_T_apply(X: np.ndarray) -> np.ndarray:
        """Multiply (accumulated A)^T by X: (m, k) → (n, k)."""
        result = (state.Vt.T * state.sigma) @ (state.U.T @ X)
        result += np.outer(c_h, b_h @ X)
        return result

    U_new, sigma_new, Vt_new = _randomised_svd(
        A_apply, A_T_apply, m, n, r, l, t, rng
    )

    return RPIState(
        U=U_new,
        sigma=sigma_new,
        Vt=Vt_new,
        step=state.step + 1,
        A_rows=rows,
        A_cols=cols,
        A_vals=vals,
    )


def frobenius_norm_sigma(state: RPIState) -> float:
    """‖Σ‖_F proxy for ‖A_h‖_F under RPI factorisation."""
    return float(np.linalg.norm(state.sigma))
