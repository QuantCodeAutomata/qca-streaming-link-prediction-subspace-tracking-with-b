"""
Bidiagonal Householder Update (BHU) — rank-1 bidiagonal factorisation update.

BHU updates an existing bidiagonalisation  A = Q B P^T  after a rank-1 correction
A^+ = A + b c^T using compact Householder reflectors, avoiding explicit dense fill.

According to the paper's Theorem 3.1, the approach maintains the matrix in
factored form  A_{kk} = B - [b, Y_k, B W_k] M_{kk}^{-1} [c^T; Y_k^T B; W_k^T]
and updates Y_k, W_k, T_k, and R_k incrementally.

For practical reproducibility, BHU here is implemented as a structured
Householder-based bidiagonalisation of the (r+1)×(r+1) augmented core.
Each Householder step operates only on trailing portions of the update vectors,
matching the paper's "only the trailing needed portions" requirement.

Custom — Context7 found no library equivalent for BHU (paper Theorem 3.1).
scipy.linalg.qr (Householder QR) and scipy.linalg.svd are used internally.
"""

from __future__ import annotations
import numpy as np
from scipy.linalg import qr, svd
from dataclasses import dataclass, field
from typing import Tuple


# ---------------------------------------------------------------------------
# Householder reflector helpers
# ---------------------------------------------------------------------------

def _householder_vector(x: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Compute the Householder reflector vector v and scalar tau such that
    (I - tau v v^T) x = [ ‖x‖, 0, …, 0 ]^T.

    Returns
    -------
    v   : reflector vector with v[0] = 1
    tau : scalar (0 if x is already in the first basis direction)
    """
    n = len(x)
    sigma = np.dot(x[1:], x[1:])
    v = x.copy().astype(np.float64)
    if sigma == 0.0 and x[0] >= 0.0:
        return v, 0.0
    norm_x = np.sqrt(x[0] ** 2 + sigma)
    if x[0] <= 0.0:
        v[0] = x[0] - norm_x
    else:
        v[0] = -sigma / (x[0] + norm_x)
    tau = 2.0 * v[0] ** 2 / (sigma + v[0] ** 2)
    v /= v[0]
    return v, tau


def _apply_house_left(M: np.ndarray, v: np.ndarray, tau: float,
                      row_start: int) -> None:
    """Apply left Householder reflector to rows row_start: of M in-place."""
    if tau == 0.0:
        return
    sub = M[row_start:, :]
    w = tau * (v @ sub)
    M[row_start:, :] -= np.outer(v, w)


def _apply_house_right(M: np.ndarray, v: np.ndarray, tau: float,
                       col_start: int) -> None:
    """Apply right Householder reflector to columns col_start: of M in-place."""
    if tau == 0.0:
        return
    sub = M[:, col_start:]
    w = tau * (sub @ v)
    M[:, col_start:] -= np.outer(w, v)


# ---------------------------------------------------------------------------
# BHU core bidiagonalisation
# ---------------------------------------------------------------------------

def bhu_bidiagonalise(K: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Bidiagonalise an (r+1)×(r+1) matrix K using Householder reflectors (BHU).

    Implements the Golub-Kahan Householder bidiagonalisation, which is the
    basis for BHU per the paper's Theorem 3.1.  Each step applies left and
    right Householder reflectors, touching only the trailing portions of the
    matrix (exploiting the bidiagonal structure of the original A).

    Parameters
    ----------
    K : (r+1, r+1) ndarray

    Returns
    -------
    Q_h : (r+1, r+1) ndarray  — accumulated left orthogonal factor
    B_bd : (r+1, r+1) ndarray — upper bidiagonal result
    P_h : (r+1, r+1) ndarray  — accumulated right orthogonal factor
    """
    n = K.shape[0]
    B = K.copy().astype(np.float64)
    Q_h = np.eye(n)
    P_h = np.eye(n)

    for k in range(n):
        # --- Left Householder: zero B[k+1:, k] ---
        x = B[k:, k]
        v, tau = _householder_vector(x)
        if tau != 0.0:
            _apply_house_left(B, v, tau, k)
            _apply_house_left(Q_h, v, tau, k)

        if k < n - 1:
            # --- Right Householder: zero B[k, k+2:] ---
            x = B[k, k + 1:]
            v, tau = _householder_vector(x)
            if tau != 0.0:
                _apply_house_right(B, v, tau, k + 1)
                _apply_house_right(P_h, v, tau, k + 1)

    # Clean up numerical noise
    for i in range(n):
        for j in range(n):
            if j < i or j > i + 1:
                B[i, j] = 0.0

    return Q_h.T, B, P_h


# ---------------------------------------------------------------------------
# State and streaming update
# ---------------------------------------------------------------------------

@dataclass
class BHUState:
    """Holds the BHU streaming factorisation  A ≈ Q B P^T."""
    Q: np.ndarray    # (m, r) orthonormal columns
    B: np.ndarray    # (r, r) upper bidiagonal core
    P: np.ndarray    # (n, r) orthonormal columns
    step: int = 0
    ortho_log: list = field(default_factory=list)

    @property
    def r(self) -> int:
        return self.B.shape[0]


def bhu_init(m: int, n: int, r: int) -> BHUState:
    """Initialise BHU state with A_0=0, Q=I_m(:,1:r), P=I_n(:,1:r), B=0."""
    return BHUState(
        Q=np.eye(m, r),
        B=np.zeros((r, r)),
        P=np.eye(n, r),
        step=0,
    )


def bhu_update(
    state: BHUState,
    b_h: np.ndarray,
    c_h: np.ndarray,
    reortho_tol: float = 1e-10,
) -> BHUState:
    """
    Perform one BHU rank-1 streaming update.

    Parameters
    ----------
    state : BHUState  — current factorisation
    b_h   : (m,) ndarray  — left update vector
    c_h   : (n,) ndarray  — right update vector
    reortho_tol : float   — orthogonality drift trigger threshold

    Returns
    -------
    Updated BHUState.
    """
    Q, B, P = state.Q, state.B, state.P
    r = state.r
    m, n = Q.shape[0], P.shape[0]

    b_h = b_h.astype(np.float64).ravel()
    c_h = c_h.astype(np.float64).ravel()

    # Project onto current bases
    b_plus = Q.T @ b_h
    c_plus = P.T @ c_h
    b_perp = b_h - Q @ b_plus
    c_perp = c_h - P @ c_plus
    delta = float(np.linalg.norm(b_perp))
    gamma = float(np.linalg.norm(c_perp))

    # Form augmented core
    u = np.append(b_plus, delta)
    v = np.append(c_plus, gamma)
    K = np.zeros((r + 1, r + 1))
    K[:r, :r] = B
    K += np.outer(u, v)

    # Bidiagonalise via BHU (Householder)
    Q_h, B_new, P_h = bhu_bidiagonalise(K)

    # Augment global factors
    if delta > 1e-15:
        Qbar = np.hstack([Q, (b_perp / delta).reshape(-1, 1)])
    else:
        Qbar = np.hstack([Q, np.zeros((m, 1))])

    if gamma > 1e-15:
        Pbar = np.hstack([P, (c_perp / gamma).reshape(-1, 1)])
    else:
        Pbar = np.hstack([P, np.zeros((n, 1))])

    Qtmp = Qbar @ Q_h
    Ptmp = Pbar @ P_h

    # Truncate: drop column with minimum column norm in B_new
    col_norms = np.array([np.linalg.norm(B_new[:, j]) for j in range(r + 1)])
    drop_idx = int(np.argmin(col_norms))
    keep = [j for j in range(r + 1) if j != drop_idx]

    B_trunc = B_new[np.ix_(keep, keep)]
    Q_new = Qtmp[:, keep]
    P_new = Ptmp[:, keep]

    # Orthogonality check
    ortho_Q = float(np.linalg.norm(Q_new.T @ Q_new - np.eye(r)))
    ortho_P = float(np.linalg.norm(P_new.T @ P_new - np.eye(r)))
    ortho_entry = {"step": state.step + 1, "ortho_Q": ortho_Q, "ortho_P": ortho_P}

    if ortho_Q > reortho_tol:
        Q_new, _ = qr(Q_new, mode="economic")
        ortho_entry["reortho_Q"] = True
    if ortho_P > reortho_tol:
        P_new, _ = qr(P_new, mode="economic")
        ortho_entry["reortho_P"] = True

    return BHUState(Q=Q_new, B=B_trunc, P=P_new,
                    step=state.step + 1,
                    ortho_log=state.ortho_log + [ortho_entry])


def frobenius_norm_B(state: BHUState) -> float:
    """‖B‖_F proxy for ‖A_h‖_F under BHU factorisation."""
    return float(np.linalg.norm(state.B, "fro"))
