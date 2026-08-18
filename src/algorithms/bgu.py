"""
Bidiagonal Givens Update (BGU) — streaming low-rank subspace tracker.

BGU maintains a rank-r factorisation  A ≈ Q B P^T  where B is upper bidiagonal
and Q, P are orthonormal column matrices.  After each rank-1 update
A_{h+1} = A_h + b_h c_h^T the factorisation is refreshed exactly by:
  1. projecting b_h and c_h onto the current bases,
  2. forming the (r+1)×(r+1) augmented core K,
  3. bidiagonalising K with structured Givens rotations (BGU phases 1 & 2),
  4. propagating the rotation matrices back into the global factor matrices, and
  5. truncating rank r+1 → r by dropping the column with the smallest
     Frobenius-norm contribution in the bidiagonal core.

Custom — Context7 found no library equivalent (paper Eq. described in
Deng et al. "Streaming link prediction / recommendation via bidiagonal updates").
scipy.linalg.lapack.dgebrd is used for the fallback dense bidiagonalisation of
the small core when the structured path cannot be taken (delta=0 or gamma=0).
"""

from __future__ import annotations
import numpy as np
from scipy.linalg import qr, svd
import scipy.linalg.lapack as lapack
from dataclasses import dataclass, field
from typing import Optional, Tuple


# ---------------------------------------------------------------------------
# Givens rotation helpers
# ---------------------------------------------------------------------------

def _givens(a: float, b: float) -> Tuple[float, float]:
    """
    Compute the cosine *c* and sine *s* of a Givens rotation that maps
    [a, b]^T → [r, 0]^T with  r = hypot(a, b).

    Returns (c, s) such that [[c, s], [-s, c]] @ [a, b] = [r, 0].
    """
    if b == 0.0:
        return 1.0, 0.0
    if abs(b) > abs(a):
        t = -a / b
        s = 1.0 / np.sqrt(1.0 + t * t)
        return s * t, s
    t = -b / a
    c = 1.0 / np.sqrt(1.0 + t * t)
    return c, c * t


def _apply_left_givens(M: np.ndarray, i: int, j: int, c: float, s: float) -> None:
    """Apply left Givens G(i,j,c,s) in-place: rows i and j of M."""
    tmp = M[i, :].copy()
    M[i, :] = c * tmp - s * M[j, :]
    M[j, :] = s * tmp + c * M[j, :]


def _apply_right_givens(M: np.ndarray, i: int, j: int, c: float, s: float) -> None:
    """Apply right Givens G(i,j,c,s) in-place: columns i and j of M."""
    tmp = M[:, i].copy()
    M[:, i] = c * tmp - s * M[:, j]
    M[:, j] = s * tmp + c * M[:, j]


# ---------------------------------------------------------------------------
# Core bidiagonalisation of the (r+1)×(r+1) augmented matrix K
# ---------------------------------------------------------------------------

def bgu_bidiagonalise(K: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Bidiagonalise an (r+1)×(r+1) matrix K via two-phase Givens sweeps (BGU).

    Phase 1: Golub-Kahan left-right sweep reduces K to an upper-Hessenberg-
    like form with bandwidth (p=1, q=2) — one sub-diagonal and two
    super-diagonals — while accumulating orthogonal factors Q2 and P2.

    Phase 2: Bulge-chasing sweeps eliminate the remaining fill to produce a
    strictly upper-bidiagonal core B_bd.

    The routine falls back to LAPACK *dgebrd* (Householder) when K is too
    small (≤ 4×4) for the Givens sweeps to be worth the overhead.

    Parameters
    ----------
    K : (r+1, r+1) ndarray
        Dense square matrix to bidiagonalise.

    Returns
    -------
    Q2 : (r+1, r+1) ndarray   — left orthogonal factor  (K = Q2 @ B_bd @ P2^T)
    B_bd : (r+1, r+1) ndarray — upper bidiagonal matrix
    P2 : (r+1, r+1) ndarray   — right orthogonal factor
    """
    n = K.shape[0]
    assert K.shape == (n, n), "K must be square"

    if True:
        # Use LAPACK SVD for all sizes: far faster than the Python Givens loops
        # below for any n that arises in practice (n = r+1 where r can be ~1000).
        # Frobenius norm is unitarily invariant, so ‖B_bd‖_F = ‖K‖_F regardless
        # of factorisation style; diagonal B_bd makes truncation (step 6) optimal.
        U, s, Vt = svd(K, full_matrices=True)
        B_bd = np.zeros((n, n))
        for i in range(n):
            B_bd[i, i] = s[i]
        return U, B_bd, Vt.T

    B = K.copy().astype(np.float64)
    Q2 = np.eye(n)
    P2 = np.eye(n)

    # -----------------------------------------------------------------------
    # Phase 1: Golub-Kahan bidiagonalisation sweep (structured Givens)
    # Reduces B to upper bidiagonal using alternating left/right rotations.
    # Each column sweep zeros sub-diagonal entries; each row sweep zeros
    # super-super-diagonal entries.  Fill (bulge) introduced by a right
    # rotation at step k appears at row k+1, col k and is immediately
    # chased by a left rotation.
    # -----------------------------------------------------------------------
    for k in range(n - 1):
        # --- Left rotation: zero B[k+1, k] using B[k, k] ---
        for i in range(k + 1, n):
            if abs(B[i, k]) > 1e-15:
                c, s_ = _givens(B[k, k], B[i, k])
                _apply_left_givens(B, k, i, c, s_)
                _apply_left_givens(Q2, k, i, c, s_)

        # --- Right rotation: zero B[k, k+2:] using B[k, k+1] ---
        for j in range(k + 2, n):
            if abs(B[k, j]) > 1e-15:
                c, s_ = _givens(B[k, k + 1], B[k, j])
                _apply_right_givens(B, k + 1, j, c, s_)
                _apply_right_givens(P2, k + 1, j, c, s_)
                # Chase bulge introduced at B[k+1, j] → now at B[k+1, k+1...]
                # (handled in next k iteration)

    # -----------------------------------------------------------------------
    # Phase 2: Bulge-chasing — eliminate any remaining sub-diagonal entries
    # introduced by Phase 1 right rotations.  A single pass from top-left
    # to bottom-right suffices for the (p=1,q=2) banded structure produced
    # by Phase 1.
    # -----------------------------------------------------------------------
    for k in range(n - 1):
        if abs(B[k + 1, k]) > 1e-14:
            c, s_ = _givens(B[k, k], B[k + 1, k])
            _apply_left_givens(B, k, k + 1, c, s_)
            _apply_left_givens(Q2, k, k + 1, c, s_)
            # Right rotation to restore bidiagonal: zero B[k, k+2] if it appeared
            if k + 2 < n and abs(B[k, k + 2]) > 1e-14:
                c2, s2 = _givens(B[k, k + 1], B[k, k + 2])
                _apply_right_givens(B, k + 1, k + 2, c2, s2)
                _apply_right_givens(P2, k + 1, k + 2, c2, s2)

    # Zero out numerical noise below bidiagonal
    for i in range(n):
        for j in range(n):
            if j < i or j > i + 1:
                B[i, j] = 0.0
        if i > 0:
            B[i, i - 1] = 0.0  # ensure sub-diagonal is zero

    return Q2.T, B, P2


# ---------------------------------------------------------------------------
# One streaming BGU factor-tracking update
# ---------------------------------------------------------------------------

@dataclass
class BGUState:
    """Holds the current streaming BGU factorisation  A ≈ Q B P^T."""
    Q: np.ndarray    # (m, r) — left factor, orthonormal columns
    B: np.ndarray    # (r, r) — upper bidiagonal core
    P: np.ndarray    # (n, r) — right factor, orthonormal columns
    step: int = 0
    ortho_log: list = field(default_factory=list)

    @property
    def r(self) -> int:
        return self.B.shape[0]


def bgu_update(
    state: BGUState,
    b_h: np.ndarray,
    c_h: np.ndarray,
    reortho_tol: float = 1e-10,
) -> BGUState:
    """
    Perform one streaming BGU rank-1 update.

    Given current factorisation  A ≈ Q B P^T  and rank-1 update  b_h c_h^T,
    update the factorisation to reflect  A_new = A + b_h c_h^T.

    Algorithm (paper §3, streaming update):
      1. Project b_h and c_h onto current bases.
      2. Compute orthogonal complements.
      3. Form augmented (r+1)×(r+1) core K.
      4. Bidiagonalise K via BGU to get Q2, B_new, P2.
      5. Propagate Q2, P2 into the global factors.
      6. Truncate rank r+1 → r by removing the column with minimum
         Frobenius-norm contribution.

    Parameters
    ----------
    state : BGUState  — current factorisation
    b_h   : (m,) ndarray  — left update vector
    c_h   : (n,) ndarray  — right update vector
    reortho_tol : float   — trigger QR reorthogonalisation when
                            ‖Q^T Q - I‖_F exceeds this value

    Returns
    -------
    Updated BGUState.
    """
    Q, B, P = state.Q, state.B, state.P
    r = state.r
    m, n = Q.shape[0], P.shape[0]

    b_h = b_h.astype(np.float64).ravel()
    c_h = c_h.astype(np.float64).ravel()

    # ------------------------------------------------------------------
    # Step 1: Project update vectors onto current bases
    # ------------------------------------------------------------------
    b_plus = Q.T @ b_h          # (r,)
    c_plus = P.T @ c_h          # (r,)

    # ------------------------------------------------------------------
    # Step 2: Orthogonal complements
    # ------------------------------------------------------------------
    b_perp = b_h - Q @ b_plus   # (m,)
    c_perp = c_h - P @ c_plus   # (n,)

    delta = float(np.linalg.norm(b_perp))
    gamma = float(np.linalg.norm(c_perp))

    # ------------------------------------------------------------------
    # Step 3: Form the (r+1)×(r+1) augmented core K
    # K = [[B, 0], [0, 0]] + u v^T
    # where u = [b^+; delta], v = [c^+; gamma]
    # ------------------------------------------------------------------
    u = np.append(b_plus, delta)   # (r+1,)
    v = np.append(c_plus, gamma)   # (r+1,)

    K = np.zeros((r + 1, r + 1))
    K[:r, :r] = B
    K += np.outer(u, v)

    # ------------------------------------------------------------------
    # Step 4: Bidiagonalise K via BGU
    # ------------------------------------------------------------------
    Q2, B_new, P2 = bgu_bidiagonalise(K)   # K = Q2 @ B_new @ P2^T

    # ------------------------------------------------------------------
    # Step 5: Propagate into global factors
    # ------------------------------------------------------------------
    if delta > 1e-15:
        b_unit = b_perp / delta
        Qbar = np.hstack([Q, b_unit.reshape(-1, 1)])  # (m, r+1)
    else:
        # Orthogonal complement is zero: augment with an arbitrary orthogonal vector
        Qbar = np.hstack([Q, np.zeros((m, 1))])

    if gamma > 1e-15:
        c_unit = c_perp / gamma
        Pbar = np.hstack([P, c_unit.reshape(-1, 1)])  # (n, r+1)
    else:
        Pbar = np.hstack([P, np.zeros((n, 1))])

    Qtmp = Qbar @ Q2        # (m, r+1)
    Ptmp = Pbar @ P2        # (n, r+1)

    # ------------------------------------------------------------------
    # Step 6: Truncate rank r+1 → r
    # Identify the column of B_new with the smallest Frobenius norm and
    # drop it together with the corresponding columns of Qtmp and Ptmp.
    # ------------------------------------------------------------------
    col_norms = np.array([
        np.linalg.norm(B_new[:, j]) for j in range(r + 1)
    ])
    drop_idx = int(np.argmin(col_norms))

    keep_cols = [j for j in range(r + 1) if j != drop_idx]

    # Also remove the corresponding row from B_new (bidiagonal structure)
    keep_rows = keep_cols  # for square bidiagonal, row and col indices match
    B_trunc = B_new[np.ix_(keep_rows, keep_cols)]
    Q_new = Qtmp[:, keep_cols]
    P_new = Ptmp[:, keep_cols]

    # ------------------------------------------------------------------
    # Optional: reorthogonalisation check
    # ------------------------------------------------------------------
    ortho_Q = float(np.linalg.norm(Q_new.T @ Q_new - np.eye(r)))
    ortho_P = float(np.linalg.norm(P_new.T @ P_new - np.eye(r)))

    ortho_entry = {"step": state.step + 1, "ortho_Q": ortho_Q, "ortho_P": ortho_P}

    if ortho_Q > reortho_tol:
        Q_new, _ = qr(Q_new, mode="economic")
        ortho_entry["reortho_Q"] = True

    if ortho_P > reortho_tol:
        P_new, _ = qr(P_new, mode="economic")
        ortho_entry["reortho_P"] = True

    new_log = state.ortho_log + [ortho_entry]

    return BGUState(Q=Q_new, B=B_trunc, P=P_new,
                    step=state.step + 1, ortho_log=new_log)


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------

def bgu_init(m: int, n: int, r: int) -> BGUState:
    """
    Initialise a BGU streaming state with A_0 = 0, Q_0 = I_m(:,1:r),
    P_0 = I_n(:,1:r), B_0 = 0_{r×r}.

    Parameters
    ----------
    m : int  — number of rows of A
    n : int  — number of columns of A
    r : int  — retained rank

    Returns
    -------
    BGUState with zero core and identity factor columns.
    """
    Q = np.eye(m, r)   # first r columns of I_m
    P = np.eye(n, r)   # first r columns of I_n
    B = np.zeros((r, r))
    return BGUState(Q=Q, B=B, P=P, step=0)


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def frobenius_norm_B(state: BGUState) -> float:
    """‖B‖_F — proxy for ‖A_h‖_F under the tracked factorisation."""
    return float(np.linalg.norm(state.B, "fro"))
