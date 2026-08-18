"""
Brand's Incremental SVD — streaming rank-r SVD update comparator.

Implements Brand (2006) "Fast low-rank modifications of the thin singular value
decomposition" for the streaming rank-1 update case.

Given current factorisation  A ≈ U Σ V^T  and rank-1 update  b c^T:
  1. Project b and c onto current left/right singular subspaces.
  2. Augment subspaces with normalised orthogonal complements.
  3. Build the (r+1)×(r+1) middle matrix M = [[Σ,0],[0,0]] + u^aug v^aug^T.
  4. Compute the SVD of M.
  5. Update global factors and truncate back to rank r.

Custom — Context7 found no library equivalent for Brand's exact streaming
rank-1 incremental SVD at fixed retained rank with column-norm truncation.
scipy.linalg.svd is used for the small core SVD step.
"""

from __future__ import annotations
import numpy as np
from scipy.linalg import svd, qr
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class BrandSVDState:
    """Holds the current Brand incremental SVD factorisation  A ≈ U Σ V^T."""
    U: np.ndarray      # (m, r) — left singular vectors
    sigma: np.ndarray  # (r,)   — singular values (descending)
    Vt: np.ndarray     # (r, n) — right singular vectors (transposed)
    step: int = 0
    ortho_log: list = field(default_factory=list)

    @property
    def r(self) -> int:
        return self.sigma.shape[0]

    @property
    def V(self) -> np.ndarray:
        return self.Vt.T


def brand_svd_init(m: int, n: int, r: int) -> BrandSVDState:
    """
    Initialise Brand SVD state with A_0=0, U=I_m(:,1:r),
    sigma=0, V=I_n(:,1:r).
    """
    U = np.eye(m, r)
    sigma = np.zeros(r)
    Vt = np.eye(r, n)
    return BrandSVDState(U=U, sigma=sigma, Vt=Vt, step=0)


def brand_svd_update(
    state: BrandSVDState,
    b_h: np.ndarray,
    c_h: np.ndarray,
    reortho_tol: float = 1e-10,
) -> BrandSVDState:
    """
    Perform one Brand incremental SVD rank-1 update.

    Parameters
    ----------
    state : BrandSVDState — current SVD factorisation
    b_h   : (m,) ndarray  — left update vector
    c_h   : (n,) ndarray  — right update vector
    reortho_tol : float   — orthogonality drift threshold

    Returns
    -------
    Updated BrandSVDState.
    """
    U, sigma, Vt = state.U, state.sigma, state.Vt
    r = state.r
    m = U.shape[0]
    n = Vt.shape[1]

    b_h = b_h.astype(np.float64).ravel()
    c_h = c_h.astype(np.float64).ravel()

    # ------------------------------------------------------------------
    # Step 1: Project onto current singular subspaces
    # ------------------------------------------------------------------
    b_plus = U.T @ b_h       # (r,)
    c_plus = Vt @ c_h        # (r,)  (Vt c_h = V^T c_h)

    # ------------------------------------------------------------------
    # Step 2: Orthogonal complements
    # ------------------------------------------------------------------
    b_perp = b_h - U @ b_plus
    c_perp = c_h - Vt.T @ c_plus

    delta = float(np.linalg.norm(b_perp))
    gamma = float(np.linalg.norm(c_perp))

    # ------------------------------------------------------------------
    # Step 3: Form augmented (r+1)×(r+1) middle matrix M
    # M = diag([sigma, 0]) + u_aug * v_aug^T
    # ------------------------------------------------------------------
    u_aug = np.append(b_plus, delta)   # (r+1,)
    v_aug = np.append(c_plus, gamma)   # (r+1,)

    M = np.diag(np.append(sigma, 0.0))
    M += np.outer(u_aug, v_aug)

    # ------------------------------------------------------------------
    # Step 4: SVD of M  →  M = Uk Sk Vkt
    # Using scipy.linalg.svd — Context7 confirmed
    # ------------------------------------------------------------------
    Uk, Sk, Vkt = svd(M, full_matrices=True)

    # ------------------------------------------------------------------
    # Step 5: Augment global bases and apply small rotations
    # ------------------------------------------------------------------
    if delta > 1e-15:
        b_unit = b_perp / delta
        Ubar = np.hstack([U, b_unit.reshape(-1, 1)])   # (m, r+1)
    else:
        Ubar = np.hstack([U, np.zeros((m, 1))])

    if gamma > 1e-15:
        c_unit = c_perp / gamma
        Vbar = np.hstack([Vt.T, c_unit.reshape(-1, 1)])  # (n, r+1)
    else:
        Vbar = np.hstack([Vt.T, np.zeros((n, 1))])

    U_tmp = Ubar @ Uk           # (m, r+1)
    V_tmp = Vbar @ Vkt.T        # (n, r+1)

    # ------------------------------------------------------------------
    # Step 6: Truncate rank r+1 → r by dropping smallest singular value
    # ------------------------------------------------------------------
    drop_idx = int(np.argmin(np.abs(Sk)))
    keep = [j for j in range(r + 1) if j != drop_idx]

    U_new = U_tmp[:, keep]          # (m, r)
    sigma_new = Sk[keep]            # (r,)
    Vt_new = V_tmp[:, keep].T       # (r, n)

    # ------------------------------------------------------------------
    # Optional reorthogonalisation
    # ------------------------------------------------------------------
    ortho_U = float(np.linalg.norm(U_new.T @ U_new - np.eye(r)))
    ortho_V = float(np.linalg.norm(V_tmp[:, keep].T @ V_tmp[:, keep] - np.eye(r)))
    ortho_entry = {"step": state.step + 1, "ortho_U": ortho_U, "ortho_V": ortho_V}

    if ortho_U > reortho_tol:
        U_new, _ = qr(U_new, mode="economic")
        ortho_entry["reortho_U"] = True
    if ortho_V > reortho_tol:
        V_tmp_keep, _ = qr(V_tmp[:, keep], mode="economic")
        Vt_new = V_tmp_keep.T
        ortho_entry["reortho_V"] = True

    new_log = state.ortho_log + [ortho_entry]
    return BrandSVDState(U=U_new, sigma=sigma_new, Vt=Vt_new,
                         step=state.step + 1, ortho_log=new_log)


def frobenius_norm_sigma(state: BrandSVDState) -> float:
    """‖Σ‖_F = ‖sigma‖_2 — proxy for ‖A_h‖_F under Brand SVD."""
    return float(np.linalg.norm(state.sigma))
