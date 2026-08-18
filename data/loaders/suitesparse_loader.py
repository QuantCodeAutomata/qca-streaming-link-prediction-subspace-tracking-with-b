"""
Loader for SuiteSparse benchmark matrices.

Tries to download real matrices via ssgetpy.
Falls back to synthetic matrices if download fails.
"""
import numpy as np
import scipy.sparse as sp
from pathlib import Path
from typing import List, Tuple

# Paper's Table 1 matrix list (42 matrices)
PAPER_MATRICES = [
    'ash608', 'ash958', 'illc1033', 'illc1850', 'well1033', 'well1850',
    'Franz1', 'Franz5', 'Franz6', 'Franz7', 'GL7d11', 'GL7d12',
    'ch7-6-b3', 'ch7-6-b2', 'ch7-6-b1', 'ch6-6-b2', 'ch5-5-b2',
    'rel6', 'relat6', 'abtaha1', 'mk10-b1', 'mk10-b2', 'mk11-b1', 'mk11-b2',
    'mk12-b1', 'mk12-b2', 'mk9-b2', 'n2c6-b3', 'n3c6-b3', 'n4c5-b3',
    'n4c6-b2', 'n4c6-b3', 'cis-n4c6-b2', 'cis-n4c6-b3', 'ch7-7-b1',
    'ch7-7-b2', 'ch7-8-b1', 'ch7-8-b2', 'ch7-9-b1', 'ch8-8-b1',
    'photogrammetry', 'photogrammetry2',
]

# Synthetic fallback dimensions (m, n, density) matching paper's selection rule:
# 500 <= m <= 15000, n < floor(0.4 * m)
SYNTHETIC_SPECS = [
    (608,  188,  0.02),  (958,  292,  0.02),  (1033, 320,  0.01),  (1850, 712,  0.01),
    (1033, 320,  0.01),  (1850, 712,  0.01),  (2000, 700,  0.005), (3000, 1000, 0.003),
    (4000, 1500, 0.002), (5000, 1800, 0.001), (6000, 2000, 0.001), (7000, 2500, 0.001),
    (800,  280,  0.05),  (900,  320,  0.04),  (1000, 380,  0.04),  (1100, 420,  0.03),
    (1200, 460,  0.03),  (2500, 900,  0.008), (3000, 1100, 0.006), (4000, 1500, 0.005),
    (1500, 550,  0.02),  (1500, 560,  0.02),  (2000, 750,  0.015), (2000, 760,  0.015),
    (2500, 950,  0.01),  (2500, 960,  0.01),  (1200, 450,  0.025), (1800, 680,  0.018),
    (2200, 820,  0.012), (1400, 520,  0.022), (1600, 600,  0.02),  (1600, 610,  0.02),
    (1700, 640,  0.018), (1700, 650,  0.018), (2300, 860,  0.012), (2400, 900,  0.011),
    (2600, 980,  0.01),  (2700, 1020, 0.009), (2900, 1080, 0.008), (3100, 1160, 0.007),
    (5000, 1800, 0.002), (5500, 2000, 0.002),
]


def generate_synthetic_matrix(m: int, n: int, density: float, seed: int = 42) -> sp.csr_matrix:
    """Generate a synthetic sparse rectangular matrix."""
    rng = np.random.default_rng(seed)
    A = sp.random(m, n, density=density, format='csr', random_state=rng)
    return A.astype(np.float64)


def load_benchmark_matrices(
    data_dir,
    use_synthetic: bool = True,
) -> List[Tuple[str, sp.csr_matrix]]:
    """
    Load SuiteSparse benchmark matrices.

    Parameters
    ----------
    data_dir    : directory for caching downloaded matrices
    use_synthetic : if True, skip download and generate all matrices synthetically

    Returns
    -------
    List of (name, A_sparse) tuples.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    matrices: List[Tuple[str, sp.csr_matrix]] = []

    if not use_synthetic:
        try:
            import ssgetpy
            for i, name in enumerate(PAPER_MATRICES):
                try:
                    results = ssgetpy.search(name, rowbounds=(500, 15000))
                    if results:
                        mat_list = results[0].download(
                            destpath=str(data_dir), extract=True
                        )
                        import scipy.io
                        A = scipy.io.mmread(mat_list[0]).tocsr().astype(np.float64)
                        if A.shape[0] >= 500 and A.shape[1] < int(0.4 * A.shape[0]):
                            matrices.append((name, A))
                            continue
                except Exception:
                    pass
                # Per-matrix synthetic fallback
                m, n, d = SYNTHETIC_SPECS[i]
                A = generate_synthetic_matrix(m, n, d, seed=i)
                matrices.append((name + '_synthetic', A))
        except ImportError:
            use_synthetic = True

    if use_synthetic or len(matrices) == 0:
        for i, (name, spec) in enumerate(zip(PAPER_MATRICES, SYNTHETIC_SPECS)):
            m, n, d = spec
            A = generate_synthetic_matrix(m, n, d, seed=i)
            matrices.append((name + '_synthetic', A))

    return matrices
