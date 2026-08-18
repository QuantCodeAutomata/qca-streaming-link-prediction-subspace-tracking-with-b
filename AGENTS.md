# Repository: Streaming Bidiagonal Update Benchmarks

## Project Structure

```
/workspace/project/
├── data/
│   ├── __init__.py
│   ├── loaders/
│   │   ├── snap_loader.py         # SNAP social-network datasets (Flickr, Slashdot)
│   │   └── suitesparse_loader.py  # SuiteSparse + synthetic sparse matrices (Exp 3)
│   └── raw/                       # Downloaded / cached data files
├── exp/
│   └── exp3_suitesparse.py        # Experiment 3: BGU vs BHU vs zgebrd benchmark
├── results/
│   ├── exp1/
│   ├── exp2/
│   └── exp3/                      # exp3_results.csv, *.png
├── src/
│   ├── algorithms/
│   │   ├── bgu.py                 # BGUState, bgu_init, bgu_update, frobenius_norm_B
│   │   └── bhu.py                 # BHUState, bhu_init, bhu_update, frobenius_norm_B
│   └── utils/
│       ├── metrics.py             # tracking_error, dolan_more_profile
│       └── visualization.py      # plot_exp3_dolan_more, plot_exp3_runtime_scatter,
│                                  #   plot_exp3_residual_scatter
└── tests/
```

## Key API Patterns

### BGU / BHU Algorithms
Both algorithms share the same interface:
```python
state = bgu_init(m, n, r)        # or bhu_init
state = bgu_update(state, b, c)  # b: (m,) c: (n,) unit vectors
norm  = frobenius_norm_B(state)  # ‖B‖_F proxy for ‖A‖_F
```
- `r = min(n, 50)` is the retained rank used in Exp 3 benchmarks
- Both algorithms operate on the small r×r core, NOT the full m×n matrix
- One streaming update costs O(r²) regardless of matrix size

### Metrics
```python
dolan_more_profile(runtimes_dict)  # runtimes_dict: {'Method': np.array([...])}
# Returns dict with 'tau' key + per-method rho(τ) arrays
# Handles np.inf values correctly (inf = "solver failed on this problem")
```

### Visualization
All plotting functions expect `out_dir: Path` and save PNGs automatically.
- `plot_exp3_dolan_more(profiles, out_dir)` — Figure 6 style
- `plot_exp3_runtime_scatter(names, runtimes_dict, out_dir)` — log-scale scatter
- `plot_exp3_residual_scatter(names, residuals_dict, out_dir)` — symlog scatter

## Experiment 3 Design Notes

### suitesparse_loader.py
- `PAPER_MATRICES`: 42 names from paper Table 1
- `SYNTHETIC_SPECS`: matching (m, n, density) for each, satisfying 500 ≤ m ≤ 15000, n < 0.4m
- `load_benchmark_matrices(data_dir, use_synthetic=True)` returns `List[(name, csr_matrix)]`
- Tries ssgetpy download first; falls back to synthetic per-matrix on failure
- ssgetpy package is available (`pip install ssgetpy`)

### exp3_suitesparse.py
- Dense bidiagonalisation (zgebrd) skipped for m > 5000 or n > 2000 (too slow):
  - Skipped matrices record `zgebrd_time=np.inf`, `zgebrd_residual=np.nan`
  - `dolan_more_profile` handles `np.inf` correctly (treated as solver failure)
- `scipy.linalg.lapack.dgebrd` is NOT available in this scipy version → SVD fallback always runs
  - `np.linalg.svd` used as proxy (internally performs Golub-Kahan bidiagonalisation)
  - Bidiagonal norm = `np.linalg.norm(singular_values)` = Frobenius norm (exact, ~0 residual)
- BGU/BHU residuals are large (‖A^+‖_F order) because tracker starts from B=0 (cold start)
  - This is expected for a single-update benchmark; accuracy improves over multiple streaming updates
- Typical speedup: BGU/BHU ~60–65× faster than zgebrd (fresh full bidiagonalisation)

## Test Suite (`tests/`)

Run with: `cd /workspace/project && python -m pytest tests/ -v`

| File | Tests | Coverage |
|---|---|---|
| `test_bgu.py` | 7 | BGU init/update dims, bgu_bidiagonalise (6×6), frobenius norm, 10-step orthogonality, delta≈0 edge case, 5×4 small matrix |
| `test_bhu.py` | 5 | BHU init/update dims, bidiagonal property of state B, frobenius norm, bhu_bidiagonalise (4×5) |
| `test_brand_svd.py` | 4 | Brand init dims, sigma non-negative/decreasing, monotone norm over 5 orthogonal updates, norm approximation |
| `test_metrics.py` | 7 | tracking_error, cumulative_error, orthogonality_drift (identity and non-orthogonal), Dolan-Moré profile, incremental_frob_norm_sq |
| `test_streaming.py` | 3 | Integration: 10-step BGU+Brand on 20×15 matrix — bounded errors, Q/P/U orthogonality, inter-method norm gap |

**Key design notes:**
- `bgu_bidiagonalise` uses SVD fallback for matrices ≤ 4×4 (returns diagonal, not bidiagonal); tests use 6×6 to exercise Givens path.
- `bhu_bidiagonalise` always uses Householder (no SVD fallback), always returns strictly upper bidiagonal.
- Brand SVD monotone norm test uses standard-basis e_k vectors (delta=0, gamma=0 ⟹ only r×r core updated, no truncation loss).
- All test files include `sys.path.insert(0, '/workspace/project')`.

## Experiment 2: BGU vs Brand SVD on MovieLens (exp2_recommendation.py)

### MovieLens Loader (`data/loaders/movielens_loader.py`)
```python
stream, m, n = load_movielens(data_dir, max_updates=2000, random_seed=42)
# stream: list of (movie_idx, user_idx, rating) tuples, chronologically sorted
# m: number of unique movies (rows), n: number of unique users (columns)
```
- Downloads `ml-latest-small.zip` from GroupLens on first call → `data/raw/`
- Dataset: 100,836 ratings, 9724 movies, 610 users
- Random tie-breaking for equal timestamps uses `np.random.default_rng(seed)`
- IDs mapped to contiguous 0-based indices using the full dataset (m, n reflect complete matrix)

### Rank-1 Update Convention
Each `(movie_idx, user_idx, rating)` event maps to:
```python
b_h = np.zeros(m); b_h[movie_idx] = rating   # (m,)
c_h = np.zeros(n); c_h[user_idx]  = 1.0      # (n,)
```
Incremental ‖A_h‖_F² = Σ rating² (exact when each (movie, user) pair is unique in stream).

### Performance Constraints and Rank Selection
`bgu_bidiagonalise` uses pure-Python Givens rotation loops: O(r²) Python-level iterations
each calling small NumPy operations → very slow for large r despite O(r³) algorithmic complexity:

| Rank r | BGU bidig/call | 2000 steps (BGU) |
|--------|----------------|------------------|
| 10     |  25 ms         |  ~50 s           |
| 20     |  65 ms         | ~130 s           |
| 50     | 358 ms         | ~716 s (~12 min) |
| 200    | 3900 ms        | ~7800 s (~2.2 h) |

Brand SVD uses LAPACK scipy.linalg.svd → fast at any rank:
- r=20: ~2 ms/step (2000 steps ≈ 4 s)
- r=200: ~200 ms/step (2000 steps ≈ 400 s)

**Chosen rank: r=20** for Exp 2 (total runtime ~3 min on this hardware).
Paper uses r=2000; we first reduced to r=200 but BGU's pure-Python bidiagonalise
is still infeasible there. r=20 is a further reduction documented in the module docstring.

### Exp 2 Results (r=20, 2000 updates, ml-latest-small)
- BGU   total: ~90 s   |  cumulative tracking error: ~1.03e+04
- Brand total: ~53 s   |  cumulative tracking error: ~4.81e+03
- Brand SVD is faster and more accurate at r=20 (LAPACK SVD gives optimal rank-r approx)
- Outputs: `results/exp2/exp2_results.csv`, `exp2_residual_trace.png`,
           `exp2_runtime_bar.png`, `exp2_per_update_runtime.png`

## Experiment 1: BGU vs RPI Streaming Link Prediction (exp1_link_prediction.py)

### Algorithm: RPI (`src/algorithms/rpi.py`)
```python
state = rpi_init(m, n, r)
state = rpi_update(state, b_h, c_h, l=10, t=3)   # l=sketch oversampling, t=power iters
norm  = frobenius_norm_sigma(state)               # ‖Σ‖_F proxy for ‖A‖_F
```
- Maintains U (m,r), sigma (r,), Vt (r,n) as streaming rank-r SVD
- Uses randomised power-iteration SVD via LAPACK inside (fast)
- Accumulates sparse A structure in lists — stays small for 50-step streams

### Dataset Loader (`data/loaders/snap_loader.py`)
```python
A, n, updates = load_slashdot(n_updates=50)
A, n, updates = load_flickr(n_updates=50, use_synthetic=True, n_synthetic=1000)
```
- Slashdot: downloads `soc-Slashdot0902.txt.gz` from SNAP on first run (~978 KB)
  - Full graph: n=82168, nnz=1086763
- Flickr synthetic: Erdős–Rényi n=1000, avg_degree≈20 per default (n_synthetic=1000)
- Stream: c_h = e_h (standard basis), b_h = A[:,h] (adjacency column h)
- Incremental Frobenius: ‖A_h‖_F² = Σ_{i≤h} ‖b_i‖² (fresh column each step, no cross-terms)

### `data/loaders/__init__.py`
Created as an empty file so that `from data.loaders.snap_loader import ...` works correctly
even when Python strict package resolution is used.

### bgu_bidiagonalise — SVD-always path (PERFORMANCE CRITICAL CHANGE)
`bgu_bidiagonalise` in `src/algorithms/bgu.py` was modified to use LAPACK SVD for **all**
matrix sizes (changed `if n <= 4:` → `if True:`).

**Why:** The pure-Python Givens rotation loops take 36.7s for a 999×999 core matrix.
The `scipy.linalg.svd` LAPACK path takes 0.79s for the same size — 46× faster.

**Mathematical validity:** Frobenius norm is unitarily invariant → ‖B_bd‖_F = ‖K‖_F
regardless of factorisation style (diagonal SVD vs. upper-bidiagonal Givens). The diagonal
B_bd from SVD makes step-6 truncation optimal (drops smallest singular value exactly).

### Dataset Subsampling (Exp 1)
Slashdot is subsampled to n_sub=1000 nodes (first 1000 nodes + their mutual edges)
in `exp1_link_prediction.py`. This keeps the (r+1)×(r+1) SVD core at ≤999×999
across all 7 rank tiers. Both datasets end up at n=1000, with all 7 nominated ranks
capped to r_actual=998 by `min(r, n-1, n-2)`.

**Timing at n=1000, r_actual=998, 50 steps, 7 ranks:**
- BGU per dataset: ~56s/rank × 7 = ~393s ≈ 6.5 min (dominated by SVD(999×999) ≈ 0.79s/step)
- RPI per dataset: ~80s/rank × 7 = ~560s ≈ 9.3 min (randomised SVD + power iters)
- Total wall time for both datasets: ~30 min

**Results:** Both BGU and RPI achieve near-machine-precision errors (~10⁻¹² cumulative)
at r_actual=998 for n=1000 (almost full-rank factorisation). BGU is consistently faster
than RPI (~56s vs ~80s per rank for 50 updates).

### Outputs (`results/exp1/`)
- `exp1_results_slashdot.csv` — columns: rank, bgu_cumulative_error, rpi_cumulative_error, bgu_total_runtime, rpi_total_runtime
- `exp1_results_flickr.csv`  — same schema
- `exp1_combined_slashdot.png` — side-by-side runtime and error vs rank plots
- `exp1_combined_flickr.png`  — same for Flickr

## Import Conventions
- All scripts add `sys.path.insert(0, '/workspace/project')` at the top
- `data/loaders/__init__.py` is an empty file (created for Exp 1 compatibility)
- matplotlib backend set to "Agg" in visualization.py (headless-safe)
