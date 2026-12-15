# WSL2 GPU Optimisation Stack — Verification

`verify_wsl_opt_gpu.py` checks that the GPU optimisation stack works end to end under WSL2: JAX, PyTorch, NVIDIA cuOpt, cuPDLPx, MPAX (raPDHG), CuPy and nvmath-python. Each check is isolated, so one broken library does not stop the others. The script exits non-zero if any check fails.

**Result of the last run (2026-12-15): 9/9 checks PASS.**

## 1. Environment

| Item | Value |
|---|---|
| Host OS | Windows 11 Pro, WSL2 (kernel 5.15.167.4-microsoft-standard-WSL2) |
| WSL distro | Ubuntu-24.04 (glibc 2.39) |
| GPU / driver | NVIDIA GeForce RTX 3090, 24 GB, driver 617.24 (CUDA UMD 13.4) |
| CPU | Intel i9-12900KF, 62 GB RAM |
| Python env | conda env `opt_gpu_env`, Python 3.12.16 |
| CUDA toolkit used by wheels | CUDA 12.9 (`cu12` wheels) |

| Package | Version |
|---|---|
| jax / jaxlib / jax-cuda12-plugin | 0.12.1 |
| torch | 2.13.0+cu129 |
| cuopt-cu12 (libcuopt-cu12) | 26.10.1 |
| cupdlpx / cupdlpx-cu12 | 0.4.1 |
| mpax | 0.2.4 |
| cupy-cuda12x | 14.2.0 |
| nvmath-python | 1.1.0 |
| numpy / scipy | 2.4.6 / 1.18.1 |

## 2. How to run

Run inside WSL2 (not in Windows PowerShell):

```bash
wsl -d Ubuntu-24.04
source ~/miniforge3/etc/profile.d/conda.sh && conda activate opt_gpu_env
cd /mnt/d/Ramakrishna_D/Python/GitProjects/optimizaton-gpu/verify_environment
python verify_wsl_opt_gpu.py                      # all checks
python verify_wsl_opt_gpu.py --only jax,mpax      # a subset
python verify_wsl_opt_gpu.py --json results.json  # machine-readable results
echo $?                                           # 0 = all passed
```

Check keys: `env, jax, torch, cuopt, cudaopt, cupdlpx, mpax, cupy, nvmath`.

## 3. What each check verifies

All solvers get the same problem, so their answers can be compared.

* **LP:** `min -x - 2y  s.t.  x + y <= 4,  0 <= x <= 3,  0 <= y <= 3`. Optimum is `x=1, y=3`, objective **-7**.
* **QP (MPAX only):** `min 0.5(x²+y²) - 3x - 4y` over the same set. Optimum is `x=1.5, y=2.5`, objective **-10.25**.
* A solver passes when its objective is within 1e-3 (relative) of the expected value.

| Key | Verifies |
|---|---|
| `env` | Running inside WSL2, `/usr/lib/wsl/lib/libcuda.so.1` present, `nvidia-smi` works |
| `jax` | `jax.devices()` contains `CudaDevice(id=0)`; a 512×512 GPU matmul is correct |
| `torch` | `torch.cuda.is_available()` is True; prints the device name; GPU matmul is correct |
| `cuopt` | cuOpt Python API (`DataModel` / `Solve`) solves the LP on the GPU |
| `cudaopt` | cuOpt installation: wheels present, `libcuopt` loads, `cuopt_cli` solves an MPS file and reports Optimal |
| `cupdlpx` | cuPDLPx solves the LP (restarted PDHG on the GPU) |
| `mpax` | MPAX `raPDHG` (JAX, on the GPU) solves the LP and the QP |
| `cupy` | Dense 2000×2000 matmul, sparse CSR SpMV, and sparse CG solve on the GPU, checked against NumPy/SciPy |
| `nvmath` | `nvmath.linalg.advanced.matmul` (dense) and `nvmath.sparse.matmul` (CSR) on the GPU, checked against NumPy/SciPy |

"cudaopt" in the request was read as the cuOpt installation check (the `cudaopt` check above). If something else was meant, say so.

## 4. Results

### Summary (console output of the last run)

```
check     status       objective    expected   time(s)  detail
env       PASS                 -           -     0.271
jax       PASS                 -           -     1.996  cuda:0
torch     PASS                 -           -     0.743  NVIDIA GeForce RTX 3090
cuopt     PASS         -7.000000       -7.00     0.947
cudaopt   PASS                 -           -     1.409
cupdlpx   PASS         -7.000000       -7.00     0.054
mpax      PASS        -10.250004      -10.25     5.141
cupy      PASS                 -           -     0.787
nvmath    PASS                 -           -     0.301
OVERALL: PASS
```

### Per-check output

**JAX**: `devices: [CudaDevice(id=0)]`, `device0: cuda:0`, `default_backend: gpu`, version 0.12.1, matmul OK.

**PyTorch**: `cuda_available: True`, `device_name: NVIDIA GeForce RTX 3090`, capability (8, 6), torch CUDA 12.9, matmul OK.

**cuOpt**: status `Optimal`, objective `-7.0`, x = [1.0, 3.0], abs error 0. The solver ran dual simplex, barrier and PDLP concurrently, and dual simplex finished first.

**cudaopt (install check)**: `cuopt-cu12`, `libcuopt-cu12`, `libcuopt-client`, `libcuopt-mathopt-cu12` and `libcuopt-routing-cu12` are all 26.10.1. `cuopt_cli` exits 0 with `Status: Optimal  Objective: -7.00000000e+00`. `libcuopt` loads.

**cuPDLPx**: status `OPTIMAL`, objective `-6.999999983`, x = [1.0, 3.0], 600 iterations, 14 ms solver runtime, primal infeasibility 0, dual infeasibility 3.0e-9.

**MPAX raPDHG**: backend `gpu`, arrays on `CudaDevice(id=0)`.
* LP: objective `-7.0`, x = [1.0, 3.0], 201 iterations, termination status 2 (optimal).
* QP: objective `-10.250004`, x = [1.5, 2.5], 393 iterations, termination status 2 (optimal).
* Times of 1.6–1.9 s per solve include JIT compilation.

**CuPy**: dense 2000×2000 matmul 5.1 ms, CSR SpMV 38 ms (includes first-call setup), CG solve 441 ms. All match NumPy/SciPy.

**nvmath-python**: dense matmul 7.6 ms, sparse CSR matmul 69 ms. Both match NumPy/SciPy.

## 5. Solver comparison

All solvers received the same LP (expected objective -7). Times are from a single run on a tiny problem. They show start-up and fixed overhead, not solver speed on real problems.

| | NVIDIA cuOpt | cuPDLPx | MPAX (raPDHG) |
|---|---|---|---|
| Version | 26.10.1 | 0.4.1 | 0.2.4 |
| Algorithm | Concurrent dual simplex, barrier and PDLP (GPU PDLP); presolve with PSLP | Restarted PDHG, first order, with PSLP presolve | Reflected, restarted, accelerated PDHG in JAX |
| Problem types | LP, MILP, routing | LP | LP, QP (convex) |
| API style | C++/Python (`DataModel`, `Solve`), CLI, server | Python (`Model`), scipy-sparse input | Python/JAX (`create_lp`, `create_qp`, `raPDHG`) |
| Runs on GPU | Yes (PDLP and barrier use the GPU; dual simplex is CPU-based) | Yes (cuSPARSE SpMV) | Yes, through JAX/XLA |
| Status | Optimal | OPTIMAL | 2 (optimal) |
| LP objective | -7.000000 | -6.999999983 | -7.000000 |
| Abs error vs -7 | 0 | 1.7e-8 | 0 |
| Solution x | [1, 3] | [1, 3] | [1, 3] |
| Iterations | 1 (dual simplex) | 600 | 201 |
| Solve time (this run) | 81 ms (Python call) | 32 ms (call), 14 ms (solver) | 1866 ms (includes JIT) |
| Also solves QP | No (this check) | No | Yes: -10.250004 (error 3.8e-6) |
| Accuracy class | Exact (simplex) | 1e-6 relative tolerance | 1e-6 tolerance (float32 JAX) |
| Check result | PASS | PASS | PASS |

### Whole-stack comparison

| Component | Version | Status | Key output | Time (s) | GPU mem change (MiB) |
|---|---|---|---|---|---|
| env | – | PASS | WSL2 + RTX 3090, driver 617.24 | 0.27 | 0 |
| JAX | 0.12.1 | PASS | `[CudaDevice(id=0)]` | 2.00 | 4057 |
| PyTorch | 2.13.0+cu129 | PASS | RTX 3090, CUDA 12.9 | 0.74 | 74 |
| cuOpt | 26.10.1 | PASS | Optimal, -7.0 | 0.95 | 0 |
| cuOpt install | 26.10.1 | PASS | CLI Optimal, libcuopt loads | 1.41 | 0 |
| cuPDLPx | 0.4.1 | PASS | OPTIMAL, -7.0 | 0.05 | 14 |
| MPAX | 0.2.4 | PASS | LP -7.0, QP -10.25 | 5.14 | 0 |
| CuPy | 14.2.0 | PASS | dense 5.1 ms, SpMV 38 ms, CG 441 ms | 0.79 | 10 |
| nvmath-python | 1.1.0 | PASS | dense 7.6 ms, sparse 69 ms | 0.30 | 0 |

The GPU memory change is read from `nvidia-smi` and is only a rough guide. Other processes share this GPU, and libraries reuse memory that earlier checks already allocated.

## 6. Known issues and notes

* **MPAX gives wrong answers with dense matrices.** With `use_sparse_matrix=False`, MPAX 0.2.4 on JAX 0.12.1 returned non-deterministic, wrong results on this tiny problem. In one run the objective was -2.0 instead of -7. In another, repeated solves of the same problem differed from each other, and some runs hit the iteration limit. With `use_sparse_matrix=True` (the MPAX default), the solve was correct in every test, including after a GPU matmul and across repeated solves. The script uses the sparse path. I did not find the root cause. Do not rely on the dense path until it is fixed.
* **MPAX has no default iteration limit** (`2147483647`). If it fails to converge it can appear to hang. Set `iteration_limit` when experimenting.
* **JAX memory warning.** `bfc_allocator ... initial shared region is 3.70GiB instead of the configured 18.00GiB` appears because other processes already use part of the GPU. It is harmless for these checks.
* **Termination status codes.** MPAX prints the integer status (2 = optimal) and cuOpt `solved_by` is also an integer. The cuOpt status text (`Optimal`) comes from `get_termination_reason()`.
* **cuOpt timing.** The first Python call takes about 1 s (CUDA init and presolve). The later call in the same process took 81 ms.
* **API changes between versions.** `cupyx.scipy.sparse.linalg.cg` uses `rtol`, not `tol`, in CuPy 14. `nvmath.sparse.matmul` is in-place only, so the output matrix must be passed.
* **Windows vs WSL.** This script only works inside WSL2. Run on Windows, it fails the `env` check on purpose.

## 7. Files

* `verify_wsl_opt_gpu.py`: the verification script.
* `results.json`: JSON output from the last run.
* `README.md`: this file.
