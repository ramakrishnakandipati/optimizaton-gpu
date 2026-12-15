#!/usr/bin/env python3
"""WSL2 GPU verification for the GPU optimisation stack.

Checks: JAX, PyTorch, NVIDIA cuOpt (+ install), cuPDLPx, MPAX (raPDHG LP/QP),
CuPy and nvmath-python (dense + sparse).  Each check is isolated, so one broken
library never stops the others.

Usage (inside WSL2):
    python verify_wsl_opt_gpu.py [--only jax,torch,...] [--json out.json]

Test LP   : min -x - 2y  s.t. x + y <= 4, 0 <= x <= 3, 0 <= y <= 3   -> x=1, y=3, obj=-7
Test QP   : min 0.5(x^2+y^2) - 3x - 4y over the same set            -> x=1.5, y=2.5, obj=-10.25
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from importlib import metadata

import numpy as np

LP_EXPECTED = -7.0
QP_EXPECTED = -10.25
TOL = 1e-3  # PDHG-type solvers are first-order, so use a modest tolerance

# LP data: min c^T x  s.t.  A x <= b, lb <= x <= ub
C = np.array([-1.0, -2.0])
A = np.array([[1.0, 1.0]])
B = np.array([4.0])
LB = np.zeros(2)
UB = np.array([3.0, 3.0])

RESULTS: list[dict] = []


# --------------------------------------------------------------------------- helpers
def ver(*names: str) -> str:
    for n in names:
        try:
            return metadata.version(n)
        except metadata.PackageNotFoundError:
            continue
    return "n/a"


def gpu_mem_mib() -> int | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
        )
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


class Skip(Exception):
    pass


def run_check(key: str, title: str, fn):
    print(f"\n{'=' * 78}\n[{key}] {title}\n{'=' * 78}")
    rec = {"key": key, "title": title, "status": "FAIL", "info": {}}
    t0 = time.perf_counter()
    mem0 = gpu_mem_mib()
    try:
        rec["info"] = fn() or {}
        rec["status"] = "PASS"
    except Skip as e:
        rec["status"], rec["error"] = "SKIP", str(e)
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    rec["elapsed_s"] = round(time.perf_counter() - t0, 3)
    mem1 = gpu_mem_mib()
    if mem0 is not None and mem1 is not None:
        rec["gpu_mem_delta_mib"] = mem1 - mem0
    for k, v in rec["info"].items():
        print(f"  {k:<22}: {v}")
    if "error" in rec:
        print(f"  error                 : {rec['error']}")
    print(f"  --> {rec['status']}  ({rec['elapsed_s']} s)")
    RESULTS.append(rec)


def expect(name: str, got: float, want: float, tol: float = TOL):
    err = abs(got - want)
    if not np.isfinite(got) or err > tol * max(1.0, abs(want)):
        raise AssertionError(f"{name}: objective {got} != expected {want} (err {err:.2e})")
    return err


# --------------------------------------------------------------------------- checks
def check_env():
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "in_wsl": "microsoft" in open("/proc/version").read().lower() if os.path.exists("/proc/version") else False,
        "libcuda_wsl": os.path.exists("/usr/lib/wsl/lib/libcuda.so.1"),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
    }
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("nvidia-smi not found")
    info["nvidia-smi"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], text=True
    ).strip()
    if not info["in_wsl"]:
        raise RuntimeError("not running inside WSL2")
    return info


def check_jax():
    import jax
    import jax.numpy as jnp

    devs = jax.devices()
    gpu0 = [d for d in devs if d.platform in ("gpu", "cuda") and d.id == 0]
    if not gpu0:
        raise RuntimeError(f"no CudaDevice(id=0) in {devs}")
    x = jnp.ones((512, 512))
    r = float((x @ x).block_until_ready()[0, 0])
    if r != 512.0:
        raise AssertionError(f"matmul wrong: {r}")
    return {"version": jax.__version__, "devices": str(devs), "device0": str(gpu0[0]),
            "default_backend": jax.default_backend(), "matmul_ok": True}


def check_torch():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is False")
    a = torch.ones(512, 512, device="cuda")
    r = (a @ a).sum().item()
    torch.cuda.synchronize()
    if r != 512.0 ** 3:
        raise AssertionError(f"matmul wrong: {r}")
    return {"version": torch.__version__, "cuda_available": True, "device_name": torch.cuda.get_device_name(0),
            "capability": torch.cuda.get_device_capability(0), "torch_cuda": torch.version.cuda, "matmul_ok": True}


def check_cuopt():
    try:
        from cuopt.linear_programming import DataModel, SolverSettings, Solve
    except ImportError as e:
        raise Skip(f"cuopt not importable: {e}")
    dm = DataModel()
    # constraint x + y <= 4 as CSR, with -inf <= Ax <= 4
    dm.set_csr_constraint_matrix(A.ravel(), np.array([0, 1], dtype=np.int32), np.array([0, 2], dtype=np.int32))
    dm.set_constraint_lower_bounds(np.array([-np.inf]))
    dm.set_constraint_upper_bounds(B)
    dm.set_objective_coefficients(C)
    dm.set_variable_lower_bounds(LB)
    dm.set_variable_upper_bounds(UB)
    dm.set_maximize(False)
    s = SolverSettings()
    t0 = time.perf_counter()
    sol = Solve(dm, s)
    dt = (time.perf_counter() - t0) * 1e3
    obj = float(sol.get_primal_objective())
    err = expect("cuOpt", obj, LP_EXPECTED)
    return {"version": ver("cuopt-cu12", "cuopt-cu13", "cuopt"), "status": str(sol.get_termination_reason()), "solved_by": str(sol.get_solved_by()),
            "objective": obj, "expected": LP_EXPECTED, "abs_err": f"{err:.2e}",
            "x": np.round(np.asarray(sol.get_primal_solution()), 6).tolist(), "solve_ms": round(dt, 2)}


def check_cudaopt_install():
    """'cudaopt' verification = cuOpt installation sanity (wheels, CLI, GPU runtime)."""
    pkgs = {p: ver(p) for p in ("cuopt-cu12", "cuopt-cu13", "libcuopt-cu12", "libcuopt-cu13",
                                "libcuopt-client", "libcuopt-mathopt-cu12", "libcuopt-routing-cu12")}
    pkgs = {k: v for k, v in pkgs.items() if v != "n/a"}
    if not pkgs:
        raise Skip("no cuopt wheels installed")
    cli = shutil.which("cuopt_cli") or os.path.join(os.path.dirname(sys.executable), "cuopt_cli")
    info = {"wheels": pkgs, "cuopt_cli": cli if os.path.exists(cli) else "not found"}
    # CLI solve of a tiny MPS file on GPU
    if os.path.exists(cli):
        mps = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tiny_lp.mps")
        with open(mps, "w") as f:
            f.write("NAME TINY\nROWS\n N OBJ\n L C1\nCOLUMNS\n X OBJ -1.0 C1 1.0\n Y OBJ -2.0 C1 1.0\n"
                    "RHS\n RHS C1 4.0\nBOUNDS\n UP BND X 3.0\n UP BND Y 3.0\nENDATA\n")
        try:
            p = subprocess.run([cli, mps], capture_output=True, text=True, timeout=120)
            out = p.stdout + p.stderr
            info["cli_exit"] = p.returncode
            info["cli_optimal"] = "optimal" in out.lower()
            info["cli_tail"] = " | ".join(out.strip().splitlines()[-3:])
            if p.returncode != 0 or not info["cli_optimal"]:
                raise RuntimeError(f"cuopt_cli failed: {out[-400:]}")
        finally:
            if os.path.exists(mps):
                os.remove(mps)
    from cuopt.linear_programming import SolverMethod  # noqa: F401  (import proves libcuopt loads)
    info["libcuopt_loads"] = True
    return info


def check_cupdlpx():
    try:
        from cupdlpx import Model
    except ImportError as e:
        raise Skip(f"cupdlpx not importable: {e}")
    m = Model(C, A, np.array([-np.inf]), B, LB, UB)
    m.setParam("OptimalityTol", 1e-6)
    t0 = time.perf_counter()
    m.optimize()
    dt = (time.perf_counter() - t0) * 1e3
    obj = float(m.ObjVal)
    err = expect("cuPDLPx", obj, LP_EXPECTED)
    return {"version": ver("cupdlpx", "cupdlpx-cu12", "cupdlpx-cu13"), "status": m.StatusName, "objective": obj,
            "expected": LP_EXPECTED, "abs_err": f"{err:.2e}", "x": np.round(np.asarray(m.X), 5).tolist(),
            "iterations": int(m.IterCount), "solve_ms": round(dt, 2), "runtime_s": float(m.Runtime)}


def check_mpax():
    import jax
    import jax.numpy as jnp
    from mpax import create_lp, create_qp, raPDHG

    if not any(d.platform in ("gpu", "cuda") for d in jax.devices()):
        raise RuntimeError("JAX has no GPU; MPAX would run on CPU")
    solver = raPDHG(eps_abs=1e-6, eps_rel=1e-6)
    out = {"version": ver("mpax"), "backend": jax.default_backend()}

    # NOTE: use_sparse_matrix=True is required: with dense matrices MPAX 0.2.4 + JAX 0.12.1 returned
    # non-deterministic wrong answers on this tiny problem (see README, Known issues).
    # LP: A x = b (none), G x >= h  with G = -A, h = -b
    lp = create_lp(c=jnp.array(C), A=jnp.zeros((0, 2)), b=jnp.zeros(0), G=jnp.array(-A), h=jnp.array(-B),
                   l=jnp.array(LB), u=jnp.array(UB), use_sparse_matrix=True)
    t0 = time.perf_counter()
    r = solver.optimize(lp)
    r.primal_solution.block_until_ready()
    dt = (time.perf_counter() - t0) * 1e3
    obj = float(r.primal_objective)
    out.update(lp_objective=obj, lp_expected=LP_EXPECTED, lp_abs_err=f"{expect('MPAX LP', obj, LP_EXPECTED):.2e}",
               lp_x=np.round(np.asarray(r.primal_solution), 5).tolist(),
               lp_status=str(r.termination_status), lp_iters=int(r.iteration_count), lp_ms=round(dt, 2),
               lp_device=str(r.primal_solution.devices()))

    # QP: min 0.5 x'Qx + c'x, Q = I, c = [-3,-4]
    qp = create_qp(Q=jnp.eye(2), c=jnp.array([-3.0, -4.0]), A=jnp.zeros((0, 2)), b=jnp.zeros(0),
                   G=jnp.array(-A), h=jnp.array(-B), l=jnp.array(LB), u=jnp.array(UB), use_sparse_matrix=True)
    t0 = time.perf_counter()
    r = solver.optimize(qp)
    r.primal_solution.block_until_ready()
    dt = (time.perf_counter() - t0) * 1e3
    obj = float(r.primal_objective)
    out.update(qp_objective=obj, qp_expected=QP_EXPECTED, qp_abs_err=f"{expect('MPAX QP', obj, QP_EXPECTED):.2e}",
               qp_x=np.round(np.asarray(r.primal_solution), 5).tolist(),
               qp_status=str(r.termination_status), qp_iters=int(r.iteration_count), qp_ms=round(dt, 2))
    # unify keys for the summary table
    out.update(status=out["lp_status"], objective=obj, expected=QP_EXPECTED, solve_ms=out["lp_ms"],
               iterations=out["lp_iters"])
    return out


def _cupy_data(n=2000):
    import cupy as cp
    import cupyx.scipy.sparse as cps

    rng = np.random.default_rng(0)
    a = rng.standard_normal((n, n)).astype(np.float32)
    b = rng.standard_normal((n, n)).astype(np.float32)
    # sparse SPD-ish tridiagonal system
    main = np.full(n, 4.0, dtype=np.float32)
    off = np.full(n - 1, -1.0, dtype=np.float32)
    import scipy.sparse as sps
    s = sps.diags([off, main, off], [-1, 0, 1], format="csr", dtype=np.float32)
    return cp, cps, a, b, s


def check_cupy():
    try:
        import cupy  # noqa: F401
    except ImportError as e:
        raise Skip(f"cupy not importable: {e}")
    cp, cps, a, b, s = _cupy_data()
    from cupyx.scipy.sparse.linalg import cg

    da, db = cp.asarray(a), cp.asarray(b)
    (da @ db).sum()  # warm-up
    cp.cuda.Device().synchronize()
    t0 = time.perf_counter()
    dc = da @ db
    cp.cuda.Device().synchronize()
    t_dense = (time.perf_counter() - t0) * 1e3
    ok_dense = bool(np.allclose(cp.asnumpy(dc), a @ b, rtol=1e-2, atol=1e-2))

    ds = cps.csr_matrix(s)
    x = cp.ones(s.shape[0], dtype=cp.float32)
    t0 = time.perf_counter()
    y = ds @ x
    cp.cuda.Device().synchronize()
    t_spmv = (time.perf_counter() - t0) * 1e3
    ok_spmv = bool(np.allclose(cp.asnumpy(y), s @ np.ones(s.shape[0], dtype=np.float32), atol=1e-4))

    rhs = cp.asarray(s @ np.ones(s.shape[0], dtype=np.float32))
    t0 = time.perf_counter()
    sol, flag = cg(ds, rhs, rtol=1e-6)
    cp.cuda.Device().synchronize()
    t_cg = (time.perf_counter() - t0) * 1e3
    ok_cg = flag == 0 and float(cp.abs(sol - 1).max()) < 1e-3
    if not (ok_dense and ok_spmv and ok_cg):
        raise AssertionError(f"dense={ok_dense} spmv={ok_spmv} cg={ok_cg}")
    return {"version": cp.__version__, "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
            "dense_matmul_2000": f"{t_dense:.2f} ms ok={ok_dense}", "sparse_spmv_csr": f"{t_spmv:.2f} ms ok={ok_spmv}",
            "sparse_cg_solve": f"{t_cg:.2f} ms ok={ok_cg}"}


def check_nvmath():
    try:
        import nvmath
    except ImportError as e:
        raise Skip(f"nvmath not importable: {e}")
    cp, cps, a, b, s = _cupy_data()
    import nvmath.linalg.advanced as nla

    da, db = cp.asarray(a), cp.asarray(b)
    nla.matmul(da, db)  # warm-up / plan
    cp.cuda.Device().synchronize()
    t0 = time.perf_counter()
    dc = nla.matmul(da, db)
    cp.cuda.Device().synchronize()
    t_dense = (time.perf_counter() - t0) * 1e3
    ok_dense = bool(np.allclose(cp.asnumpy(dc), a @ b, rtol=1e-2, atol=1e-2))
    info = {"version": ver("nvmath-python"), "dense_matmul_2000": f"{t_dense:.2f} ms ok={ok_dense}"}
    if not ok_dense:
        raise AssertionError("nvmath dense matmul mismatch")

    # Sparse: nvmath.sparse.advanced.sparse_matmul style API (version dependent)
    try:
        import nvmath.sparse as nsp
        ds = cps.csr_matrix(s)
        xm = cp.ones((s.shape[0], 8), dtype=cp.float32)
        y = cp.zeros_like(xm)
        t0 = time.perf_counter()
        nsp.matmul(ds, xm, y)  # in-place: y = A @ x
        cp.cuda.Device().synchronize()
        t_sp = (time.perf_counter() - t0) * 1e3
        ref = s @ np.ones((s.shape[0], 8), dtype=np.float32)
        ok_sp = bool(np.allclose(cp.asnumpy(y), ref, atol=1e-4))
        info["sparse_matmul_csr"] = f"{t_sp:.2f} ms ok={ok_sp}"
        if not ok_sp:
            raise AssertionError("nvmath sparse matmul mismatch")
    except (ImportError, AttributeError, TypeError) as e:
        info["sparse_matmul_csr"] = f"SKIPPED ({type(e).__name__}: {e})"
    return info


CHECKS = [
    ("env", "Environment (WSL2 + NVIDIA driver)", check_env),
    ("jax", "JAX -> CudaDevice(id=0)", check_jax),
    ("torch", "PyTorch -> torch.cuda.is_available()", check_torch),
    ("cuopt", "NVIDIA cuOpt LP (GPU)", check_cuopt),
    ("cudaopt", "cuOpt installation / CLI verification", check_cudaopt_install),
    ("cupdlpx", "cuPDLPx LP (GPU)", check_cupdlpx),
    ("mpax", "MPAX raPDHG LP + QP (GPU)", check_mpax),
    ("cupy", "CuPy dense + sparse (GPU)", check_cupy),
    ("nvmath", "nvmath-python dense + sparse (GPU)", check_nvmath),
]


def summary():
    print(f"\n{'#' * 78}\nSUMMARY\n{'#' * 78}")
    print(f"{'check':<10}{'status':<8}{'objective':>14}{'expected':>12}{'time(s)':>10}  detail")
    for r in RESULTS:
        i = r["info"]
        obj = f"{i['objective']:.6f}" if isinstance(i.get("objective"), float) else "-"
        exp = f"{i['expected']:.2f}" if isinstance(i.get("expected"), float) else "-"
        detail = r.get("error", i.get("device_name") or i.get("device0") or "")
        print(f"{r['key']:<10}{r['status']:<8}{obj:>14}{exp:>12}{r['elapsed_s']:>10}  {str(detail)[:60]}")
    failed = [r["key"] for r in RESULTS if r["status"] == "FAIL"]
    print(f"\nOVERALL: {'FAIL ' + str(failed) if failed else 'PASS'}")
    return 1 if failed else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated check keys: " + ",".join(k for k, _, _ in CHECKS))
    ap.add_argument("--json", help="write results to this JSON file")
    args = ap.parse_args()
    only = set(args.only.split(",")) if args.only else None
    for key, title, fn in CHECKS:
        if only is None or key in only:
            run_check(key, title, fn)
    rc = summary()
    if args.json:
        with open(args.json, "w") as f:
            json.dump(RESULTS, f, indent=2, default=str)
    sys.exit(rc)


if __name__ == "__main__":
    main()
