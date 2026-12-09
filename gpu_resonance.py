"""Non-Hermitian CUDA shift-invert eigenvalue iterations.

The large matrices, LU factors and Krylov vectors remain on the GPU. Arnoldi's
small Hessenberg eigenproblem is solved on the CPU. All returned candidates
are checked against the original (possibly generalized) eigenproblem.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eig


@dataclass
class GPUResult:
    eigenvalue: complex
    vector: object
    residual: float
    iterations: int
    method: str


def nearest_eigenpair_with_fallback(matrix, derivative=None, method="arnoldi", tol=1e-6):
    """Use a larger Arnoldi space when clustered modes resist convergence."""
    if method in ("power", "arnoldi"):
        import cupy as cp
        from cupyx.scipy.linalg import lu_factor
        factor = lu_factor(cp.array(matrix, dtype=cp.complex128, order="F", copy=True),
                           overwrite_a=True, check_finite=False)
        try:
            return nearest_eigenpair(matrix, derivative, method=method, tol=tol,
                                     max_iterations=24 if method == "power" else 120,
                                     _factor=factor)
        except RuntimeError as exc:
            if "did not converge" not in str(exc):
                raise
            if method == "power":
                try:
                    result = nearest_eigenpair(matrix, derivative, method="arnoldi", tol=tol,
                                               _factor=factor)
                    result.method = "arnoldi-fallback"
                    return result
                except RuntimeError as retry:
                    if "did not converge" not in str(retry):
                        raise
            result = nearest_eigenpair(matrix, derivative, method="arnoldi", tol=tol,
                                       max_iterations=320, subspace=64, _factor=factor)
            result.method = "arnoldi-expanded"
            return result
    return nearest_eigenpair(matrix, derivative, method=method, tol=tol)


def nearest_eigenpair(matrix, derivative=None, method="arnoldi", tol=1e-6,
                      max_iterations=120, subspace=24, _factor=None):
    """Find lambda nearest zero, or delta near zero for A v = -delta B v.

    Inverse power and restarted Arnoldi use the operators A^-1 and -A^-1 B,
    respectively. LU uses pivoting. Nonconvergence raises RuntimeError.
    """
    import cupy as cp
    from cupyx.scipy.linalg import lu_factor, lu_solve

    a = cp.asarray(matrix, dtype=cp.complex128)
    b = None if derivative is None else cp.asarray(derivative, dtype=cp.complex128)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] < 2:
        raise ValueError("matrix must be a square matrix of size at least two")
    if b is not None and b.shape != a.shape:
        raise ValueError("derivative must match matrix shape")
    if method not in ("arnoldi", "power") or not np.isfinite(tol) or tol <= 0:
        raise ValueError("method must be arnoldi or power, and tolerance positive")
    if max_iterations < 1 or subspace < 2:
        raise ValueError("iteration and subspace limits must be positive")
    # lu_factor overwrites its own Fortran-order copy, never the input A.
    factor = (_factor if _factor is not None else
              lu_factor(cp.array(a, order="F", copy=True), overwrite_a=True, check_finite=False))

    def apply(x):
        rhs = x if b is None else -(b @ x)
        return lu_solve(factor, rhs, check_finite=False)

    def check(mu, vector):
        if not np.isfinite(mu) or abs(mu) < np.finfo(float).tiny:
            return None
        value = 1/mu
        av = a @ vector
        bv = vector if b is None else b @ vector
        residual_vector = av-value*bv if b is None else av+value*bv
        denominator = cp.linalg.norm(av)+abs(value)*cp.linalg.norm(bv)
        residual = float((cp.linalg.norm(residual_vector)/cp.maximum(denominator, 1e-300)).item())
        return value, residual

    rng = np.random.default_rng(719)
    x = cp.asarray(rng.standard_normal(a.shape[0])+1j*rng.standard_normal(a.shape[0]))
    x /= cp.linalg.norm(x)
    if method == "power":
        for iteration in range(1, max_iterations+1):
            y = apply(x)
            mu = complex(cp.vdot(x, y).item())
            norm = float(cp.linalg.norm(y).item())
            if not np.isfinite(norm) or norm == 0:
                raise RuntimeError("Inverse iteration produced a zero or non-finite vector")
            x = y/norm
            result = check(mu, x)
            if result is not None and result[1] <= tol:
                return GPUResult(result[0], x, result[1], iteration, method)
        raise RuntimeError(f"GPU inverse iteration did not converge in {max_iterations} iterations")

    iteration = 0
    while iteration < max_iterations:
        steps = min(subspace, max_iterations-iteration, a.shape[0]-1)
        basis = cp.empty((a.shape[0], steps+1), dtype=cp.complex128, order="F")
        h = cp.zeros((steps+1, steps), dtype=cp.complex128, order="F")
        basis[:, 0] = x
        actual = 0
        for j in range(steps):
            y = apply(basis[:, j])
            # Reorthogonalized classical Gram-Schmidt for non-normal problems.
            for _ in range(2):
                projection = basis[:, :j+1].conj().T @ y
                h[:j+1, j] += projection
                y -= basis[:, :j+1] @ projection
            norm = float(cp.linalg.norm(y).item())
            h[j+1, j] = norm
            actual = j+1
            iteration += 1
            if norm < 1e-14:
                break
            basis[:, j+1] = y/norm
        projected = cp.asnumpy(h[:actual, :actual])
        eigenvalues, eigenvectors = eig(projected, check_finite=False)
        choice = int(np.argmax(np.abs(eigenvalues)))
        mu = complex(eigenvalues[choice])
        x = basis[:, :actual] @ cp.asarray(eigenvectors[:, choice])
        x /= cp.linalg.norm(x)
        result = check(mu, x)
        if result is not None and result[1] <= tol:
            return GPUResult(result[0], x, result[1], iteration, method)
    raise RuntimeError(f"GPU Arnoldi did not converge in {max_iterations} iterations")
