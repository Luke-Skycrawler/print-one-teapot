"""Local linearization of the homogeneous mixed-boundary BEM problem.

This module requires SciPy; MATLAB Engine for Python is optional. A candidate
must be checked against a newly assembled nonlinear matrix at its predicted k.
"""
from pathlib import Path
import tempfile

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse.linalg import LinearOperator, eigs
from scipy.io import savemat, loadmat


def linearized_candidates(matrix, derivative, count=4, backend="scipy", tol=1e-9):
    """Find corrections delta k near zero in A v = -delta k B v.

    A and B are dense complex matrices at the same real k. The shift-invert
    operator -A^{-1} B has eigenvalues 1/delta k, so A, not B, is factored.
    Returns complex corrections and corresponding unit-norm column vectors.
    Candidates can be spurious or complex and require nonlinear verification.
    """
    a = np.asarray(matrix, dtype=np.complex128)
    b = np.asarray(derivative, dtype=np.complex128)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or b.shape != a.shape:
        raise ValueError("matrix and derivative must be equally sized square matrices")
    n = len(a)
    if not isinstance(count, (int, np.integer)) or not 1 <= count < n-1:
        raise ValueError("count must be between 1 and n-2")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or not np.isfinite(tol) or tol <= 0:
        raise ValueError("matrices and positive tolerance must be finite")
    if backend == "scipy":
        lu = lu_factor(a, check_finite=False)
        op = LinearOperator(a.shape, matvec=lambda v: lu_solve(lu, -(b @ v), check_finite=False),
                            dtype=np.complex128)
        inverse_delta, vectors = eigs(op, k=count, which="LM", tol=tol)
        delta = 1/inverse_delta
    elif backend == "matlab":
        try:
            import matlab.engine
        except ImportError as exc:
            raise ImportError("MATLAB Engine for Python is required for backend='matlab'") from exc
        with tempfile.TemporaryDirectory(prefix="bem_eigs_") as directory:
            input_path = Path(directory)/"matrices.mat"
            output_path = Path(directory)/"eigenpairs.mat"
            savemat(input_path, {"A": a, "B": b}, do_compression=False)
            engine = matlab.engine.start_matlab()
            try:
                engine.addpath(str(Path(__file__).resolve().parent), nargout=0)
                engine.bem_linearized_eigs(str(input_path), str(output_path),
                                           float(count), float(tol), nargout=0)
            finally:
                engine.quit()
            result = loadmat(output_path)
            delta, vectors = result["delta"].ravel(), result["vectors"]
    else:
        raise ValueError("backend must be 'scipy' or 'matlab'")
    order = np.argsort(np.abs(delta))
    return delta[order], vectors[:, order]
