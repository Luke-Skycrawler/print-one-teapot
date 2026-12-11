"""Finite-difference, bounded multi-fingering hole-radius tuning."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass
class TuneTarget:
    mask: np.ndarray
    frequency: float
    label: str = ""


@dataclass
class TuneResult:
    radii: np.ndarray
    frequencies: np.ndarray
    errors_cents: np.ndarray
    evaluations: int
    converged: bool
    message: str


def tune_holes(topology, targets, initial_radii, predictor, *, step_mm=.1,
               max_evaluations=12, difference="central", progress=None):
    """Fit target frequencies using finite differences on fixed face IDs.

    `predictor(mesh, mask, starting_frequency)` returns a positive frequency.
    Each trial begins near its target, so modes should be independently checked
    for tracking; this is not a global search or a blowing simulation.
    """
    x0 = np.asarray(initial_radii, dtype=float)
    if x0.ndim != 1 or not len(x0) or not np.isfinite(x0).all() or np.any((x0 < 1) | (x0 > 8)):
        raise ValueError("Start with at least one radius between 1 and 8 mm")
    if not targets or not np.isfinite(step_mm) or step_mm <= 0 or max_evaluations < 1:
        raise ValueError("Add a target and choose a positive finite-difference step")
    if difference not in ("central", "forward"):
        raise ValueError("difference must be central or forward")
    for target in targets:
        if not np.isfinite(target.frequency) or target.frequency <= 0:
            raise ValueError("Target frequencies must be finite and positive")
        if np.asarray(target.mask).dtype != np.bool_ or np.asarray(target.mask).shape != (len(topology.mesh.faces),):
            raise ValueError("Target masks must match the fixed mesh")
    goal = np.asarray([t.frequency for t in targets], dtype=float)
    cache = {}
    evaluations = 0

    class InvalidGeometry(ValueError):
        pass

    def evaluate(radii):
        nonlocal evaluations
        key = tuple(np.asarray(radii, dtype=float))
        if key not in cache:
            try:
                mesh = topology.deform(radii)
            except ValueError as exc:
                raise InvalidGeometry(str(exc)) from exc
            frequencies = []
            for index, target in enumerate(targets):
                if progress:
                    progress(f"Evaluating design {evaluations+1}, target {index+1}/{len(targets)}")
                frequency = float(predictor(mesh, target.mask, target.frequency))
                if not np.isfinite(frequency) or frequency <= 0:
                    raise ValueError("Prediction returned an invalid frequency")
                frequencies.append(frequency)
            frequencies = np.asarray(frequencies)
            cache[key] = (frequencies, 1200*np.log2(frequencies/goal))
            evaluations += 1
        return cache[key]

    def residual(radii):
        try:
            return evaluate(radii)[1]
        except InvalidGeometry:
            # Invalid mesh proposals are unattractive to the optimizer. The
            # final solution is checked again before returning.
            return np.full(len(targets), 1e5)

    def jacobian(radii):
        center = evaluate(radii)[1]
        jac = np.empty((len(targets), len(radii)))
        for i in range(len(radii)):
            left, right = radii.copy(), radii.copy()
            left[i], right[i] = max(1., radii[i]-step_mm), min(8., radii[i]+step_mm)
            yl = yr = None
            if left[i] < radii[i] and (difference == "central" or right[i] == radii[i]):
                try:
                    yl = evaluate(left)[1]
                except InvalidGeometry:
                    pass
            if right[i] > radii[i]:
                try:
                    yr = evaluate(right)[1]
                except InvalidGeometry:
                    pass
            if difference == "forward" and yr is None and yl is None and left[i] < radii[i]:
                try:
                    yl = evaluate(left)[1]
                except InvalidGeometry:
                    pass
            if yl is not None and yr is not None:
                jac[:, i] = (yr-yl)/(right[i]-left[i])
            elif yr is not None:
                jac[:, i] = (yr-center)/(right[i]-radii[i])
            elif yl is not None:
                jac[:, i] = (center-yl)/(radii[i]-left[i])
            else:
                raise ValueError(f"Cannot perturb hole {i+1} without damaging the mesh")
        return jac

    # Verify the initial geometry rather than replacing its error with a penalty.
    evaluate(x0)
    result = least_squares(residual, x0, jac=jacobian, bounds=(1., 8.),
                           max_nfev=max_evaluations, ftol=1e-4, xtol=1e-4, gtol=1e-4)
    frequencies, errors = evaluate(result.x)
    return TuneResult(result.x.copy(), frequencies.copy(), errors.copy(), evaluations,
                      bool(result.success), str(result.message))
