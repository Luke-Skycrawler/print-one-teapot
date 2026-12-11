"""Fit five requested notes on the saved right-handed gun design.

Configurations use middle/ring/pinky order; c=covered, o=open. The fit is
local, uses fixed topology and minimizes equal-weight pitch errors in cents.
"""
import argparse
import csv
from dataclasses import replace
from pathlib import Path
import time

import numpy as np

from auto_tune import TuneTarget, tune_holes
from design_io import load_design, save_design
from polyscope_viewer import load_masks, load_mesh, predict


SPECS = (("cco", "F5", 77, 692.3856114806141),
         ("coc", "G5", 79, 769.0574444601541),
         ("coo", "A5", 81, 895.2257508167686),
         ("oco", "B5", 83, 1003.1585658885442),
         ("ooo", "C6", 84, 1064.4012632699194))


def five_note_targets(design):
    """Return target masks and equal-tempered frequencies for the five notes."""
    if [hole.name for hole in design.holes] != ["middle", "ring", "pinky"]:
        raise ValueError("Design must have middle, ring, and pinky holes in that order")
    if not design.state.get("inlet") or not design.state.get("window") or design.state.get("bottom"):
        raise ValueError("Expected inlet and window open and the magazine bottom closed")
    fixed = design.masks["inlet"] | design.masks["window"]
    targets = []
    for fingering, note, midi, _ in SPECS:
        mask = fixed.copy()
        for index, state in enumerate(fingering):
            if state == "o":
                mask |= design.hole_masks[index]
        targets.append(TuneTarget(mask, 440*2**((midi-69)/12), f"{fingering} {note}"))
    return targets


def optimize_five_notes(design, *, device="cuda:0", backend="cuda-arnoldi",
                        order=8, max_evaluations=4, step_mm=.1,
                        difference="forward", starting_frequencies=None, progress=print):
    """Tune this design and return the fit plus starting predicted frequencies.

    Uses finite differences and one local eigenvalue update. The default seeds
    are from the checked 3 mm design; a different design needs explicit seeds.
    Validity and residual are checked for every trial. This is a local fit.
    """
    if design.topology is None:
        raise ValueError("Design must include fixed hole topology")
    targets = five_note_targets(design)
    if starting_frequencies is None:
        if any(abs(h.radius_mm-3.) > 1e-9 for h in design.holes):
            raise ValueError("Provide starting frequencies when the holes are not all 3 mm")
        starting_frequencies = [spec[3] for spec in SPECS]
    starting_frequencies = np.asarray(starting_frequencies, dtype=float)
    if starting_frequencies.shape != (5,) or not np.isfinite(starting_frequencies).all() or np.any(starting_frequencies <= 0):
        raise ValueError("Provide five positive starting frequencies in target order")
    seeds = {target.frequency: float(seed) for target, seed in zip(targets, starting_frequencies)}
    baseline = {}

    def predictor(mesh, mask, target_frequency):
        candidate, residual, _ = predict(mesh, mask, seeds[target_frequency], 1,
                                         device, backend, order)
        if residual > .001:
            raise ValueError(f"Unreliable eigenvalue candidate: residual {residual:g}")
        if target_frequency not in baseline:
            baseline[target_frequency] = float(candidate.real)
        return float(candidate.real)

    result = tune_holes(design.topology, targets, [h.radius_mm for h in design.holes],
                        predictor, step_mm=step_mm, max_evaluations=max_evaluations,
                        difference=difference, progress=progress)
    return result, np.asarray([baseline[t.frequency] for t in targets]), targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, default=Path("outputs/gun_three_holes.npz"))
    parser.add_argument("--mesh", type=Path, default=Path("assets/gun_viewer_example.stl"))
    parser.add_argument("--masks", type=Path, default=Path("assets/gun_viewer_example.npz"))
    parser.add_argument("--output-design", type=Path, default=Path("outputs/gun_five_notes_tuned.npz"))
    parser.add_argument("--output-csv", type=Path, default=Path("outputs/gun_five_notes_fit.csv"))
    parser.add_argument("--max-evaluations", type=int, default=4,
                        help="optimizer objective-step limit; finite-difference trials are additional")
    parser.add_argument("--step-mm", type=float, default=.1)
    parser.add_argument("--difference", choices=("forward", "central"), default="forward")
    parser.add_argument("--seed-csv", type=Path, help="previous fit CSV containing after_hz")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backend", choices=("scipy", "matlab", "cuda-arnoldi", "cuda-power"),
                        default="cuda-arnoldi")
    parser.add_argument("--order", type=int, default=8)
    parser.add_argument("--force", action="store_true", help="overwrite existing output files")
    args = parser.parse_args()
    if not args.force and (args.output_design.exists() or args.output_csv.exists()):
        parser.error("Output already exists; choose another path or pass --force")
    base = load_mesh(args.mesh, .001)
    base_masks = load_masks(args.masks, len(base.faces), ["inlet", "window", "bottom"], args.mesh)
    design = load_design(args.design, base, base_masks)
    starting_frequencies = None
    if args.seed_csv is not None:
        with args.seed_csv.open(newline="", encoding="utf-8") as stream:
            seed_rows = {row["fingering"]: float(row["after_hz"]) for row in csv.DictReader(stream)}
        starting_frequencies = [seed_rows[spec[0]] for spec in SPECS]
    started = time.perf_counter()
    result, before, targets = optimize_five_notes(
        design, device=args.device, backend=args.backend, order=args.order,
        max_evaluations=args.max_evaluations, step_mm=args.step_mm, difference=args.difference,
        starting_frequencies=starting_frequencies, progress=lambda message: print(message, flush=True))
    print(f"Optimization {'converged' if result.converged else 'stopped'}: {result.message}", flush=True)
    print("radii_mm", result.radii, "designs", result.evaluations,
          "seconds", round(time.perf_counter()-started, 1), flush=True)
    # Reassemble and check both baseline and final candidates with the same
    # three local iterations. Optimization itself uses cheaper one-step solves.
    final_mesh = design.topology.deform(result.radii)
    verified_before = []
    after = []
    residuals = []
    for target, initial_seed, seed in zip(targets, before, result.frequencies):
        initial_candidate, initial_residual, _ = predict(
            design.mesh, target.mask, initial_seed, 3, args.device, args.backend, args.order)
        if initial_residual > .001:
            raise ValueError(f"Initial {target.label} residual too large: {initial_residual:g}")
        candidate, residual, _ = predict(final_mesh, target.mask, seed, 3,
                                          args.device, args.backend, args.order)
        if residual > .001:
            raise ValueError(f"Final {target.label} residual too large: {residual:g}")
        after.append(candidate.real)
        verified_before.append(initial_candidate.real)
        residuals.append(residual)
        print(f"verify {target.label}: {candidate.real:.3f} Hz, residual {residual:.3g}", flush=True)
    holes = [replace(h, radius_mm=float(r)) for h, r in zip(design.holes, result.radii)]
    save_design(args.output_design, base, base_masks, final_mesh, design.masks, holes,
                design.hole_masks, design.hole_enabled, design.state, design.scale,
                design.topology, targets)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["fingering", "note", "target_hz", "before_hz", "before_error_cents",
                         "after_hz", "after_error_cents", "after_residual"])
        for spec, target, old, new, residual in zip(SPECS, targets, verified_before, after, residuals):
            writer.writerow([spec[0], spec[1], target.frequency, old,
                             1200*np.log2(old/target.frequency), new,
                             1200*np.log2(new/target.frequency), residual])
    print(f"Wrote {args.output_design} and {args.output_csv}")


if __name__ == "__main__":
    main()
