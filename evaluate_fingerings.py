"""Predict local resonances for all open/closed patterns of a saved design."""
import argparse
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from design_io import load_design
from polyscope_viewer import load_masks, load_mesh, note_name, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, default=Path("outputs/gun_three_holes.npz"))
    parser.add_argument("--mesh", type=Path, default=Path("assets/gun_viewer_example.stl"))
    parser.add_argument("--masks", type=Path, default=Path("assets/gun_viewer_example.npz"))
    parser.add_argument("--scale", type=float, default=.001)
    parser.add_argument("--output", type=Path, default=Path("outputs/gun_three_hole_frequencies.csv"))
    parser.add_argument("--frequency", type=float, default=190.)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--quadrature-order", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backend", choices=("scipy", "matlab", "cuda-arnoldi", "cuda-power"),
                        default="cuda-arnoldi")
    args = parser.parse_args()
    mesh = load_mesh(args.mesh, args.scale)
    masks = load_masks(args.masks, len(mesh.faces), ["inlet", "window", "bottom"], args.mesh)
    design = load_design(args.design, mesh, masks)
    if [hole.name for hole in design.holes] != ["middle", "ring", "pinky"]:
        parser.error("This comparison expects middle, ring, and pinky holes in that order")
    if design.state.get("bottom", False):
        parser.error("This comparison expects the bottom to be closed")
    fixed = np.zeros(len(design.mesh.faces), dtype=bool)
    for name, enabled in design.state.items():
        if enabled:
            fixed |= design.masks[name]
    results = {}
    n = len(design.holes)
    for count in range(n+1):
        for opened in combinations(range(n), count):
            parents = [results[tuple(i for i in opened if i != j)]["frequency_hz"] for j in opened]
            seed = max(parents) if parents else args.frequency
            mask = fixed.copy()
            for index in opened:
                mask |= design.hole_masks[index]
            candidate, residual, _ = predict(design.mesh, mask, seed, args.iterations,
                                              args.device, args.backend, args.quadrature_order)
            if not np.isfinite(candidate) or residual > .001:
                raise ValueError(f"Unreliable result for {opened}: {candidate}, residual {residual}")
            record = {"frequency_hz": float(candidate.real), "imaginary_hz": float(candidate.imag),
                      "residual": float(residual), "starting_hz": float(seed)}
            results[opened] = record
            print(f"{opened}: {candidate.real:.3f} Hz ({note_name(candidate.real)}), "
                  f"residual={residual:.3g}, seed={seed:.3f} Hz", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        fields = ["middle", "ring", "pinky", "frequency_hz", "note", "imaginary_hz", "residual", "starting_hz"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for opened, record in results.items():
            row = {name: ("open" if i in opened else "closed")
                   for i, name in enumerate(fields[:3])}
            row.update(record)
            row["note"] = note_name(record["frequency_hz"])
            writer.writerow(row)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
