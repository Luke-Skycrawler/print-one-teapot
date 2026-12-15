"""Remesh a closed STL with Houdini's Remesh SOP while retaining sharp edges.

Run with Houdini's hython, not a regular Python interpreter.
"""
import argparse
from pathlib import Path

import hou


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target-size", type=float, default=1.8,
                        help="target edge length in the STL's coordinate units")
    parser.add_argument("--sharp-angle", type=float, default=25,
                        help="minimum edge angle to preserve, in degrees")
    args = parser.parse_args()
    if args.target_size <= 0 or not 0 < args.sharp_angle < 180:
        parser.error("target-size must be positive and sharp-angle must be between 0 and 180")
    if not args.input.is_file():
        parser.error(f"input does not exist: {args.input}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    geo = hou.node("/obj").createNode("geo", "air_remesh")
    source = geo.createNode("file", "source")
    source.parm("file").set(str(args.input.resolve()))
    edges = geo.createNode("groupcreate", "sharp_edges")
    edges.setInput(0, source)
    edges.parm("groupname").set("sharp_edges")
    edges.parm("grouptype").set(2)  # edges
    edges.parm("groupbase").set(0)
    edges.parm("groupedges").set(1)
    edges.parm("dominedgeangle").set(1)
    edges.parm("minedgeangle").set(args.sharp_angle)
    remesh = geo.createNode("remesh", "remesh_surface")
    remesh.setInput(0, edges)
    remesh.parm("hard_edges").set("sharp_edges")
    remesh.parm("sizing").set(0)  # uniform
    remesh.parm("targetsize").set(args.target_size)
    remesh.parm("iterations").set(3)
    remesh.parm("smoothing").set(0)
    remesh.cook(force=True)
    if remesh.errors():
        raise RuntimeError("; ".join(remesh.errors()))
    result = remesh.geometry()
    result.saveToFile(str(args.output.resolve()))
    print(f"Wrote {args.output} with {len(result.points())} points and {len(result.prims())} faces")
    for warning in remesh.warnings():
        print(f"Warning: {warning}")


if __name__ == "__main__":
    main()
