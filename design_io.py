"""Save/load a fixed-topology viewer design without pickled objects."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from auto_tune import TuneTarget
from helmholtz_bem import TriangleMesh
from hole_design import FixedHoleTopology, Hole


@dataclass
class LoadedDesign:
    mesh: TriangleMesh
    masks: dict
    holes: list
    hole_masks: list
    hole_enabled: list
    state: dict
    scale: float
    topology: object
    targets: list


def base_fingerprint(mesh, masks):
    digest = hashlib.sha256()
    for array in (mesh.vertices, mesh.faces):
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(np.ascontiguousarray(array).tobytes())
    for name in sorted(masks):
        digest.update(name.encode("utf-8")+b"\0")
        digest.update(np.asarray(masks[name], dtype=np.uint8).tobytes())
    return digest.hexdigest()


def save_design(path, base_mesh, base_masks, mesh, masks, holes, hole_masks,
                hole_enabled, state, scale, topology, targets):
    """Write a single atomic NPZ file with topology, labels and GUI state."""
    path = Path(path)
    if path.suffix.lower() != ".npz":
        raise ValueError("Design file must have an .npz extension")
    if len(holes) != len(hole_masks) or len(holes) != len(hole_enabled):
        raise ValueError("Hole data is inconsistent")
    if holes and topology is None:
        raise ValueError("Holes require a fixed-topology reference")
    reference = topology.mesh if topology is not None else mesh
    if not np.array_equal(reference.faces, mesh.faces):
        raise ValueError("Current mesh does not match its reference topology")
    names = list(masks)
    if set(names) != set(base_masks) or set(state) != set(names):
        raise ValueError("Opening names do not match the base design")
    metadata = {
        "format": "printone-design", "version": 1,
        "base_fingerprint": base_fingerprint(base_mesh, base_masks),
        "scale": float(scale), "mask_names": names,
        "state": {name: bool(state[name]) for name in names},
        "holes": [{"center": np.asarray(h.center, float).tolist(),
                   "normal": np.asarray(h.normal, float).tolist(),
                   "radius_mm": float(h.radius_mm),
                   "reference_radius_mm": float(topology.radii[i]),
                   "reserve_mm": None if h.reserve_mm is None else float(h.reserve_mm),
                   "open": bool(hole_enabled[i]), "name": h.name}
                  for i, h in enumerate(holes)],
        "targets": [{"frequency": float(t.frequency), "label": str(t.label)} for t in targets],
    }
    data = {"metadata": np.asarray(json.dumps(metadata)),
            "vertices": reference.vertices, "faces": reference.faces,
            "masks": np.asarray([masks[name] for name in names], dtype=bool).reshape(len(names), len(mesh.faces)),
            "hole_masks": np.asarray(hole_masks, dtype=bool).reshape(len(holes), len(mesh.faces)),
            "target_masks": np.asarray([t.mask for t in targets], dtype=bool).reshape(len(targets), len(mesh.faces))}
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".printone-", suffix=".npz", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            np.savez_compressed(stream, **data)
        os.replace(temp, path)
    except BaseException:
        if os.path.exists(temp):
            os.unlink(temp)
        raise


def load_design(path, base_mesh, base_masks):
    """Validate source identity and restore the saved reference mesh and state."""
    with np.load(Path(path), allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"].item()))
        if metadata.get("format") != "printone-design" or metadata.get("version") != 1:
            raise ValueError("Unsupported design format")
        if metadata.get("base_fingerprint") != base_fingerprint(base_mesh, base_masks):
            raise ValueError("This design belongs to a different base mesh or boundary labels")
        scale = float(metadata["scale"])
        if not np.isfinite(scale) or not .25 <= scale <= 3.:
            raise ValueError("Saved scale is invalid")
        reference = TriangleMesh(data["vertices"], data["faces"])
        names = metadata["mask_names"]
        if not isinstance(names, list) or len(set(names)) != len(names) or set(names) != set(base_masks):
            raise ValueError("Saved opening labels do not match the base design")
        mask_array = data["masks"]
        hole_array = data["hole_masks"]
        target_array = data["target_masks"]
        hole_info, target_info = metadata["holes"], metadata["targets"]
        n = len(reference.faces)
        for array, count in ((mask_array, len(names)), (hole_array, len(hole_info)),
                             (target_array, len(target_info))):
            if array.dtype != np.bool_ or array.shape != (count, n):
                raise ValueError("Saved face masks do not match the saved mesh")
        masks = {name: mask_array[i].copy() for i, name in enumerate(names)}
        if set(metadata["state"]) != set(names) or any(type(v) is not bool for v in metadata["state"].values()):
            raise ValueError("Saved opening states are invalid")
        holes, initial_holes, enabled = [], [], []
        for item in hole_info:
            center, normal = np.asarray(item["center"], dtype=float), np.asarray(item["normal"], dtype=float)
            radius, initial = float(item["radius_mm"]), float(item["reference_radius_mm"])
            reserve = item["reserve_mm"]
            if (center.shape != (3,) or normal.shape != (3,) or not np.isfinite(center).all()
                    or not np.isfinite(normal).all() or np.linalg.norm(normal) == 0
                    or not 1 <= radius <= 8 or not 1 <= initial <= 8
                    or (reserve is not None and (not np.isfinite(float(reserve)) or float(reserve) <= 0))
                    or type(item["open"]) is not bool or not isinstance(item.get("name", ""), str)):
                raise ValueError("Saved hole parameters are invalid")
            holes.append(Hole(center, normal, radius, reserve_mm=reserve, name=item.get("name", "")))
            initial_holes.append(Hole(center, normal, initial, reserve_mm=reserve, name=item.get("name", "")))
            enabled.append(item["open"])
        hole_masks = [row.copy() for row in hole_array]
        topology = FixedHoleTopology(reference, masks, hole_masks, initial_holes, scale) if holes else None
        mesh = topology.deform([h.radius_mm for h in holes]) if topology is not None else reference
        targets = []
        for item, mask in zip(target_info, target_array):
            frequency = float(item["frequency"])
            if not np.isfinite(frequency) or frequency <= 0:
                raise ValueError("Saved target frequency is invalid")
            targets.append(TuneTarget(mask.copy(), frequency, str(item.get("label", ""))))
        return LoadedDesign(mesh, masks, holes, hole_masks, enabled,
                            metadata["state"], scale, topology, targets)
