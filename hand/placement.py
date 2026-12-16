"""Place finger holes on an instrument by posing the player's arm and hand around it.

Usage: python hand/placement.py hand/teapot.toml

The arm hangs from its fixed shoulder (hand_model.write_mjcf(..., "arm")) and the instrument's lip point sits at
the lips; the solver chooses the instrument's orientation and every arm and finger joint. Each hole finger's pad
and each grip contact (thumb pad, palm) must rest on the instrument and face it, the arm and hand must stay out
of the instrument and the head, the instrument must stay out of the head, the mouthpiece must point into the
mouth, and the joints are pulled toward the saved rest pose (arm included). A hole goes where its finger pad
touches, unless the setup pins it with fixed_holes_mm, which scores an existing layout instead. Random starts are solved with scipy least_squares; the lowest-cost pose that passes the hold check
wins. The hold check asks whether forces at the contacts and the lips, inside friction cones, can balance the
instrument's weight.

Contacts may land anywhere on the outer surface except near the lip point. A per-sample `allowed` mask is
where painted constraints will plug in.

Writes outputs/<setup>_placement.json (holes in the instrument frame) and outputs/<setup>_placement.xml (body
frame, z up; load its "placed" key in python -m mujoco.viewer), then opens the result in the viewer.
"""
from itertools import combinations
from pathlib import Path
import json
import sys
import tempfile
import tomllib
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
import mujoco.viewer
from scipy import ndimage
from scipy.optimize import least_squares, linprog
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hand.hand_model import FINGERS, load_hand, write_mjcf

VOXEL_MM = 1.0
SAMPLE_MM = 0.4
CLOSE_MM = 6.0                      # openings narrower than twice this are closed when filling the hollow shell
SKIN_MM = 2.0                       # how far soft tissue may press into the surface
CAPSULE_POINTS = np.linspace(-1, 1, 5)
HEAD_SAMPLES = 400                  # instrument surface points kept clear of the head
GRAVITY_N_PER_KG = 9.81
SMOOTH_VOXELS = 1.0                 # Gaussian blur of the signed distance, so the solver sees a smooth surface
REACH_COMFORT = 0.1                 # comfort weight scale while first pulling the contacts onto the surface


def _rotate_x(deg):
    return Rotation.from_euler("x", deg, degrees=True)


def place(setup_path):
    """Solve the arm and hand pose, the instrument's tilt and the hole positions for a placement setup TOML.

    Everything is posed in the body frame of hand_model.write_mjcf(..., "arm"): origin at the lips, x forward,
    y to the player's left, z up, gravity -z. The instrument's lip point sits at the lips; its orientation is
    solved, with the mouthpiece axis pulled toward -x (into the mouth).

    Returns:
        dict: "holes" and "grip" ({name: {"center_mm", "normal"}} in the instrument frame), "hold"
        ({"feasible", "grip_force_N", "contact_force_N"}), "cost", "qpos" (arm model), "instrument_quat"
        (w, x, y, z; instrument frame -> body frame), "lip_point_mm" and "hand" (load_hand output).
    """
    setup_path = Path(setup_path)
    setup = tomllib.loads(setup_path.read_text())
    inst, mouth, hand_cfg, cons, w = (setup[k] for k in ("instrument", "mouthpiece", "hand", "constraints", "weights"))

    tris = []
    for part, angle in zip(inst["parts"], inst["part_rotation_x_deg"]):
        raw = (setup_path.parent / part).read_bytes()
        n = int.from_bytes(raw[80:84], "little")
        stl = np.frombuffer(raw[84:84 + 50 * n], np.dtype([("normal", "<3f4"), ("v", "<9f4"), ("attr", "<u2")]))
        tris.append(_rotate_x(angle).apply(stl["v"].reshape(-1, 3).astype(float)).reshape(-1, 3, 3))
    tris = np.concatenate(tris)
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    tet_volume = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
    volume = tet_volume.sum()
    com = (tet_volume[:, None] * (a + b + c) / 4).sum(0) / volume
    weight_n = volume / 1000 * inst["pla_density_g_cm3"] / 1000 * GRAVITY_N_PER_KG

    keep = ~np.all(np.abs(tris[:, :, 2] - inst["seam_z_mm"]) < 1e-3, axis=1)
    cross = np.cross(b - a, c - a)[keep]
    area = np.linalg.norm(cross, axis=1) / 2
    rng = np.random.default_rng(setup["search"]["seed"])
    face = rng.choice(len(area), int(area.sum() / SAMPLE_MM ** 2), p=area / area.sum())
    u, v = rng.random((2, len(face)))
    u, v = np.where(u + v > 1, 1 - u, u), np.where(u + v > 1, 1 - v, v)
    points = a[keep][face] + u[:, None] * (b - a)[keep][face] + v[:, None] * (c - a)[keep][face]
    normals = cross[face] / (2 * area[face, None])

    lo = points.min(0) - CLOSE_MM - 40
    wall = np.zeros(np.ceil((points.max(0) + CLOSE_MM + 40 - lo) / VOXEL_MM).astype(int), bool)
    wall[tuple(np.round((points - lo) / VOXEL_MM).astype(int).T)] = True
    closing = CLOSE_MM / VOXEL_MM
    filled = ndimage.binary_fill_holes(ndimage.distance_transform_edt(~wall) <= closing)
    solid = (ndimage.distance_transform_edt(filled) > closing) | wall
    sdf_grid = VOXEL_MM * np.where(solid, 0.5 - ndimage.distance_transform_edt(solid), ndimage.distance_transform_edt(~solid) - 0.5)

    sdf_grid = ndimage.gaussian_filter(sdf_grid, SMOOTH_VOXELS)
    splines = [ndimage.spline_filter(g) for g in (sdf_grid, *np.gradient(sdf_grid))]

    def sample(grid, p):
        return ndimage.map_coordinates(grid, ((p - lo) / VOXEL_MM).T, order=3, mode="nearest", prefilter=False)

    def signed_distance(p):
        return sample(splines[0], p)

    def surface_normal(p):
        grad = np.stack([sample(g, p) for g in splines[1:]], axis=1)
        return grad / np.maximum(np.linalg.norm(grad, axis=1, keepdims=True), 1e-9)

    lip = np.asarray(mouth["lip_point_xyz"], float)
    axis = np.asarray(mouth["axis"], float) / np.linalg.norm(mouth["axis"])
    head_center = np.array([-mouth["head_radius_mm"], 0, 0])
    outer = signed_distance(points + 1.5 * normals) > 0
    allowed = outer & (np.linalg.norm(points - lip, axis=1) > mouth["keep_clear_mm"])
    allowed_tree = cKDTree(points[allowed])
    near_head = points[allowed][rng.choice(allowed.sum(), HEAD_SAMPLES, replace=False)] - lip

    hand = load_hand(setup_path.parent / hand_cfg["measurements"])
    with tempfile.TemporaryDirectory() as tmp:
        write_mjcf(hand, Path(tmp) / "hand.xml", "arm")
        model = mujoco.MjModel.from_xml_path(str(Path(tmp) / "hand.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("rest").id)
    joints = [model.joint(i) for i in range(model.njnt) if not model.joint(i).name.endswith("dip_flex")]
    adr = np.array([j.qposadr[0] for j in joints])
    q_lo, q_hi = np.array([j.range for j in joints]).T
    rest = data.qpos[adr].copy()
    dips = [(model.joint(f"{f}_dip_flex").qposadr[0], model.joint(f"{f}_pip_flex").qposadr[0],
             hand["digits"][f]["dip_pip_ratio"]) for f in FINGERS]
    names = hand_cfg["holes"] + hand_cfg["grip"]
    pinned_rows = [names.index(n) for n in hand_cfg["fixed_holes_mm"]]
    pinned_points = np.array(list(hand_cfg["fixed_holes_mm"].values()), float).reshape(-1, 3)
    pinned_normals = surface_normal(pinned_points)
    pinned_points -= signed_distance(pinned_points)[:, None] * pinned_normals
    sites = np.array([model.site(n if n == "palm" else f"{n}_pad").id for n in names])
    optional_sites = np.setdiff1d(np.arange(model.nsite), sites)
    capsules = np.where(model.geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE)[0]
    radii = np.repeat(model.geom_size[capsules, 0] * 1000, len(CAPSULE_POINTS))

    def pose(x):
        """Set the joints from x; return the instrument rotation (instrument -> body) as a matrix."""
        data.qpos[adr] = x[3:]
        for dip, pip, ratio in dips:
            data.qpos[dip] = ratio * data.qpos[pip]
        mujoco.mj_kinematics(model, data)
        return Rotation.from_rotvec(x[:3]).as_matrix()

    def contact_state(x):
        """Contacts in the instrument frame: pads, pad directions, their surface points and surface normals."""
        rotation = pose(x)
        pads, pad_normals = skin(sites, rotation)
        surface_normals = surface_normal(pads)
        targets = pads - signed_distance(pads)[:, None] * surface_normals
        targets[pinned_rows], surface_normals[pinned_rows] = pinned_points, pinned_normals
        return pads, pad_normals, targets, surface_normals

    def skin(site_ids, rotation):
        """Sites and their outward skin directions, in the instrument frame."""
        return data.site_xpos[site_ids] * 1000 @ rotation + lip, data.site_xmat[site_ids].reshape(-1, 3, 3)[:, :, 2] @ rotation

    def residuals(x, w):
        pads, pad_normals, targets, target_normals = contact_state(x)
        rotation = Rotation.from_rotvec(x[:3]).as_matrix()
        axes = data.geom_xmat[capsules].reshape(-1, 3, 3)[:, :, 2]
        body = (data.geom_xpos[capsules, None] * 1000 + CAPSULE_POINTS[None, :, None] * (model.geom_size[capsules, 1, None, None] * 1000) * axes[:, None]).reshape(-1, 3)
        overlap = np.maximum(0, radii - SKIN_MM - signed_distance(body @ rotation + lip))
        head = np.maximum(0, mouth["head_radius_mm"] + radii - np.linalg.norm(body - head_center, axis=1))
        instrument_in_head = np.maximum(0, mouth["head_radius_mm"] - np.linalg.norm(near_head @ rotation.T - head_center, axis=1))
        holes = pads[:len(hand_cfg["holes"])]
        crowding = [max(0.0, cons["min_hole_spacing_mm"] - np.linalg.norm(p - q)) for p, q in combinations(holes, 2)]
        outside_allowed = np.maximum(0, allowed_tree.query(targets)[0] - SAMPLE_MM)
        return np.concatenate([w["contact"] * (pads - targets).ravel(), w["contact"] * outside_allowed,
                               w["normal"] * (pad_normals + target_normals).ravel(),
                               w["penetration"] * overlap, w["penetration"] * head, w["penetration"] * instrument_in_head,
                               w["mouth"] * (rotation @ axis - [-1, 0, 0]), w["contact"] * np.array(crowding),
                               w["comfort"] * (x[3:] - rest) / (q_hi - q_lo)])

    def hold(x):
        """Can the contacts hold the instrument still? Uses the named contacts, the lips, and every other skin site
        that touches the surface (within SKIN_MM, facing it)."""
        _, _, targets, target_normals = contact_state(x)
        points, outward = skin(optional_sites, Rotation.from_rotvec(x[:3]).as_matrix())
        distance, normals = signed_distance(points), surface_normal(points)
        touching = (distance < SKIN_MM) & ((outward * normals).sum(1) < 0)
        touch_names = [model.site(i).name for i in optional_sites[touching]]
        targets = np.r_[targets, points[touching] - distance[touching, None] * normals[touching]]
        target_normals = np.r_[target_normals, normals[touching]]
        gravity = Rotation.from_rotvec(x[:3]).inv().apply([0, 0, -weight_n])
        contact_points, inward = np.r_[targets, lip[None]], -np.r_[target_normals, axis[None]]
        columns = []
        for p, n in zip(contact_points, inward):
            t1 = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0])
            t1 /= np.linalg.norm(t1)
            t2 = np.cross(n, t1)
            for edge in (n + cons["friction"] * t for t in (t1, -t1, t2, -t2)):
                columns.append(np.r_[edge, np.cross(p - com, edge) / 100])
        lp = linprog(np.ones(len(columns)), A_eq=np.array(columns).T, b_eq=np.r_[-gravity, 0, 0, 0], bounds=(0, None))
        forces = lp.x.reshape(-1, 4).sum(1) if lp.status == 0 else np.full(len(contact_points), np.nan)
        return {"feasible": lp.status == 0, "grip_force_N": float(forces.sum()),
                "contact_force_N": dict(zip(names + touch_names + ["lips"], forces.round(3).tolist()))}

    into_mouth = Rotation.align_vectors([[-1, 0, 0]], [axis])[0]
    solutions = []
    starts = setup["search"]["starts"]
    for start in range(starts):
        roll = Rotation.from_rotvec([rng.uniform(-np.pi, np.pi), 0, 0])
        x0 = np.r_[(roll * into_mouth).as_rotvec(), np.clip(rest, q_lo + 1e-6, q_hi - 1e-6)]
        for weights in (dict(w, normal=0.0, comfort=w["comfort"] * REACH_COMFORT), w):
            fit = least_squares(residuals, x0, bounds=(np.r_[np.full(3, -np.inf), q_lo], np.r_[np.full(3, np.inf), q_hi]),
                                x_scale=1.0, max_nfev=400, args=(weights,))
            x0 = fit.x
        holds = hold(fit.x)["feasible"]
        solutions.append((not holds, fit.cost, fit.x))
        print(f"start {start + 1}/{starts}: cost {fit.cost:.1f}, {'holds' if holds else 'does not hold'}", flush=True)
    _, cost, x = min(solutions, key=lambda s: s[:2])

    pads, _, targets, target_normals = contact_state(x)
    contacts = {n: {"center_mm": t.round(2).tolist(), "normal": nrm.round(4).tolist()} for n, t, nrm in zip(names, targets, target_normals)}
    return {"holes": {n: contacts[n] for n in hand_cfg["holes"]}, "grip": {n: contacts[n] for n in hand_cfg["grip"]},
            "hold": hold(x), "cost": float(cost), "qpos": data.qpos.tolist(),
            "instrument_quat": Rotation.from_rotvec(x[:3]).as_quat(scalar_first=True).tolist(), "lip_point_mm": lip.tolist(), "hand": hand}


if __name__ == "__main__":
    setup_path = Path(sys.argv[1])
    setup = tomllib.loads(setup_path.read_text())
    result = place(setup_path)
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    json_path, xml_path = out / f"{setup_path.stem}_placement.json", out / f"{setup_path.stem}_placement.xml"
    json_path.write_text(json.dumps({k: v for k, v in result.items() if k != "hand"}, indent=2))

    instrument = Rotation.from_quat(result["instrument_quat"], scalar_first=True)
    lip = np.array(result["lip_point_mm"])
    head_radius = setup["mouthpiece"]["head_radius_mm"]
    shoulder = np.array(result["hand"]["arm"]["shoulder_mm"])

    def metres(points_mm):
        return " ".join(f"{v:.6g}" for v in np.ravel(points_mm) / 1000)

    write_mjcf(result["hand"], xml_path, "arm")
    root = ET.parse(xml_path).getroot()
    asset, world = ET.SubElement(root, "asset"), root.find("worldbody")
    for i, (part, angle) in enumerate(zip(setup["instrument"]["parts"], setup["instrument"]["part_rotation_x_deg"])):
        ET.SubElement(asset, "mesh", name=f"part{i}", file=str((setup_path.parent / part).resolve()), scale="0.001 0.001 0.001")
        ET.SubElement(world, "geom", type="mesh", mesh=f"part{i}", rgba="0.7 0.75 0.85 0.7", pos=metres(instrument.apply(-lip)),
                      quat=" ".join(f"{v:.6g}" for v in (instrument * _rotate_x(angle)).as_quat(scalar_first=True)))
    for name, hole in result["holes"].items():
        ET.SubElement(world, "site", name=f"hole_{name}", pos=metres(instrument.apply(np.array(hole["center_mm"]) - lip)),
                      size="0.004", rgba="0.1 0.8 0.2 1")
    neck_base = [-head_radius, 0, shoulder[2]]
    for kind, size, ends in (("sphere", head_radius, None), ("capsule", 30, [[-head_radius, 0, 0], neck_base]),
                             ("capsule", 45, [shoulder, shoulder * [1, -1, 1]]), ("capsule", 60, [neck_base, np.add(neck_base, [0, 0, -250])])):
        placement = {"pos": metres([-head_radius, 0, 0])} if ends is None else {"fromto": metres(ends)}
        ET.SubElement(world, "geom", type=kind, size=str(size / 1000), rgba="0.9 0.8 0.7 0.3", **placement)
    ET.SubElement(root.find("keyframe"), "key", name="placed", qpos=" ".join(map(str, result["qpos"])))
    ET.indent(root)
    ET.ElementTree(root).write(xml_path, encoding="unicode")

    print(json.dumps({k: result[k] for k in ("holes", "hold", "cost")}, indent=2))
    print("wrote", json_path, xml_path)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("placed").id)
    mujoco.viewer.launch(model, data)
