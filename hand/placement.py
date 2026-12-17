"""Place finger holes on an instrument by posing the player's arm and hand around it.

Usage: python hand/placement.py hand/teapot.toml

Pose first, seeded for coverage: hole layouts are sampled on the allowed surface (holes ordered away from the
lip point, index first; neighbours between min_hole_spacing_mm and max_hole_spacing_mm apart), and each one
seeds a solve from a random pose (shoulder and elbow near rest, forearm, wrist and fingers anywhere in range,
no self-overlap; the instrument rolled to bring the holes nearest the pads). The arm hangs from its fixed
shoulder (hand_model.write_mjcf(..., "arm")), the instrument's lip point sits at the lips, and scipy
least_squares chooses the instrument's orientation and every arm and finger joint. A first stage pulls the hole pads onto the seed layout; the second frees them, so each hole goes where
its pad lands, and minimises the full score: each hole pad sits on the surface, the grip contacts (thumb pad,
palm) rest on the surface, everything faces the surface, the arm and hand stay out of the instrument, the head
and themselves (capsules of bodies that are not parent and child), the instrument stays out of the head, the
mouthpiece points into the mouth, the supports hold the instrument under every fingering (see hold; in the
score, the leftover force and torque of a non-negative least-squares fit of the support pushes, where distant
supports cost more and every newton costs a little), and the joints stay near the saved rest pose. A pose is
valid only if every hole pad is on its hole within a tolerance band (contact_tolerance_mm,
contact_tolerance_deg); valid holding poses win over valid non-holding ones, which win over invalid ones, and
the lowest cost wins within each. The hold check asks whether, for every fingering of the holes, the supports
(thumb, palm and other touching skin, with friction; the lips, only along the mouthpiece axis) can balance the
instrument's weight plus each covering finger's seal press.
fixed_holes_mm scores one given layout instead, pinned in both stages.

Contacts may land anywhere on the outer surface except near the lip point. A per-sample `allowed` mask is
where painted constraints will plug in.

Writes outputs/<setup>_placement_v<N>.json (holes in the instrument frame) and outputs/<setup>_placement_v<N>.xml
(body frame, z up; load its "placed" key in python -m mujoco.viewer), N being the next unused version from 10
up, then opens the result in the viewer. The JSON's "considered" lists every solve (its seed layout and where
its holes landed); the viewer marks each landed hole as a flat yellow disc.
"""
from concurrent.futures import ProcessPoolExecutor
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
from scipy.optimize import least_squares, linprog, nnls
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
SUPPORT_FADE_MM = 10.0              # a support counts less the farther past SKIN_MM it is from the surface, none past this
SUPPORT_EFFORT = 0.2                # cost of support force relative to unbalanced load, so cradles beat squeezes
STATUSES = ["holds", "does not hold", "pads off holes"]   # solve outcomes, best first
ARM_JITTER_DEG = 15.0               # spread of random start shoulder and elbow angles around rest
REACH_COMFORT = 0.1                 # comfort weight scale while first pulling the contacts onto the surface


def _rotate_x(deg):
    return Rotation.from_euler("x", deg, degrees=True)


def build(setup_path):
    """Load a placement setup and build its problem.

    Everything is posed in the body frame of hand_model.write_mjcf(..., "arm"): origin at the lips, x forward,
    y to the player's left, z up, gravity -z. The instrument's lip point sits at the lips; its orientation is
    solved, with the mouthpiece axis pulled toward -x (into the mouth). x = [instrument rotation vector,
    non-DIP joint angles]. pinned = (hole points, surface normals) in the instrument frame, or None to let
    each hole go where its pad lands.

    Returns:
        dict: "solve" (x0, [(weights, pinned), ...] stages -> (cost, status, x), status one of STATUSES; the
        hold check uses the last stage's pinned), "contact_state" (x, pinned -> pads, pad directions, surface
        points, surface normals), "hold" (x, pinned -> hold report), "layout_jobs" (solve arguments for each
        seed layout), and "data", "names", "lip", "hand".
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
    n_holes = len(hand_cfg["holes"])
    sites = np.array([model.site(n if n == "palm" else f"{n}_pad").id for n in names])
    hole_bodies = [i for i in range(model.nbody) if model.body(i).name.split("_")[0] in hand_cfg["holes"]]
    support_sites = np.array([i for i in range(model.nsite) if i not in sites and model.site_bodyid[i] not in hole_bodies])
    hold_sites = np.r_[sites[n_holes:], support_sites]
    capsules = np.where(model.geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE)[0]
    radii = np.repeat(model.geom_size[capsules, 0] * 1000, len(CAPSULE_POINTS))
    body_of, parent = model.geom_bodyid[capsules], model.body_parentid
    self_pairs = np.array([(i, k) for i, k in combinations(range(len(capsules)), 2) if body_of[i] != body_of[k]
                           and parent[body_of[i]] != body_of[k] and parent[body_of[k]] != body_of[i]])
    self_reach = model.geom_size[capsules[self_pairs], 0].sum(1) * 1000 - SKIN_MM

    def pose(x):
        """Set the joints from x; return the instrument rotation (instrument -> body) as a matrix."""
        data.qpos[adr] = x[3:]
        for dip, pip, ratio in dips:
            data.qpos[dip] = ratio * data.qpos[pip]
        mujoco.mj_kinematics(model, data)
        return Rotation.from_rotvec(x[:3]).as_matrix()

    def contact_state(x, pinned):
        rotation = pose(x)
        pads, pad_normals = skin(sites, rotation)
        surface_normals = surface_normal(pads)
        targets = pads - signed_distance(pads)[:, None] * surface_normals
        if pinned is not None:
            targets[:n_holes], surface_normals[:n_holes] = pinned
        return pads, pad_normals, targets, surface_normals

    def skin(site_ids, rotation):
        """Sites and their outward skin directions, in the instrument frame."""
        return data.site_xpos[site_ids] * 1000 @ rotation + lip, data.site_xmat[site_ids].reshape(-1, 3, 3)[:, :, 2] @ rotation

    def wrench_columns(points, inward, friction):
        """Force and torque (about the centre of mass, per 100 mm) of each contact's 4 friction-pyramid edges."""
        t1 = np.cross(inward, np.where(np.abs(inward[:, :1]) < 0.9, [1.0, 0, 0], [0, 1.0, 0]))
        t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
        t2 = np.cross(inward, t1)
        edges = (inward[:, None] + np.asarray(friction)[:, None, None] * np.stack([t1, -t1, t2, -t2], 1)).reshape(-1, 3)
        return np.c_[edges, np.cross(np.repeat(points, 4, axis=0) - com, edges) / 100].T

    def fingering_loads(rotation, targets, target_normals):
        """{"index+middle", ..., "none": force and torque that the instrument's weight and the covering fingers'
        seal presses put on the instrument}."""
        presses = -cons["seal_force_N"] * target_normals[:n_holes]
        torques = np.cross(targets[:n_holes] - com, presses) / 100
        gravity = rotation.T @ [0, 0, -weight_n]
        return {"+".join(hand_cfg["holes"][i] for i in pressed) or "none": np.r_[gravity + presses[list(pressed)].sum(0), torques[list(pressed)].sum(0)]
                for count in range(n_holes, -1, -1) for pressed in combinations(range(n_holes), count)}

    def self_overlap():
        """How far each capsule pair (bodies not parent and child) of the current pose presses past SKIN_MM."""
        half = data.geom_xmat[capsules].reshape(-1, 3, 3)[:, :, 2] * model.geom_size[capsules, 1, None] * 1000
        start, direction = data.geom_xpos[capsules] * 1000 - half, 2 * half
        p0, d1, q0, d2 = start[self_pairs[:, 0]], direction[self_pairs[:, 0]], start[self_pairs[:, 1]], direction[self_pairs[:, 1]]
        a, b, e, c, f = ((u * v).sum(1) for u, v in ((d1, d1), (d1, d2), (d2, d2), (d1, p0 - q0), (d2, p0 - q0)))
        s = np.clip((b * f - c * e) / np.maximum(a * e - b * b, 1e-9), 0, 1)
        u = np.clip((b * s + f) / e, 0, 1)
        s = np.clip((b * u - c) / a, 0, 1)
        return np.maximum(0, self_reach - np.linalg.norm(p0 + s[:, None] * d1 - q0 - u[:, None] * d2, axis=1))

    def residuals(x, w, pinned):
        pads, pad_normals, targets, target_normals = contact_state(x, pinned)
        rotation = Rotation.from_rotvec(x[:3]).as_matrix()
        axes = data.geom_xmat[capsules].reshape(-1, 3, 3)[:, :, 2]
        body = (data.geom_xpos[capsules, None] * 1000 + CAPSULE_POINTS[None, :, None] * (model.geom_size[capsules, 1, None, None] * 1000) * axes[:, None]).reshape(-1, 3)
        overlap = np.maximum(0, radii - SKIN_MM - signed_distance(body @ rotation + lip))
        head = np.maximum(0, mouth["head_radius_mm"] + radii - np.linalg.norm(body - head_center, axis=1))
        instrument_in_head = np.maximum(0, mouth["head_radius_mm"] - np.linalg.norm(near_head @ rotation.T - head_center, axis=1))
        holes = pads[:n_holes]
        crowding = [max(0.0, cons["min_hole_spacing_mm"] - np.linalg.norm(p - q)) for p, q in combinations(holes, 2)]
        outside_allowed = np.maximum(0, allowed_tree.query(targets)[0] - SAMPLE_MM)
        site_points, site_outward = skin(support_sites, rotation)
        site_distance, site_normals = signed_distance(site_points), surface_normal(site_points)
        support_points = np.r_[targets[n_holes:], site_points - site_distance[:, None] * site_normals]
        support_normals = np.r_[target_normals[n_holes:], site_normals]
        distance = np.r_[((pads - targets)[n_holes:] * target_normals[n_holes:]).sum(1), site_distance]
        outward = np.r_[pad_normals[n_holes:], site_outward]
        closeness = (np.clip((SKIN_MM + SUPPORT_FADE_MM - distance) / SUPPORT_FADE_MM, 0, 1)
                     * np.clip(-(outward * support_normals).sum(1), 0, 1))
        near = closeness > 0.01
        columns = np.c_[wrench_columns(support_points[near], -support_normals[near], np.full(near.sum(), cons["friction"])),
                        wrench_columns(lip[None], -axis[None], [0.0])]
        price = SUPPORT_EFFORT / np.r_[np.repeat(closeness[near], 4), np.ones(4)]
        support = []
        for load in fingering_loads(rotation, targets, target_normals).values():
            forces = nnls(np.r_[columns, np.diag(price)], np.r_[-load, np.zeros(len(price))])[0]
            support += [*(columns @ forces + load), np.linalg.norm(price * forces)]
        return np.concatenate([w["contact"] * (pads - targets).ravel(), w["contact"] * outside_allowed,
                               w["normal"] * (pad_normals + target_normals).ravel(),
                               w["penetration"] * overlap, w["penetration"] * self_overlap(), w["penetration"] * head, w["penetration"] * instrument_in_head,
                               w["mouth"] * (rotation @ axis - [-1, 0, 0]), w["contact"] * np.array(crowding),
                               w["support"] * np.array(support), w["comfort"] * (x[3:] - rest) / (q_hi - q_lo)])

    def hold(x, pinned):
        """Is the pose valid, and can the hand then hold the instrument still under every fingering?

        Valid: every hole finger pad is within contact_tolerance_mm of its hole and faces into it within
        contact_tolerance_deg. Each hole finger is a load, not a support: a covering finger presses
        seal_force_N straight into its hole (no friction), a lifted one does nothing, and no part of a hole finger
        ever helps hold. The supports are the skin sites (thumb pad, palm and the rest) that touch the surface
        within the same tolerance band, with friction cones, and the lips, which only push along the mouthpiece
        axis.

        Returns:
            dict: "valid", "feasible" (valid and every fingering holds), "hole_contacts" ({finger: {"gap_mm",
            "facing_deg"}}), "grip_force_N" (largest total support force over the fingerings) and "fingerings"
            ({"index+middle", ..., "none": {"feasible", "grip_force_N", "contact_force_N"}}).
        """
        pads, pad_normals, targets, target_normals = contact_state(x, pinned)
        rotation = Rotation.from_rotvec(x[:3]).as_matrix()
        gap = np.linalg.norm(pads[:n_holes] - targets[:n_holes], axis=1)
        facing = np.degrees(np.arccos(np.clip(-(pad_normals[:n_holes] * target_normals[:n_holes]).sum(1), -1, 1)))
        valid = bool(np.all(gap <= cons["contact_tolerance_mm"]) and np.all(facing <= cons["contact_tolerance_deg"]))
        points, outward = skin(hold_sites, rotation)
        distance, normals = signed_distance(points), surface_normal(points)
        touching = (distance <= cons["contact_tolerance_mm"]) & (-(outward * normals).sum(1) >= np.cos(np.radians(cons["contact_tolerance_deg"])))
        support_names = [model.site(i).name for i in hold_sites[touching]] + ["lips"]
        contact_points = np.r_[points[touching] - distance[touching, None] * normals[touching], lip[None]]
        inward = -np.r_[normals[touching], axis[None]]
        columns = wrench_columns(contact_points, inward, [cons["friction"]] * (len(contact_points) - 1) + [0.0])
        fingerings = {}
        for name, load in fingering_loads(rotation, targets, target_normals).items():
            lp = linprog(np.ones(columns.shape[1]), A_eq=columns, b_eq=-load, bounds=(0, None))
            forces = lp.x.reshape(-1, 4).sum(1) if lp.status == 0 else np.full(len(contact_points), np.nan)
            fingerings[name] = {"feasible": lp.status == 0, "grip_force_N": float(forces.sum()),
                                "contact_force_N": dict(zip(support_names, forces.round(3).tolist()))}
        return {"valid": valid, "feasible": valid and all(f["feasible"] for f in fingerings.values()),
                "hole_contacts": {n: {"gap_mm": round(float(g), 1), "facing_deg": round(float(f), 1)}
                                  for n, g, f in zip(hand_cfg["holes"], gap, facing)},
                "grip_force_N": max(f["grip_force_N"] for f in fingerings.values()), "fingerings": fingerings}

    bounds = (np.r_[np.full(3, -np.inf), q_lo], np.r_[np.full(3, np.inf), q_hi])

    def solve(x0, stages):
        for weights, pinned in stages:
            fit = least_squares(residuals, x0, bounds=bounds, x_scale=1.0, max_nfev=400, args=(weights, pinned))
            x0 = fit.x
        report = hold(fit.x, pinned)
        return fit.cost, "holds" if report["feasible"] else "does not hold" if report["valid"] else "pads off holes", fit.x

    if hand_cfg["fixed_holes_mm"]:
        layouts = [np.array([hand_cfg["fixed_holes_mm"][n] for n in hand_cfg["holes"]], float)]
    else:
        candidates = points[allowed]
        from_lip = np.linalg.norm(candidates - lip, axis=1)
        tree = cKDTree(candidates)
        layouts = []
        while len(layouts) < setup["search"]["layouts"]:
            chain = [rng.integers(len(candidates))]
            for _ in range(n_holes - 1):
                near = [i for i in tree.query_ball_point(candidates[chain[-1]], cons["max_hole_spacing_mm"]) if from_lip[i] > from_lip[chain[-1]]]
                if not near:
                    break
                chain.append(rng.choice(near))
            layout = candidates[chain]
            if len(chain) == n_holes and all(np.linalg.norm(p - q) >= cons["min_hole_spacing_mm"] for p, q in combinations(layout, 2)):
                layouts.append(layout)

    near_rest = np.array([j.name.startswith(("arm_shoulder", "arm_elbow")) for j in joints])
    into_mouth = Rotation.align_vectors([[-1, 0, 0]], [axis])[0]
    rolls = [Rotation.from_rotvec([angle, 0, 0]) * into_mouth for angle in np.linspace(-np.pi, np.pi, 72, endpoint=False)]
    reach = dict(w, normal=0.0, support=0.0, comfort=w["comfort"] * REACH_COMFORT)
    layout_jobs = []
    for layout in layouts:
        while True:
            q = np.where(near_rest, rest + rng.normal(0, np.radians(ARM_JITTER_DEG), len(rest)), rng.uniform(q_lo, q_hi))
            q = np.clip(q, q_lo + 1e-6, q_hi - 1e-6)
            pose(np.r_[np.zeros(3), q])
            if not self_overlap().any():
                break
        start_pads = data.site_xpos[sites[:n_holes]] * 1000
        hole_normals = surface_normal(layout)
        holes = layout - signed_distance(layout)[:, None] * hole_normals
        facing = min(rolls, key=lambda r: np.linalg.norm(r.apply(holes - lip) - start_pads))
        seed = (holes, hole_normals)
        layout_jobs.append((np.r_[facing.as_rotvec(), q],
                            [(reach, seed), (w, seed if hand_cfg["fixed_holes_mm"] else None)]))
    return {"solve": solve, "contact_state": contact_state, "hold": hold, "layout_jobs": layout_jobs,
            "data": data, "names": names, "lip": lip, "hand": hand}


_worker_problem = None


def _start_worker(setup_path):
    global _worker_problem
    _worker_problem = build(setup_path)


def _solve_in_worker(job):
    return _worker_problem["solve"](*job)


def place(setup_path):
    """Solve the pose from every seed layout (or the setup's fixed_holes_mm), in parallel processes, and keep the
    best.

    Returns:
        dict: "holes" and "grip" ({name: {"center_mm", "normal"}} in the instrument frame), "hold"
        (see build's hold), "cost", "qpos" (arm model), "instrument_quat"
        (w, x, y, z; instrument frame -> body frame), "lip_point_mm", "considered" (one entry per solve:
        "seed_mm", "holes_mm", "normals", "cost", "status") and "hand" (load_hand output).
    """
    setup = tomllib.loads(Path(setup_path).read_text())
    problem = build(setup_path)
    jobs = problem["layout_jobs"]
    n_holes = len(setup["hand"]["holes"])
    with ProcessPoolExecutor(initializer=_start_worker, initargs=(str(setup_path),)) as pool:
        scored, considered = [], []
        for (_, stages), (cost, status, x) in zip(jobs, pool.map(_solve_in_worker, jobs)):
            pinned = stages[-1][1]
            _, _, holes, normals = problem["contact_state"](x, pinned)
            scored.append((cost, status, x, pinned))
            considered.append({"seed_mm": stages[0][1][0].round(2).tolist(), "holes_mm": holes[:n_holes].round(2).tolist(),
                               "normals": normals[:n_holes].round(4).tolist(), "cost": float(cost), "status": status})
            print(f"solve {len(scored)}/{len(jobs)}: cost {cost:.1f}, {status}", flush=True)
    cost, _, x, pinned = min(scored, key=lambda s: (STATUSES.index(s[1]), s[0]))

    names, data = problem["names"], problem["data"]
    _, _, targets, target_normals = problem["contact_state"](x, pinned)
    contacts = {n: {"center_mm": t.round(2).tolist(), "normal": nrm.round(4).tolist()} for n, t, nrm in zip(names, targets, target_normals)}
    return {"holes": {n: contacts[n] for n in setup["hand"]["holes"]}, "grip": {n: contacts[n] for n in setup["hand"]["grip"]},
            "hold": problem["hold"](x, pinned), "cost": float(cost), "qpos": data.qpos.tolist(),
            "instrument_quat": Rotation.from_rotvec(x[:3]).as_quat(scalar_first=True).tolist(),
            "lip_point_mm": problem["lip"].tolist(), "considered": considered, "hand": problem["hand"]}


if __name__ == "__main__":
    setup_path = Path(sys.argv[1])
    setup = tomllib.loads(setup_path.read_text())
    result = place(setup_path)
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    version = max([10, *(int(p.stem.rsplit("_v", 1)[1]) + 1 for p in out.glob(f"{setup_path.stem}_placement_v*.json"))])
    json_path, xml_path = (out / f"{setup_path.stem}_placement_v{version}{ext}" for ext in (".json", ".xml"))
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
    marks = [(np.array(c), np.array(n)) for layout in result["considered"] for c, n in zip(layout["holes_mm"], layout["normals"])]
    for i, (center, normal) in enumerate(marks):
        ET.SubElement(world, "geom", name=f"considered{i}", type="cylinder", size="0.0012 0.0001", rgba="1 0.85 0 1",
                      contype="0", conaffinity="0", pos=metres(instrument.apply(center + 0.3 * normal - lip)),
                      zaxis=metres(instrument.apply(normal) * 1000))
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
