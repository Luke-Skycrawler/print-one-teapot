"""Pose both arms and hands in front of the head and save them as each hand's rest pose.

Usage: python hand/pose_hands.py

Body frame (mm): origin at the lips (red dot), x forward out of the mouth, y to the player's left, z up. Each
arm hangs from its fixed shoulder (hand_<side>_arm.xml). Click a part to select it: a gizmo appears at its
origin, along its own axes. A ring turns the part with the joints whose axes pass through its origin (a finger
segment's own joint; wrist and forearm rotation for the hand; elbow and forearm rotation for the forearm; the
shoulder for the upper arm). An arrow moves the origin by bending the joints above it. Ctrl+right-drag pulls the
clicked point, Ctrl+left-drag rotates the clicked part freely. Everything stays within the joint ranges, with
DIP coupled to PIP. With "Mirror" on, the other side copies every joint angle. "Save" (or Enter) writes both
sides' angles into [rest_pose] of hand_<side>.toml and regenerates the hand XMLs. MuJoCo does the kinematics;
Polyscope draws and takes the mouse.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
import polyscope as ps
import polyscope.imgui as psim
from scipy.spatial.transform import Rotation
from hand_model import load_hand, save_pose

SIDES = ("right", "left")
HEAD_RADIUS_MM = 90.0
SKIN = (0.92, 0.76, 0.65)
ROTATION_WEIGHT_M = 0.05        # metres of position error that weigh as much as one radian of rotation error
DAMPING = 0.01
DRAG_RAD_PER_PIXEL = 0.01


def capsule_mesh(radius, half_length, segments=16, rings=6):
    """Capsule along z, centred at the origin, as (vertices, triangles)."""
    theta = np.linspace(0, np.pi / 2, rings + 1)
    profile = [(np.sin(t), np.cos(t) + half_length / radius) for t in theta]
    profile += [(np.sin(t), -np.cos(t) - half_length / radius) for t in theta[::-1]]
    phi = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    vertices = radius * np.array([[r * np.cos(p), r * np.sin(p), z] for r, z in profile for p in phi])
    faces = []
    for i in range(len(profile) - 1):
        for j in range(segments):
            a, b = i * segments + j, i * segments + (j + 1) % segments
            faces += [[a, b, b + segments], [a, b + segments, a + segments]]
    return vertices, np.array(faces)


def segment_mesh(radius, start, end):
    """Capsule mesh from `start` to `end`."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    rotation = Rotation.align_vectors([end - start], [[0, 0, 1]])[0] if np.linalg.norm(end - start) else Rotation.identity()
    vertices, faces = capsule_mesh(radius, np.linalg.norm(end - start) / 2)
    return rotation.apply(vertices) + (start + end) / 2, faces


def merged(meshes):
    offsets = np.cumsum([0] + [len(v) for v, _ in meshes[:-1]])
    return np.vstack([v for v, _ in meshes]), np.vstack([f + o for (_, f), o in zip(meshes, offsets)])


def body_transform(body):
    transform = np.eye(4)
    transform[:3, :3] = data.xmat[body].reshape(3, 3)
    transform[:3, 3] = data.xpos[body] * 1000
    return transform


here = Path(__file__).parent
root = None
for side in SIDES:
    arm = ET.parse(here / f"hand_{side}_arm.xml").getroot()
    for element in arm.iter():
        for attr in ("name", "joint1", "joint2"):
            if attr in element.attrib:
                element.set(attr, f"{side}_{element.get(attr)}")
    if root is None:
        root, rest = arm, arm.find("keyframe/key")
    else:
        root.find("worldbody").extend(arm.find("worldbody").findall("body"))
        root.find("equality").extend(arm.find("equality"))
        rest.set("qpos", f"{rest.get('qpos')} {arm.find('keyframe/key').get('qpos')}")
model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, 0)
mujoco.mj_kinematics(model, data)

couplings = [(model.jnt_qposadr[model.eq_obj1id[e]], model.jnt_qposadr[model.eq_obj2id[e]], model.eq_data[e, 1])
             for e in range(model.neq)]
dependent = {dip: (pip, ratio) for dip, pip, ratio in couplings}
mirror_of = {model.jnt_qposadr[j]: model.joint(f"{other}_{model.joint(j).name.removeprefix(f'{side}_')}").qposadr[0]
             for side, other in zip(SIDES, SIDES[::-1]) for j in range(model.njnt) if model.joint(j).name.startswith(f"{side}_")}


def chain_joints(body):
    joints = []
    while body:
        joints = list(range(model.body_jntadr[body], model.body_jntadr[body] + model.body_jntnum[body])) + joints
        body = model.body_parentid[body]
    return joints


def rotation_joints(body):
    """Joints above `body` whose axes pass through its origin: turning them rotates it in place."""
    def through_origin(j):
        offset = data.xpos[body] - data.xanchor[j]
        return np.linalg.norm(offset - (offset @ data.xaxis[j]) * data.xaxis[j]) < 1e-4
    return [j for j in chain_joints(body) if through_origin(j)]


def solve(body, joints, point_local, target_mm=None, target_rotation=None):
    """Damped least squares on `joints` (a DIP stands in for its PIP) toward a target point and/or orientation."""
    variables = sorted({dependent.get(model.jnt_qposadr[j], (model.jnt_qposadr[j],))[0] for j in joints})
    if not variables:
        return
    mapping = np.zeros((model.nv, len(variables)))
    for k, adr in enumerate(variables):
        for qadr, scale in [(adr, 1.0)] + [(dip, ratio) for dip, (pip, ratio) in dependent.items() if pip == adr]:
            mapping[model.jnt_dofadr[model.jnt_qposadr == qadr][0], k] = scale
    limits = np.array([model.jnt_range[model.jnt_qposadr == adr][0] for adr in variables])
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for _ in range(20):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        rotation = data.xmat[body].reshape(3, 3)
        point = data.xpos[body] + rotation @ point_local
        mujoco.mj_jac(model, data, jacp, jacr, point, body)
        error, jacobian = [], []
        if target_mm is not None:
            error.append(target_mm / 1000 - point)
            jacobian.append(jacp)
        if target_rotation is not None:
            error.append(ROTATION_WEIGHT_M * Rotation.from_matrix(target_rotation @ rotation.T).as_rotvec())
            jacobian.append(ROTATION_WEIGHT_M * jacr)
        j = np.vstack(jacobian) @ mapping
        step = j.T @ np.linalg.solve(j @ j.T + DAMPING ** 2 * np.eye(len(j)), np.concatenate(error))
        data.qpos[variables] = np.clip(data.qpos[variables] + step, limits[:, 0], limits[:, 1])
        for dip, pip, ratio in couplings:
            data.qpos[dip] = ratio * data.qpos[pip]
    if state["mirror"]:
        for adr in variables + [dip for dip, (pip, _) in dependent.items() if pip in variables]:
            data.qpos[mirror_of[adr]] = data.qpos[adr]
    mujoco.mj_kinematics(model, data)


def save():
    for side in SIDES:
        angles = {model.joint(j).name.removeprefix(f"{side}_"): np.degrees(data.qpos[model.jnt_qposadr[j]])
                  for j in range(model.njnt) if model.joint(j).name.startswith(f"{side}_")}
        save_pose(here / f"hand_{side}.toml", angles)


ps.init()
ps.set_up_dir("z_up")
ps.set_front_dir("x_front")
ps.set_ground_plane_mode("none")
meshes = {}
for body in range(1, model.nbody):
    geoms = range(model.body_geomadr[body], model.body_geomadr[body] + model.body_geomnum[body])
    parts = []
    for g in geoms:
        vertices, faces = capsule_mesh(*model.geom_size[g, :2] * 1000)
        parts.append((Rotation.from_quat(model.geom_quat[g], scalar_first=True).apply(vertices) + model.geom_pos[g] * 1000, faces))
    if parts:
        meshes[model.body(body).name] = body, ps.register_surface_mesh(model.body(body).name, *merged(parts), color=SKIN, smooth_shade=True)
shoulders = [np.array(load_hand(here / f"hand_{side}.toml")["arm"]["shoulder_mm"]) for side in SIDES]
head_center = np.array([-HEAD_RADIUS_MM, 0, 0])
neck_base = np.mean(shoulders, axis=0) * [0, 0, 1] + [head_center[0], 0, 0]
person = [segment_mesh(HEAD_RADIUS_MM, head_center, head_center), segment_mesh(30, head_center, neck_base),
          segment_mesh(45, *shoulders), segment_mesh(60, neck_base, neck_base - [0, 0, 250])]
ps.register_surface_mesh("head and body", *merged(person), color=SKIN, transparency=0.35)
ps.register_point_cloud("lips", np.zeros((1, 3)), color=(0.9, 0.1, 0.1), radius=0.004)
origin_marker = ps.register_point_cloud("selected origin", np.zeros((1, 3)), color=(1.0, 0.9, 0.1), radius=0.006, enabled=False)
gizmo = ps.add_transformation_gizmo("pose")
gizmo.set_allow_scaling(False)
gizmo.set_interact_in_local_space(True)
gizmo.set_enabled(False)

state = {"selected": None, "gizmo": None, "press": None, "drag": None, "mirror": False, "status": ""}


def pick_body(screen):
    hit = ps.pick(screen_coords=screen)
    if hit.is_hit and hit.structure_name in meshes:
        return meshes[hit.structure_name][0], np.asarray(hit.position)
    return None, None


def select(body):
    state["selected"] = body
    gizmo.set_enabled(body is not None)
    origin_marker.set_enabled(body is not None)
    if body is not None:
        gizmo.set_allow_translation(len(chain_joints(body)) > len(rotation_joints(body)))
        gizmo.set_transform(body_transform(body))
        state["gizmo"] = gizmo.get_transform()


def callback():
    io = psim.GetIO()
    mouse = np.array(io.MousePos)
    camera = ps.get_view_camera_parameters()

    for button, mode in ((1, "pull"), (0, "rotate")):
        if io.KeyCtrl and psim.IsMouseClicked(button):
            body, hit = pick_body(mouse)
            if body is not None:
                rotation = data.xmat[body].reshape(3, 3).copy()
                ps.set_do_default_mouse_interaction(False)
                select(body)
                state["drag"] = dict(button=button, mode=mode, body=body, hit=hit, mouse=mouse, rotation=rotation,
                                     local=rotation.T @ (hit / 1000 - data.xpos[body]), normal=camera.get_look_dir(),
                                     up=camera.get_up_dir(), right=camera.get_right_dir())
    drag = state["drag"]
    if drag:
        body = drag["body"]
        if drag["mode"] == "pull":
            direction = ps.screen_coords_to_world_ray(mouse)
            eye = camera.get_position()
            target = eye + direction * ((drag["hit"] - eye) @ drag["normal"]) / (direction @ drag["normal"])
            solve(body, chain_joints(body), drag["local"], target_mm=target)
        else:
            dx, dy = mouse - drag["mouse"]
            axis = drag["up"] * dx + drag["right"] * dy
            if np.linalg.norm(axis) > 0:
                turn = Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.hypot(dx, dy) * DRAG_RAD_PER_PIXEL)
                solve(body, rotation_joints(body), np.zeros(3), target_rotation=turn.as_matrix() @ drag["rotation"])
        if not psim.IsMouseDown(drag["button"]):
            state["drag"] = None
            ps.set_do_default_mouse_interaction(True)

    selected = state["selected"]
    if selected is not None and not drag:
        transform = gizmo.get_transform()
        if not np.allclose(transform, state["gizmo"]):
            if np.allclose(transform[:3, :3], state["gizmo"][:3, :3]):
                solve(selected, chain_joints(selected), np.zeros(3), target_mm=transform[:3, 3])
            else:
                solve(selected, rotation_joints(selected), np.zeros(3), target_rotation=transform[:3, :3])
        if not psim.IsMouseDown(0):
            gizmo.set_transform(body_transform(selected))
        state["gizmo"] = gizmo.get_transform()

    if psim.IsMouseClicked(0) and not io.KeyCtrl:
        state["press"] = (mouse, gizmo.get_transform())
    if psim.IsMouseReleased(0) and state["press"] is not None and not io.KeyCtrl:
        press_mouse, press_gizmo = state["press"]
        if np.linalg.norm(mouse - press_mouse) < 3 and np.allclose(gizmo.get_transform(), press_gizmo) and not io.WantCaptureMouse:
            select(pick_body(mouse)[0])
        state["press"] = None

    for body, mesh in meshes.values():
        mesh.set_transform(body_transform(body))
    if state["selected"] is not None:
        origin_marker.update_point_positions(data.xpos[state["selected"]][None] * 1000)

    psim.SetNextWindowPos((ps.get_window_size()[0] - 480, 10), psim.ImGuiCond_Once)
    psim.Begin("Pose")
    psim.TextUnformatted(f"Selected: {model.body(state['selected']).name if state['selected'] is not None else 'none'}")
    psim.TextUnformatted("Click a part, then drag the gizmo arrows or rings.\nCtrl+right-drag: pull. Ctrl+left-drag: rotate.")
    changed, state["mirror"] = psim.Checkbox("Mirror (the other side copies the joint angles)", state["mirror"])
    if changed and state["mirror"] and state["selected"] is not None:
        side = model.body(state["selected"]).name.split("_")[0]
        for j in range(model.njnt):
            if model.joint(j).name.startswith(f"{side}_"):
                data.qpos[mirror_of[model.jnt_qposadr[j]]] = data.qpos[model.jnt_qposadr[j]]
        mujoco.mj_kinematics(model, data)
    if psim.Button("Save (Enter)") or psim.IsKeyPressed(psim.ImGuiKey_Enter):
        save()
        state["status"] = "Saved both sides to hand_right.toml and hand_left.toml"
    psim.TextUnformatted(state["status"])
    psim.End()


ps.set_user_callback(callback)
ps.show()
