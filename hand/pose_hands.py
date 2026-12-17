"""Pose both arms and hands in front of the head and save them as each hand's rest pose.

Usage: python hand/pose_hands.py

Body frame (mm): origin at the lips (red dot), x forward out of the mouth, y to the player's left, z up. Each
arm hangs from its fixed shoulder (hand_model.arms_xml). Click a part to select it: a gizmo appears at its
origin, along its own axes. A ring turns the part with the joints whose axes pass through its origin (a finger
segment's own joint; wrist and forearm rotation for the hand; elbow and forearm rotation for the forearm; the
shoulder for the upper arm). An arrow moves the origin by bending the joints above it. Ctrl+right-drag pulls the
clicked point, Ctrl+left-drag rotates the clicked part freely. Everything stays within the joint ranges, with
DIP coupled to PIP. With "Mirror" on, the other side copies every joint angle. "Save" (or Enter) writes both
sides' angles into [rest_pose] of hand_<side>.toml and regenerates the hand XMLs. MuJoCo does the kinematics;
Polyscope draws and takes the mouse. hand/solver.py reuses the scene and the PoseEditor.
"""
from pathlib import Path
import numpy as np
import mujoco
import polyscope as ps
import polyscope.imgui as psim
from scipy.spatial.transform import Rotation
from hand_model import SIDES, arms_xml, load_hand, save_pose

HERE = Path(__file__).parent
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


def body_transform(data, body):
    transform = np.eye(4)
    transform[:3, :3] = data.xmat[body].reshape(3, 3)
    transform[:3, 3] = data.xpos[body] * 1000
    return transform


def load_arms():
    """Both hands (side -> load_hand output), their arms model and its data at the rest pose."""
    hands = {side: load_hand(HERE / f"hand_{side}.toml") for side in SIDES}
    model = mujoco.MjModel.from_xml_string(arms_xml(hands))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_kinematics(model, data)
    return hands, model, data


def register_arms(model):
    """One Polyscope mesh per body with capsules: {name: (body id, mesh)}, meshes in the body's own frame (mm)."""
    meshes = {}
    for body in range(1, model.nbody):
        parts = []
        for g in range(model.body_geomadr[body], model.body_geomadr[body] + model.body_geomnum[body]):
            vertices, faces = capsule_mesh(*model.geom_size[g, :2] * 1000)
            parts.append((Rotation.from_quat(model.geom_quat[g], scalar_first=True).apply(vertices) + model.geom_pos[g] * 1000, faces))
        if parts:
            meshes[model.body(body).name] = body, ps.register_surface_mesh(model.body(body).name, *merged(parts), color=SKIN, smooth_shade=True)
    return meshes


def register_person(hands):
    """Head, neck, shoulders and torso as one see-through mesh, and the lips as a red dot."""
    shoulders = [np.array(hand["arm"]["shoulder_mm"]) for hand in hands.values()]
    head_center = np.array([-HEAD_RADIUS_MM, 0, 0])
    neck_base = np.mean(shoulders, axis=0) * [0, 0, 1] + [head_center[0], 0, 0]
    person = [segment_mesh(HEAD_RADIUS_MM, head_center, head_center), segment_mesh(30, head_center, neck_base),
              segment_mesh(45, *shoulders), segment_mesh(60, neck_base, neck_base - [0, 0, 250])]
    ps.register_surface_mesh("head and body", *merged(person), color=SKIN, transparency=0.35)
    ps.register_point_cloud("lips", np.zeros((1, 3)), color=(0.9, 0.1, 0.1), radius=0.004)


def show_pose(meshes, data):
    for body, mesh in meshes.values():
        mesh.set_transform(body_transform(data, body))


class PoseEditor:
    """Mouse and gizmo posing of an arms model (see the module docstring); edits data.qpos in place."""

    def __init__(self, model, data, meshes):
        self.model, self.data, self.meshes = model, data, meshes
        self.couplings = [(model.jnt_qposadr[model.eq_obj1id[e]], model.jnt_qposadr[model.eq_obj2id[e]], model.eq_data[e, 1])
                          for e in range(model.neq)]
        self.dependent = {dip: (pip, ratio) for dip, pip, ratio in self.couplings}
        self.mirror_of = {model.jnt_qposadr[j]: model.joint(f"{other}_{model.joint(j).name.removeprefix(f'{side}_')}").qposadr[0]
                          for side, other in zip(SIDES, SIDES[::-1]) for j in range(model.njnt) if model.joint(j).name.startswith(f"{side}_")}
        self.origin_marker = ps.register_point_cloud("selected origin", np.zeros((1, 3)), color=(1.0, 0.9, 0.1), radius=0.006, enabled=False)
        self.gizmo = ps.add_transformation_gizmo("pose")
        self.gizmo.set_allow_scaling(False)
        self.gizmo.set_interact_in_local_space(True)
        self.gizmo.set_enabled(False)
        self.selected = self.press = self.drag = self.gizmo_transform = None
        self.mirror = False

    def chain_joints(self, body):
        joints = []
        while body:
            joints = list(range(self.model.body_jntadr[body], self.model.body_jntadr[body] + self.model.body_jntnum[body])) + joints
            body = self.model.body_parentid[body]
        return joints

    def rotation_joints(self, body):
        """Joints above `body` whose axes pass through its origin: turning them rotates it in place."""
        def through_origin(j):
            offset = self.data.xpos[body] - self.data.xanchor[j]
            return np.linalg.norm(offset - (offset @ self.data.xaxis[j]) * self.data.xaxis[j]) < 1e-4
        return [j for j in self.chain_joints(body) if through_origin(j)]

    def solve(self, body, joints, point_local, target_mm=None, target_rotation=None):
        """Damped least squares on `joints` (a DIP stands in for its PIP) toward a target point and/or orientation."""
        model, data = self.model, self.data
        variables = sorted({self.dependent.get(model.jnt_qposadr[j], (model.jnt_qposadr[j],))[0] for j in joints})
        if not variables:
            return
        mapping = np.zeros((model.nv, len(variables)))
        for k, adr in enumerate(variables):
            for qadr, scale in [(adr, 1.0)] + [(dip, ratio) for dip, (pip, ratio) in self.dependent.items() if pip == adr]:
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
            for dip, pip, ratio in self.couplings:
                data.qpos[dip] = ratio * data.qpos[pip]
        if self.mirror:
            for adr in variables + [dip for dip, (pip, _) in self.dependent.items() if pip in variables]:
                data.qpos[self.mirror_of[adr]] = data.qpos[adr]
        mujoco.mj_kinematics(model, data)

    def pick_body(self, screen):
        hit = ps.pick(screen_coords=screen)
        if hit.is_hit and hit.structure_name in self.meshes:
            return self.meshes[hit.structure_name][0], np.asarray(hit.position)
        return None, None

    def select(self, body):
        self.selected = body
        self.gizmo.set_enabled(body is not None)
        self.origin_marker.set_enabled(body is not None)
        if body is not None:
            self.gizmo.set_allow_translation(len(self.chain_joints(body)) > len(self.rotation_joints(body)))
            self.gizmo.set_transform(body_transform(self.data, body))
            self.gizmo_transform = self.gizmo.get_transform()

    def update(self):
        """Handle this frame's mouse and gizmo input."""
        io = psim.GetIO()
        mouse = np.array(io.MousePos)
        camera = ps.get_view_camera_parameters()
        for button, mode in ((1, "pull"), (0, "rotate")):
            if io.KeyCtrl and psim.IsMouseClicked(button):
                body, hit = self.pick_body(mouse)
                if body is not None:
                    rotation = self.data.xmat[body].reshape(3, 3).copy()
                    ps.set_do_default_mouse_interaction(False)
                    self.select(body)
                    self.drag = dict(button=button, mode=mode, body=body, hit=hit, mouse=mouse, rotation=rotation,
                                     local=rotation.T @ (hit / 1000 - self.data.xpos[body]), normal=camera.get_look_dir(),
                                     up=camera.get_up_dir(), right=camera.get_right_dir())
        drag = self.drag
        if drag:
            body = drag["body"]
            if drag["mode"] == "pull":
                direction = ps.screen_coords_to_world_ray(mouse)
                eye = camera.get_position()
                target = eye + direction * ((drag["hit"] - eye) @ drag["normal"]) / (direction @ drag["normal"])
                self.solve(body, self.chain_joints(body), drag["local"], target_mm=target)
            else:
                dx, dy = mouse - drag["mouse"]
                axis = drag["up"] * dx + drag["right"] * dy
                if np.linalg.norm(axis) > 0:
                    turn = Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.hypot(dx, dy) * DRAG_RAD_PER_PIXEL)
                    self.solve(body, self.rotation_joints(body), np.zeros(3), target_rotation=turn.as_matrix() @ drag["rotation"])
            if not psim.IsMouseDown(drag["button"]):
                self.drag = None
                ps.set_do_default_mouse_interaction(True)

        if self.selected is not None and not drag:
            transform = self.gizmo.get_transform()
            if not np.allclose(transform, self.gizmo_transform):
                if np.allclose(transform[:3, :3], self.gizmo_transform[:3, :3]):
                    self.solve(self.selected, self.chain_joints(self.selected), np.zeros(3), target_mm=transform[:3, 3])
                else:
                    self.solve(self.selected, self.rotation_joints(self.selected), np.zeros(3), target_rotation=transform[:3, :3])
            if not psim.IsMouseDown(0):
                self.gizmo.set_transform(body_transform(self.data, self.selected))
            self.gizmo_transform = self.gizmo.get_transform()

        if psim.IsMouseClicked(0) and not io.KeyCtrl:
            self.press = (mouse, self.gizmo.get_transform())
        if psim.IsMouseReleased(0) and self.press is not None and not io.KeyCtrl:
            press_mouse, press_gizmo = self.press
            if np.linalg.norm(mouse - press_mouse) < 3 and np.allclose(self.gizmo.get_transform(), press_gizmo) and not io.WantCaptureMouse:
                self.select(self.pick_body(mouse)[0])
            self.press = None
        if self.selected is not None:
            self.origin_marker.update_point_positions(self.data.xpos[self.selected][None] * 1000)

    def panel(self):
        """Selection, instructions and the Mirror checkbox, inside the caller's window."""
        model, data = self.model, self.data
        psim.TextUnformatted(f"Selected: {model.body(self.selected).name if self.selected is not None else 'none'}")
        psim.TextUnformatted("Click a part, then drag the gizmo arrows or rings.\nCtrl+right-drag: pull. Ctrl+left-drag: rotate.")
        changed, self.mirror = psim.Checkbox("Mirror (the other side copies the joint angles)", self.mirror)
        if changed and self.mirror and self.selected is not None:
            side = model.body(self.selected).name.split("_")[0]
            for j in range(model.njnt):
                if model.joint(j).name.startswith(f"{side}_"):
                    data.qpos[self.mirror_of[model.jnt_qposadr[j]]] = data.qpos[model.jnt_qposadr[j]]
            mujoco.mj_kinematics(model, data)

    def save(self):
        """Write both sides' angles into hand_<side>.toml [rest_pose] and regenerate the hand XMLs."""
        for side in SIDES:
            angles = {self.model.joint(j).name.removeprefix(f"{side}_"): np.degrees(self.data.qpos[self.model.jnt_qposadr[j]])
                      for j in range(self.model.njnt) if self.model.joint(j).name.startswith(f"{side}_")}
            save_pose(HERE / f"hand_{side}.toml", angles)


if __name__ == "__main__":
    ps.init()
    ps.set_up_dir("z_up")
    ps.set_front_dir("x_front")
    ps.set_ground_plane_mode("none")
    hands, model, data = load_arms()
    meshes = register_arms(model)
    register_person(hands)
    editor = PoseEditor(model, data, meshes)
    status = [""]

    def callback():
        editor.update()
        show_pose(meshes, data)
        psim.SetNextWindowPos((ps.get_window_size()[0] - 480, 10), psim.ImGuiCond_Once)
        psim.Begin("Pose")
        editor.panel()
        if psim.Button("Save (Enter)") or psim.IsKeyPressed(psim.ImGuiKey_Enter):
            editor.save()
            status[0] = "Saved both sides to hand_right.toml and hand_left.toml"
        psim.TextUnformatted(status[0])
        psim.End()

    ps.set_user_callback(callback)
    ps.show()
