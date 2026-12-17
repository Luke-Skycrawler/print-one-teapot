"""Interactive hole placement: pose the player, import an instrument, assign holes to fingers and solve.

Usage: python hand/solver.py

Opens on the player (both arms) at the saved rest pose. The panel, top to bottom:
- Edit rest pose: pose the arms as in pose_hands.py; Save writes hand_<side>.toml, which every later solve uses.
- Reset pose: stop any replay and show the rest pose. Reset: back to startup, keeping the imported instrument
  (its default holes, no start, no placed holes, no solves).
- Import instrument: pick a placement setup TOML (e.g. hand/teapot.toml); it gives the meshes, the mouthpiece
  and the default holes. Remove instrument takes it away again.
- Holes: each has a note name, a hand and a finger; add or remove them. Only arms with assigned fingers move.
- Set start: pose the arms and roll the instrument about its mouthpiece; Find placement then solves from that
  start alone (holes free). Without a start it runs the full seeded search (placement.build's layout_jobs).
- Place holes: click the instrument to put the selected hole there; Find pose solves the pose with the holes
  pinned there.
Solves run in worker processes (placement.start_worker). Finished solves are replayed sped up, one after
another in the order they finish, never cutting one short; a run with a single solve plays live. The Solves
list replays any of them from its start; a replay holds its end pose, and Show winner goes back to the winner. Every run is saved to
outputs/solver/<setup>_<time>.json (placement.summarize's dict plus "setup", "hole_fingers", "kind" and each
considered solve's "path") and can be loaded back from Saved results.
"""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import Manager
from pathlib import Path
import json
import os
import queue
import tkinter
import tkinter.filedialog
import tomllib
import numpy as np
import mujoco
import polyscope as ps
import polyscope.imgui as psim
from scipy.spatial.transform import Rotation
from hand_model import FINGERS, SIDES
from pose_hands import HERE, PoseEditor, load_arms, merged, register_arms, register_person, show_pose
import placement

RESULTS = placement.ROOT / "outputs" / "solver"
HOLD_FRAMES = 30                    # frames a finished replay stays on its last pose before the next one starts
DISC_MM = 1.2
COLORS = {"considered": (1.0, 0.85, 0.0), "holes": (0.1, 0.8, 0.2), "seed": (1.0, 0.5, 0.1), "manual": (0.2, 0.4, 1.0)}


def disc_mesh(centers, normals):
    """Flat discs of radius DISC_MM lying on the surface at each centre, as one mesh."""
    angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    fan = np.array([[0, 1 + i, 1 + (i + 1) % 12] for i in range(12)])
    discs = []
    for center, normal in zip(np.asarray(centers), np.asarray(normals)):
        t1 = np.cross(normal, [1.0, 0, 0] if abs(normal[0]) < 0.9 else [0, 1.0, 0])
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(normal, t1)
        middle = center + 0.3 * normal
        discs.append((np.vstack([middle, middle + DISC_MM * (np.cos(angles)[:, None] * t1 + np.sin(angles)[:, None] * t2)]), fan))
    return merged(discs)


class Solver:
    def __init__(self):
        self.hands, self.model, self.data = load_arms()
        self.rest = self.data.qpos.copy()
        self.meshes = register_arms(self.model)
        register_person(self.hands)
        self.editor = PoseEditor(self.model, self.data, self.meshes)
        self.mode = "view"
        self.setup_path = self.instrument = self.problem = self.problem_key = None
        self.holes, self.manual, self.selected_hole = [], [], 0
        self.start, self.roll_deg, self.rotation = None, 0.0, np.eye(3)
        self.markers = {}
        self.run = self.result = self.play = self.shown_problem = None
        self.solves, self.waiting, self.speed = [], [], 3
        self.press = None
        self.status = ""

    def problem_for_holes(self):
        key = (self.setup_path, json.dumps(self.holes), self.rest.tobytes())
        if key != self.problem_key:
            self.problem, self.problem_key = placement.build(self.setup_path, self.holes, self.instrument), key
        return self.problem

    def rolled(self, deg):
        """Instrument rotation with the mouthpiece into the mouth, rolled `deg` about it."""
        return Rotation.from_euler("x", deg, degrees=True) * Rotation.align_vectors([[-1, 0, 0]], [self.instrument["axis"]])[0]

    def load_setup(self, path):
        self.setup_path = Path(path)
        self.instrument = placement.load_instrument(self.setup_path)
        triangles = self.instrument["triangles"]
        self.markers["instrument"] = ps.register_surface_mesh("instrument", triangles.reshape(-1, 3), np.arange(triangles.size // 3).reshape(-1, 3),
                                                              color=(0.7, 0.75, 0.85), transparency=0.8)
        self.reset()

    def remove_instrument(self):
        self.markers.pop("instrument").remove()
        self.setup_path = self.instrument = None
        self.reset()

    def reset(self):
        """Back to startup, keeping the imported instrument with its setup's default holes."""
        setup = tomllib.loads(self.setup_path.read_text()) if self.setup_path else {"hand": {"holes": []}}
        self.holes = [dict(h) for h in setup["hand"]["holes"]]
        self.start, self.solves, self.result = None, [], None
        self.clear_holes()
        for name in ("considered", "holes", "seed"):
            self.mark(name, [])
        self.reset_pose()
        self.status = ""

    def reset_pose(self):
        """Stop any replay and put the arms at the rest pose and the instrument unrolled."""
        self.play, self.waiting, self.roll_deg = None, [], 0.0
        self.data.qpos[:] = self.rest
        mujoco.mj_kinematics(self.model, self.data)
        if self.instrument is not None:
            self.place_instrument(self.rolled(0).as_matrix())

    def clear_holes(self):
        self.manual, self.selected_hole = [None] * len(self.holes), 0
        self.mark("manual", [])

    def place_instrument(self, rotation):
        self.rotation = rotation
        transform = np.eye(4)
        transform[:3, :3], transform[:3, 3] = rotation, -rotation @ self.instrument["lip"]
        for structure in self.markers.values():
            structure.set_transform(transform)

    def mark(self, name, points, normals=None):
        """Show instrument-frame points as discs (given normals) or dots; no points removes the mark."""
        existing = self.markers.get(name)
        if normals is None and isinstance(existing, ps.PointCloud) and existing.n_points() == len(points) > 0:
            self.markers[name].update_point_positions(np.asarray(points))
            return
        if name in self.markers:
            self.markers.pop(name).remove()
        if len(points):
            self.markers[name] = (ps.register_surface_mesh(name, *disc_mesh(points, normals), color=COLORS[name]) if normals is not None
                                  else ps.register_point_cloud(name, np.asarray(points), color=COLORS[name], radius=0.003))
            self.place_instrument(self.rotation)

    def show(self, x, seed):
        """Pose the player and the instrument from x (of the shown run's problem) and mark where the hole pads touch."""
        problem = self.shown_problem
        _, _, targets, _ = problem["contact_state"](x, None)
        self.data.qpos[:] = problem["data"].qpos
        mujoco.mj_kinematics(self.model, self.data)
        self.place_instrument(Rotation.from_rotvec(x[:3]).as_matrix())
        self.mark("holes", targets[:problem["n_holes"]])
        self.mark("seed", [] if seed is None else seed)

    def show_best(self):
        result = self.result
        self.show(next(s for s in self.solves if s["job"] == result["best"])["path"][-1], None)
        self.mark("holes", [h["center_mm"] for h in result["holes"].values()], [h["normal"] for h in result["holes"].values()])
        self.mark("considered", [c for s in result["considered"] for c in s["holes_mm"]], [n for s in result["considered"] for n in s["normals"]])

    def start_run(self, kind, jobs):
        manager = Manager()
        updates = manager.Queue()
        pool = ProcessPoolExecutor(max_workers=min(len(jobs), os.cpu_count()), initializer=placement.start_worker,
                                   initargs=(str(self.setup_path), self.holes, updates))
        self.shown_problem = self.problem_for_holes()
        self.run = {"kind": kind, "jobs": jobs, "manager": manager, "updates": updates, "pool": pool, "done": [],
                    "futures": {pool.submit(placement.solve_in_worker, job): job for job in jobs}}
        self.solves, self.waiting, self.play, self.result = [], [], None, None
        self.mark("considered", [])
        if len(jobs) == 1:
            self.solves.append({"label": "running", "path": [jobs[0][1]], "done": False, "seed": None, "job": jobs[0][0]})
            self.waiting.append(0)
        self.status = f"Running {len(jobs)} solve(s); workers start in a few seconds"

    def poll(self):
        run = self.run
        try:
            while True:
                _, x = run["updates"].get_nowait()
                if len(run["jobs"]) == 1:
                    self.solves[0]["path"].append(x)
        except queue.Empty:
            pass
        for future in [f for f in run["futures"] if f.done()]:
            job = run["futures"].pop(future)
            try:
                solved = future.result()
            except Exception as error:
                self.status = f"Solve failed: {error}"
                self.stop_run()
                return
            run["done"].append((job, solved))
            seed = job[2][0][1]
            entry = {"label": f"{job[0] + 1}: cost {solved[1]:.1f}, {solved[2]}", "path": list(solved[4]), "done": True,
                     "seed": None if seed is None else seed[0], "job": job[0]}
            if len(run["jobs"]) == 1:
                self.solves[0] = entry
            else:
                self.solves.append(entry)
                self.waiting.append(len(self.solves) - 1)
            self.status = f"{len(run['done'])}/{len(run['jobs'])} solves finished"
        if not run["futures"]:
            self.finish_run()

    def finish_run(self):
        run = self.run
        done = sorted(run["done"], key=lambda d: d[0][0])
        self.result = placement.summarize(self.shown_problem, [job for job, _ in done], [solved for _, solved in done])
        for considered, (_, solved) in zip(self.result["considered"], done):
            considered["path"] = np.round(solved[4], 5).tolist()
        RESULTS.mkdir(parents=True, exist_ok=True)
        path = RESULTS / f"{self.setup_path.stem}_{datetime.now():%Y%m%d-%H%M%S}.json"
        path.write_text(json.dumps({"setup": str(self.setup_path), "hole_fingers": self.holes, "kind": run["kind"], **self.result}, indent=1))
        next(s for s in self.solves if s["job"] == self.result["best"])["label"] += "  (best)"
        self.stop_run()
        if self.play is None and not self.waiting:
            self.show_best()
        self.status = f"Best: cost {self.result['cost']:.1f}, {self.result['considered'][self.result['best']]['status']}; saved {path.name}"

    def stop_run(self):
        self.run["pool"].shutdown(wait=False, cancel_futures=True)
        self.run["manager"].shutdown()
        self.run = None

    def load_result(self, path):
        saved = json.loads(path.read_text())
        if self.setup_path != Path(saved["setup"]):
            self.load_setup(saved["setup"])
        self.holes, self.manual = saved["hole_fingers"], [None] * len(saved["hole_fingers"])
        problem = self.problem_for_holes()
        if len(saved["considered"][0]["path"][0]) != len(problem["adr"]) + 3:
            self.status = f"{path.name} was saved with a different hand model and cannot be shown"
            return
        self.shown_problem = problem
        self.solves = [{"label": f"{i + 1}: cost {s['cost']:.1f}, {s['status']}" + ("  (best)" if i == saved["best"] else ""),
                        "path": [np.array(x) for x in s["path"]], "done": True, "seed": s["seed_mm"], "job": i}
                       for i, s in enumerate(saved["considered"])]
        self.result, self.waiting, self.play = saved, [], None
        self.show_best()
        self.status = f"Loaded {path.name}"

    def replay(self):
        """Advance the playing solve by `speed` iterates; when it is done, hold its end pose or start the next queued one."""
        if self.play is None and self.waiting:
            self.play = [self.waiting.pop(0), 0.0, 0]
        if self.play is None:
            return
        solve = self.solves[self.play[0]]
        last = len(solve["path"]) - 1
        self.play[1] = min(self.play[1] + self.speed, last)
        self.show(solve["path"][int(self.play[1])], solve["seed"])
        if self.play[1] >= last and solve["done"]:
            self.play[2] += 1
            if self.play[2] > HOLD_FRAMES and (self.waiting or self.run is None):
                self.play = None

    def click_hole(self):
        """In Place holes mode, a click on the instrument puts the selected hole there."""
        io = psim.GetIO()
        mouse = np.array(io.MousePos)
        if psim.IsMouseClicked(0):
            self.press = mouse
        if psim.IsMouseReleased(0) and self.press is not None:
            if np.linalg.norm(mouse - self.press) < 3 and not io.WantCaptureMouse:
                hit = ps.pick(screen_coords=mouse)
                if hit.is_hit and hit.structure_name == "instrument":
                    point = self.rotation.T @ np.asarray(hit.position) + self.instrument["lip"]
                    self.manual[self.selected_hole] = self.problem_for_holes()["on_surface"](point[None])[0][0]
                    self.selected_hole = (self.selected_hole + 1) % len(self.holes)
                    self.mark("manual", [p for p in self.manual if p is not None])
            self.press = None

    def x_start(self, problem, holes):
        """Start of a single solve: the set start, or the rest pose with the instrument rolled toward `holes`."""
        if self.start:
            roll, qpos = self.start
            return np.r_[self.rolled(roll).as_rotvec(), qpos[problem["adr"]]]
        problem["pose"](np.r_[np.zeros(3), self.rest[problem["adr"]]])
        return np.r_[problem["facing_roll"](holes), self.rest[problem["adr"]]]

    def holes_panel(self):
        psim.SeparatorText("Holes")
        for i, hole in enumerate(list(self.holes)):
            psim.PushID(i)
            psim.SetNextItemWidth(70)
            _, hole["note"] = psim.InputText("##note", hole["note"])
            psim.SameLine()
            psim.SetNextItemWidth(80)
            _, side = psim.Combo("##hand", SIDES.index(hole["hand"]), list(SIDES))
            hole["hand"] = SIDES[side]
            psim.SameLine()
            psim.SetNextItemWidth(90)
            _, finger = psim.Combo("##finger", FINGERS.index(hole["finger"]), FINGERS)
            hole["finger"] = FINGERS[finger]
            psim.SameLine()
            if psim.Button("Remove"):
                del self.holes[i], self.manual[i]
                self.selected_hole = 0
            psim.PopID()
        if psim.Button("Add hole"):
            used = {(h["hand"], h["finger"]) for h in self.holes}
            finger = next((f for f in FINGERS if ("right", f) not in used), FINGERS[0])
            self.holes.append({"note": str(len(self.holes) + 1), "hand": "right", "finger": finger})
            self.manual.append(None)

    def frame(self):
        if self.mode in ("edit", "start"):
            self.editor.update()
        if self.mode == "place":
            self.click_hole()
        if self.run:
            self.poll()
        if self.mode == "view":
            self.replay()
        show_pose(self.meshes, self.data)

        psim.SetNextWindowPos((ps.get_window_size()[0] - 520, 10), psim.ImGuiCond_Once)
        psim.SetNextWindowSize((510, 0), psim.ImGuiCond_Once)
        psim.Begin("Solver")
        busy = self.run is not None
        if self.mode == "edit":
            psim.SeparatorText("Edit rest pose")
            self.editor.panel()
            if psim.Button("Save rest pose"):
                self.editor.save()
                self.rest = self.data.qpos.copy()
                self.leave_mode("Saved the rest pose to hand_right.toml and hand_left.toml")
            psim.SameLine()
            if psim.Button("Reset pose"):
                self.reset_pose()
            psim.SameLine()
            if psim.Button("Cancel"):
                self.data.qpos[:] = self.rest
                self.leave_mode("")
        elif self.mode == "start":
            psim.SeparatorText("Set start")
            self.editor.panel()
            changed, self.roll_deg = psim.SliderFloat("Instrument roll (deg)", self.roll_deg, -180, 180, "%.0f")
            if changed:
                self.place_instrument(self.rolled(self.roll_deg).as_matrix())
            if psim.Button("Use this start"):
                self.start = (self.roll_deg, self.data.qpos.copy())
                self.leave_mode("Start set: Find placement solves from it alone")
            psim.SameLine()
            if psim.Button("Reset pose"):
                self.reset_pose()
            psim.SameLine()
            if psim.Button("Cancel"):
                self.leave_mode("")
        elif self.mode == "place":
            psim.SeparatorText("Place holes")
            psim.TextUnformatted("Pick a hole, then click the instrument to put it there.")
            for i, hole in enumerate(self.holes):
                placed = "placed" if self.manual[i] is not None else "not placed"
                if psim.RadioButton(f"{hole['note']} ({hole['hand']} {hole['finger']}): {placed}", self.selected_hole == i):
                    self.selected_hole = i
            if psim.Button("Done"):
                self.leave_mode("")
            psim.SameLine()
            if psim.Button("Clear placed holes"):
                self.clear_holes()
        else:
            psim.BeginDisabled(busy)
            if psim.Button("Edit rest pose"):
                self.data.qpos[:] = self.rest
                mujoco.mj_kinematics(self.model, self.data)
                self.mode = "edit"
            psim.SameLine()
            if psim.Button("Reset pose"):
                self.reset_pose()
            psim.SameLine()
            if psim.Button("Reset"):
                self.reset()
            if psim.Button("Import instrument"):
                root = tkinter.Tk()
                root.withdraw()
                path = tkinter.filedialog.askopenfilename(initialdir=HERE, filetypes=[("Placement setup", "*.toml")])
                root.destroy()
                if path:
                    self.load_setup(path)
                    self.status = f"Imported {Path(path).name}"
            if self.instrument is not None:
                psim.SameLine()
                if psim.Button("Remove instrument"):
                    self.remove_instrument()
            if self.instrument is not None:
                psim.TextUnformatted(f"Instrument: {self.setup_path.name}")
                self.holes_panel()
                psim.SeparatorText("Solve")
                if psim.Button("Set start"):
                    self.data.qpos[:] = self.start[1] if self.start else self.rest
                    mujoco.mj_kinematics(self.model, self.data)
                    self.roll_deg = self.start[0] if self.start else 0.0
                    self.place_instrument(self.rolled(self.roll_deg).as_matrix())
                    self.mode = "start"
                if self.start:
                    psim.SameLine()
                    if psim.Button("Clear start"):
                        self.start = None
                psim.SameLine()
                if psim.Button("Place holes"):
                    self.mode = "place"
                if any(p is not None for p in self.manual):
                    psim.SameLine()
                    if psim.Button("Clear placed holes"):
                        self.clear_holes()
                psim.BeginDisabled(not self.holes)
                if psim.Button("Find placement"):
                    problem = self.problem_for_holes()
                    if self.start:
                        jobs = [(0, self.x_start(problem, None), [(problem["reach"], None), (problem["weights"], None)])]
                    else:
                        jobs = [(i, x0, stages) for i, (x0, stages) in enumerate(problem["layout_jobs"])]
                    self.start_run("placement", jobs)
                psim.EndDisabled()
                psim.SameLine()
                psim.BeginDisabled(not self.holes or any(p is None for p in self.manual))
                if psim.Button("Find pose"):
                    problem = self.problem_for_holes()
                    pinned = problem["on_surface"](np.array(self.manual))
                    stages = [(problem["reach"], pinned), (problem["weights"], pinned)]
                    self.start_run("pose", [(0, self.x_start(problem, pinned[0]), stages)])
                psim.EndDisabled()
            psim.EndDisabled()

            if self.solves:
                psim.SeparatorText("Solves (click to replay)")
                _, self.speed = psim.SliderInt("Replay speed (steps per frame)", self.speed, 1, 20)
                psim.BeginDisabled(self.result is None)
                if psim.Button("Show winner"):
                    self.play, self.waiting = None, []
                    self.show_best()
                psim.EndDisabled()
                if psim.BeginListBox("##solves", (-1, 160)):
                    for i, solve in enumerate(self.solves):
                        if psim.Selectable(solve["label"], self.play is not None and self.play[0] == i):
                            self.play = [i, 0.0, 0]
                    psim.EndListBox()
            saved = sorted(RESULTS.glob("*.json"), reverse=True) if RESULTS.exists() else []
            if saved:
                psim.SeparatorText("Saved results")
                psim.BeginDisabled(busy)
                for path in saved[:10]:
                    if psim.Button(f"Load {path.stem}"):
                        self.load_result(path)
                psim.EndDisabled()
        psim.TextUnformatted(self.status)
        psim.End()

    def leave_mode(self, status):
        self.editor.select(None)
        mujoco.mj_kinematics(self.model, self.data)
        self.mode, self.status = "view", status


if __name__ == "__main__":
    ps.init()
    ps.set_up_dir("z_up")
    ps.set_front_dir("x_front")
    ps.set_ground_plane_mode("none")
    ps.set_build_default_gui_panels(False)
    ps.set_open_imgui_window_for_user_callback(False)
    ps.set_user_callback(Solver().frame)
    ps.show()
