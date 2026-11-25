"""Desktop viewer for the Printone fixed-frequency BEM solver."""

from pathlib import Path
import os
import sys
import time

os.environ.setdefault("QT_API", "pyside6")
import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtWidgets
from pyvistaqt import QtInteractor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from helmholtz_bem import HelmholtzBEM, TriangleMesh
from instrument_analysis import solve_at
from instrument_panel import InstrumentPanel


STYLE = """
QWidget { background: #151a23; color: #e5eaf2; font-size: 13px; font-family: "Segoe UI"; }
QFrame#sidebar { background: #1c2330; border-radius: 12px; }
QFrame#sidebar QLabel { background: transparent; }
QLabel#title { font-size: 24px; font-weight: 700; }
QLabel#muted { color: #9fb0c5; }
QPushButton, QComboBox, QAbstractSpinBox { background: #252f40;
    border: 1px solid #3c4a60; border-radius: 6px; padding: 6px; }
QPushButton:hover { background: #33425a; }
QPushButton#solve { background: #a9e6d5; color: #17252b; font-weight: 700; }
QPushButton#solve:hover { background: #c5f4e6; }
QPushButton:disabled, QComboBox:disabled, QAbstractSpinBox:disabled { color: #8492a6; }
QComboBox QAbstractItemView { selection-background-color: #33425a; }
"""


class SolveWorker(QtCore.QObject):
    solved = QtCore.Signal(object, float, float, str)
    failed = QtCore.Signal(str)
    finished = QtCore.Signal()

    def __init__(self, mesh, k, domain, device, drive_face, instrument_case=None, frequency=None, order=16):
        super().__init__()
        self.mesh = mesh
        self.k = k
        self.domain = domain
        self.device = device
        self.drive_face = drive_face
        self.instrument_case, self.frequency, self.order = instrument_case, frequency, order

    @QtCore.Slot()
    def run(self):
        start = time.perf_counter()
        try:
            if self.instrument_case is not None:
                field = solve_at(self.instrument_case,self.frequency,self.device,self.order)
                self.solved.emit(field.pressure,field.residual,field.seconds,field.device)
                return
            solver = HelmholtzBEM(self.mesh, self.k, domain=self.domain, device=self.device,
                                  quadrature_order=self.order)
            q = np.zeros(len(self.mesh.faces), dtype=np.complex128)
            q[self.drive_face] = 1.0
            result = solver.solve_neumann(q)
            if not np.isfinite(result.u).all():
                raise ValueError("The solve returned non-finite pressure. Try a different frequency.")
            self.solved.emit(result.u, result.relative_residual,
                             time.perf_counter() - start, str(solver.device))
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            self.finished.emit()


class Viewer(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Printone | Acoustic Viewer")
        self.resize(1220, 780)
        self.mesh = None
        self.surface = None
        self.pressure = None
        self.thread = None
        self.worker = None
        self.instrument_case = None

        root = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(root)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(14)
        self.setCentralWidget(root)
        sidebar = QtWidgets.QFrame()
        sidebar.setObjectName("sidebar")
        panel = QtWidgets.QVBoxLayout(sidebar)
        panel.setContentsMargins(16, 16, 16, 16)
        panel.setSpacing(12)
        scroll = QtWidgets.QScrollArea()
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedWidth(340)
        scroll.setWidget(sidebar)
        layout.addWidget(scroll)

        title = QtWidgets.QLabel("Printone")
        title.setObjectName("title")
        panel.addWidget(title)
        panel.addWidget(self.label("Acoustic field viewer"))
        self.open_button = QtWidgets.QPushButton("Open OBJ…")
        self.open_button.clicked.connect(self.open_mesh)
        panel.addWidget(self.open_button)
        self.demo_button = QtWidgets.QPushButton("Load sphere demo")
        self.demo_button.clicked.connect(self.load_demo)
        panel.addWidget(self.demo_button)
        self.bottle_button = QtWidgets.QPushButton("Load bottle test")
        self.bottle_button.clicked.connect(self.load_bottle)
        panel.addWidget(self.bottle_button)
        self.mesh_label = self.label("No mesh loaded")
        panel.addWidget(self.mesh_label)

        form = QtWidgets.QFormLayout()
        form.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)
        self.frequency = QtWidgets.QDoubleSpinBox()
        self.frequency.setRange(1, 24000)
        self.frequency.setDecimals(2)
        self.frequency.setValue(546)
        self.frequency.setSuffix(" Hz")
        self.units = self.combo([("Meters", 1.0), ("Centimeters", 0.01), ("Millimeters", 0.001)])
        self.domain = self.combo([("Interior", "interior"), ("Exterior", "exterior")])
        self.device = self.combo([("CPU", "cpu"), ("Automatic", None), ("CUDA", "cuda:0")])
        self.face = QtWidgets.QSpinBox()
        self.face.setRange(1, 1)
        for label, control in [("Frequency", self.frequency), ("OBJ units", self.units),
                               ("Air domain", self.domain), ("Compute", self.device),
                               ("Driven face", self.face)]:
            form.addRow(label, control)
        panel.addLayout(form)
        self.drive_label = self.label("The highlighted triangle drives the field. All other faces are rigid.")
        panel.addWidget(self.drive_label)
        self.solve_button = QtWidgets.QPushButton("Solve at frequency")
        self.solve_button.setObjectName("solve")
        self.solve_button.setEnabled(False)
        self.solve_button.clicked.connect(self.solve)
        panel.addWidget(self.solve_button)
        self.status = self.label("Open a closed triangle OBJ or load the sphere demo.")
        panel.addWidget(self.status)

        panel.addStretch()
        self.quantity = self.combo([("Pressure magnitude", "magnitude"), ("Phase (degrees)", "phase")])
        self.quantity.currentIndexChanged.connect(self.render_mesh)
        panel.addWidget(self.quantity)
        self.edges = QtWidgets.QCheckBox("Show triangle edges")
        self.edges.setChecked(True)
        self.edges.toggled.connect(self.render_mesh)
        panel.addWidget(self.edges)
        self.cutaway = QtWidgets.QCheckBox('Show cavity cutaway')
        self.cutaway.toggled.connect(self.render_mesh)
        panel.addWidget(self.cutaway)
        reset = QtWidgets.QPushButton("Fit mesh to view")
        reset.clicked.connect(lambda: self.view.reset_camera())
        panel.addWidget(reset)

        right = QtWidgets.QWidget(root)
        right_layout = QtWidgets.QVBoxLayout(right)
        right_layout.setContentsMargins(0,0,0,0)
        self.view = QtInteractor(right)
        right_layout.addWidget(self.view,1)
        layout.addWidget(right, 1)
        self.view.set_background("#131923")
        self.view.add_axes()
        self.controls = [self.open_button, self.demo_button, self.bottle_button, self.frequency, self.units,
                         self.domain, self.device, self.face, self.solve_button]
        self.face.valueChanged.connect(self.invalidate_result)
        self.frequency.valueChanged.connect(self.invalidate_result)
        self.units.currentIndexChanged.connect(self.invalidate_result)
        self.domain.currentIndexChanged.connect(self.invalidate_result)
        self.instrument_panel = InstrumentPanel(self,panel,right_layout,ROOT)

    @staticmethod
    def label(message):
        label = QtWidgets.QLabel(message)
        label.setObjectName("muted")
        label.setWordWrap(True)
        return label

    @staticmethod
    def combo(choices):
        widget = QtWidgets.QComboBox()
        for text, value in choices:
            widget.addItem(text, value)
        return widget

    def open_mesh(self):
        filename, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open triangle mesh", "", "OBJ meshes (*.obj)")
        if filename:
            self.load_mesh(Path(filename))

    def load_demo(self):
        self.units.setCurrentIndex(0)
        self.domain.setCurrentIndex(0)
        self.frequency.setValue(546)
        self.load_mesh(ROOT / "assets" / "sphere.obj")

    def load_bottle(self):
        self.load_mesh(ROOT / "models" / "test_bottle.obj", preset=(2, 1, 450), drive_point=(0, 0, 4))

    def load_mesh(self, path, *, preset=None, drive_point=None, instrument_case=None, preserve_sweep=False):
        try:
            mesh = instrument_case.mesh if instrument_case else TriangleMesh.from_obj(path)
            faces = np.column_stack((np.full(len(mesh.faces), 3), mesh.faces)).ravel()
            surface = pv.PolyData(mesh.vertices, faces)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "Could not open mesh", str(exc))
            return
        self.mesh = mesh
        self.surface = surface
        self.pressure = None
        self.instrument_case = instrument_case
        self.drive_label.setText('The highlighted cavity-floor patch drives the passive response. All other faces are rigid.' if instrument_case else
                                'The highlighted triangle drives the field. All other faces are rigid.')
        if preset is not None:
            for control, value, setter in ((self.units, preset[0], self.units.setCurrentIndex),
                                           (self.domain, preset[1], self.domain.setCurrentIndex),
                                           (self.frequency, preset[2], self.frequency.setValue)):
                blocker = QtCore.QSignalBlocker(control)
                setter(value)
                blocker.unblock()
        self.face.blockSignals(True)
        self.face.setRange(1, len(mesh.faces))
        index = (np.argmax(mesh.centroids[:, 0]) if drive_point is None
                 else np.argmin(np.linalg.norm(mesh.centroids - drive_point, axis=1)))
        self.face.setValue(int(index) + 1)
        self.face.blockSignals(False)
        self.mesh_label.setText(f"{path.name}\n{len(mesh.vertices):,} vertices · {len(mesh.faces):,} triangles")
        self.solve_button.setEnabled(True)
        self.instrument_panel.sync(preserve=preserve_sweep)
        self.status.setText("Mesh ready. Check units, then solve at a chosen frequency.")
        self.render_mesh()
        self.view.reset_camera()

    def invalidate_result(self):
        if self.mesh is not None:
            self.pressure = None
            self.status.setText("Settings changed. Solve again to update the pressure field.")
            self.render_mesh()

    def render_mesh(self):
        if self.surface is None:
            return
        self.view.remove_actor("surface", reset_camera=False, render=False)
        opts = {"name": "surface", "show_edges": self.edges.isChecked(),
                "edge_color": "#52657b", "reset_camera": False, "render": False}
        def visible(mesh):
            if self.cutaway.isChecked():
                return mesh.clip(normal=(0,1,0),origin=self.mesh.vertices.mean(axis=0),invert=True)
            return mesh
        if self.pressure is None:
            self.view.add_mesh(visible(self.surface), color="#93aebd", **opts)
        else:
            phase = self.quantity.currentData() == "phase"
            title = "Phase (degrees)" if phase else "Pressure magnitude (relative)"
            values = np.angle(self.pressure, deg=True) if phase else np.abs(self.pressure)
            self.surface.cell_data[title] = values
            self.view.add_mesh(visible(self.surface), scalars=title, preference="cell",
                               cmap="twilight" if phase else "viridis",
                               clim=(-180, 180) if phase else None,
                               scalar_bar_args={"title": title, "color": "white", "vertical": False,
                                                "position_x": 0.17, "position_y": 0.05,
                                                "width": 0.66, "height": 0.10, "n_labels": 4,
                                                "fmt": "%.3g", "title_font_size": 13,
                                                "label_font_size": 11}, **opts)
        if self.instrument_case is None:
            triangle = self.mesh.vertices[self.mesh.faces[self.face.value() - 1]]
            drive = pv.lines_from_points(triangle,close=True)
        else:
            ids = self.instrument_case.drive_faces
            drive = pv.PolyData(self.mesh.vertices,np.column_stack((np.full(len(ids),3),self.mesh.faces[ids])).ravel())
        drive = visible(drive)
        self.view.remove_actor('drive',reset_camera=False,render=False)
        if drive.n_points:
            self.view.add_mesh(drive, name="drive",style='wireframe',
                               color="#ffbe74", line_width=3, reset_camera=False, render=False)
        self.view.render()

    def solve(self):
        if self.mesh is None or self.thread is not None:
            return
        scale = self.units.currentData()
        k = 2 * np.pi * self.frequency.value() * scale / 343.0
        # The core solver works in OBJ coordinates; k is in inverse OBJ units.
        self.thread = QtCore.QThread(self)
        self.worker = SolveWorker(self.mesh, k, self.domain.currentData(),
                                  self.device.currentData(), self.face.value() - 1,
                                  self.instrument_case,self.frequency.value(),self.instrument_panel.order.currentData())
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.solved.connect(self.on_solved)
        self.worker.failed.connect(self.on_failed)
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker.finished.connect(self.thread.quit)
        self.thread.finished.connect(self.on_finished)
        self.thread.finished.connect(self.thread.deleteLater)
        for control in self.controls:
            control.setEnabled(False)
        self.instrument_panel.update_enabled()
        self.status.setText("Assembling and solving. The first Warp run may take longer.")
        self.thread.start()

    @QtCore.Slot(object, float, float, str)
    def on_solved(self, pressure, residual, seconds, device):
        self.pressure = pressure
        self.status.setText(f"Solved in {seconds:.2f} s · {device}\nLinear residual: {residual:.2e}")
        self.render_mesh()

    @QtCore.Slot(str)
    def on_failed(self, message):
        self.status.setText("Solve failed.")
        QtWidgets.QMessageBox.warning(self, "Solve failed", message)

    @QtCore.Slot()
    def on_finished(self):
        self.worker = None
        self.thread = None
        for control in self.controls:
            control.setEnabled(True)
        self.instrument_panel.busy(False)

    def closeEvent(self, event):
        if self.thread is not None:
            self.instrument_panel.cancel()
            self.status.setText("Wait for the current solve to finish before closing.")
            event.ignore()
            return
        self.view.close()
        super().closeEvent(event)


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = Viewer()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
