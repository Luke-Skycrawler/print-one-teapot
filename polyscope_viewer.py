"""View a closed interior mesh and estimate its mixed-boundary resonances.

Face masks in an NPZ file use the original mesh's triangle order. True means
an open, pressure-release (Dirichlet) patch; all other faces are rigid walls.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
from queue import SimpleQueue, Empty
from time import perf_counter, sleep

import igl
import numpy as np
import polyscope as ps
import polyscope.imgui as ui

from helmholtz_bem import HelmholtzBEM, TriangleMesh
from resonance import linearized_candidates


def assemble_matrix(solver, mask):
    """Homogeneous mixed matrix with a fixed length scaling on open panels."""
    solver.assemble()
    matrix = -solver.H
    matrix[:, mask] = solver.S[:, mask] / np.ptp(solver.mesh.vertices, axis=0).max()
    return matrix


def load_mesh(path, scale):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Mesh scale must be positive and finite")
    vertices, faces = igl.read_triangle_mesh(str(path))
    if not len(vertices) or not len(faces):
        raise ValueError(f"Could not load a triangular mesh from {path}")
    # STL stores separate copies of each triangle's vertices. Merge only exact
    # duplicates; do not change the face order used by saved boundary masks.
    vertices, _, _, faces = igl.remove_duplicate_vertices(vertices, faces, 0.0)
    return TriangleMesh(vertices * scale, faces)


def load_masks(path, count, names, mesh_path=None):
    if path is None:
        return {}
    with np.load(path, allow_pickle=False) as archive:
        if mesh_path is not None and "mesh_sha256" in archive:
            expected = str(archive["mesh_sha256"].item())
            actual = hashlib.sha256(Path(mesh_path).read_bytes()).hexdigest()
            if expected != actual:
                raise ValueError("Boundary mask file does not match the mesh (SHA-256 mismatch)")
        selected = names or (["dirichlet"] if "dirichlet" in archive else [
            name for name in archive.files
            if archive[name].dtype == np.bool_ and archive[name].shape == (count,)])
        if not selected:
            raise ValueError("No matching boolean face masks found")
        result = {}
        for name in selected:
            if name not in archive:
                raise ValueError(f"Missing boundary mask: {name}")
            mask = np.asarray(archive[name])
            if mask.shape != (count,) or mask.dtype != np.bool_:
                raise ValueError(f"{name}: expected one boolean per mesh triangle")
            result[name] = mask.copy()
        return result


def predict(mesh, mask, frequency, iterations, device, backend, order, _solver=None, _verify=True):
    if not np.isfinite(frequency) or frequency <= 0 or iterations < 1:
        raise ValueError("Frequency and iterations must be positive")
    if len(mesh.faces) < 4:
        raise ValueError("At least four triangles are required")
    c = 343.0
    k = 2*np.pi*frequency/c
    # Scale the Neumann-unknown columns to improve conditioning, using the
    # cavity size. This constant scaling does not move the roots.
    length = np.ptp(mesh.vertices, axis=0).max()
    previous = None
    candidate = None
    solver = _solver or HelmholtzBEM(mesh, k, domain="interior", device=device,
                                     quadrature_order=order)
    use_cuda = backend in ("cuda-arnoldi", "cuda-power")
    if use_cuda:
        import cupy as cp
        from gpu_resonance import nearest_eigenpair_with_fallback
        method = backend.removeprefix("cuda-")
        if not solver.device.is_cuda:
            raise ValueError("CUDA eigensolver requires a CUDA assembly device")
        cp.cuda.Device(solver.device.ordinal).use()
        gpu_mask = cp.asarray(mask)
    for _ in range(iterations):
        solver.k = k
        if use_cuda:
            matrix = solver.mixed_matrix_cuda(mask)
            matrix[:, gpu_mask] /= length
            derivative = solver.mixed_matrix_cuda(mask, derivative=True)
            derivative[:, gpu_mask] /= length
            result = nearest_eigenpair_with_fallback(matrix, derivative, method=method)
            correction, previous = result.eigenvalue, result.vector
        else:
            matrix = assemble_matrix(solver, mask)
            derivative = solver.mixed_matrix_k_derivative(mask)
            derivative[:, mask] /= length
            corrections, vectors = linearized_candidates(matrix, derivative,
                count=min(3, len(mesh.faces)-2), backend=backend)
            correction, previous = corrections[0], vectors[:, 0]
        candidate = k + correction
        k = float(candidate.real)
        if not np.isfinite(k) or k <= 0:
            raise ValueError("Iteration left the positive real-wavenumber domain")
    if not _verify:
        return candidate*c/(2*np.pi), None, None
    if use_cuda:
        solver.k = k
        matrix = solver.mixed_matrix_cuda(mask)
        matrix[:, gpu_mask] /= length
        residual = float((cp.linalg.norm(matrix @ previous)/
                          (cp.linalg.norm(matrix, ord=cp.inf)*cp.linalg.norm(previous))).item())
        previous = cp.asnumpy(previous)
    else:
        solver.k = k
        matrix = assemble_matrix(solver, mask)
        residual = np.linalg.norm(matrix @ previous)/(np.linalg.norm(matrix, ord=np.inf)*np.linalg.norm(previous))
    # The unknown on Dirichlet panels is normal derivative, not pressure.
    pressure = np.where(mask, 0, np.abs(previous))
    return candidate*c/(2*np.pi), float(residual), pressure


def eigenvalue_curve(mesh, mask, start, stop, samples, device, order,
                     backend="scipy", progress=None, max_refinements=2):
    """Sample |lambda_min(A)| and refine sampled valleys using dA/dk.

    The matrices use a fixed Dirichlet column scaling. The dense shift-invert
    eigensolver internally factors A; no driven boundary-value problem is solved.
    """
    from scipy.sparse.linalg import eigs

    if not np.isfinite([start, stop]).all() or not 0 < start < stop:
        raise ValueError("Frequency range must satisfy 0 < start < stop")
    if not 3 <= samples <= 201:
        raise ValueError("Choose between 3 and 201 samples")
    if len(mesh.faces) < 4:
        raise ValueError("At least four triangles are required")
    frequencies = np.linspace(start, stop, samples)
    values = []
    timings = {"assembly": 0., "eigen": 0., "refinement": 0.}
    # Keep the mesh and quadrature data on the Warp device between samples.
    solver = HelmholtzBEM(mesh, 2*np.pi*start/343, domain="interior",
                          device=device, quadrature_order=order)
    use_cuda = backend in ("cuda-arnoldi", "cuda-power")
    if use_cuda:
        import cupy as cp
        from gpu_resonance import nearest_eigenpair_with_fallback
        if not solver.device.is_cuda:
            raise ValueError("CUDA eigensolver requires a CUDA assembly device")
        cp.cuda.Device(solver.device.ordinal).use()
        gpu_mask = cp.asarray(mask)
        length = np.ptp(mesh.vertices, axis=0).max()

    def sample(frequency):
        solver.k = 2*np.pi*frequency/343
        t = perf_counter()
        if use_cuda:
            matrix = solver.mixed_matrix_cuda(mask)
            matrix[:, gpu_mask] /= length
            cp.cuda.get_current_stream().synchronize()
        else:
            matrix = assemble_matrix(solver, mask)
        timings["assembly"] += perf_counter()-t
        t = perf_counter()
        # Shift-invert targets the eigenvalue closest to zero. This entails an
        # LU factorization, but does not solve a driven acoustic system.
        if use_cuda:
            result = nearest_eigenpair_with_fallback(matrix, method=backend.removeprefix("cuda-"))
            eigenvalue = result.eigenvalue
            if result.method == "arnoldi-fallback" and progress:
                progress(f"Power iteration needed Arnoldi fallback at {frequency:.1f} Hz")
            cp.cuda.get_current_stream().synchronize()
        else:
            eigenvalue = eigs(matrix, k=1, sigma=0, which="LM", tol=1e-6,
                              return_eigenvectors=False)[0]
        timings["eigen"] += perf_counter()-t
        if not np.isfinite(eigenvalue):
            raise ValueError(f"Non-finite eigenvalue at {frequency:g} Hz")
        return float(abs(eigenvalue))

    for index, frequency in enumerate(frequencies):
        values.append(sample(frequency))
        if progress:
            progress(f"Sampling {index+1}/{samples}: {frequency:.1f} Hz")
    values = np.asarray(values)
    # At each coarse sample, use the local derivative to estimate a root.
    # A sparse grid may not contain any sampled local minimum at all.
    candidates = []
    step = (stop-start)/(samples-1)
    for index in range(samples) if max_refinements else ():
        if progress:
            progress(f"Estimating resonance near {frequencies[index]:.1f} Hz ({index+1}/{samples})")
        t = perf_counter()
        try:
            candidate, residual, _ = predict(mesh, mask, frequencies[index], 1, device, backend, order,
                                              _solver=solver, _verify=False)
        except (ValueError, RuntimeError):
            timings["refinement"] += perf_counter()-t
            continue
        timings["refinement"] += perf_counter()-t
        frequency = float(candidate.real)
        # The paper accepts the estimate nearest its seed, within half a step.
        if start <= frequency <= stop and abs(frequency-frequencies[index]) <= step/2:
            candidates.append((abs(frequency-frequencies[index]), frequency))
    candidates.sort()
    refined = []
    for _, seed in candidates:
        if len(refined) >= max_refinements:
            break
        if any(abs(seed-existing[0]) < max(1., step*.02) for existing in refined):
            continue
        if progress:
            progress(f"Refining candidate near {seed:.1f} Hz")
        t = perf_counter()
        try:
            candidate, residual, _ = predict(mesh, mask, seed, 2, device, backend, order,
                                              _solver=solver)
        except (ValueError, RuntimeError):
            timings["refinement"] += perf_counter()-t
            continue
        timings["refinement"] += perf_counter()-t
        frequency = float(candidate.real)
        if start <= frequency <= stop:
            refined.append((frequency, sample(frequency), float(residual)))
    return frequencies, values, refined, timings


def note_name(frequency):
    midi = int(round(69 + 12*np.log2(frequency/440)))
    name = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")[midi % 12]
    cents = 1200*np.log2(frequency/(440*2**((midi-69)/12)))
    return f"{name}{midi//12-1} ({cents:+.0f} cents)"


def curve_hover(mouse_x, plot_left, plot_width, padding, frequencies, magnitudes):
    """Map the plotted x position to frequency and log-interpolated magnitude."""
    inner_width = plot_width-2*padding
    if inner_width <= 0:
        raise ValueError("Plot width must exceed its padding")
    position = np.clip((mouse_x-plot_left-padding)/inner_width, 0., 1.)
    frequency = float(frequencies[0] + position*(frequencies[-1]-frequencies[0]))
    logs = np.log10(np.maximum(magnitudes, 1e-300))
    magnitude = float(10**np.interp(frequency, frequencies, logs))
    nearest = int(np.argmin(np.abs(frequencies-frequency)))
    return frequency, magnitude, nearest


def frequency_sample_count(start, stop, interval):
    """Use a uniform grid no coarser than the requested frequency interval."""
    if not np.isfinite([start, stop, interval]).all() or not 0 < start < stop or interval <= 0:
        raise ValueError("Require 0 < start < stop and a positive scan interval")
    count = max(3, int(np.ceil((stop-start)/interval))+1)
    if count > 201:
        raise ValueError("Scan would exceed 201 samples; increase the interval")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path, nargs="?", help="Closed, triangular OBJ or STL")
    parser.add_argument("--example-gun", action="store_true", help="load the prepared gun interior example")
    parser.add_argument("--scale", type=float, default=.001, help="metres per mesh unit (default: mm)")
    parser.add_argument("--masks", type=Path, help="NPZ containing boolean masks in mesh face order")
    parser.add_argument("--patch", action="append", default=[], help="Mask to expose as an open/closed control; repeatable")
    parser.add_argument("--closed-patch", action="append", default=[], help="Start a named patch as rigid; repeatable")
    parser.add_argument("--frequency", type=float, default=1000, help="initial frequency in Hz")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--quadrature-order", type=int, default=8)
    parser.add_argument("--device", default=None)
    parser.add_argument("--backend", choices=("auto", "scipy", "matlab", "cuda-arnoldi", "cuda-power"), default="auto")
    args = parser.parse_args()
    if args.backend == "auto":
        import importlib.util
        import warp as wp
        cuda_available = (args.device != "cpu" and importlib.util.find_spec("cupy") is not None
                          and wp.is_cuda_available())
        args.backend = "cuda-arnoldi" if cuda_available else "scipy"
    if args.example_gun:
        if args.mesh or args.masks or args.patch or args.closed_patch:
            parser.error("--example-gun supplies mesh, masks, and initial patch states")
        args.mesh = Path("assets/gun_viewer_example.stl")
        args.masks = Path("assets/gun_viewer_example.npz")
        args.patch = ["inlet", "window", "bottom"]
        args.closed_patch = ["bottom"]
        args.frequency = 190
        if not args.mesh.exists() or not args.masks.exists():
            parser.error("prepare the example first with: python prepare_gun_example.py")
    if args.mesh is None:
        parser.error("provide a mesh or --example-gun")
    mesh = load_mesh(args.mesh, args.scale)
    masks = load_masks(args.masks, len(mesh.faces), args.patch, args.mesh)
    if any(name not in masks for name in args.closed_patch):
        parser.error("--closed-patch must name a loaded mask")
    state = {name: name not in args.closed_patch for name in masks}
    values = {"frequency": args.frequency, "iterations": args.iterations,
              "status": "Choose patches and a starting frequency.", "future": None,
              "submitted": None, "job": None, "curve": None,
              "prediction": "No resonance calculated yet.",
              "start": 100., "stop": 400., "interval": 150.}
    progress = SimpleQueue()
    pool = ThreadPoolExecutor(max_workers=1)
    ps.init()
    surface = ps.register_surface_mesh("Interior", mesh.vertices, mesh.faces, smooth_shade=False)

    def selected_mask():
        mask = np.zeros(len(mesh.faces), dtype=bool)
        for name, enabled in state.items():
            if enabled:
                mask |= masks[name]
        return mask

    def update_mask():
        colors = np.tile([.55, .62, .70], (len(mesh.faces), 1))
        colors[selected_mask()] = [1., .25, .18]
        surface.add_color_quantity("Boundary conditions", colors, defined_on="faces", enabled=True)

    update_mask()

    def callback():
        while True:
            try:
                values["status"] = progress.get_nowait()
            except Empty:
                break
        ui.TextColored((.5, 1., .55, 1.), values["prediction"])
        ui.TextWrapped(values["status"])
        ui.Separator()
        ui.TextUnformatted(f"Triangles: {len(mesh.faces)}")
        ui.TextUnformatted(f"Eigen solver: {args.backend}")
        ui.TextColored((1., .25, .18, 1.), "Red: Dirichlet (open)")
        ui.TextColored((.65, .72, .80, 1.), "Gray: Neumann (rigid)")
        for name in state:
            changed, enabled = ui.Checkbox(name, state[name])
            if changed:
                state[name] = enabled
                update_mask()
                values["curve"] = None
                values["prediction"] = "Boundary changed; predict again."
                values["status"] = "Boundary changed; predict again."
        changed_f, values["frequency"] = ui.InputFloat("Starting frequency (Hz)", values["frequency"])
        changed_i, values["iterations"] = ui.InputInt("Iterations", values["iterations"])
        if changed_f or changed_i:
            values["status"] = "Settings changed; predict again."
            values["prediction"] = "Settings changed; predict again."
            update_mask()
        if ui.Button("Predict resonance") and values["future"] is None:
            mask = selected_mask()
            values["submitted"] = (mask.copy(), values["frequency"], values["iterations"])
            values["future"] = pool.submit(predict, mesh, mask, values["frequency"],
                values["iterations"], args.device, args.backend, args.quadrature_order)
            values["job"] = "prediction"
            values["prediction"] = "Predicting resonance..."
            values["status"] = "Computing; dense BEM may take a while."
        ui.Separator()
        ui.TextUnformatted("Smallest eigenvalue magnitude")
        start_changed, values["start"] = ui.InputFloat("Start (Hz)", values["start"])
        stop_changed, values["stop"] = ui.InputFloat("Stop (Hz)", values["stop"])
        interval_changed, values["interval"] = ui.InputFloat("Max interval (Hz)", values["interval"])
        if start_changed or stop_changed or interval_changed:
            values["curve"] = None
        if ui.Button("Calculate eigenvalue curve") and values["future"] is None:
            try:
                samples = frequency_sample_count(values["start"], values["stop"], values["interval"])
                mask = selected_mask()
                values["submitted"] = (mask.copy(), values["start"], values["stop"], values["interval"])
                values["future"] = pool.submit(eigenvalue_curve, mesh, mask, values["start"],
                    values["stop"], samples, args.device, args.quadrature_order,
                    args.backend, progress.put)
                values["job"] = "response"
                values["curve"] = None
                values["status"] = f"Computing {samples} coarse samples..."
            except ValueError as exc:
                values["status"] = f"Invalid scan: {exc}"
        future = values["future"]
        if future is not None and future.done():
            try:
                result = future.result()
                submitted = values["submitted"]
                if values["job"] == "prediction":
                    current = (values["frequency"], values["iterations"])
                else:
                    current = (values["start"], values["stop"], values["interval"])
                if not np.array_equal(submitted[0], selected_mask()) or submitted[1:] != current:
                    values["status"] = "Settings changed during calculation; predict again."
                elif values["job"] == "prediction":
                    candidate, residual, pressure = result
                    values["prediction"] = f"Resonance: {candidate.real:.2f} Hz  {note_name(candidate.real)}"
                    values["status"] = (f"Local candidate; imaginary part {candidate.imag:.2f} Hz; "
                                        f"reassembled residual {residual:.3g}.")
                    surface.add_scalar_quantity("Relative pressure mode", pressure, defined_on="faces", enabled=False)
                else:
                    values["curve"] = result
                    frequencies, magnitudes, refined, timings = result
                    if refined:
                        best = min(refined, key=lambda item: item[1])
                        values["prediction"] = f"Refined resonance: {best[0]:.2f} Hz  {note_name(best[0])}"
                        values["status"] = (f"{len(refined)} refined valleys; residual {best[2]:.3g}. "
                            f"Assembly {timings['assembly']:.1f}s, eigen {timings['eigen']:.1f}s, "
                            f"refine {timings['refinement']:.1f}s.")
                    else:
                        values["status"] = "No candidate refined; expand the range or reduce the interval."
            except Exception as exc:
                values["status"] = f"Calculation failed: {exc}"
                if values["job"] == "prediction":
                    values["prediction"] = "Prediction failed; see status."
            values["future"] = None
        if values["curve"] is not None:
            frequencies, magnitudes, refined, _ = values["curve"]
            points = sorted(list(zip(frequencies, magnitudes)) + [(f, value) for f, value, _ in refined])
            x = np.array([point[0] for point in points])
            log_values = np.log10(np.maximum([point[1] for point in points], 1e-300))
            # PlotLines assumes equally spaced x; interpolate for display only.
            display = np.interp(np.linspace(x[0], x[-1], 300), x, log_values)
            ui.TextUnformatted("log10 |minimum eigenvalue|")
            ui.PlotLines("##eigenvalue_graph", np.asarray(display, dtype=np.float32),
                         graph_size=(300., 120.))
            if ui.IsItemHovered():
                left = ui.GetItemRectMin()[0]
                mouse_x = ui.GetMousePos()[0]
                if left <= mouse_x <= left+300.:
                    padding = ui.GetStyle().FramePadding[0]
                    f, value, nearest = curve_hover(mouse_x, left, 300., padding,
                                                    x, [point[1] for point in points])
                    ui.SetTooltip(f"Frequency: {f:.2f} Hz\n"
                                  f"|eigenvalue|: {value:.3g} (interpolated)\n"
                                  f"Nearest computed: {x[nearest]:.2f} Hz, {points[nearest][1]:.3g}")
            ui.TextUnformatted(f"{frequencies[0]:.1f} Hz  to  {frequencies[-1]:.1f} Hz")
            ui.TextWrapped("Line interpolates sampled values; dips indicate candidate resonances.")
        ui.TextWrapped("Candidates require mesh and convergence checks.")
        if values["future"] is not None:
            # Polyscope's tight Python callback loop competes with SciPy/Warp's
            # worker for the GIL. Yield briefly without blocking rendering for
            # the duration of the calculation.
            sleep(.01)

    ps.set_user_callback(callback)
    try:
        ps.show()
    finally:
        pool.shutdown(wait=True)


if __name__ == "__main__":
    main()
