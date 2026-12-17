# Project setup

Use **64-bit Python 3.13** and Windows PowerShell. Open PowerShell in the project
root, the folder containing `requirements.txt`.

\[
\nabla^2u+k^2u=0.
\]

It uses flat triangular elements, constant boundary values per element, and
collocation at triangle centroids. NVIDIA Warp assembles the single- and
double-layer operators in double precision on CUDA or CPU. NumPy performs the
complex dense linear solve on the CPU. Both interior and outgoing exterior
Dirichlet and Neumann problems are supported.

## Polyscope interior viewer

Install `requirements-viewer.txt` (Polyscope and libigl; Qt is not required),
then launch with a **closed air-volume** STL or OBJ, for example:

```powershell
conda activate nwarp
python polyscope_viewer.py assets/sphere.obj --scale 1 --frequency 1000
```

This example is a fully closed, rigid sphere. Mesh coordinates default to
millimetres; use `--scale 1` for metres. To add opening controls, pass a
matching `--masks path/to/masks.npz --patch inlet --patch window`. The NPZ
contains boolean arrays with one value per triangle in the mesh's original
face order. Each `--patch` exposes a checkbox: checked means zero-pressure
Dirichlet; all other faces are rigid Neumann walls. Without `--patch`, the
`dirichlet` array is used when present, otherwise matching boolean arrays are exposed.
Without a mask file the entire interior is rigid. The mask must describe the
exact mesh supplied; a mask from a remeshed or simplified mesh is not valid.
The viewer checks the array length but cannot prove that face order matches.

The viewer displays boundary labels and uses the existing mixed-boundary
linearized eigenvalue calculation. It returns a **local candidate**, so the
starting frequency matters; check the reassembled residual, other starting
frequencies, and mesh convergence. The displayed mode is relative pressure,
not calibrated sound pressure. Dense matrices can consume substantial memory. `--backend
matlab` selects the optional MATLAB Engine eigenvalue backend.

The **Scale** slider uniformly scales the air volume (0.25–3 times the loaded
size). Enable **Place hole** and click the mesh to add a green circular
pressure-release patch. Each hole has an open/closed checkbox, a radius slider
from 1 to 8 mm, and a delete button. Hole radii are physical millimetres and
stay fixed when the model is scaled. Placing a hole reserves a conservative
surface neighborhood and triangulates it once with libigl's Triangle. Radius
changes move the hole and nearby vertices with a sparse harmonic deformation,
then project them back to the reference surface. Triangle connectivity and
boundary labels stay fixed; vertices outside the reserved neighborhood do not
move. Adding or deleting a hole or scaling the model constructs a new topology.
The installed libigl build must include its `igl.triangle` bindings. Overlapping
existing openings or candidates are rejected. If a radius does not fit the
reserved neighborhood or would invert a triangle, the edit is rejected and
the previous design is retained. Although the slider spans 1–8 mm, a particular
fixed mesh may support only part of that range. Any geometry edit invalidates
old predictions.

Use **Save design** and **Load design** in the viewer to persist the mesh,
hole positions and radii, open/closed states, scale, and auto-tune targets.
The default path is `outputs/design.npz`; edit **Design file** to choose
another `.npz`. Files include the fixed reference topology and reject a load
against a different base mesh or different original boundary masks. To load
from the command line, use `--design outputs/design.npz` with the same base
mesh and mask options used when saving.

These holes are surface boundary-condition candidates on the air-volume mesh;
they do not yet drill a channel through a printable solid or account for wall
thickness. The surface-circle approximation works best on locally smooth,
nearly planar areas. The tool rejects neighborhoods that cannot be flattened
and stitched safely; a radius that does not fit a local patch may also be
rejected. Inspect patches on tight bends and compare mesh-resolved results
before fabrication.

### Experimental finite-difference auto-tuning

Place holes, select their open/closed states and the other opening states, enter
a target frequency, and press **Add target for current fingering**. Repeat for
other fingerings, then press **Auto-tune hole radii**. The tuner minimizes
target errors in cents using bounded least squares and 0.1 mm finite differences
of predicted frequencies. It uses the fixed triangle connectivity and checks
trial meshes. More targets than holes are allowed and generally require a
compromise. Adding or deleting holes or scaling rebuilds the mesh and clears
the saved targets.

Each trial searches locally around its target frequency; a mode can switch,
and an optimizer or solver residual does not prove a physical pitch. This is
an initial tool, not a global search or a coupled blowing and radiation model.
Finite differences require several dense BEM solves per iteration. The mesh may
become invalid before a radius reaches the 1–8 mm slider endpoints. Check the
resulting modes and validate with refined meshes and printed measurements.
For a closed candidate, the surface remains a rigid wall in this model; moving
its triangles can still introduce a numerical sensitivity. The model does not
include the physical wall-thickness or covered-hole geometry.

### Gun interior example and eigenvalue curve

The workspace example uses the previously remeshed gun and whistle interior.
Prepare it once (requires `requirements-analysis.txt` and the original assets):

```powershell
python prepare_gun_example.py
conda activate nwarp
python polyscope_viewer.py --example-gun
```

To reproduce the earlier right-handed middle, ring, and pinky candidate
positions on this interior, prepare the saved example and load it:

```powershell
python three_hole_example.py
python polyscope_viewer.py --example-gun --design outputs/gun_three_holes.npz
python evaluate_fingerings.py
```

`evaluate_fingerings.py` writes all eight local resonance estimates to
`outputs/gun_three_hole_frequencies.csv`. It holds the magazine bottom closed,
keeps the inlet and window open, and uses 3 mm radius surface openings. These
are ideal pressure-release patches, not finite-length finger channels. The
local iteration uses simpler configurations as starting points and is not a
global proof that each reported mode is the fundamental.

For the requested F5/G5/A5/B5/C6 mapping (`cco`, `coc`, `coo`, `oco`,
`ooo`), run `python tune_gun_five_notes.py`. It starts from the saved three
3 mm holes, uses equal-tempered targets and forward 0.1 mm finite differences,
and writes a tuned design and before/after errors under `outputs/`. Its default
limit is four optimizer objective steps, plus finite-difference trials;
`--max-evaluations` changes that limit.
These are local numerical estimates, and the requested five frequencies may
not all be attainable with three radii and a fixed valid mesh.
To continue from a prior fit, supply its saved `--design` and `--seed-csv`,
and use new output paths. The CSV provides mode seeds for the same five
fingerings; smaller `--step-mm` and `--difference central` can be used to
check the sensitivity at additional computational cost.

The preparation script saves `assets/gun_viewer_example.stl` and the matching
`assets/gun_viewer_example.npz`. It simplifies with a 0.25 mm tolerance and
identifies the inlet, window, and magazine-bottom caps. The viewer initially
marks inlet and window red (Dirichlet), with the bottom and other faces gray
(Neumann). Use the checkboxes to change caps, **Predict resonance** for a
local eigenvalue estimate, and **Calculate eigenvalue curve** for a coarse
frequency sweep and derivative-based refinement. When the viewer shows a pressure mode, select **Boundary
conditions** under its surface quantities to restore boundary colors.

On the current workspace mesh, the example has 1,794 triangles; its inlet,
window and bottom patch areas are approximately 7.41, 44.44 and 435.94 mm²,
compared with 7.65, 44.74 and 438.54 mm² on the original mesh. The simplified
mesh's local estimate is about 186 Hz with the bottom closed. These numbers
are an illustration, not a mesh-converged prediction of the playing pitch.

The curve shows `log10` of the magnitude of the eigenvalue of the mixed BEM
matrix nearest zero. The **Max interval** defaults to 150 Hz; the actual grid
is uniform and no coarser than that, with at least three samples. At each
sample the analytical matrix derivative proposes a nearby resonance, even if
the coarse samples do not show a local dip. Estimates within half a grid
interval are candidates; up to two are iterated and checked by reassembling
the matrix at the refined frequency. The displayed line interpolates between
computed values. The result label appears above the controls, and the GUI
reports progress and time spent on assembly, eigenvalues, and refinement.

The curve uses a fixed column scaling to balance pressure and normal-derivative
unknowns; changing this scaling can change eigenvalue magnitudes and their
minima for a non-normal matrix, though it does not change exact singularities.
The interior model uses rigid walls and ideal pressure-release openings. It
does not simulate the air jet, the player's mouth, or radiation. Sparse samples
can miss narrow modes; a 150 Hz interval is an example from the paper, not a
guarantee for every geometry or frequency range. Reduce the interval and
compare results. Shift-invert computes
eigenvalues with an internal LU factorization, but no driven response is solved.
Dense matrices still require substantial memory and a calculation cannot be
interrupted mid-solve. `--quadrature-order 4` can be faster; validate it against
the default order 8 for each mesh.

The viewer's default `--backend auto` selects GPU Arnoldi when CUDA and CuPy
are available, otherwise SciPy on the CPU. Explicit choices are `scipy`,
`matlab` (refinement only), `cuda-arnoldi`, and `cuda-power`. The two CUDA
choices keep dense matrices, their LU factors and the iteration vectors on
the GPU. Arnoldi solves its small projected non-Hermitian eigenproblem on the
CPU. The power option tries inverse power iteration first, then falls back to
Arnoldi when it does not converge within 24 iterations. The GUI reports which
backend is selected and displays fallback messages during a sweep. Both GPU
methods check the original eigenproblem residual; failure to converge is an
error, not a frequency estimate. CuPy must match the installed CUDA runtime;
`nwarp` already has it. `--device cpu` requires a CPU backend.

For the 1,794-panel gun example, a warmed-up headless 100–400 Hz sweep at the
default 150 Hz maximum interval, including derivative estimates and one
refinement, took about 2.0 s using GPU Arnoldi on an RTX 3090. This is an
example measurement, not a general speed guarantee. Power iteration converged
rapidly near the resonance but needed Arnoldi fallback at many coarse
frequencies where eigenvalues were clustered. Dense GPU matrices and LU
workspace still scale quadratically with triangle count.

## Run

The existing `warp` conda environment already contains NumPy and Warp:

```powershell
conda activate warp
python helmholtz-3d.py
python helmholtz-3d.py --frequency-hz 1000 --sound-speed 343 --density 1.204
python helmholtz-3d.py --refinements 0 1 2 --output output/monopole.npz
python helmholtz-3d.py --domain interior --bc dirichlet
python helmholtz-3d.py --bc neumann --device cpu
```

These commands use the virtual environment directly; activation is not required.
An NVIDIA GPU is optional. CPU mode is available.

The supplied `assets/sphere.obj` has 180 triangles and radius approximately 0.1 m
(20 cm diameter), with the default interpretation of one OBJ unit as one meter.
The default frequency of 500 Hz and sound speed of 343 m/s give a wavelength of
0.686 m, wavenumber of 9.15916 rad/m, and `ka=0.915916`. Sphere projection
during refinement produces 720 and 2,880 triangles. The CLI is a sphere
benchmark; the Python solver accepts other closed triangular surfaces.

## SI acoustic parameters

All CLI geometry and field coordinates are converted to meters before assembly.
OBJ files do not declare units: `--mesh-scale` specifies **meters per OBJ unit**.
Use `--mesh-scale 0.001` for geometry authored in mm, or `0.01` for cm. The
provided sphere is interpreted as meters by default; scaling it by `0.001`
would make its radius 0.1 mm. Scaling changes its physical size, so at fixed
frequency it also changes `ka`.

The medium is homogeneous, lossless, and stationary. Defaults approximate dry
air at 20 degrees Celsius and atmospheric pressure: sound speed `343 m/s` and
density `1.204 kg/m^3`. Sound speed varies with medium and temperature; see
[NASA's speed-of-sound discussion](https://www.grc.nasa.gov/www/k-12/BGP/sound.html).
Supply `--sound-speed` and `--density` to represent another medium or condition.
There is no automatic temperature or humidity model.

The conversion is `omega = 2*pi*frequency_hz`, `k = omega/sound_speed`, and
`wavelength = sound_speed/frequency_hz`. `--frequency-hz` (alias `--frequency`)
and `--k` are mutually exclusive. `--k` is now explicitly in rad/m; for example,
`--k 10` reproduces the original `ka=1` benchmark at approximately 545.90 Hz in
the default air. Density does not enter the homogeneous pressure Helmholtz
equation; it enters the pressure-to-velocity conversion.

The solved field `u` represents complex acoustic **pressure in Pa** and `q`
represents its outward normal derivative **in Pa/m**, not velocity. With the
`exp(-i*omega*t)` convention, linearized momentum gives

\[
v_n=\frac{q}{i\omega\rho_0},\qquad q=i\omega\rho_0v_n.
\]

`AcousticParameters.normal_velocity(q)` performs this conversion. Normals for
the velocity also point out of the bounded body. At zero frequency the static
pressure problem remains available for the exterior, but harmonic velocity
conversion is undefined and velocity arrays are omitted from exports.

`--pressure-pa 1` sets a **peak phasor amplitude**, not RMS. The exterior exact
benchmark is normalized as

\[
p(r)=P_0\frac{a}{r}e^{ik(r-a)},
\]

so the ideal sphere has uniform pressure `P0=1 Pa` at its radius `a`. The
interior plane wave has peak amplitude `P0`. Actual flat-panel centroids and
normals are still used for boundary sampling. These are prescribed analytical
fields; their amplitude is not inferred from a physical loudspeaker model.

Reports contain frequency, sound speed, density, wavelength, radius, mesh scale,
pressure amplitude, and unit labels. The `.npz` boundary and field pressures
are in Pa, gradients in Pa/m, and coordinates in m; it additionally includes
`normal_velocity_m_s` and `exact_normal_velocity_m_s` at positive frequency.

## Conventions and equations

Time dependence is \(e^{-i\omega t}\). The Green function is

\[
G(x,y)=\frac{e^{ikr}}{4\pi r},\qquad r=|y-x|,
\]

and \(q=\partial_nu\). Normals always point out of the bounded body, including
for exterior problems. With differentiation at the source point \(y\),

\[
\partial_{n_y}G=\frac{e^{ikr}(ikr-1)}{4\pi r^3}(y-x)\cdot n_y.
\]

The matrices are \(S_{ij}=\int_{T_j}G(x_i,y)\,dS_y\) and
\(D_{ij}=\operatorname{PV}\int_{T_j}\partial_{n_y}G(x_i,y)\,dS_y\).
Boundary traces satisfy

\[
(D+\tfrac12 I)u=Sq\quad\text{(interior)},\qquad
(D-\tfrac12 I)u=Sq\quad\text{(exterior)}.
\]

Thus Dirichlet data give a solve for `q`; Neumann data give a solve for `u`.
Off-surface representations are \(u=Sq-Du\) inside and \(u=Du-Sq\) outside,
where the matrices are evaluated at the requested target points.

## Quadrature and singular integration

The reference is the supplied [BEMLIB book](BoundaryElementMethod%20with%20software%20library%20Bemlib.pdf),
PDF page 135 / printed page 120, equations (5.2.10)-(5.2.11).
Those equations describe **singularity removal followed by quadrature**, rather
than a closed-form integral over the entire triangle.

For distinct panels, a tensor Gauss-Legendre rule is mapped onto the source
triangle, with its Jacobian included. `--quadrature-order 8` uses 64 points per
triangle. There is no endpoint or centroid sampling of singular integrands.

For self panels, split the triangle into three triangles with the collocation
point as a common vertex. On each subtriangle set

\[
y-x=\rho(a\cos\chi+b\sin\chi),\quad
0\le\chi\le\pi/2,\quad
0\le\rho\le R(\chi)=\frac1{\cos\chi+\sin\chi},
\]

where \(a,b\) are the two edge vertices relative to the collocation point.
This is the polar transformation in the cited equations. With
\(J=|a\times b|\), \(L=|a\cos\chi+b\sin\chi|\),
\(z=kLR\), the radial integral can be performed analytically:

\[
\int_{\rm subtriangle}G\,dS
=\frac{J}{4\pi}\int_0^{\pi/2}\frac{R}{L}
\left[\frac{\sin z}{z}+i\frac{1-\cos z}{z}\right]d\chi.
\]

The implementation further separates the singular static term:

\[
G=\frac1{4\pi r}+\frac{e^{ikr}-1}{4\pi r}.
\]

The first term is integrated **in closed form**. If an opposite edge has
length \(\ell\), distance \(h\) from the collocation point, and projected
coordinates \(t_0,t_1=t_0+\ell\), its contribution to
\(\int_T1/r\,dS\) is

\[
h\left[\operatorname{asinh}(t_1/h)-\operatorname{asinh}(t_0/h)\right].
\]

Only the smooth Helmholtz correction is integrated over the remaining angular
coordinate, using `--singular-order 24` Gauss-Legendre points per subtriangle.
Its radial integral is analytical, and small-argument series avoid cancellation.
At `k=0` the correction vanishes and the entire self integral is analytical.
At nonzero `k`, the full Helmholtz self integral still requires angular
quadrature; the method does not claim a fully closed-form Helmholtz integral.

The principal-value double-layer self term is exactly zero on a flat triangle.
The half-identity jump is included separately in the boundary equation.

## Analytical boundary conditions

An outgoing monopole is the simplest exterior test:

\[
u(x)=\frac{e^{ikr}}r,\qquad
q(x)=u(x)\left(ik-\frac1r\right)\hat r\cdot n(x),
\quad r=|x-x_s|.
\]

Put the source \(x_s\) inside the excluded body. This field is homogeneous and
outgoing everywhere in the exterior domain. Prescribe its `u` or `q` at the
panel centroids and compare the computed complementary trace and exterior field.
On the ideal sphere centered at the source, \(u(a)=e^{ika}/a\) and
\(q(a)=(ik-1/a)u(a)\) are both constant.

The benchmark evaluates the exact formula at the **actual flat-panel
centroids**, using the **panel normals**. Those centroids are slightly inside
the ideal sphere, so simply inserting `r=a` would introduce an additional
geometry mismatch. The exact field remains a valid solution on the polyhedron.

For the interior, a plane wave is equally simple:

\[
u(x)=e^{ikd\cdot x},\qquad q(x)=ik(d\cdot n)u(x),\qquad |d|=1.
\]

This is the default `--domain interior` benchmark. A plane wave alone does not
satisfy the outgoing condition and should not be used as the exterior solution.

Measured in the provided environment (Warp 1.12.0, RTX 3080), with default
quadrature, `k=10`, exterior monopole Dirichlet data:

| Triangles | Area-weighted flux relative L2 error | Field relative L2 error |
| ---: | ---: | ---: |
| 180 | 1.21949% | 0.56053% |
| 720 | 0.30729% | 0.13030% |
| 2,880 | 0.07727% | 0.03128% |

Field errors use six target directions at radius `2a`. Linear-system relative
residuals are below `5e-16`; they measure the algebraic solve, not discretization
accuracy. The prescribed boundary trace has zero error by construction and is
not an independent validation.

## Python API

```python
import numpy as np
from helmholtz_bem import TriangleMesh, HelmholtzBEM, outgoing_point_source
from acoustics import AcousticParameters

air = AcousticParameters(frequency_hz=500, sound_speed_m_s=343, density_kg_m3=1.204)
mesh = TriangleMesh.from_obj("assets/sphere.obj", scale_to_meters=1.0)
k = air.wavenumber_rad_m
bem = HelmholtzBEM(mesh, k=k, domain="exterior", device="cuda:0")
u_exact, q_exact = outgoing_point_source(mesh.centroids, k, normals=mesh.normals)
# Source strength [Pa*m] giving 1 Pa at radius 0.1 m.
strength = 0.1*np.exp(-1j*k*0.1)
u_exact, q_exact = strength*u_exact, strength*q_exact
solution = bem.solve_dirichlet(u_exact)
field = solution.evaluate(np.array([[0.2, 0, 0], [0, 0.3, 0]]))
normal_velocity = air.normal_velocity(solution.q)  # m/s
print(solution.q, solution.relative_residual, field)
# Alternatively: solution = bem.solve_neumann(q_exact)
```

Boundary arrays contain one complex number per triangle; scalar data broadcast
to all triangles. `assemble()` returns `S, D`; `bem.H` includes the jump term.
The optional CLI `.npz` contains mesh data, computed and exact boundary traces,
field target coordinates, computed and exact fields, and the final JSON report.

### Mixed boundary conditions

`solve_mixed` prescribes pressure on selected triangles and outward pressure
derivative on the remainder. Supply a boolean mask with one entry per triangle;
`True` selects a Dirichlet panel. Both values may be scalars or arrays in mesh
face order. For example, with an interior air-volume mesh and a mask identifying
the panels that cover openings:

```python
bem = HelmholtzBEM(mesh, k=10, domain="interior")
opening_mask = ...  # Boolean array in mesh face order, True at each opening
solution = bem.solve_mixed(opening_mask, u=0, q=0)
```

This specifies zero acoustic pressure at the openings and zero normal pressure
derivative at the remaining rigid walls. STL files do not contain these labels;
the caller must identify the opening panels. With homogeneous data at a generic
frequency, the solution is zero; this is not a resonance finder.

For custom frequency scans, `A, b = bem.mixed_system(opening_mask, u=0, q=0)`
returns the dense system `A @ x = b`. In panel order, `x` holds the unknown
normal derivative on Dirichlet panels and the unknown pressure on Neumann panels.
Reassemble at each wavenumber. The same singular-frequency and quadrature
limitations described below apply, and matrix near-singularity alone does not
validate a physical resonance.

### Local resonance prediction

`bem.assemble_k_derivatives()` analytically differentiates the numerical
single- and double-layer quadrature, including the self-panel angular rule.
`bem.mixed_matrix_k_derivative(mask)` returns `dA/dk` in the same column order
as `mixed_system()`. The half-identity jump has zero derivative.

The optional local prediction solves `A(k0) v = -delta_k A'(k0) v` and returns
complex corrections and vectors:

```python
from resonance import linearized_candidates

A, _ = bem.mixed_system(opening_mask)
B = bem.mixed_matrix_k_derivative(opening_mask)
delta_k, modes = linearized_candidates(A, B, count=3, backend="scipy")
```

The shift-invert operator is `-A(k0)^(-1) B`; its largest-magnitude
eigenvalues are reciprocals of the corrections closest to zero. SciPy's ARPACK
implementation is the default. `backend="matlab"` uses MATLAB Engine and
`bem_linearized_eigs.m`; it requires a working MATLAB installation and engine
in the Python environment. Matrices are exchanged through temporary MAT files,
so the MATLAB option also needs sufficient disk and memory for dense matrices.

For the specific small whistle mesh in this workspace, a reproducible example
selects the two opening patches geometrically (STL has no boundary labels):

```powershell
conda run -n nwarp python -m pip install trimesh
conda run -n nwarp python whistle_resonance.py --backend matlab --device cuda:0
```

The example assumes millimeters, 343 m/s, the original `interior_lowpoly.stl`
coordinates, and a closed large end. It starts at 2200 Hz, rescales Dirichlet
columns by a fixed length to balance units, and follows the smallest correction
while updating only its real part. With 2,446 panels and order-12 quadrature,
the first prediction was 2376.47 + 6.03i Hz and the next was 2370.10 + 0.53i Hz;
MATLAB and SciPy agreed. The previous driven scan peaked at about 2375 Hz on a
25 Hz grid. This agreement validates the local prediction against that scan,
not against the measured pitch or a convergence study.

The same opening-selection rules also apply to the 100 mm closed-piston mesh:

```powershell
conda run -n nwarp python whistle_resonance.py --mesh assets/interior_100mm_lowpoly.stl --frequency-hz 550 --quadrature-order 8 --backend matlab --device cuda:0
```

On its 8,388 panels, the first prediction was 588.14 + 0.83i Hz with both
backends; a second SciPy real-k iteration gave 586.97 + 0.19i Hz. The earlier
response scan peaked around 590 Hz on a 10 Hz grid. These results assume the
piston end is sealed; they do not model the open-ended pipe or exterior radiation.

These are local approximations, not a global resonance search. The current
solver accepts real wavenumbers only, so the example cannot verify a complex
root or infer physical damping from its imaginary part. Reassemble the original
matrix at predicted real frequencies and inspect residuals, mode shapes,
quadrature and mesh convergence, and possible spurious modes. Small singular
values or eigenvalues alone do not establish a physical resonance.

### M1911 boundary-condition experiments

The reproducible [m1911_resonance_experiment.py](m1911_resonance_experiment.py)
uses the workspace's `assets/interior_gun_remeshed_mouthpiece_on.stl`, the
mouthpiece and grip reference meshes, and `assets/m1911_side_finger_positions.json`.
Install its optional geometry dependencies with:

```powershell
python -m pip install -r requirements-analysis.txt
```

The script assumes STL dimensions are millimeters and sound speed is 343 m/s.
It geometrically selects the mouth inlet, side window, and magazine bottom; the
inlet and window are always pressure-release boundaries. By default it reduces
the mesh using a 0.1 mm manifold simplification tolerance. The following
commands reproduce the two bottom-closed configurations:

```powershell
python m1911_resonance_experiment.py --bottom closed --frequency-hz 190 --quadrature-order 12 --device cuda:0
python m1911_resonance_experiment.py --bottom closed --finger-ports --open-fingers middle ring pinky --frequency-hz 705 --quadrature-order 16 --device cuda:0 --export-mesh output/m1911_three_finger_ports.stl --export-masks output/m1911_three_open_masks.npz
```

`--finger-ports` adds three 6 mm diameter cylindrical air channels, extending
from the cavity to the previously sampled exterior centers. They remain capped
in the mesh; `--open-fingers` selects caps to assign Dirichlet data. With no
names, all three caps are rigid. These are tentative physical holes, not just
boundary-condition switches on the original mesh. Hole locations, diameters,
and channel lengths are assumptions, not optimized results. `--bottom open`
changes the magazine bottom to Dirichlet. Add `--scan-hz 100 200 300` to run a
driven frequency scan instead of the local eigenvalue iteration. Simplification
`0` uses the full mesh and can require substantial memory. The mesh and masks
exported together share the same face order; remeshing invalidates those masks.

For the clockwise-rotated mouthpiece mesh, pass
`--mesh assets/m1911_mouthpiece_clockwise90_remeshed.stl --mouth-rotation-deg 90`
so the geometric boundary selection follows the rotation. Positive rotation is
clockwise when looking from the muzzle toward the grip.

With Houdini and its `hython` interpreter, a sharp-edge-preserving remesh can
be reproduced with:

```powershell
& 'D:\Program Files\Side Effects Software\Houdini 21.0.440\bin\hython.exe' houdini_remesh.py input.stl output.stl --target-size 1.8
```

The target is in STL units. Validate topology, feature dimensions, and mesh
quality after remeshing; preserving sharp edges can leave very thin triangles.

Tests in `tests/test_m1911_resonance_experiment.py` check boundary classification
and that a capped channel forms a single connected body with an identifiable
cap. They use the optional geometry dependencies and skip if they are absent.
The physical frequency still needs mesh and quadrature checks, and the model
uses ideal pressure-release openings rather than exterior radiation.

### Parametric mouthpiece and gun interior

`mouthpiece_parallel.scad` creates the physical mouthpiece and imports the
reference windway from `assets/mouthpiece_windway_air_reference.stl`.
`gun_interior_parametric.scad` creates the **air volume**, not the outer gun
shell. Both include `chamber_octagon.scad`; edit that file to change the shared
outlet/barrel cross-section. The default inlet is centered with its bottom at
Z=0. The magazine air volume is inset by 2.5 mm from each side and end, and
the barrel axis is offset 1 mm toward the grip to retain a connected junction.
Set `component` to `magazine` or `barrel` to export separate air volumes.

`assets/mouthpiece_centered_octagon_aligned.stl` places the mouthpiece at the
gun barrel as a reference, with its inlet at the original muzzle plane. The
separate solid and air-volume meshes intentionally overlap at this placement;
they are not yet a combined printable model or a combined air mesh. After any
parameter edit, re-export the meshes, inspect the air passages and physical
fit, and regenerate boundary labels before acoustic simulation.

## Validation and limits

```powershell
.\.venv\Scripts\python.exe UI\app.py
```

The numerical tests cover independent SciPy adaptive 2D reference integrals for
self panels (`k=0`, `1e-8`, `10`, `200`), the double-layer derivative sign,
triangle-rule moments, the closed-surface Laplace identity, all four
interior/exterior Dirichlet/Neumann combinations, monopole mesh convergence,
CPU/CUDA agreement, mesh validation, derivative checks, and a sphere resonance
benchmark. SciPy is also used by the local resonance solver.
Additional SI checks cover frequency conversion, the pressure-gradient/velocity
phase convention, mesh scaling, and CLI exports.

- Dense assembly/storage scales as `O(N^2)` and the host solve as `O(N^3)`.
  This implementation is intended for small meshes.
- Classical direct BEM has resonance and exterior fictitious-frequency issues.
  There is no Burton-Miller or combined-field stabilization. Use frequencies
  away from these exceptional values; a small residual cannot establish accuracy.
- Regular fixed quadrature can lose accuracy for close but distinct panels or
  targets very near the surface. Increase quadrature order and verify convergence;
  there is no adaptive near-singular integration.
- `evaluate()` expects strictly off-surface points in the selected physical
  domain. It does not classify points or compute boundary limits. Use `u` and
  `q` for boundary traces.
- Surfaces must be closed, nondegenerate, consistently wound, and bound a
  single connected body without self-intersections. Open surfaces and inconsistent
  edge winding are rejected. A globally inward mesh is flipped automatically;
  self-intersections are not detected.
- Wavenumbers are real and nonnegative. Robin conditions, scattering
  incident-field bookkeeping, higher-order elements, and lossy complex
  wavenumbers are outside this minimal implementation.
- Interior Laplace Neumann data require compatibility and a gauge; that case
  is explicitly rejected.

## Hand model

Regenerate the MuJoCo hand models from `hand/hand_left.toml` and `hand/hand_right.toml`, then
inspect one. The `_free` variant gives the wrist a free joint; the `_arm` variant hangs the hand on
the arm from a fixed shoulder.

```powershell
.\.venv\Scripts\python.exe hand\hand_model.py
.\.venv\Scripts\python.exe -m mujoco.viewer --mjcf hand\hand_left.xml
```

To pose both arms and hands in front of the head, install `requirements-viewer.txt` and run
`hand\pose_hands.py`. Click a part to get a move/rotate gizmo at its origin (Ctrl+right-drag pulls,
Ctrl+left-drag rotates freely; **Mirror** makes the other side copy the joint angles); **Save** or
Enter writes the arm and finger angles into each TOML's `[rest_pose]` and regenerates the XMLs.

To place finger holes interactively, run `hand\solver.py`: edit the rest pose, import a setup such as
`hand\teapot.toml`, assign each hole a note and a finger, then **Find placement** (or click holes onto the
instrument and **Find pose**). Results are saved in `outputs\solver\` and can be loaded back.

To place finger holes without the UI, run `hand\placement.py hand\teapot.toml` (a few minutes). It writes
`outputs\teapot_placement_v<N>.json` and `.xml` (N counts up from 10 on each run) and opens the result.

## Optional: model generation and tests

With the local `models/` folder in place:

```powershell
.\.venv\Scripts\python.exe -m pip install -r models\requirements-models.txt -r requirements-test.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
