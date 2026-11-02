# 3D Helmholtz BEM with NVIDIA Warp

A small, dense boundary-element solver for

\[
\nabla^2u+k^2u=0.
\]

It uses flat triangular elements, constant boundary values per element, and
collocation at triangle centroids. NVIDIA Warp assembles the single- and
double-layer operators in double precision on CUDA or CPU. NumPy performs the
complex dense linear solve on the CPU. Both interior and outgoing exterior
Dirichlet and Neumann problems are supported.

## Run

The existing `warp` conda environment already contains NumPy and Warp:

```powershell
conda activate warp
python helmholtz-3d.py
python helmholtz-3d.py --refinements 0 1 2 --output output/monopole.npz
python helmholtz-3d.py --domain interior --bc dirichlet
python helmholtz-3d.py --bc neumann --device cpu
```

Alternatively, prefix commands with `conda run -n warp`. The default device is
Warp's preferred device; use `--device cpu` or `--device cuda:0` to select one.
To install in another environment: `python -m pip install -r requirements.txt`.

The supplied `assets/sphere.obj` has 180 triangles and radius approximately 0.1
in mesh units. The default `--k 10` therefore gives `ka=1`. Sphere projection
during refinement produces 720 and 2,880 triangles. The CLI is a sphere
benchmark; the Python solver accepts other closed triangular surfaces.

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

mesh = TriangleMesh.from_obj("assets/sphere.obj")
bem = HelmholtzBEM(mesh, k=10, domain="exterior", device="cuda:0")
u_exact, q_exact = outgoing_point_source(mesh.centroids, 10, normals=mesh.normals)
solution = bem.solve_dirichlet(u_exact)
field = solution.evaluate(np.array([[0.2, 0, 0], [0, 0.3, 0]]))
print(solution.q, solution.relative_residual, field)
# Alternatively: solution = bem.solve_neumann(q_exact)
```

Boundary arrays contain one complex number per triangle; scalar data broadcast
to all triangles. `assemble()` returns `S, D`; `bem.H` includes the jump term.
The optional CLI `.npz` contains mesh data, computed and exact boundary traces,
field target coordinates, computed and exact fields, and the final JSON report.

## Validation and limits

```powershell
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
```

The eight tests cover independent SciPy adaptive 2D reference integrals for
self panels (`k=0`, `1e-8`, `10`, `200`), the double-layer derivative sign,
triangle-rule moments, the closed-surface Laplace identity, all four
interior/exterior Dirichlet/Neumann combinations, monopole mesh convergence,
CPU/CUDA agreement, and mesh validation. SciPy is only a test dependency.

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
- Wavenumbers are real and nonnegative. Mixed/Robin conditions, scattering
  incident-field bookkeeping, higher-order elements, and lossy complex
  wavenumbers are outside this minimal implementation.
- Interior Laplace Neumann data require compatibility and a gauge; that case
  is explicitly rejected.
