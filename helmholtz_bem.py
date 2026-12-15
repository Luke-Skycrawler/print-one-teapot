"""Constant-triangle collocation BEM for (Laplacian + k**2) u = 0.

Time dependence is exp(-i omega t), G(x,y) = exp(ik|x-y|)/(4 pi |x-y|).
Normals point out of the bounded body, for both interior and exterior problems.
Warp assembles dense complex operators in float64; NumPy solves on the host.
For SI acoustics use coordinates in m, k in rad/m, u as pressure in Pa,
and q = dp/dn in Pa/m. See acoustics.AcousticParameters for conversions.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
import warp as wp


wp.set_module_options({"enable_backward": False})
# Construct non-binary constants on the host: Warp 1.12 casts kernel literals
# through float32 even when wrapped in wp.float64(...).
INV4PI = wp.constant(wp.float64(1/(4*np.pi)))


@wp.func
def _asinh_stable(z: wp.float64):
    a = wp.abs(z)
    value = wp.log(a + wp.sqrt(a*a + wp.float64(1.0)))
    if z < wp.float64(0.0):
        value = -value
    return value


@wp.func
def _laplace_triangle(x: wp.vec3d, a: wp.vec3d, b: wp.vec3d,
                      c: wp.vec3d, normal: wp.vec3d):

    # Exact static single and double layers, including nearly touching panels.
    va, vb, vc = a-x, b-x, c-x
    ra, rb, rc = wp.length(va), wp.length(vb), wp.length(vc)
    h = wp.dot(va, normal)
    omega = wp.float64(0.0)
    if wp.abs(h) > wp.float64(1.e-14)*wp.max(ra, wp.max(rb, rc)):
        determinant = wp.dot(va, wp.cross(vb, vc))
        denom = ra*rb*rc + wp.dot(va, vb)*rc + wp.dot(vb, vc)*ra + wp.dot(vc, va)*rb
        omega = wp.float64(2.0)*wp.atan2(determinant, denom)
    potential = -h*omega
    for edge in range(3):
        u, v = va, vb
        if edge == 1:
            u, v = vb, vc
        elif edge == 2:
            u, v = vc, va
        tangent = (v-u)/wp.length(v-u)
        height = wp.dot(u, wp.cross(tangent, normal))
        rho = wp.length(wp.cross(u, tangent))
        if rho > wp.float64(0.0):
            t0 = wp.dot(u, tangent)
            t1 = t0 + wp.length(v-u)
            potential += height*(_asinh_stable(t1/rho)-_asinh_stable(t0/rho))
    return wp.vec2d(potential*INV4PI, -omega*INV4PI)


@wp.func
def _self_single_layer(
    x: wp.vec3d, a: wp.vec3d, b: wp.vec3d, c: wp.vec3d,
    k: wp.float64, angles: wp.array(dtype=wp.float64),
    weights: wp.array(dtype=wp.float64),
):
    result = wp.vec2d(wp.float64(0.0))
    for edge in range(3):
        va = a - x
        vb = b - x
        if edge == 1:
            va = b - x
            vb = c - x
        elif edge == 2:
            va = c - x
            vb = a - x
        length = wp.length(vb - va)
        jac = wp.length(wp.cross(va, vb))
        height = jac / length
        t0 = wp.dot(va, (vb - va) / length)
        t1 = t0 + length
        # Exact integral of 1/r on this fan triangle (boundary divergence theorem).
        laplace = height * (_asinh_stable(t1/height)-_asinh_stable(t0/height))
        result += wp.vec2d(laplace * INV4PI, wp.float64(0.0))
        # Book eqs. (5.2.10)-(5.2.11): xi=rho*cos(chi), eta=rho*sin(chi).
        # Integrate rho analytically; only the smooth angular correction remains.
        for j in range(angles.shape[0]):
            chi = angles[j]
            cs = wp.cos(chi)
            sn = wp.sin(chi)
            radial_limit = wp.float64(1.0) / (cs + sn)
            metric = wp.length(cs * va + sn * vb)
            z = k * metric * radial_limit
            re = wp.float64(0.0)
            im = wp.float64(0.0)
            if wp.abs(z) < wp.float64(0.01):
                z2 = z*z
                re = z2 * (-wp.float64(1.0)/wp.float64(6.0)
                     + z2 * (wp.float64(1.0)/wp.float64(120.0)
                     - z2/wp.float64(5040.0)))
                im = z * (wp.float64(0.5) + z2 * (-wp.float64(1.0)/wp.float64(24.0)
                     + z2 * (wp.float64(1.0)/wp.float64(720.0) - z2/wp.float64(40320.0))))
            else:
                re = wp.sin(z)/z - wp.float64(1.0)
                im = (wp.float64(1.0) - wp.cos(z))/z
            factor = INV4PI * jac * weights[j] * radial_limit / metric
            result += factor * wp.vec2d(re, im)
    return result


@wp.kernel
def _integrate(
    targets: wp.array(dtype=wp.vec3d),
    self_indices: wp.array(dtype=wp.int32),
    vertices: wp.array(dtype=wp.vec3d),
    faces: wp.array2d(dtype=wp.int32),
    normals: wp.array(dtype=wp.vec3d),
    areas: wp.array(dtype=wp.float64),
    barycentric: wp.array(dtype=wp.vec3d),
    weights: wp.array(dtype=wp.float64),
    angles: wp.array(dtype=wp.float64),
    angle_weights: wp.array(dtype=wp.float64),
    k: wp.float64,
    single_layer: wp.array2d(dtype=wp.vec2d),
    double_layer: wp.array2d(dtype=wp.vec2d),
):
    i, j = wp.tid()
    a = vertices[faces[j, 0]]
    b = vertices[faces[j, 1]]
    c = vertices[faces[j, 2]]
    x = targets[i]
    s = wp.vec2d(wp.float64(0.0))
    d = wp.vec2d(wp.float64(0.0))
    if self_indices[i] == j:
        s = _self_single_layer(x, a, b, c, k, angles, angle_weights)
        # Principal-value double-layer self integral on a flat panel is zero.
    else:
        static = _laplace_triangle(x, a, b, c, normals[j])
        s = wp.vec2d(static[0], wp.float64(0.0))
        d = wp.vec2d(static[1], wp.float64(0.0))
        for q in range(weights.shape[0]):
            bc = barycentric[q]
            y = bc[0]*a + bc[1]*b + bc[2]*c
            delta = y - x
            r = wp.length(delta)
            kr = k*r
            cs = wp.cos(kr)
            sn = wp.sin(kr)
            factor = areas[j]*weights[q]*INV4PI/r
            half_sine = wp.sin(kr/wp.float64(2.0))
            cm1 = -wp.float64(2.0)*half_sine*half_sine
            s += factor*wp.vec2d(cm1, sn)
            dn = wp.dot(delta, normals[j])/(r*r)
            re = -cm1-kr*sn
            im = -sn+kr*cs
            if wp.abs(kr) < wp.float64(0.01):
                z2 = kr*kr
                re = z2*(-wp.float64(0.5)+z2*(wp.float64(1.0)/wp.float64(8.0)-z2/wp.float64(144.0)))
                im = kr*z2*(-wp.float64(1.0)/wp.float64(3.0)+z2*(wp.float64(1.0)/wp.float64(30.0)-z2/wp.float64(840.0)))
            d += factor*dn*wp.vec2d(re, im)
    single_layer[i, j] = s
    double_layer[i, j] = d


@wp.kernel
def _integrate_k_derivative(
    vertices: wp.array(dtype=wp.vec3d), faces: wp.array2d(dtype=wp.int32),
    targets: wp.array(dtype=wp.vec3d), normals: wp.array(dtype=wp.vec3d),
    areas: wp.array(dtype=wp.float64), barycentric: wp.array(dtype=wp.vec3d),
    weights: wp.array(dtype=wp.float64), angles: wp.array(dtype=wp.float64),
    angle_weights: wp.array(dtype=wp.float64), k: wp.float64,
    ds: wp.array2d(dtype=wp.vec2d), dd: wp.array2d(dtype=wp.vec2d),
):
    i, j = wp.tid()
    a = vertices[faces[j, 0]]
    b = vertices[faces[j, 1]]
    c = vertices[faces[j, 2]]
    x = targets[i]
    s = wp.vec2d(wp.float64(0.0))
    d = wp.vec2d(wp.float64(0.0))
    if i == j:
        # Differentiate the same polar angular rule used by _self_single_layer.
        for edge in range(3):
            va = a - x
            vb = b - x
            if edge == 1:
                va = b - x
                vb = c - x
            elif edge == 2:
                va = c - x
                vb = a - x
            jac = wp.length(wp.cross(va, vb))
            for q in range(angles.shape[0]):
                chi = angles[q]
                cs = wp.cos(chi)
                sn = wp.sin(chi)
                radial = wp.float64(1.0)/(cs+sn)
                metric = wp.length(cs*va+sn*vb)
                z = k*metric*radial
                re = wp.float64(0.0)
                im = wp.float64(0.0)
                if wp.abs(z) < wp.float64(0.01):
                    z2 = z*z
                    re = z*(-wp.float64(1.0)/wp.float64(3.0) + z2*(wp.float64(1.0)/wp.float64(30.0) - z2/wp.float64(840.0)))
                    im = wp.float64(0.5) + z2*(-wp.float64(1.0)/wp.float64(8.0) + z2*(wp.float64(1.0)/wp.float64(144.0) - z2/wp.float64(5760.0)))
                else:
                    re = (z*wp.cos(z)-wp.sin(z))/(z*z)
                    im = (z*wp.sin(z)+wp.cos(z)-wp.float64(1.0))/(z*z)
                s += INV4PI*jac*angle_weights[q]*radial*radial*wp.vec2d(re, im)
    else:
        for q in range(weights.shape[0]):
            bc = barycentric[q]
            y = bc[0]*a + bc[1]*b + bc[2]*c
            delta = y-x
            r = wp.length(delta)
            kr = k*r
            cs = wp.cos(kr)
            sn = wp.sin(kr)
            factor = areas[j]*weights[q]*INV4PI
            s += factor*wp.vec2d(-sn, cs)
            d += (-k*factor*wp.dot(delta, normals[j])/r)*wp.vec2d(cs, sn)
    ds[i, j] = s
    dd[i, j] = d


@dataclass
class TriangleMesh:
    """Closed, consistently wound triangular surface, oriented outward."""

    vertices: np.ndarray
    faces: np.ndarray

    def __post_init__(self):
        self.vertices = np.asarray(self.vertices, dtype=np.float64)
        raw_faces = np.asarray(self.faces)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3 or not np.isfinite(self.vertices).all():
            raise ValueError("vertices must be finite (N, 3) coordinates")
        if raw_faces.ndim != 2 or raw_faces.shape[1] != 3 or not np.issubdtype(raw_faces.dtype, np.integer):
            raise ValueError("faces must be integer (M, 3) triangle indices")
        if not len(raw_faces) or raw_faces.min() < 0 or raw_faces.max() >= len(self.vertices):
            raise ValueError("empty mesh or invalid vertex indices")
        self.faces = raw_faces.astype(np.int32, copy=True)
        edges = {}
        for face in self.faces:
            for a, b in zip(face, np.roll(face, -1)):
                key = (min(a, b), max(a, b))
                edges.setdefault(key, []).append(1 if a < b else -1)
        if any(len(signs) != 2 or sum(signs) != 0 for signs in edges.values()):
            raise ValueError("surface must be closed with consistent triangle winding")
        tri = self.vertices[self.faces]
        cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        twice_area = np.linalg.norm(cross, axis=1)
        scale = np.ptp(self.vertices, axis=0).max()
        if np.any(twice_area <= np.finfo(float).eps*scale**2):
            raise ValueError("degenerate triangle")
        # Shift the volume origin for numerical stability on translated meshes.
        volume6 = np.einsum("ij,ij->", tri[:, 0]-self.vertices.mean(0), cross)
        if abs(volume6) <= np.finfo(float).eps*scale**3:
            raise ValueError("surface has zero enclosed volume")
        if volume6 < 0:
            self.faces = self.faces[:, [0, 2, 1]].copy()
            cross = -cross
        self.centroids = tri.mean(axis=1)
        self.areas = twice_area/2
        self.normals = cross/twice_area[:, None]

    @classmethod
    def from_obj(cls, path, scale_to_meters=1.0):
        """Read triangular OBJ; multiply coordinates by meters per mesh unit.

        OBJ has no intrinsic units. Default: coordinates already represent m.
        For an OBJ authored in mm, pass scale_to_meters=0.001.
        """
        if not np.isfinite(scale_to_meters) or scale_to_meters <= 0:
            raise ValueError("scale_to_meters must be finite and positive")
        vertices, faces = [], []
        for line in Path(path).read_text().splitlines():
            fields = line.split("#", 1)[0].split()
            if not fields:
                continue
            if fields[0] == "v":
                vertices.append([float(v) for v in fields[1:4]])
            elif fields[0] == "f":
                if len(fields) != 4:
                    raise ValueError("OBJ must contain triangular faces")
                ids = [int(f.split("/")[0]) for f in fields[1:]]
                if 0 in ids:
                    raise ValueError("OBJ vertex indices cannot be zero")
                faces.append([i-1 if i > 0 else len(vertices)+i for i in ids])
        return cls(np.asarray(vertices)*scale_to_meters, np.asarray(faces))

    def refine(self, sphere_center=None, sphere_radius=None):
        """Split each face into four; optionally project new vertices onto a sphere."""
        if (sphere_center is None) != (sphere_radius is None):
            raise ValueError("provide both sphere_center and sphere_radius")
        if sphere_radius is not None and (not np.isfinite(sphere_radius) or sphere_radius <= 0):
            raise ValueError("sphere_radius must be positive")
        vertices = list(self.vertices.copy())
        midpoints, faces = {}, []
        def midpoint(a, b):
            key = (min(a, b), max(a, b))
            if key not in midpoints:
                v = (self.vertices[a]+self.vertices[b])/2
                if sphere_center is not None:
                    center = np.asarray(sphere_center, dtype=float)
                    v = center + sphere_radius*(v-center)/np.linalg.norm(v-center)
                midpoints[key] = len(vertices)
                vertices.append(v)
            return midpoints[key]
        for a, b, c in self.faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            faces.extend([(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)])
        return TriangleMesh(np.asarray(vertices), np.asarray(faces))


def triangle_gauss_rule(order):
    """Tensor Gauss-Legendre rule on a triangle, weights normalized to one."""
    if not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("quadrature order must be a positive integer")
    x, w = leggauss(order)
    u, v = np.meshgrid((x+1)/2, (x+1)/2, indexing="ij")
    wu, wv = np.meshgrid(w/2, w/2, indexing="ij")
    bary = np.stack(((1-u)*(1-v), u, (1-u)*v), axis=-1).reshape(-1, 3)
    weights = (2*(1-u)*wu*wv).ravel()
    return bary, weights


class HelmholtzBEM:
    """Dense direct BEM. Boundary unknowns live at triangle centroids.

    Interior: (D + I/2) u = S q; exterior: (D - I/2) u = S q.
    The exterior solution must satisfy the outgoing Sommerfeld condition.
    Classical direct equations can be singular at resonance frequencies.
    """

    def __init__(self, mesh, k, domain="exterior", device=None, quadrature_order=8,
                 singular_order=24):
        if domain not in ("interior", "exterior"):
            raise ValueError("domain must be 'interior' or 'exterior'")
        if not np.isscalar(k) or np.iscomplexobj(k) or not np.isreal(k) or not np.isfinite(k) or k < 0:
            raise ValueError("k must be a finite nonnegative real wavenumber")
        if not isinstance(singular_order, (int, np.integer)) or singular_order < 1:
            raise ValueError("singular_order must be a positive integer")
        self.mesh, self.k, self.domain = mesh, float(k), domain
        wp.init()
        self.device = wp.get_device(device)
        bary, weights = triangle_gauss_rule(quadrature_order)
        x, w = leggauss(singular_order)
        self._vertices = wp.array(mesh.vertices, dtype=wp.vec3d, device=self.device)
        self._faces = wp.array(mesh.faces, dtype=wp.int32, device=self.device)
        self._normals = wp.array(mesh.normals, dtype=wp.vec3d, device=self.device)
        self._areas = wp.array(mesh.areas, dtype=wp.float64, device=self.device)
        self._bary = wp.array(bary, dtype=wp.vec3d, device=self.device)
        self._weights = wp.array(weights, dtype=wp.float64, device=self.device)
        self._angles = wp.array((x+1)*np.pi/4, dtype=wp.float64, device=self.device)
        self._angle_weights = wp.array(w*np.pi/4, dtype=wp.float64, device=self.device)
        self.S = self.D = self.H = None

    def _operators(self, points, self_indices):
        shape = (len(points), len(self.mesh.faces))
        s = wp.empty(shape, dtype=wp.vec2d, device=self.device)
        d = wp.empty(shape, dtype=wp.vec2d, device=self.device)
        wp.launch(_integrate, dim=shape, inputs=[
            wp.array(points, dtype=wp.vec3d, device=self.device),
            wp.array(self_indices, dtype=wp.int32, device=self.device),
            self._vertices, self._faces, self._normals, self._areas,
            self._bary, self._weights, self._angles, self._angle_weights,
            wp.float64(self.k), s, d], device=self.device)
        sr, dr = s.numpy(), d.numpy()
        result = sr[..., 0]+1j*sr[..., 1], dr[..., 0]+1j*dr[..., 1]
        if not all(np.isfinite(a).all() for a in result):
            raise ValueError("Non-finite boundary integral; inspect mesh quality and target positions")
        return result

    def mixed_matrix_cuda(self, dirichlet_mask, derivative=False):
        """Assemble the mixed matrix on CUDA as a CuPy complex128 array.

        DLPack shares Warp's GPU buffers with CuPy; no dense matrix is copied
        to the host. Dirichlet-column scaling is left to the caller.
        """
        import cupy as cp

        mask = np.asarray(dirichlet_mask)
        n = len(self.mesh.faces)
        if mask.dtype != np.bool_ or mask.shape != (n,):
            raise ValueError("dirichlet_mask must be a boolean array with one entry per triangle")
        if not self.device.is_cuda:
            raise ValueError("CUDA mixed matrix assembly requires a CUDA Warp device")
        with cp.cuda.Device(self.device.ordinal):
            s = wp.empty((n, n), dtype=wp.vec2d, device=self.device)
            d = wp.empty((n, n), dtype=wp.vec2d, device=self.device)
            points = wp.array(self.mesh.centroids, dtype=wp.vec3d, device=self.device)
            if derivative:
                wp.launch(_integrate_k_derivative, dim=(n, n), inputs=[
                    self._vertices, self._faces, points, self._normals, self._areas,
                    self._bary, self._weights, self._angles, self._angle_weights,
                    wp.float64(self.k), s, d], device=self.device)
            else:
                wp.launch(_integrate, dim=(n, n), inputs=[points,
                    wp.array(np.arange(n, dtype=np.int32), dtype=wp.int32, device=self.device),
                    self._vertices, self._faces, self._normals, self._areas,
                    self._bary, self._weights, self._angles, self._angle_weights,
                    wp.float64(self.k), s, d], device=self.device)
            # Warp and CuPy may use different streams; synchronize before the
            # shared buffers are consumed by CuPy.
            wp.synchronize_device(self.device)
            single = cp.from_dlpack(wp.to_dlpack(s)).view(cp.complex128).reshape(n, n)
            double = cp.from_dlpack(wp.to_dlpack(d)).view(cp.complex128).reshape(n, n)
            matrix = -double
            if not derivative:
                jump = .5 if self.domain == "interior" else -.5
                matrix[cp.arange(n), cp.arange(n)] -= jump
            gpu_mask = cp.asarray(mask)
            matrix[:, gpu_mask] = single[:, gpu_mask]
            return matrix

    def assemble(self):
        self.S, self.D = self._operators(self.mesh.centroids,
                                       np.arange(len(self.mesh.faces), dtype=np.int32))
        jump = 0.5 if self.domain == "interior" else -0.5
        self.H = self.D + jump*np.eye(len(self.mesh.faces))
        return self.S, self.D

    def assemble_k_derivatives(self):
        """Return dS/dk and dD/dk at this solver's real wavenumber.

        Differentiate the same numerical quadrature as assemble(), including
        the polar self-panel rule. The jump term has zero derivative.
        """
        n = len(self.mesh.faces)
        ds = wp.empty((n, n), dtype=wp.vec2d, device=self.device)
        dd = wp.empty((n, n), dtype=wp.vec2d, device=self.device)
        wp.launch(_integrate_k_derivative, dim=(n, n), inputs=[
            self._vertices, self._faces,
            wp.array(self.mesh.centroids, dtype=wp.vec3d, device=self.device),
            self._normals, self._areas, self._bary, self._weights,
            self._angles, self._angle_weights, wp.float64(self.k), ds, dd],
            device=self.device)
        sr, dr = ds.numpy(), dd.numpy()
        return sr[..., 0]+1j*sr[..., 1], dr[..., 0]+1j*dr[..., 1]

    def mixed_matrix_k_derivative(self, dirichlet_mask):
        """Return dA/dk for the matrix returned by mixed_system()."""
        mask = np.asarray(dirichlet_mask)
        if mask.dtype != np.bool_ or mask.shape != (len(self.mesh.faces),):
            raise ValueError("dirichlet_mask must be a boolean array with one entry per triangle")
        ds, dd = self.assemble_k_derivatives()
        return np.where(mask[None, :], ds, -dd)

    def _boundary_values(self, values):
        result = np.broadcast_to(np.asarray(values, dtype=np.complex128),
                                 (len(self.mesh.faces),)).copy()
        if not np.isfinite(result).all():
            raise ValueError("boundary values must be finite")
        return result

    def solve_dirichlet(self, u):
        """Prescribe u and solve for q = outward-normal derivative of u."""
        if self.S is None:
            self.assemble()
        u = self._boundary_values(u)
        q = np.linalg.solve(self.S, self.H @ u)
        return BoundarySolution(self, u, q)

    def solve_neumann(self, q):
        """Prescribe q and solve for u. Interior k=0 needs a gauge and is rejected."""
        if self.k == 0 and self.domain == "interior":
            raise ValueError("interior Laplace Neumann problem needs compatibility and a gauge")
        if self.S is None:
            self.assemble()
        q = self._boundary_values(q)
        u = np.linalg.solve(self.H, self.S @ q)
        return BoundarySolution(self, u, q)

    def mixed_system(self, dirichlet_mask, u=0, q=0):
        """Return A, b for mixed boundary conditions, with A @ x = b.

        The boolean mask selects panels with prescribed pressure u; the other
        panels have prescribed outward pressure derivative q. Inputs are scalars
        or full per-panel arrays. In x, each Dirichlet panel holds unknown q and
        each Neumann panel holds unknown u, in the original panel order.
        """
        mask = np.asarray(dirichlet_mask)
        if mask.dtype != np.bool_ or mask.shape != (len(self.mesh.faces),):
            raise ValueError("dirichlet_mask must be a boolean array with one entry per triangle")
        u = self._boundary_values(u)
        q = self._boundary_values(q)
        if self.S is None:
            self.assemble()
        # H u = S q. Unknowns remain in panel order so the returned matrix
        # can also be inspected for homogeneous mixed-boundary resonances.
        matrix = np.where(mask[None, :], self.S, -self.H)
        rhs = self.H[:, mask] @ u[mask] - self.S[:, ~mask] @ q[~mask]
        return matrix, rhs

    def solve_mixed(self, dirichlet_mask, u=0, q=0):
        """Solve prescribed u on masked panels and prescribed q on the rest."""
        mask = np.asarray(dirichlet_mask)
        matrix, rhs = self.mixed_system(mask, u=u, q=q)
        if self.k == 0 and self.domain == "interior" and not mask.any():
            raise ValueError("interior Laplace Neumann problem needs compatibility and a gauge")
        unknown = np.linalg.solve(matrix, rhs)
        pressure = self._boundary_values(u)
        derivative = self._boundary_values(q)
        derivative[mask] = unknown[mask]
        pressure[~mask] = unknown[~mask]
        return BoundarySolution(self, pressure, derivative)


@dataclass
class BoundarySolution:
    solver: HelmholtzBEM
    u: np.ndarray
    q: np.ndarray

    @property
    def relative_residual(self):
        lhs = self.solver.H @ self.u
        rhs = self.solver.S @ self.q
        return float(np.linalg.norm(lhs-rhs) / max(np.linalg.norm(lhs), np.linalg.norm(rhs), 1e-30))

    def evaluate(self, points, batch_size=1024):
        """Evaluate strictly off-surface points in the selected physical domain.

        Ordinary Gaussian quadrature loses accuracy very close to the surface;
        increase quadrature_order or move targets away from the boundary.
        Boundary traces are available directly as u and q.
        """
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("points must be finite (M, 3) coordinates")
        if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        result = np.empty(len(points), dtype=complex)
        sign = 1 if self.solver.domain == "interior" else -1
        for start in range(0, len(points), batch_size):
            batch = points[start:start+batch_size]
            s, d = self.solver._operators(batch, np.full(len(batch), -1, dtype=np.int32))
            result[start:start+batch_size] = sign*(s @ self.q - d @ self.u)
        return result


def outgoing_point_source(points, k, source=(0, 0, 0), normals=None):
    """Exact outgoing u=exp(ik r)/r; source must lie outside the solution domain."""
    delta = np.asarray(points, dtype=float)-np.asarray(source, dtype=float)
    r = np.linalg.norm(delta, axis=1)
    if np.any(r == 0):
        raise ValueError("cannot evaluate at the point source")
    u = np.exp(1j*k*r)/r
    if normals is None:
        return u
    q = u*(1j*k-1/r)*np.einsum("ij,ij->i", delta/r[:, None], normals)
    return u, q


def plane_wave(points, k, direction=(1, 0, 0), normals=None):
    """Exact interior solution u=exp(ik d.x), with unit propagation direction d."""
    direction = np.asarray(direction, dtype=float)
    if direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction) == 0:
        raise ValueError("direction must be a finite nonzero 3-vector")
    direction = direction/np.linalg.norm(direction)
    u = np.exp(1j*k*(np.asarray(points) @ direction))
    if normals is None:
        return u
    return u, 1j*k*(np.asarray(normals) @ direction)*u
