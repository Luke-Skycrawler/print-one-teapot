"""Local, conforming surface remeshing for circular pressure-release patches.

The result remains a closed air-volume boundary. A hole is a labeled surface
patch, not a physical bore through the printed instrument's solid wall.
"""
from dataclasses import dataclass, field
import hashlib

import numpy as np

from helmholtz_bem import TriangleMesh


@dataclass
class Hole:
    # Position is in original mesh coordinates, before the GUI scale factor.
    center: np.ndarray
    normal: np.ndarray
    radius_mm: float = 3.0
    reserve_mm: float | None = None
    _reservation: object = field(default=None, repr=False, compare=False)
    name: str = ""


def _reserved_neighborhood(hole, vertices, faces, center, normal, reserve_mm):
    """Reuse the original cut and its outside faces while this source is unchanged."""
    digest = hashlib.blake2b(digest_size=16)
    for array in (vertices, faces, center, normal, np.asarray([reserve_mm])):
        digest.update(np.ascontiguousarray(array).view(np.uint8))
    key = digest.digest()
    if hole._reservation is not None and hole._reservation[0] == key:
        return hole._reservation[1]
    ancestry = np.arange(len(faces), dtype=np.int32)
    reservation = _remesh_hole(vertices, faces, ancestry, center, normal, reserve_mm*.001)
    hole._reservation = (key, reservation)
    return reservation


def _local_component(vertices, faces, center, normal, radius):
    tri = vertices[faces]
    centers = tri.mean(axis=1)
    extent = np.linalg.norm(tri-centers[:, None, :], axis=2).max(axis=1)
    cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    normals = cross/np.linalg.norm(cross, axis=1)[:, None]
    distance = np.linalg.norm(centers-center, axis=1)
    candidates = (distance <= radius+extent) & (normals @ normal > .25)
    if not candidates.any():
        raise ValueError("No local surface near the hole center")
    seed = int(np.argmin(np.where(candidates, distance, np.inf)))
    edge_faces = {}
    for i in np.flatnonzero(candidates):
        face = faces[i]
        for j in range(3):
            a, b = int(face[j]), int(face[(j+1)%3])
            edge_faces.setdefault((min(a, b), max(a, b)), []).append(int(i))
    connected = np.zeros(len(faces), dtype=bool)
    connected[seed] = True
    pending = [seed]
    while pending:
        face = faces[pending.pop()]
        for j in range(3):
            a, b = int(face[j]), int(face[(j+1)%3])
            for neighbor in edge_faces.get((min(a, b), max(a, b)), ()):
                if not connected[neighbor]:
                    connected[neighbor] = True
                    pending.append(neighbor)
    return connected


def _split_edges(vertices, faces, parents, edges):
    vertices = list(vertices)
    midpoint = {}
    for edge in edges:
        midpoint[edge] = len(vertices)
        vertices.append((vertices[edge[0]]+vertices[edge[1]])*.5)
    out, ancestry = [], []
    for face, parent in zip(faces, parents):
        triangles = [list(map(int, face))]
        for i in range(3):
            a, b = int(face[i]), int(face[(i+1)%3])
            mid = midpoint.get((min(a, b), max(a, b)))
            if mid is None:
                continue
            for index, triangle in enumerate(triangles):
                for j in range(3):
                    if {triangle[j], triangle[(j+1)%3]} == {a, b}:
                        u, v, w = triangle[j], triangle[(j+1)%3], triangle[(j+2)%3]
                        triangles[index:index+1] = [[u, mid, w], [mid, v, w]]
                        break
                else:
                    continue
                break
        out.extend(triangles)
        ancestry.extend([parent]*len(triangles))
    return np.asarray(vertices), np.asarray(out, dtype=np.int32), np.asarray(ancestry, dtype=np.int32)


def _remesh_hole(vertices, faces, parents, center, normal, radius):
    """Locally refine then split faces along a linearized distance isoline."""
    # Refine only triangles whose bounding spheres intersect the requested
    # disk, plus conforming neighbors sharing their edges.
    for _ in range(11):
        candidate = _local_component(vertices, faces, center, normal, radius)
        edges = set()
        for face in faces[candidate]:
            for i in range(3):
                a, b = int(face[i]), int(face[(i+1)%3])
                if np.linalg.norm(vertices[a]-vertices[b]) > radius*.65:
                    edges.add((min(a, b), max(a, b)))
        if not edges:
            break
        vertices, faces, parents = _split_edges(vertices, faces, parents, edges)

    compatible = _local_component(vertices, faces, center, normal, radius)
    # Restrict the distance field to surfaces facing the picked face; otherwise
    # a nearby opposite wall could accidentally become a second opening.
    vertex_ok = np.zeros(len(vertices), dtype=bool)
    vertex_ok[faces[compatible].ravel()] = True
    distances = np.linalg.norm(vertices-center, axis=1)-radius
    distances[~vertex_ok] = radius
    # Avoid exactly-on-isoline vertices producing zero-area triangles.
    distances[np.abs(distances) < radius*1e-10] = radius*1e-10
    vertices_out = list(vertices)
    intersections = {}
    out, ancestry, opening = [], [], []

    def crossing(a, b):
        key = (min(a, b), max(a, b))
        if key not in intersections:
            t = distances[a]/(distances[a]-distances[b])
            intersections[key] = len(vertices_out)
            vertices_out.append(vertices[a]+t*(vertices[b]-vertices[a]))
        return intersections[key]

    def clip(face, inside):
        result = []
        for i in range(3):
            a, b = int(face[i]), int(face[(i+1)%3])
            in_a = (distances[a] < 0) == inside
            in_b = (distances[b] < 0) == inside
            if in_a:
                result.append(a)
            if in_a != in_b:
                result.append(crossing(a, b))
        return result

    for face, parent in zip(faces, parents):
        for inside in (True, False):
            polygon = clip(face, inside)
            for i in range(1, len(polygon)-1):
                out.append([polygon[0], polygon[i], polygon[i+1]])
                ancestry.append(parent)
                opening.append(inside)
    return (np.asarray(vertices_out), np.asarray(out, dtype=np.int32),
            np.asarray(ancestry, dtype=np.int32), np.asarray(opening, dtype=bool))


def _triangle_patch(vertices, faces, parents, region, center, normal, radius, labels):
    """Replace a disk-like surface neighborhood by constrained 2D triangulation."""
    import igl
    try:
        import igl.triangle
    except ImportError as exc:
        raise ValueError("This libigl installation lacks the Triangle bindings") from exc

    selected = np.flatnonzero(region)
    if not len(selected):
        raise ValueError("Could not select a local surface patch")
    # Orthographic parameterization of the connected neighborhood. Refuse
    # folded or back-facing patches rather than creating overlapping surfaces.
    axis = np.eye(3)[np.argmin(np.abs(normal))]
    u = np.cross(normal, axis)
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    uv = np.column_stack(((vertices-center) @ u, (vertices-center) @ v))/radius
    tri3 = vertices[faces[selected]]
    cross = np.cross(tri3[:, 1]-tri3[:, 0], tri3[:, 2]-tri3[:, 0])
    aligned = cross @ normal > .05*np.linalg.norm(cross, axis=1)
    region = region.copy()
    region[selected[~aligned]] = False
    selected = np.flatnonzero(region)
    if not len(selected):
        raise ValueError("Local surface folds over; select a flatter location")

    edge_faces = {}
    for face_index in selected:
        face = faces[face_index]
        for i in range(3):
            a, b = int(face[i]), int(face[(i+1)%3])
            edge_faces.setdefault((min(a, b), max(a, b)), []).append(int(face_index))
    boundary = [edge for edge, adjacent in edge_faces.items() if len(adjacent) == 1]
    degree = {}
    for a, b in boundary:
        degree[a] = degree.get(a, 0)+1
        degree[b] = degree.get(b, 0)+1
    if not boundary or any(value != 2 for value in degree.values()):
        raise ValueError("Local patch boundary is not a simple loop")
    adjacency = {key: [] for key in degree}
    for a, b in boundary:
        adjacency[a].append(b)
        adjacency[b].append(a)
    seen, pending = set(), [boundary[0][0]]
    while pending:
        node = pending.pop()
        if node not in seen:
            seen.add(node)
            pending.extend(adjacency[node])
    if len(seen) != len(degree):
        raise ValueError("Local patch has multiple boundaries; select another location")

    # Check that the full circle lies in the projected source patch.
    theta = np.arange(32)*2*np.pi/32
    circle = np.column_stack((np.cos(theta), np.sin(theta)))
    projected = np.column_stack((uv, np.zeros(len(uv))))
    circle3 = np.column_stack((circle, np.zeros(len(circle))))
    distance, _, _ = igl.point_mesh_squared_distance(circle3, projected, faces[selected])
    if np.max(distance) > 1e-12:
        raise ValueError("Hole crosses the local surface boundary; select another location")

    # Preserve existing labeled patch boundaries and sharp features. Original
    # boundary vertices remain fixed so the untouched mesh still stitches.
    constraints = list(boundary)
    for edge, adjacent in edge_faces.items():
        if len(adjacent) != 2:
            continue
        i, j = adjacent
        label_change = any(label[i] != label[j] for label in labels)
        ni = np.cross(*(vertices[faces[i, 1:]]-vertices[faces[i, 0]]))
        nj = np.cross(*(vertices[faces[j, 1:]]-vertices[faces[j, 0]]))
        sharp = np.dot(ni, nj)/(np.linalg.norm(ni)*np.linalg.norm(nj)) < .9
        if label_change or sharp:
            constraints.append(edge)
    original_ids = np.unique(np.asarray(constraints).ravel())
    lookup = {int(key): i for i, key in enumerate(original_ids)}
    segments = [[lookup[a], lookup[b]] for a, b in constraints]
    count = len(original_ids)
    segments.extend([[count+i, count+(i+1)%len(circle)] for i in range(len(circle))])
    points = np.vstack((uv[original_ids], circle))
    # Y protects the outer seam from Steiner points. The area constraint is
    # expressed in units of radius squared; q requests a 20-degree minimum
    # where the preserved boundary geometry permits it.
    result_uv, result_faces = igl.triangle.triangulate(
        np.asarray(points, dtype=float), np.asarray(segments, dtype=np.int32),
        flags="pq20a0.35YQ")
    if not len(result_faces) or len(result_faces) > 200000:
        raise ValueError("Local triangulation failed or exceeded the triangle limit")

    result_xyz = np.column_stack((result_uv, np.zeros(len(result_uv))))
    distances, containing, _ = igl.point_mesh_squared_distance(result_xyz, projected, faces[selected])
    if np.max(distances) > 1e-10:
        raise ValueError("Triangulation escaped the original surface patch")
    # Lift points through barycentric coordinates in their source triangle.
    source_faces = faces[selected[containing]]
    source_uv = uv[source_faces]
    p = result_uv
    a, b, c = source_uv[:, 0], source_uv[:, 1], source_uv[:, 2]
    det = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1])-(b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
    w1 = ((p[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1])-(p[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0]))/det
    w2 = ((b[:, 0]-a[:, 0])*(p[:, 1]-a[:, 1])-(b[:, 1]-a[:, 1])*(p[:, 0]-a[:, 0]))/det
    lifted = ((1-w1-w2)[:, None]*vertices[source_faces[:, 0]]
              + w1[:, None]*vertices[source_faces[:, 1]] + w2[:, None]*vertices[source_faces[:, 2]])

    # Triangle retains input vertices; verify rather than assuming their order.
    from scipy.spatial import cKDTree
    distance, index = cKDTree(result_uv).query(uv[original_ids])
    if np.max(distance) > 1e-9 or len(np.unique(index)) != len(index):
        raise ValueError("Triangulation did not preserve the patch boundary")
    output_index = np.full(len(result_uv), -1, dtype=np.int32)
    output_index[index] = original_ids
    new = np.flatnonzero(output_index < 0)
    output_index[new] = len(vertices)+np.arange(len(new))
    vertices_out = np.vstack((vertices, lifted[new]))
    result_faces = output_index[result_faces]
    keep = np.flatnonzero(~region)
    faces_out = np.vstack((faces[keep], result_faces))

    # Assign source labels by projected face centroid. Label-transition edges
    # above prevent output triangles from straddling prescribed boundaries.
    # Map remeshed face vertices back to projected coordinates using lifted 3D.
    new_centroids = vertices_out[result_faces].mean(axis=1)
    cent_uv = np.column_stack(((new_centroids-center) @ u, (new_centroids-center) @ v))/radius
    _, source_index, _ = igl.point_mesh_squared_distance(
        np.column_stack((cent_uv, np.zeros(len(cent_uv)))), projected, faces[selected])
    parents_out = np.concatenate((parents[keep], parents[selected[source_index]]))
    # Convex polygon inclusion, rather than radius alone, respects the
    # segmented circle used as an exact triangulation constraint.
    edge = np.roll(circle, -1, axis=0)-circle
    rel = cent_uv[:, None, :]-circle[None, :, :]
    inside = np.all(edge[None, :, 0]*rel[:, :, 1]-edge[None, :, 1]*rel[:, :, 0] >= -1e-10, axis=1)
    opening = np.concatenate((np.zeros(len(keep), dtype=bool), inside))
    return vertices_out, faces_out, parents_out, opening


def build_design(base_mesh, base_masks, holes, scale=1.0):
    """Rebuild each local edit from the unmodified base, preserving face labels."""
    if not np.isfinite(scale) or not .25 <= scale <= 3:
        raise ValueError("Scale must be between 0.25 and 3")
    vertices = base_mesh.vertices*scale
    faces = base_mesh.faces.copy()
    parents = np.arange(len(faces), dtype=np.int32)
    hole_masks = []
    for hole_index, hole in enumerate(holes):
        radius = float(hole.radius_mm)*.001
        normal = np.asarray(hole.normal, dtype=float)
        if not 1 <= hole.radius_mm <= 8 or normal.shape != (3,) or not np.isfinite(normal).all() or np.linalg.norm(normal) == 0:
            raise ValueError("Hole radius must be 1–8 mm and normal must be valid")
        normal = normal/np.linalg.norm(normal)
        for other in holes[:hole_index]:
            if np.linalg.norm((np.asarray(hole.center)-np.asarray(other.center))*scale) < radius+other.radius_mm*.001:
                raise ValueError("Hole overlaps an existing candidate")
        center = np.asarray(hole.center)*scale
        last_error = None
        # Fix the conservative region on creation. On smooth surfaces 9 mm
        # contains the full 1–8 mm slider range; locally folded geometry may
        # require a smaller neighborhood or constrain the maximum radius.
        neighborhoods = [hole.reserve_mm] if hole.reserve_mm is not None else [9., 7.5, 6.]
        for reserve_mm in neighborhoods:
            try:
                if reserve_mm <= hole.radius_mm:
                    raise ValueError("Radius does not fit within the reserved neighborhood")
                nv, nf, ancestry, region = _reserved_neighborhood(
                    hole, vertices, faces, center, normal, reserve_mm)
                labels = [mask[parents[ancestry]] for mask in base_masks.values()]
                labels.extend(old[ancestry] for old in hole_masks)
                nv, nf, ancestry, opening = _triangle_patch(
                    nv, nf, ancestry, region, center, normal, radius, labels)
                # Validate before committing the edit; a different local
                # neighborhood may stitch successfully on irregular meshes.
                TriangleMesh(nv, nf)
                vertices, faces, local_parent = nv, nf, ancestry
                hole.reserve_mm = reserve_mm
                break
            except ValueError as exc:
                last_error = exc
        else:
            raise ValueError(f"Cannot remesh this hole: {last_error}")
        parents = parents[local_parent]
        hole_masks = [old[local_parent] for old in hole_masks]
        if not opening.any():
            raise ValueError("Hole was too small or off the surface; select another location")
        if any(np.any(old & opening) for old in hole_masks):
            raise ValueError("Hole overlaps an existing candidate")
        if any(np.any(mask[parents] & opening) for mask in base_masks.values()):
            raise ValueError("Hole overlaps an existing opening")
        hole_masks.append(opening)
    mesh = TriangleMesh(vertices, faces)
    return mesh, {name: mask[parents] for name, mask in base_masks.items()}, hole_masks


class FixedHoleTopology:
    """Move hole outlines on a fixed triangulation, with an anchored exterior.

    A sparse harmonic extension moves nearby vertices. Moved vertices are
    projected to the reference surface; labels and face order never change.
    Create a new object after adding/deleting a hole or scaling the model.
    """

    def __init__(self, mesh, base_masks, hole_masks, holes, scale=1.):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components, laplacian
        from scipy.sparse.linalg import splu

        if len(hole_masks) != len(holes):
            raise ValueError("Every hole needs a face mask")
        self.mesh = mesh
        self.radii = np.asarray([h.radius_mm for h in holes], dtype=float)
        self.centers = np.asarray([np.asarray(h.center)*scale for h in holes], dtype=float).reshape(-1, 3)
        self.normals = np.asarray([h.normal/np.linalg.norm(h.normal) for h in holes], dtype=float).reshape(-1, 3)
        self.hole_masks = [np.asarray(mask, dtype=bool).copy() for mask in hole_masks]
        self._charts = []
        for hole, center, normal in zip(holes, self.centers, self.normals):
            axis = np.eye(3)[np.argmin(np.abs(normal))]
            u = np.cross(normal, axis)
            u /= np.linalg.norm(u)
            v = np.cross(normal, u)
            region = _local_component(mesh.vertices, mesh.faces, center, normal,
                                      (hole.reserve_mm or 9.)*.001*1.5)
            uv = np.column_stack(((mesh.vertices-center) @ u, (mesh.vertices-center) @ v))
            projected = np.column_stack((uv, np.zeros(len(uv))))
            self._charts.append((u, v, uv, projected, mesh.faces[region]))
        n = len(mesh.vertices)
        faces = mesh.faces
        edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
        edges = np.unique(np.sort(edges, axis=1), axis=0)
        graph = coo_matrix((np.ones(2*len(edges)),
                           (np.concatenate((edges[:, 0], edges[:, 1])),
                            np.concatenate((edges[:, 1], edges[:, 0])))), shape=(n, n)).tocsr()
        self.rings = []
        self.hole_vertices = []
        for mask in self.hole_masks:
            on_hole = np.zeros(n, dtype=bool)
            outside_hole = np.zeros(n, dtype=bool)
            on_hole[faces[mask].ravel()] = True
            outside_hole[faces[~mask].ravel()] = True
            ring = np.flatnonzero(on_hole & outside_hole)
            if len(ring) < 3:
                raise ValueError("Hole has no closed boundary ring")
            self.rings.append(ring)
            self.hole_vertices.append(np.flatnonzero(on_hole))
        all_ring = np.concatenate(self.rings) if self.rings else np.empty(0, dtype=int)
        if len(np.unique(all_ring)) != len(all_ring):
            raise ValueError("Hole boundaries share vertices")
        control = np.concatenate(self.hole_vertices) if self.hole_vertices else np.empty(0, dtype=int)
        if len(np.unique(control)) != len(control):
            raise ValueError("Hole patches share vertices")
        active = np.zeros(n, dtype=bool)
        for hole, center in zip(holes, self.centers):
            reserve = (hole.reserve_mm or 9.)*.001
            active |= np.linalg.norm(mesh.vertices-center, axis=1) < reserve
        # Only connected active regions containing a hole can move.
        if active.any():
            active_ids = np.flatnonzero(active)
            _, component = connected_components(graph[active_ids][:, active_ids], directed=False)
            ring_components = np.unique(component[np.isin(active_ids, all_ring)])
            active[active_ids[~np.isin(component, ring_components)]] = False
        if np.any(~active[control]):
            raise ValueError("Hole patch lies outside its reserved region")
        boundary = np.zeros(n, dtype=bool)
        boundary[edges[active[edges[:, 0]] & ~active[edges[:, 1]], 0]] = True
        boundary[edges[active[edges[:, 1]] & ~active[edges[:, 0]], 1]] = True
        # Existing marked opening vertices remain fixed.
        for mask in base_masks.values():
            boundary[faces[np.asarray(mask, dtype=bool)].ravel()] = True
        if np.any(boundary[control]):
            raise ValueError("Hole patch is too close to a fixed patch or reservation edge")
        free = active & ~boundary
        free[control] = False
        self.free = np.flatnonzero(free)
        self.all_ring = all_ring
        self.control = control
        self.active = active
        self._factor = None
        self._rhs = None
        if len(self.free):
            matrix = laplacian(graph, normed=False).tocsc()
            try:
                self._factor = splu(matrix[self.free][:, self.free].tocsc())
            except RuntimeError as exc:
                raise ValueError("Hole neighborhood cannot be anchored") from exc
            self._rhs = matrix[self.free][:, control]
        tri = mesh.vertices[faces]
        self._cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        normals = np.zeros((n, 3), dtype=float)
        for j in range(3):
            np.add.at(normals, faces[:, j], self._cross)
        lengths = np.linalg.norm(normals, axis=1)
        lengths[lengths == 0] = 1
        self._vertex_normals = normals/lengths[:, None]

    def deform(self, radii_mm):
        """Return a validated mesh with identical connectivity and face IDs."""
        import igl

        radii = np.asarray(radii_mm, dtype=float)
        if radii.shape != self.radii.shape or not np.isfinite(radii).all() or np.any((radii < 1) | (radii > 8)):
            raise ValueError("Each hole radius must be between 1 and 8 mm")
        for i in range(len(radii)):
            for j in range(i):
                if np.linalg.norm(self.centers[i]-self.centers[j]) < (radii[i]+radii[j])*.001:
                    raise ValueError("Hole candidates overlap")
        if np.array_equal(radii, self.radii):
            return self.mesh
        displacement = np.zeros_like(self.mesh.vertices)
        for i, control in enumerate(self.hole_vertices):
            offset = self.mesh.vertices[control]-self.centers[i]
            tangent = offset-(offset @ self.normals[i])[:, None]*self.normals[i]
            displacement[control] = tangent*(radii[i]/self.radii[i]-1.)
        if self._factor is not None:
            displacement[self.free] = self._factor.solve(-(self._rhs @ displacement[self.control]))
        vertices = self.mesh.vertices+displacement
        moving = np.flatnonzero(np.linalg.norm(displacement, axis=1) > 1e-14)
        if len(moving):
            for i, (u, v, uv, projected, faces) in enumerate(self._charts):
                ids = np.intersect1d(moving, self.hole_vertices[i], assume_unique=True)
                if not len(ids):
                    continue
                relative = vertices[ids]-self.centers[i]
                target_uv = np.column_stack((relative @ u, relative @ v))
                distance, face_ids, _ = igl.point_mesh_squared_distance(
                    np.column_stack((target_uv, np.zeros(len(ids)))), projected, faces)
                if np.any(distance > 1e-16):
                    raise ValueError("Requested radius leaves the reserved surface chart")
                source = faces[face_ids]
                a, b, c = uv[source[:, 0]], uv[source[:, 1]], uv[source[:, 2]]
                det = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1])-(b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
                if np.any(np.abs(det) < 1e-20):
                    raise ValueError("Reference surface chart contains a degenerate triangle")
                w1 = ((target_uv[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1])-(target_uv[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0]))/det
                w2 = ((b[:, 0]-a[:, 0])*(target_uv[:, 1]-a[:, 1])-(b[:, 1]-a[:, 1])*(target_uv[:, 0]-a[:, 0]))/det
                vertices[ids] = ((1-w1-w2)[:, None]*self.mesh.vertices[source[:, 0]]
                                 + w1[:, None]*self.mesh.vertices[source[:, 1]]
                                 + w2[:, None]*self.mesh.vertices[source[:, 2]])
            # Other deforming vertices use the nearest original surface; the
            # hole boundary itself uses the chart above to preserve its radius.
            free_moving = moving[~np.isin(moving, self.control)]
            if len(free_moving):
                distance, face_ids, projected = igl.point_mesh_squared_distance(
                    vertices[free_moving], self.mesh.vertices, self.mesh.faces)
                if np.any(distance > .002**2):
                    raise ValueError("Requested radius moves the patch too far from the reference surface")
                if np.any(np.einsum("ij,ij->i", self.mesh.normals[face_ids],
                                    self._vertex_normals[free_moving]) < .2):
                    raise ValueError("Requested radius would project onto another surface")
                vertices[free_moving] = projected
        tri = vertices[self.mesh.faces]
        cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        if np.any(np.einsum("ij,ij->i", cross, self._cross) <= 1e-10*np.einsum("ij,ij->i", self._cross, self._cross)):
            raise ValueError("Requested radius would invert or collapse a triangle")
        return TriangleMesh(vertices, self.mesh.faces)
