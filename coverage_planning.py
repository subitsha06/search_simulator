"""Geometric planning for convex Layer 1 search regions, in metres."""
import numpy as np


def lawnmower(polygon, spacing, axis=0, start=None):
    """Generate alternating clipped passes, centred across the region."""
    polygon = np.asarray(polygon, dtype=float)[:, [axis, 1-axis]]
    low, high = polygon[:, 1].min(), polygon[:, 1].max()
    count = max(1, int(np.ceil((high - low) / spacing)))
    actual = (high - low) / count
    points = []
    for lane in range(count):
        y = low + (lane + 0.5) * actual
        intersections = []
        for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
            if min(a[1], b[1]) <= y < max(a[1], b[1]):
                intersections.append(a[0] + (b[0]-a[0])*(y-a[1])/(b[1]-a[1]))
        ends = [min(intersections), max(intersections)]
        points.extend((x, y) for x in ends[::(-1 if lane % 2 else 1)])
    path = np.asarray(points)[:, [axis, 1-axis]]
    if start is not None:
        # Both sweep orders and both initial headings; preserve every lane.
        flipped = path.reshape(-1, 2, 2)[:, ::-1, :].reshape(-1, 2)
        candidates = (path, path[::-1], flipped, flipped[::-1])
        path = min(candidates, key=lambda p: np.linalg.norm(p[0]-start))
    return path, actual


def coverage_grid(tracks, width, height, sweep_width, cell):
    """Cell-centre estimate. Overlap counts coverage shared by different ASVs."""
    nx, ny = int(np.ceil(width/cell)), int(np.ceil(height/cell))
    dx, dy = width/nx, height/ny
    x, y = (np.arange(nx)+0.5)*dx, (np.arange(ny)+0.5)*dy
    visits = np.zeros((ny, nx), dtype=int)
    radius = sweep_width/2
    for points, scanning in tracks:
        covered = np.zeros_like(visits, dtype=bool)
        for a, b, scan in zip(points, points[1:], scanning):
            if not scan:
                continue
            lo, hi = np.minimum(a,b)-radius, np.maximum(a,b)+radius
            i, j = np.searchsorted(x, [lo[0], hi[0]], side="left")
            k, m = np.searchsorted(y, [lo[1], hi[1]], side="left")
            if i == j or k == m:
                continue
            ox, oy = x[None,i:j]-a[0], y[k:m,None]-a[1]
            v = b-a
            squared_length = v @ v
            t = np.clip((ox*v[0]+oy*v[1])/squared_length,0,1) if squared_length else 0
            covered[k:m,i:j] |= (ox-t*v[0])**2+(oy-t*v[1])**2 <= radius**2
        visits += covered
    return x, y, visits, dx*dy


def inset_polygon(polygon, width, height, clearance):
    """Clip a region to the safe rectangle for vessel centres."""
    vertices = list(polygon)
    for axis, limit, sign in [(0,clearance,1), (0,width-clearance,-1),
                              (1,clearance,1), (1,height-clearance,-1)]:
        clipped = []
        for a,b in zip(vertices,vertices[1:]+vertices[:1]):
            a_inside = sign*(a[axis]-limit) >= 0
            b_inside = sign*(b[axis]-limit) >= 0
            if a_inside:
                clipped.append(a)
            if a_inside != b_inside:
                clipped.append(a+(b-a)*(limit-a[axis])/(b[axis]-a[axis]))
        vertices = clipped
    p = np.asarray(vertices)
    if len(p)<3 or abs(np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1)))<1e-8:
        raise ValueError("A region has no usable area at the selected shore clearance.")
    return p
