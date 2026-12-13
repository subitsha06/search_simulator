
import numpy as np


# 1. Vertical rectangular partition
def vertical_partition(length, width):

    regions = []
    strip_width = length / 3

    for i in range(3):
        x1 = i * strip_width
        x2 = (i + 1) * strip_width

        regions.append([
            (x1, 0),
            (x2, 0),
            (x2, width),
            (x1, width)
        ])

    return regions


# 2. Horizontal rectangular partition
def horizontal_partition(length, width):

    regions = []
    strip_height = width / 3

    for i in range(3):
        y1 = i * strip_height
        y2 = (i + 1) * strip_height

        regions.append([
            (0, y1),
            (length, y1),
            (length, y2),
            (0, y2)
        ])

    return regions


# 3. Equal-area fan-shaped partition
def fan_partition(length, width):

    origin = (0, 0)
    p1 = (2 * length / 3, width)
    p2 = (length, 2 * width / 3)

    return [
        [origin, (0, width), p1],
        [origin, p1, (length, width), p2],
        [origin, p2, (length, 0)]
    ]


# 4. Polygon clipping for Voronoi
def clip_polygon(polygon, normal, limit):

    result = []

    for i in range(len(polygon)):

        a = np.array(polygon[i])
        b = np.array(
            polygon[(i + 1) % len(polygon)]
        )

        da = np.dot(normal, a) - limit
        db = np.dot(normal, b) - limit

        if da <= 0:
            result.append(tuple(a))

        if (da <= 0) != (db <= 0):

            t = da / (da - db)
            intersection = a + t * (b - a)

            result.append(tuple(intersection))

    return result


# 5. Voronoi partition
def voronoi_partition(length, width, positions):

    seeds = np.array(positions, dtype=float)
    regions = []

    if len(set(map(tuple, positions))) != len(positions):
        raise ValueError(
            "Voronoi requires distinct ASV positions."
        )

    for i, seed in enumerate(seeds):

        polygon = [
            (0, 0),
            (length, 0),
            (length, width),
            (0, width)
        ]

        for j, other in enumerate(seeds):

            if i == j:
                continue

            normal = other - seed

            limit = (
                np.dot(other, other)
                - np.dot(seed, seed)
            ) / 2

            polygon = clip_polygon(
                polygon, normal, limit
            )

        regions.append(polygon)

    return regions


# 6. Calculate polygon area
def calculate_area(polygon):

    if len(polygon) < 3:
        return 0.0

    x = np.array([p[0] for p in polygon])
    y = np.array([p[1] for p in polygon])

    area = 0.5 * abs(
        np.dot(x, np.roll(y, -1))
        - np.dot(y, np.roll(x, -1))
    )

    return float(area)


# 7. Main partition selection function
def partition_area(
    method, length, width, positions
):

    if method == "Vertical strips":
        return vertical_partition(length, width)

    elif method == "Horizontal strips":
        return horizontal_partition(length, width)

    elif method == "Fan-shaped partition":
        return fan_partition(length, width)

    elif method == "Voronoi":
        return voronoi_partition(
            length, width, positions
        )

    else:
        raise ValueError("Unsupported partition method")


def deployment_fan(length, width, positions, spacing, axis, clearance):
    """Choose corner and region assignment by total geometric entry distance.

    All candidates preserve equal areas. Score the actual safe scan entry,
    not the region centroid. Tie-break by worst entry distance.
    """
    from itertools import permutations
    from coverage_planning import lawnmower, inset_polygon
    base = fan_partition(length, width)
    best = None
    for flip_x, flip_y in ((False, False), (True, False), (False, True), (True, True)):
        regions = [[(length-x if flip_x else x, width-y if flip_y else y)
                    for x,y in poly] for poly in base]
        try:
            safe = [inset_polygon(np.asarray(poly,float),length,width,clearance) for poly in regions]
        except ValueError:
            continue
        costs = np.empty((3,3))
        for i,start in enumerate(positions):
            for j,poly in enumerate(safe):
                path,_ = lawnmower(poly,spacing,axis,start=np.asarray(start))
                costs[i,j] = np.linalg.norm(path[0]-start)
        for order in permutations(range(3)):
            distances = costs[np.arange(3),order]
            score = (float(distances.sum()),float(distances.max()))
            if best is None or score < best[0]:
                best = (score,[regions[j] for j in order])
    if best is None:
        raise ValueError('No usable fan regions at selected shore clearance.')
    return best[1]
