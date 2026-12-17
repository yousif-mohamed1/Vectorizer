"""Other ways to draw a traced image for print: as outlines, or as shapes lying side by side."""
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.ops import linemerge

import fit
from engine import GRID, Layer, Vector, borders

GAP_WIDTH = 2.5    # px, hidden behind the shapes
TOLERANCE = 0.15   # px; the outlines were flattened to within 0.1


@dataclass
class Look:
    outline: bool = False         # draw every border once as a line, instead of filled shapes
    line_mm: float = 0.3
    line_color: tuple = (0, 0, 0)
    side_by_side: bool = False    # cut shapes out of each other, instead of stacking them
    fill_gaps: bool = False       # side by side only: hide the hairlines some viewers draw
    group: str = "color"          # SVG groups: "color", "none" or "parent" (which needs side_by_side)

    def needs_regions(self):
        return self.outline or self.side_by_side or self.group == "parent"


def apply(vec, regions, look, width_mm):
    """The vector as it should be printed. regions: engine.visible_regions(vec), if needs_regions()."""
    if look.outline:
        return _outlines(vec, regions, look.line_mm * vec.width / width_mm, look.line_color)
    if look.needs_regions() and regions:
        return _side_by_side(vec, regions, look.fill_gaps)
    return vec


def _curve(points, closed, tol):
    segs = []
    for s in fit.curves_from(points, closed, tol):
        chord = s[3] - s[0]
        off = s[1:3] - s[0]
        straight = np.abs(off[:, 0] * chord[1] - off[:, 1] * chord[0]).max() < 1e-6 * max(1, chord @ chord)
        segs.append(s[[0, 3]] if straight else s)
    return fit.to_path(segs, closed)


def _lines(geom):
    """Every line string in a geometry, joined up where they meet end to end."""
    parts = [g for g in shapely.get_parts(geom).tolist() if g.geom_type in ("LineString", "LinearRing") and g.length > 0]
    if not parts:
        return []
    merged = linemerge(parts)
    return [g for g in getattr(merged, "geoms", [merged])]


def _outlines(vec, regions, width, color):
    layers = [Layer(l.label, color, l.paths, width) for l in vec.layers if l.stroke]
    if regions:
        net = borders(regions)
        layers.append(Layer(-1, color, [_curve(l.coords, l.is_ring, TOLERANCE) for l in _lines(net)], width))
    return Vector(vec.width, vec.height, layers, vec.labels, vec.behind, vec.found)


def _side_by_side(vec, regions, fill_gaps):
    layers = []
    if fill_gaps:
        edges = [(l, g.boundary) for l, g in regions]
        for i, (a, ea) in enumerate(edges):
            for b, eb in edges[i + 1:]:
                shared = _lines(shapely.intersection(ea, eb, grid_size=GRID))
                if shared:
                    mix = tuple((x + y) // 2 for x, y in zip(a.color, b.color))
                    paths = [_curve(s.coords, s.is_ring, TOLERANCE) for s in shared]
                    layers.append(Layer(-1, mix, paths, GAP_WIDTH, cap="butt"))
    for l, g in regions:
        paths = [sum((_curve(r.coords, True, TOLERANCE) for r in (p.exterior, *p.interiors)), []) for p in g.geoms]
        layers.append(Layer(l.label, l.color, paths, shapes=list(g.geoms)))
    return Vector(vec.width, vec.height, layers, vec.labels, vec.behind, vec.found)


def nest(shapes):
    """For each polygon, the index of the smallest one around it, or -1."""
    full = [shapely.Polygon(s.exterior) for s in shapes]
    area = np.array([f.area for f in full])
    parent = np.full(len(shapes), -1)
    inner, outer = shapely.STRtree(full).query([s.representative_point() for s in shapes], predicate="within")
    for i, j in zip(inner, outer):
        if area[j] > area[i] and (parent[i] < 0 or area[j] < area[parent[i]]):
            parent[i] = j
    return parent.tolist()
