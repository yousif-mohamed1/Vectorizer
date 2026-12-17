"""Writes vectors to SVG, PDF, EPS, PNG and DXF. Sizes are in millimetres."""
import math
from pathlib import Path

import ezdxf
from ezdxf.math import Bezier4P, Vec2, bezier_to_bspline
from PySide6.QtCore import QMarginsF, QSizeF, Qt
from PySide6.QtGui import QColor, QImage, QPageLayout, QPageSize, QPainter, QPainterPath, QPdfWriter, QPen
from shapely.geometry import LineString
from shapely.ops import linemerge, unary_union

import fit
import style
from engine import borders, flatten, polygons, visible_regions

INK = "http://www.inkscape.org/namespaces/inkscape"


def hexa(rgb):
    return "#%02x%02x%02x" % tuple(rgb)


def _n(v):
    return f"{v:.3f}".rstrip("0").rstrip(".")


def _path_d(path, k=1.0):
    return "".join(c[0] + " ".join(f"{_n(x * k)},{_n(y * k)}" for x, y in c[1:]) for c in path)


def _line_d(points, k, closed):
    pts = list(points)[:-1] if closed else list(points)
    return "M" + "L".join(f"{_n(x * k)},{_n(y * k)}" for x, y in pts) + ("Z" if closed else "")


def _poly_d(poly, k):
    return "".join(_line_d(r.coords, k, True) for r in (poly.exterior, *poly.interiors))


def _group(name, attrs, paths):
    body = "\n".join(f'<path d="{d}"/>' for d in paths)
    return f'<g id="{name}" inkscape:groupmode="layer" inkscape:label="{name}" {attrs}>\n{body}\n</g>'


def _svg(path, w_mm, h_mm, view, groups):
    Path(path).write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="{INK}" '
        f'width="{_n(w_mm)}mm" height="{_n(h_mm)}mm" viewBox="{view}">\n' + "\n".join(groups) + "\n</svg>\n",
        encoding="utf-8")


def _name(i, layer):
    return f"{i:02d}_{hexa(layer.color)[1:]}"


# ----------------------------------------------------------------------- print

def _attrs(l):
    if l.stroke:
        return (f'fill="none" stroke="{hexa(l.color)}" stroke-width="{_n(l.stroke)}" '
                f'stroke-linecap="{l.cap}" stroke-linejoin="round"')
    return f'fill="{hexa(l.color)}" fill-rule="evenodd"'


def print_svg(vec, path, width_mm, group="color"):
    """group: "color" (one layer each), "none", or "parent" (shapes nested in the shape around them)."""
    groups, shapes = [], []
    for i, l in enumerate(vec.layers, 1):
        if group == "parent" and l.shapes:
            shapes += [(s, f'<path d="{_path_d(p)}" {_attrs(l)}/>') for s, p in zip(l.shapes, l.paths)]
        elif group == "none":
            groups += [f'<path d="{_path_d(p)}" {_attrs(l)}/>' for p in l.paths]
        else:
            groups.append(_group(_name(i, l), _attrs(l), [_path_d(p) for p in l.paths]))
    if shapes:
        inside = {}
        for i, p in enumerate(style.nest([s for s, _ in shapes])):
            inside.setdefault(p, []).append(i)
        todo = [("", i) for i in reversed(inside[-1])]
        while todo:
            text, i = todo.pop()
            if text:
                groups.append(text)
            elif i in inside:
                groups.append(f'<g id="shape_{i + 1}">\n{shapes[i][1]}')
                todo += [("</g>", -1)] + [("", k) for k in reversed(inside[i])]
            else:
                groups.append(shapes[i][1])
    _svg(path, width_mm, width_mm * vec.height / vec.width, f"0 0 {vec.width} {vec.height}", groups)


def print_png(vec, path, pixels_wide, width_mm):
    """A clean picture with a transparent background."""
    w, h = int(round(pixels_wide)), max(1, int(round(pixels_wide * vec.height / vec.width)))
    if w * h > 150_000_000:
        raise ValueError(f"A PNG of {w} x {h} pixels is too large. Choose a smaller size.")
    image = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    image.setDotsPerMeterX(round(w / width_mm * 1000))
    image.setDotsPerMeterY(round(w / width_mm * 1000))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    paint(painter, vec, w / vec.width)
    painter.end()
    if not image.save(str(path), "PNG"):
        raise OSError(f"Cannot write {path}.")


def print_eps(vec, path, width_mm):
    """Encapsulated PostScript. It has no transparency: empty areas simply stay unpainted."""
    k = width_mm / 25.4 * 72 / vec.width
    w, h = vec.width * k, vec.height * k
    xy = lambda p: f"{_n(p[0] * k)} {_n(h - p[1] * k)}"
    out = ["%!PS-Adobe-3.0 EPSF-3.0", f"%%BoundingBox: 0 0 {math.ceil(w)} {math.ceil(h)}",
           f"%%HiResBoundingBox: 0 0 {_n(w)} {_n(h)}", "%%LanguageLevel: 2", "%%Pages: 1", "%%EndComments",
           "%%BeginProlog", "/m {moveto} bind def /l {lineto} bind def /c {curveto} bind def /z {closepath} bind def",
           "/f {eofill} bind def /s {stroke} bind def /rgb {setrgbcolor} bind def",
           "/w {setlinewidth} bind def /cap {setlinecap} bind def", "%%EndProlog", "%%Page: 1 1",
           "gsave", "1 setlinejoin"]
    for l in vec.layers:
        out.append(" ".join(_n(v / 255) for v in l.color) + " rgb")
        if l.stroke:
            out.append(f"{_n(l.stroke * k)} w {int(l.cap == 'round')} cap")
        for p in l.paths:
            out += [" ".join([*(xy(q) for q in c[1:]), c[0].lower()]) for c in p]
            out.append("s" if l.stroke else "f")
    Path(path).write_text("\n".join(out + ["grestore", "showpage", "%%EOF", ""]), encoding="ascii")


def qt_path(path, k=1.0):
    q = QPainterPath()
    q.setFillRule(Qt.FillRule.OddEvenFill)
    for c in path:
        v = [n * k for p in c[1:] for n in p]
        if c[0] == "M":
            q.moveTo(*v)
        elif c[0] == "L":
            q.lineTo(*v)
        elif c[0] == "C":
            q.cubicTo(*v)
        else:
            q.closeSubpath()
    return q


def stroke_pen(layer, k=1.0):
    return QPen(QColor(*layer.color), layer.stroke * k, Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap if layer.cap == "round" else Qt.PenCapStyle.FlatCap, Qt.PenJoinStyle.RoundJoin)


def paint(painter, vec, k=1.0):
    for l in vec.layers:
        painter.setPen(stroke_pen(l, k) if l.stroke else Qt.PenStyle.NoPen)
        painter.setBrush(Qt.BrushStyle.NoBrush if l.stroke else QColor(*l.color))
        for p in l.paths:
            painter.drawPath(qt_path(p, k))


def print_pdf(vec, path, width_mm):
    size = QSizeF(width_mm, width_mm * vec.height / vec.width)
    pdf = QPdfWriter(str(path))
    pdf.setResolution(1200)
    pdf.setPageLayout(QPageLayout(QPageSize(size, QPageSize.Unit.Millimeter, "", QPageSize.SizeMatchPolicy.ExactMatch),
                                  QPageLayout.Orientation.Portrait, QMarginsF(0, 0, 0, 0)))
    painter = QPainter()
    if not painter.begin(pdf):
        raise OSError(f"Cannot write {path}. Is it open in another program?")
    paint(painter, vec, width_mm / 25.4 * 1200 / vec.width)
    painter.end()


def ink_films(vec, path, width_mm):
    """One black SVG per ink color, all with the same registration marks."""
    k, gap = width_mm / vec.width, 10
    w, h = width_mm, vec.height * k
    marks = []
    for x, y in ((-5, -5), (w + 5, -5), (-5, h + 5), (w + 5, h + 5)):
        marks.append(f"M{_n(x - 3)},{_n(y)}H{_n(x + 3)}M{_n(x)},{_n(y - 3)}V{_n(y + 3)}")
    if vec.layers and vec.layers[0].stroke:
        films = [(l, [_path_d(p, k) for p in l.paths]) for l in vec.layers]
    else:
        films = [(l, [_poly_d(p, k) for p in g.geoms]) for l, g in visible_regions(vec)]
    written, path = [], Path(path)
    for i, (l, ds) in enumerate(films, 1):
        attrs = (f'fill="none" stroke="#000" stroke-width="{_n(l.stroke * k)}" stroke-linecap="round" '
                 'stroke-linejoin="round"' if l.stroke else 'fill="#000" fill-rule="evenodd"')
        out = path.with_name(f"{path.stem}_ink{_name(i, l)}.svg")
        _svg(out, w + 2 * gap, h + 2 * gap, f"{-gap} {-gap} {_n(w + 2 * gap)} {_n(h + 2 * gap)}",
             [_group("registration", 'fill="none" stroke="#000" stroke-width="0.2"', marks),
              _group(_name(i, l), attrs, ds)])
        written.append(out)
    return written


# ------------------------------------------------------------------------- cut

def cut_layers(vec, regions, machine, engrave=()):
    """Returns [(name, rgb, filled, [(points, closed)])] in pixel units.
    Laser: everything goes to CUT or ENGRAVE, and edges shared by two pieces are cut once.
    Vinyl and CNC: one layer of closed shapes per color."""
    strokes = [(i, l, [(s, s[0] == s[-1]) for p in l.paths for s in flatten(p)])
               for i, l in enumerate(vec.layers, 1) if l.stroke]
    rings = lambda g: [(list(r.coords), True) for p in polygons(g) for r in (p.exterior, *p.interiors)]
    if machine != "Laser":
        return ([(_name(i, l), l.color, False, lines) for i, l, lines in strokes]
                + [(_name(i, l), l.color, True, rings(g)) for i, (l, g) in enumerate(regions, 1)])
    out = []
    etch = [g for l, g in regions if l.label in engrave]
    if etch:
        out.append(("ENGRAVE", (0, 0, 0), True, rings(unary_union(etch))))
    etch_lines = [x for _, l, lines in strokes if l.label in engrave for x in lines]
    if etch_lines:
        out.append(("ENGRAVE_LINES", (0, 0, 255), False, etch_lines))
    cut = [x for _, l, lines in strokes if l.label not in engrave for x in lines]
    kept = [(l, g) for l, g in regions if l.label not in engrave]
    if kept:
        net = borders(kept)
        net = linemerge(net) if net.geom_type != "LineString" else net
        cut += [(list(l.coords), l.is_ring) for l in getattr(net, "geoms", [net])]
    if cut:
        out.append(("CUT", (255, 0, 0), False, cut))  # last, so the piece stays put while engraving
    return out


def cut_svg(vec, layers, path, width_mm):
    k, h = width_mm / vec.width, width_mm * vec.height / vec.width
    groups = []
    for name, rgb, filled, lines in layers:
        if filled:  # one compound path, so holes stay holes
            ds = ["".join(_line_d(p, k, c) for p, c in lines)]
            attrs = f'fill="{hexa(rgb)}" fill-rule="evenodd"'
        else:
            ds = [_line_d(p, k, c) for p, c in lines]
            attrs = f'fill="none" stroke="{hexa(rgb)}" stroke-width="0.1"'
        groups.append(_group(name, attrs, ds))
    _svg(path, width_mm, h, f"0 0 {_n(width_mm)} {_n(h)}", groups)


def cut_dxf(vec, layers, path, width_mm, curves="lines"):
    """curves: "lines" (read by everything), "arcs" (lines and arcs) or "splines"."""
    k = width_mm / vec.width
    doc = ezdxf.new("R2010")
    doc.units = ezdxf.units.MM
    space, tol = doc.modelspace(), max(0.02, 0.15 * k)  # mm
    for name, rgb, _, lines in layers:
        doc.layers.add(name, true_color=ezdxf.colors.rgb2int(rgb))
        at = {"layer": name}
        for pts, closed in lines:
            if curves != "lines":
                up = [(x * k, (vec.height - y) * k) for x, y in pts]
                if curves == "splines":
                    parts = [Bezier4P(Vec2.list(c.tolist())) for c in fit.curves_from(up, closed, tol)]
                    space.add_spline(dxfattribs=at).apply_construction_tool(bezier_to_bspline(parts))
                    continue
                arcs = fit.arcs_from(up, closed, tol)
                if arcs[0] == "circle":
                    space.add_circle(arcs[1], arcs[2], dxfattribs=at)
                else:
                    space.add_lwpolyline(arcs, format="xyb", close=closed, dxfattribs=at)
                continue
            pts = LineString(pts).simplify(0.02 / k).coords  # 0.02 mm: far below machine accuracy
            pts = [(x * k, (vec.height - y) * k) for x, y in pts]  # DXF's Y axis points up
            space.add_lwpolyline(pts[:-1] if closed else pts, close=closed, dxfattribs=at)
    doc.saveas(path)
