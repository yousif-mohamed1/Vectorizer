"""Turns dense outline points into clean geometry: whole shapes, lines, curves and corners.

A "loop" is an (n, 2) array of points about 1 px apart, closed, first point not repeated.
A "segment" is an array of 2 points (line) or 4 points (cubic Bezier).
"""
from dataclasses import dataclass, replace

import cv2
import numba
import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.spatial import cKDTree


@dataclass
class Style:
    """How to fit. noise and tolerance are in working pixels."""
    scale: float = 1.0       # working pixels per original pixel; blur and errors grow with it
    smooth: int = 3
    corners: str = "auto"    # "auto", "sharp" or "round"
    radius: float = 0        # px, for "round"
    shapes: bool = True
    fine: bool = False       # fit small shapes more closely

    def for_size(self, size):
        """Small shapes, such as tiny letters, would lose their form with the normal amount of smoothing."""
        if not self.fine:
            return self
        k = min(1, max(0.3, size / (40 * self.scale)))
        return replace(self, scale=self.scale * k, smooth=self.smooth * k)

    @property
    def noise(self):
        return 0.6 + 0.3 * self.smooth + 0.5 * self.scale

    @property
    def tolerance(self):
        return 0.25 + 0.07 * self.smooth + 0.12 * self.scale


def _unit(v):
    return v / max(np.hypot(*v), 1e-9)


def _angle(a, b):
    """Unsigned angle between vectors (rows)."""
    return np.abs(np.arctan2(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0], (a * b).sum(-1)))


def resample(p):
    q = np.vstack([p, p[:1]])
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
    t = np.linspace(0, s[-1], max(8, int(round(s[-1]))), endpoint=False)
    return np.stack([np.interp(t, s, q[:, c]) for c in (0, 1)], 1)


def blur_line(p, sigma):
    """Gaussian smoothing of an open line that keeps both end points."""
    r = min(int(3 * sigma), len(p) - 1)
    if r < 1:
        return p
    k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma ** 2))
    ext = np.pad(p, ((r, r), (0, 0)), "reflect", reflect_type="odd")
    return np.stack([np.convolve(ext[:, c], k / k.sum(), "valid") for c in (0, 1)], 1)


# -------------------------------------------------------------------- curves

def fit_curve(p, t0, t1, tol):
    """Least-squares cubic Beziers through p (Schneider's method), splitting where needed."""
    return list(_fit_curve(np.ascontiguousarray(p, float), np.ascontiguousarray(t0, float),
                           np.ascontiguousarray(t1, float), float(tol)))


@numba.njit(cache=True)
def _fit_curve(p, t0, t1, tol):
    out = np.empty((len(p), 4, 2))
    count = 0
    todo = [(0, len(p) - 1, t0[0], t0[1], t1[0], t1[1])]
    while todo:
        lo, hi, ax, ay, bx, by = todo.pop()
        x0, y0, x3, y3 = p[lo, 0], p[lo, 1], p[hi, 0], p[hi, 1]
        n = hi - lo + 1
        if n < 3:
            h1 = h2 = np.hypot(x3 - x0, y3 - y0) / 3
            fits, worst = True, lo
        else:
            m = min(n, 60)
            pick = np.empty(m, np.int64)
            u = np.zeros(m)
            for k in range(m):
                pick[k] = lo + int(round(k * (n - 1) / (m - 1)))
                if k:
                    u[k] = u[k - 1] + np.hypot(p[pick[k], 0] - p[pick[k - 1], 0], p[pick[k], 1] - p[pick[k - 1], 1])
            size = max(u[-1], 1e-9)
            u /= size
            dot, fits, worst = ax * bx + ay * by, False, lo
            h1 = h2 = size / 3
            for _ in range(4):
                c11 = c12 = c22 = r1 = r2 = 0.0
                for k in range(m):
                    t, v = u[k], 1 - u[k]
                    b1, b2 = 3 * t * v * v, 3 * t * t * v
                    f, g = v ** 3 + b1, b2 + t ** 3
                    rx, ry = p[pick[k], 0] - f * x0 - g * x3, p[pick[k], 1] - f * y0 - g * y3
                    c11 += b1 * b1
                    c12 += b1 * b2 * dot
                    c22 += b2 * b2
                    r1 += b1 * (rx * ax + ry * ay)
                    r2 += b2 * (rx * bx + ry * by)
                det = c11 * c22 - c12 * c12
                h1 = h2 = size / 3
                if det > 1e-9:
                    s1, s2 = (r1 * c22 - r2 * c12) / det, (c11 * r2 - c12 * r1) / det
                    if min(s1, s2) > 0.02 * size and max(s1, s2) < 1.5 * size:
                        h1, h2 = s1, s2
                x1, y1, x2, y2 = x0 + ax * h1, y0 + ay * h1, x3 + bx * h2, y3 + by * h2
                top = -1.0
                for k in range(m):
                    t, v = u[k], 1 - u[k]
                    b0, b1, b2, b3 = v ** 3, 3 * t * v * v, 3 * t * t * v, t ** 3
                    ex = b0 * x0 + b1 * x1 + b2 * x2 + b3 * x3 - p[pick[k], 0]
                    ey = b0 * y0 + b1 * y1 + b2 * y2 + b3 * y3 - p[pick[k], 1]
                    err = ex * ex + ey * ey
                    if err > top:
                        top, worst = err, pick[k]
                    # move t to the closest spot on the curve (one Newton step) for the next round
                    dx = 3 * (v * v * (x1 - x0) + 2 * t * v * (x2 - x1) + t * t * (x3 - x2))
                    dy = 3 * (v * v * (y1 - y0) + 2 * t * v * (y2 - y1) + t * t * (y3 - y2))
                    qx = 6 * (v * (x2 - 2 * x1 + x0) + t * (x3 - 2 * x2 + x1))
                    qy = 6 * (v * (y2 - 2 * y1 + y0) + t * (y3 - 2 * y2 + y1))
                    den = dx * dx + dy * dy + ex * qx + ey * qy
                    if abs(den) > 1e-9:
                        u[k] = min(max(t - (ex * dx + ey * dy) / den, 0.0), 1.0)
                if top <= tol * tol:
                    fits = True
                    break
                if top > 25 * tol * tol:
                    break
        if fits:
            c = out[count]
            c[0, 0], c[0, 1], c[3, 0], c[3, 1] = x0, y0, x3, y3
            c[1, 0], c[1, 1], c[2, 0], c[2, 1] = x0 + ax * h1, y0 + ay * h1, x3 + bx * h2, y3 + by * h2
            count += 1
            continue
        k = min(max(worst, lo + 1), hi - 1)
        m = min(3, k - lo, hi - k)
        tx, ty = p[k - m, 0] - p[k + m, 0], p[k - m, 1] - p[k + m, 1]
        d = max(np.hypot(tx, ty), 1e-9)
        tx, ty = tx / d, ty / d
        todo.append((k, hi, -tx, -ty, bx, by))
        todo.append((lo, k, ax, ay, tx, ty))  # taken first, so pieces come out in order
    return out[:count].copy()


def fit_section(p, style, t0=None, t1=None):
    """Points between two corners -> one line, or a few curves."""
    tol = style.tolerance
    p = blur_line(p, style.noise)
    chord = p[-1] - p[0]
    size = np.hypot(*chord)
    if size > 1e-6:
        off = p - p[0]
        away = np.abs(off[:, 0] * chord[1] - off[:, 1] * chord[0]) / size
        if away.max() < 1.6 * tol and np.sqrt((away ** 2).mean()) < 0.7 * tol:
            return [np.array([p[0], p[-1]])]
    m = min(4, len(p) - 1)
    return fit_curve(p, _unit(p[m] - p[0]) if t0 is None else t0,
                     _unit(p[-1 - m] - p[-1]) if t1 is None else t1, tol)


# ------------------------------------------------------------------- corners

def find_corners(p, style):
    """Returns [(index, exact position)]. The blur at a corner is undone by extending both sides."""
    n, sharp = len(p), style.corners == "sharp"
    arm = min(int(round((2.5 if sharp else 1.5) * style.scale + 3)), n // 6)
    if arm < 2:
        return []
    turn = _angle(p - np.roll(p, arm, 0), np.roll(p, -arm, 0) - p)
    limit = np.radians(30 if sharp else 38 + 3 * style.smooth)
    peaks = np.nonzero((turn > limit) & (turn >= maximum_filter1d(turn, 2 * arm + 1, mode="wrap") - 1e-9))[0]
    gap = min(int(np.ceil(0.75 * style.scale)) + 1, arm - 1)
    found, reach = [], (3.0 if sharp else 1.2) * style.scale + 1.5
    for i in peaks:
        if found and i - found[-1][0] <= arm or found and found[0][0] + n - i <= arm:
            continue
        sides = []
        for sign in (-1, 1):
            s = p[(i + sign * np.arange(gap, gap + arm)) % n]
            mid = s.mean(0)
            sides.append((mid, np.linalg.svd(s - mid, full_matrices=False)[2][0]))
        (a, u), (b, v) = sides
        det, at = u[0] * v[1] - u[1] * v[0], p[i]
        if abs(det) > 0.2:
            x = a + u * ((b - a)[0] * v[1] - (b - a)[1] * v[0]) / det
            if np.hypot(*(x - at)) < reach:
                at = x
        found.append((int(i), at))
    return found


def _sections(p, corners, style):
    """Segments for a closed loop, and which of them start at a corner."""
    n = len(p)
    if not corners:
        k = min(3, n // 4)
        t = _unit(p[k] - p[-k])
        ext = np.vstack([p, p[:1]])
        r = min(int(3 * style.noise), n // 3)
        # smooth across the seam, then cut the loop open
        wrapped = blur_line(np.vstack([p[-r:], ext, p[1:r + 1]]), style.noise)[r:r + n + 1]
        segs = fit_curve(wrapped, t, -t, style.tolerance)
        return segs, [False] * len(segs)
    segs, flags = [], []
    gap = int(np.ceil(0.75 * style.scale)) + 1
    for (i, a), (j, b) in zip(corners, corners[1:] + corners[:1]):
        span = (j - i) % n or n
        inner = p[(i + np.arange(gap, span - gap + 1)) % n] if span > 2 * gap else np.empty((0, 2))
        new = fit_section(np.vstack([a, inner, b]), style)
        segs += new
        flags += [True] + [False] * (len(new) - 1)
    return segs, flags


def _cut(seg, t):
    """Split a segment at t (de Casteljau)."""
    if len(seg) == 2:
        m = seg[0] + (seg[1] - seg[0]) * t
        return np.array([seg[0], m]), np.array([m, seg[1]])
    a, b, c, d = seg
    ab, bc, cd = a + (b - a) * t, b + (c - b) * t, c + (d - c) * t
    abc, bcd = ab + (bc - ab) * t, bc + (cd - bc) * t
    m = abc + (bcd - abc) * t
    return np.array([a, ab, abc, m]), np.array([m, bcd, cd, d])


def points_on(seg, n=24):
    t = np.linspace(0, 1, n + 1)[:, None]
    if len(seg) == 2:
        return seg[0] + (seg[1] - seg[0]) * t
    a, b, c, d = seg
    return (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t ** 2 * c + t ** 3 * d


def _at_length(seg, d):
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(points_on(seg), axis=0).T))])
    return float(np.interp(d, s, np.linspace(0, 1, len(s)))), s[-1]


def round_corners(segs, flags, radius):
    """Replace each flagged corner by an arc that touches both sides."""
    n = len(segs)
    full = [_at_length(s, 0)[1] for s in segs]
    trimmed, arcs = list(segs), {}
    for i in range(n):
        if not flags[i]:
            continue
        before, after = trimmed[i - 1], trimmed[i]
        turn = _angle(_unit(before[-1] - before[-2]), _unit(after[1] - after[0]))
        if turn < 0.2 or turn > 3.0:
            continue
        d = min(radius * np.tan(turn / 2), 0.49 * full[i - 1], 0.49 * full[i])
        if d < 0.05:
            continue
        back, length = _at_length(before[::-1], d)
        trimmed[i - 1] = before = _cut(before, 1 - back)[0]
        trimmed[i] = after = _cut(after, _at_length(after, d)[0])[1]
        h = 4 / 3 * np.tan(turn / 4) * d / np.tan(turn / 2)
        a, b = before[-1], after[0]
        arcs[i] = np.array([a, a + h * _unit(a - before[-2]), b - h * _unit(after[1] - b), b])
    out = []
    for i in range(n):
        out += ([arcs[i]] if i in arcs else []) + [trimmed[i]]
    return out


# -------------------------------------------------------------- whole shapes

@dataclass
class Shape:
    kind: str  # "circle", "ellipse" or "rect"
    center: np.ndarray
    half: np.ndarray  # half width, half height
    angle: float = 0.0
    radius: float = 0.0

    def _turn(self):
        c, s = np.cos(self.angle), np.sin(self.angle)
        return np.array([[c, s], [-s, c]])  # rows: the shape's own axes

    def local(self, p):
        return (p - self.center) @ self._turn().T

    def distance(self, p):
        q = self.local(p)
        if self.kind == "rect":
            d = np.abs(q) - self.half + self.radius
            return np.hypot(*np.maximum(d, 0).T) + np.minimum(d.max(1), 0) - self.radius
        k = np.maximum(np.hypot(*(q / self.half).T), 1e-9)
        return np.hypot(*q.T) * (1 - 1 / k)

    def segments(self):
        a, b = self.half
        if self.kind != "rect":
            k, c = 0.5522847498, np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
            segs = [np.array([c[i], c[i] + k * c[(i + 1) % 4], c[(i + 1) % 4] + k * c[i], c[(i + 1) % 4]]) * self.half
                    for i in range(4)]
        else:
            c = np.array([[-a, -b], [a, -b], [a, b], [-a, b]])
            segs = [np.array([c[i], c[(i + 1) % 4]]) for i in range(4)]
            if self.radius > 0:
                segs = round_corners(segs, [True] * 4, self.radius)
                segs = [s for s in segs if np.hypot(*(s[-1] - s[0])) > 1e-6]
        return [s @ self._turn() + self.center for s in segs]


def _circle(p):
    m = p.mean(0)
    q = p - m
    x = np.linalg.lstsq(np.column_stack([2 * q, np.ones(len(q))]), (q * q).sum(1), rcond=None)[0]
    r = np.sqrt(max(x[2] + x[0] ** 2 + x[1] ** 2, 0))
    return Shape("circle", m + x[:2], np.array([r, r]))


def _ellipse(p):
    (x, y), (w, h), deg = cv2.fitEllipseAMS(p.astype(np.float32))
    if not np.isfinite([x, y, w, h]).all() or min(w, h) < 4 or max(w, h) > 10 * min(w, h):
        return None
    return Shape("ellipse", np.array([x, y]), np.array([w, h]) / 2, np.radians(deg))


def _rect(p, style, full):
    (x, y), (w, h), deg = cv2.minAreaRect(p.astype(np.float32))
    s = Shape("rect", np.array([x, y], float), np.array([w, h], float) / 2, np.radians((deg + 45) % 90 - 45))
    if abs(((deg + 45) % 90 - 45) - deg) % 180 > 45:
        s.half = s.half[::-1].copy()
    if s.half.min() < 2 or full and cv2.contourArea(p.astype(np.float32)) < 3 * s.half.prod():
        return None  # fills less than 3/4 of its box
    for _ in range(3):  # straighten it using only the middle part of each side
        q, slopes, weights, edge = s.local(p), [], [], np.zeros((2, 2))
        for axis in (0, 1):
            for k, sign in enumerate((-1, 1)):
                on = (np.abs(q[:, 1 - axis]) < 0.6 * s.half[1 - axis]) & (np.abs(q[:, axis] - sign * s.half[axis]) < 0.25 * s.half.min() + 2)
                edge[axis, k] = sign * s.half[axis]
                if on.sum() >= 4:
                    along, off = q[on, 1 - axis], q[on, axis]
                    edge[axis, k] = off.mean()
                    if np.ptp(along) > 3:
                        slopes.append(np.polyfit(along, off, 1)[0] * (1 if axis else -1))
                        weights.append(np.ptp(along) ** 2)
        s.center = s.center + edge.mean(1) @ s._turn()
        s.half = np.maximum(np.ptp(edge, axis=1) / 2, 1)
        if slopes:
            s.angle += np.arctan(np.average(slopes, weights=weights))
    quarter = round(s.angle / (np.pi / 2)) * np.pi / 2
    if abs(np.sin(s.angle - quarter)) * s.half.max() < 0.4 * style.scale + 0.2:
        s.angle = quarter
    options = np.linspace(0, s.half.min(), 41)
    costs = []
    for s.radius in options:
        costs.append((s.distance(p) ** 2).mean())
    s.radius = float(options[int(np.argmin(costs))])
    if s.radius < 1.3 * style.scale + 1:
        s.radius = 0.0  # that is only the blur of the pixels
    return s


def match_shape(p, style, corners, full=True):
    """The simplest whole shape within a fraction of a pixel of all points, or None."""
    if len(p) < 16:
        return None
    size = np.ptp(p, axis=0).max()
    worst_ok = min(0.45 * style.scale + 0.55, 0.05 * size + 0.4)
    found = []
    for make, penalty in ((_circle, 1.0), (lambda q: _rect(q, style, full), 1.2), (_ellipse, 1.4)):
        s = make(p)
        if s is None or len(corners) > (8 if s.kind == "rect" else 0):
            continue
        d = np.abs(s.distance(p))
        if s.kind == "rect" and not s.radius:  # blurred corners never reach a sharp corner
            d = d[(s.half - np.abs(s.local(p)) > 1.2 * style.scale + 1).any(1)]
        if len(d) and s.half.max() < 2 * size and d.max() < worst_ok:
            found.append(((np.sqrt((d * d).mean()) + 0.05) * penalty, s))
    if not found:
        return None
    s = min(found, key=lambda f: f[0])[1]
    if s.kind == "rect" and s.radius < 0.8 * s.half.min():  # leave pill shapes alone
        if style.corners == "sharp":
            s.radius = 0.0
        elif style.corners == "round":
            s.radius = float(min(style.radius, s.half.min()))
    return s


# --------------------------------------------------------------------- loops

def close_to(a, b, limit):
    """True if nearly every point of a lies within limit of b."""
    return np.mean(cKDTree(b).query(a, distance_upper_bound=limit)[0] < limit) > 0.98


def flip(x, axis, at):
    out = np.array(x, float)
    out[..., axis] = 2 * at - out[..., axis]
    return out


def flip_segments(segs, axis, at):
    return [flip(s, axis, at)[::-1] for s in reversed(segs)]


def _mirrored_half(p, corners, style, axis, at):
    """Fit one side of the mirror line and copy it to the other. None if the loop is not suited."""
    s, n = p[:, axis] - at, len(p)
    cross = np.nonzero((s < 0) != (np.roll(s, -1) < 0))[0]
    if len(cross) != 2:
        return None
    i, j = cross if s[(cross[0] + 1) % n] < 0 else cross[::-1]  # i -> j runs along the negative side
    near = int(round(1.5 * style.scale + 3))
    ends = []
    for k in (i, j):
        hit = next((c for c in corners if min((c[0] - k) % n, (k - c[0]) % n) <= near), None)
        x = p[k] + (p[(k + 1) % n] - p[k]) * (s[k] / (s[k] - s[(k + 1) % n]))
        if hit:
            x = np.array(hit[1])
        x[axis] = at
        ends.append((x, hit is not None))
    span, gap = (j - i) % n, int(np.ceil(0.75 * style.scale)) + 1
    marks = [(0, *ends[0])]
    marks += sorted(((c[0] - i) % n, c[1], True) for c in corners if near < (c[0] - i) % n < span - near)
    marks.append((span, *ends[1]))
    normal = np.zeros(2)
    normal[axis] = -1.0  # the outline leaves and meets the mirror line at a right angle
    segs, flags = [], []
    for (a, pa, ca), (b, pb, cb) in zip(marks, marks[1:]):
        lo, hi = a + (gap if ca else 1), b - (gap if cb else 1)
        inner = p[(i + np.arange(lo, hi + 1)) % n] if hi > lo else np.empty((0, 2))
        new = fit_section(np.vstack([pa, inner, pb]), style, None if ca else normal, None if cb else normal)
        segs += new
        flags += [ca] + [False] * (len(new) - 1)
    back = flip_segments(segs, axis, at)
    # the corner flag sits on the segment that starts there, so shift it when reversing
    return segs + back, flags + [ends[1][1]] + flags[1:][::-1]


def fit_loop(p, style, visible=None, covered=None, mirror=None):
    """Returns (segments, kind). visible: which points are real edges rather than hidden under another
    shape. covered(points): is that place hidden? mirror: (axis, position) if this loop is symmetric."""
    corners = find_corners(p, style)
    if style.shapes:
        real = p if visible is None or visible.all() else p[visible]
        hidden = len(real) < len(p)
        shape = match_shape(real, style, [c for c in corners if visible is None or visible[c[0]]] if not hidden else [], not hidden)
        if shape and hidden:
            # A partly hidden shape may be completed, but only underneath what hides it.
            line = np.vstack([points_on(s) for s in shape.segments()])
            near = cKDTree(real).query(line)[0] < 1.5 * style.scale + 1.5
            length = sum(np.hypot(*np.diff(points_on(s), axis=0).T).sum() for s in shape.segments())
            if len(real) < 0.5 * length or not (near | covered(line)).all():
                shape = None
        if shape and mirror:
            straight = abs(np.sin(2 * shape.angle)) < 1e-6 or shape.kind == "circle"
            if straight:
                shape.center[mirror[0]] = mirror[1]
            else:
                shape = None
        if shape:
            return shape.segments(), shape.kind
    done = _mirrored_half(p, corners, style, *mirror) if mirror else None
    segs, flags = done or _sections(p, corners, style)
    if style.corners == "round" and style.radius > 0:
        segs = round_corners(segs, flags, style.radius)
    return segs, "mirrored" if done else "curve"


# ------------------------------------------------- polylines -> arcs, splines

def arcs_from(p, closed, tol):
    """Polyline -> ("circle", center, radius) or [(x, y, bulge)], as DXF polylines store arcs.
    Y has to point up. Every arc stays within tol of the polyline."""
    p = np.asarray(p, float)
    if closed and len(p) > 12:
        c = _circle(p[:-1])
        mids = (p[1:] + p[:-1]) / 2
        if np.abs(c.distance(np.vstack([p, mids]))).max() < 1.5 * tol:
            return "circle", c.center, c.half[0]
    out, i, n = [], 0, len(p)
    if closed and n > 3:  # begin at the sharpest corner, so that no arc has to bend around it
        q = p[:-1]
        k = int(_angle(q - np.roll(q, 1, 0), np.roll(q, -1, 0) - q).argmax())
        p = np.vstack([q[k:], q[:k], q[k:k + 1]])
    while i < n - 1:
        best, j, misses = (i + 1, 0.0), i + 2, 0
        while j < n and misses < 3:
            b = _bulge(p[i:j + 1], tol)
            if b is None:
                misses += 1
            else:
                best, misses = (j, b), 0
            j += 1
        out.append((*p[i], best[1]))
        i = best[0]
    return out if closed else out + [(*p[-1], 0.0)]


def _bulge(q, tol):
    """The arc from q[0] to q[-1] that follows q, as a DXF bulge. None if q is not an arc."""
    a, b = q[0], q[-1]
    chord = b - a
    size = np.hypot(*chord)
    if size < 1e-9:
        return None
    test = np.vstack([q[1:-1], (q[1:] + q[:-1]) / 2])
    side = (chord[0] * (test[:, 1] - a[1]) - chord[1] * (test[:, 0] - a[0])) / size
    along = (test - a) @ chord / size
    if np.abs(side).max() < tol and along.min() > -tol and along.max() < size + tol:
        return 0.0
    inner = q[1:-1]
    k = inner[len(inner) // 3: max(len(inner) - len(inner) // 3, len(inner) // 3 + 1)]
    left = chord[0] * (k[:, 1] - a[1]) - chord[1] * (k[:, 0] - a[0])
    v = float(np.median(np.tan((np.pi - _angle(a - k, b - k)) / 2) * -np.sign(left)))
    if not 1e-6 < abs(v) <= 1:
        return None
    radius = size * (1 + v * v) / (4 * abs(v))
    normal = np.array([-chord[1], chord[0]]) / size
    center = (a + b) / 2 + normal * np.sign(v) * (radius - abs(v) * size / 2)
    ok = np.abs(np.hypot(*(test - center).T) - radius).max() < tol and (side * -np.sign(v)).min() > -tol
    return v if ok else None


def curves_from(p, closed, tol):
    """Polyline -> cubic Beziers, keeping its corners."""
    p = np.asarray(p, float)
    q = p[:-1] if closed else p
    turn = _angle(q - np.roll(q, 1, 0), np.roll(q, -1, 0) - q) > np.radians(25)
    if closed:
        k = int(np.argmax(turn))
        p, turn = np.vstack([q[k:], q[:k], q[k:k + 1]]), np.roll(turn, -k)
        cuts = [0, *(np.nonzero(turn[1:])[0] + 1), len(p) - 1]
        seam = None if turn[0] else _unit(p[1] - p[-2])
    else:
        cuts = [0, *(np.nonzero(turn[1:-1])[0] + 1), len(p) - 1]
        seam = None
    out = []
    for a, b in zip(cuts, cuts[1:]):
        s = p[a:b + 1]
        if len(s) == 2:
            out.append(s[0] + (s[1] - s[0]) * np.linspace(0, 1, 4)[:, None])
            continue
        dense = np.vstack([np.linspace(u, v, 4)[:-1] for u, v in zip(s, s[1:])] + [s[-1:]])
        t0 = seam if seam is not None and a == 0 else _unit(s[1] - s[0])
        t1 = -seam if seam is not None and b == len(p) - 1 else _unit(s[-2] - s[-1])
        out += fit_curve(dense, t0, t1, tol)
    return out


def to_path(segs, closed=True):
    out = [("M", tuple(segs[0][0].tolist()))]
    for s in segs:
        out.append(("L" if len(s) == 2 else "C", *(tuple(q) for q in s[1:].tolist())))
    return out + [("Z",)] if closed else out
