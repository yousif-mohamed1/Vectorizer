"""Raster -> vector engine. No GUI code here.

load_image -> segment (pixels to a label map + palette) -> trace (label map to curves)
-> visible_regions (non-overlapping polygons, used for cutting and ink layers)
"""
from dataclasses import dataclass, field

import cv2
import numpy as np
import shapely
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.ops import linemerge, unary_union
from skimage.measure import find_contours
from skimage.morphology import skeletonize

import fit

PRESETS = {  # speck: ignore spots below this many pixels across; shapes, subpixel: see trace()
    "Logo / icon": dict(colors=8, denoise=1, smooth=3, speck=1, shapes=True, subpixel=True),
    "Line art": dict(colors=2, denoise=1, smooth=2, speck=4, shapes=True, subpixel=True),
    "Illustration": dict(colors=16, denoise=2, smooth=3, speck=4, shapes=True, subpixel=True),
    "Photo": dict(colors=12, denoise=5, smooth=4, speck=6, shapes=False, subpixel=False),
}


@dataclass
class Segmentation:
    labels: np.ndarray  # int16 label per pixel, -1 = transparent
    palette: list       # (r, g, b) per label
    scale: float        # working pixels per original pixel
    image: np.ndarray   # RGBA at working size, used to place edges between pixels
    paper: int = -1     # label that is blank paper (line art only)
    behind: object = None  # Segmentation of the removed background, so that parts can be brought back
    fine: bool = False     # treat thin strokes and small shapes with extra care


@dataclass
class Layer:
    label: int
    color: tuple
    paths: list = field(default_factory=list)  # each: [("M", p), ("L", p), ("C", a, b, p), ("Z",)]
    stroke: float = 0                          # 0 = filled shape, otherwise line width
    cap: str = "round"                         # line ends: "round" or "butt"
    shapes: list = field(default_factory=list) # polygon of each path, only for shapes lying side by side


@dataclass
class Vector:
    width: int
    height: int
    layers: list  # bottom to top
    labels: np.ndarray = None                  # final label per pixel, to find what was clicked
    behind: np.ndarray = None                  # the same for the removed background
    found: dict = field(default_factory=dict)  # how many circles, rects, mirrored outlines...

    def counts(self):
        paths = [p for l in self.layers for p in l.paths]
        return len(paths), sum(c[0] != "Z" for p in paths for c in p)


def load_image(path):
    """Returns an RGBA uint8 array. Reads via bytes so non-English Windows paths work."""
    raw = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError("This file is not an image I can read.")
    if raw.dtype == np.uint16:
        raw = (raw / 257).astype(np.uint8)
    elif raw.dtype != np.uint8:
        raise ValueError("Unsupported image bit depth.")
    if raw.ndim == 3 and raw.shape[2] == 4:
        return cv2.cvtColor(raw, cv2.COLOR_BGRA2RGBA)
    # decode again in color mode: this one applies the camera's rotation tag
    bgr = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)


def remove_background(rgba):
    """AI background removal. Downloads its model (~170 MB) on first use."""
    from rembg import new_session, remove  # slow import, only when needed
    global _session
    if "_session" not in globals():
        _session = new_session("isnet-general-use")
    mask = np.asarray(remove(rgba[..., :3], session=_session, only_mask=True))
    out = rgba.copy()
    out[..., 3] = np.minimum(out[..., 3], mask)
    return out


# ---------------------------------------------------------------- segmentation

def _lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def _make_palette(lab, flat, inside, k):
    """Weighted k-means over color bins. Deterministic. Returns Lab centers."""
    px, w = lab[inside], np.where(flat[inside], 1.0, 0.05)
    b = np.round(px / 3).astype(np.int32) + (0, 60, 60)
    code = (b[:, 0] * 128 + b[:, 1]) * 128 + b[:, 2]
    inv = (np.cumsum(np.bincount(code) > 0) - 1)[code]
    weight = np.bincount(inv, w)
    pts = np.stack([np.bincount(inv, w * px[:, c]) for c in range(3)], 1) / weight[:, None]
    soft = np.sqrt(weight)  # so small accent colors are not drowned out
    centers = [pts[weight.argmax()]]
    dist = np.full(len(pts), np.inf)
    while len(centers) < min(k, len(pts)):
        dist = np.minimum(dist, ((pts - centers[-1]) ** 2).sum(1))
        centers.append(pts[(dist * soft).argmax()])
    centers = np.array(centers)
    for _ in range(25):
        near = ((pts[:, None] - centers[None]) ** 2).sum(2).argmin(1)
        for i in range(len(centers)):
            m = near == i
            if m.any():
                centers[i] = np.average(pts[m], axis=0, weights=soft[m])
    near = ((pts[:, None] - centers[None]) ** 2).sum(2).argmin(1)
    mass = np.bincount(near, weight, len(centers))
    # Biggest first. Skip near-duplicates, and skip rare colors that are just the
    # blur between two bigger ones (anti-aliased edges).
    keep = []
    for i in np.argsort(-mass):
        c = centers[i]
        if mass[i] == 0 or any(np.linalg.norm(c - centers[j]) < 7 for j in keep):
            continue
        if mass[i] < 0.004 * mass.sum() and _is_blend(c, [centers[j] for j in keep]):
            continue
        keep.append(i)
    return centers[keep].astype(np.float32)


def _is_blend(c, others):
    for i, a in enumerate(others):
        for b in others[i + 1:]:
            t = np.dot(c - a, b - a) / np.dot(b - a, b - a)
            if 0.05 < t < 0.95 and np.linalg.norm(a + t * (b - a) - c) < 12:
                return True
    return False


def _working_size(rgba, fine=False, quick=False):
    """Enlarge small images so curves have something to follow; shrink huge ones.
    fine: for logos, whose small letters need more room."""
    target, most = (500, 750) if quick else (3200, 3200) if fine else (1600, 2400)
    big = max(rgba.shape[:2])
    scale = min(4.0, target / big) if big < target else min(1.0, most / big)
    if scale == 1:
        return rgba, 1.0
    size = [max(1, round(n * scale)) for n in (rgba.shape[1], rgba.shape[0])]
    if scale < 1 or not fine:
        return cv2.resize(rgba, size, interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA), scale
    # cubic enlarging overshoots next to edges, which would invent colors: stay within the neighbours
    box = np.ones((3, 3), np.uint8)
    low, high = (cv2.resize(f(rgba, box), size, interpolation=cv2.INTER_LINEAR) for f in (cv2.erode, cv2.dilate))
    return np.clip(cv2.resize(rgba, size, interpolation=cv2.INTER_CUBIC), low, high), scale


def plain_color(rgba, share=0.8):
    """The color of a plain background, or None if too little of the picture's edge has one color."""
    edge = np.concatenate([rgba[0], rgba[-1], rgba[:, 0], rgba[:, -1]])
    edge = edge[edge[:, 3] > 127][:, :3]
    if not len(edge):
        return None
    bins, n = np.unique(edge // 16, axis=0, return_counts=True)
    common = np.median(edge[(edge // 16 == bins[n.argmax()]).all(1)], axis=0)
    near = np.linalg.norm(_lab(edge[None])[0] - _lab(common[None, None])[0, 0], axis=1) < 10
    if near.mean() < share:
        return None
    return tuple(int(v) for v in np.median(edge[near], axis=0))


def segment_plain(image, color, inside, kind, colors, denoise):
    """Segment a picture and leave out its plain background. Working with whole colors, not with a mask,
    keeps the edges clean. inside: also leave out areas that do not touch the edge of the picture."""
    seg = segment(image, kind, colors, denoise)
    away = np.linalg.norm(_lab(np.array([seg.palette]))[0] - _lab(np.array([[color]]))[0, 0], axis=1)
    back = np.isin(seg.labels, np.nonzero(away <= max(8, away.min() + 0.01))[0])
    if not inside:
        _, cc = cv2.connectedComponents(back.astype(np.uint8), connectivity=4)
        back &= np.isin(cc, np.concatenate([cc[0], cc[-1], cc[:, 0], cc[:, -1]]))
    front = seg.labels.copy()
    front[back] = -1
    used = np.unique(front[front >= 0])
    if not len(used):
        raise ValueError("The whole picture has the color of the background.")
    table = np.full(len(seg.palette) + 1, -1, np.int16)  # index 0 is label -1
    table[used + 1] = np.arange(len(used))
    return Segmentation(table[front + 1], [seg.palette[i] for i in used], seg.scale, seg.image,
                        int(table[seg.paper + 1]),
                        Segmentation(np.where(back, 0, -1).astype(np.int16), [tuple(color)], seg.scale, seg.image),
                        seg.fine)


def segment_cutout(image, cutout, kind, colors, denoise):
    """Segment a picture without its background, and the background separately."""
    seg = segment(cutout, kind, colors, denoise)
    rest = image.copy()
    rest[cutout[..., 3] > 127, 3] = 0
    if (rest[..., 3] > 127).any():
        seg.behind = segment(rest, kind, colors, denoise)
    return seg


def segment(rgba, kind="Illustration", colors=16, denoise=2, quick=False):
    fine = kind == "Logo / icon"
    clear = rgba[..., 3] < 8
    if clear.any() and not clear.all():
        # Transparent pixels often hide black; give them the nearest real color so it cannot bleed in.
        _, idx = cv2.distanceTransformWithLabels(clear.astype(np.uint8), cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
        lookup = np.zeros((idx.max() + 1, 3), np.uint8)
        lookup[idx[~clear]] = rgba[~clear][:, :3]
        rgba = np.dstack([lookup[idx], rgba[..., 3]])
    rgba, scale = _working_size(rgba, fine, quick)
    rgb, inside = rgba[..., :3].copy(), rgba[..., 3] > 127
    if not inside.any():
        raise ValueError("The image is completely transparent.")
    if kind == "Line art":
        return _segment_lines(rgb, inside, scale, denoise, rgba)
    for _ in range((denoise + 2) // 3):
        rgb = cv2.bilateralFilter(rgb, 9, 12 + denoise * 8, 2 + denoise / 2)
    lab = _lab(rgb)
    grad = cv2.morphologyEx(lab, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).max(2)
    flat = grad < 4
    pal = _make_palette(lab, flat, inside, colors)
    if fine:
        pal = _drop_edge_colors(lab, pal, inside, rgb, scale)

    reach = 2 * int(np.ceil(scale)) + 1
    window = np.ones((reach, reach), np.uint8)
    best = np.full(lab.shape[:2], np.inf, np.float32)
    labels = np.zeros(lab.shape[:2], np.int16)
    nearest = np.full_like(best, np.inf)
    for c in pal:
        nearest = np.minimum(nearest, ((lab - c) ** 2).sum(2))
    for i, c in enumerate(pal):
        d = ((lab - c) ** 2).sum(2)
        if kind != "Photo":
            # A blurry edge pixel may only take a color that really exists next to it.
            solid = ((d == nearest) & (flat | (d < 36))).astype(np.uint8)
            d = np.where(cv2.dilate(solid, window) > 0, d, d + 1e6)
        m = d < best
        best[m], labels[m] = d[m], i
    if fine:
        labels = _draw_thin_lines(labels, rgba[..., :3], scale)
    labels[~inside] = -1
    return _compact(labels, rgb, scale, rgba, fine)


def _core_color(rgb, mask):
    """The color in the middle of an area, away from its blurred edges, and how deep the area is in pixels."""
    if not mask.any():
        return np.zeros(3, np.float32), 0
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    cut = mask[y:y + h, x:x + w]
    d = cv2.distanceTransform(np.pad(cut, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
    depth = np.percentile(d[cut], 95)
    return np.median(rgb[y:y + h, x:x + w][d >= 0.8 * depth], axis=0).astype(np.float32), depth


def _drop_edge_colors(lab, pal, inside, rgb, scale):
    """Leave out colors that only exist where two real colors melt into each other along a soft edge."""
    if len(pal) < 3:
        return pal
    near = np.argmin([((lab - c) ** 2).sum(2) for c in pal], axis=0)
    near[~inside] = -1
    deep, mids = [], []
    for i in range(len(pal)):
        m = near == i
        mid, depth = _core_color(rgb, m)
        mids.append(mid)
        deep.append(depth > 3 * scale)
    w = 2 * int(np.ceil(2 * scale)) + 1
    gone = set()
    for a in range(len(pal)):
        for b in range(a + 1, len(pal)):
            v = mids[b] - mids[a]
            if (v ** 2).sum() < 900 or a in gone or b in gone:
                continue
            between = []
            for c in range(len(pal)):
                t = np.dot(mids[c] - mids[a], v) / np.dot(v, v)
                if c not in (a, b) and not deep[c] and 0.08 < t < 0.92 and np.linalg.norm(mids[a] + t * v - mids[c]) < 25:
                    between.append(c)
            if not between:
                continue
            m = np.isin(near, between)  # do these pixels lie on a slope, with more of a on one side, of b on the other?
            part = np.clip((rgb.astype(np.float32) - mids[a]) @ v / np.dot(v, v), 0, 1).astype(np.float32)
            box = np.ones((w, w), np.uint8)
            slope = (cv2.dilate(part, box) > part + 0.15)[m] & (cv2.erode(part, box) < part - 0.15)[m]
            if slope.mean() > (0.6 if len(between) == 1 else 0.2):
                gone |= set(between)
    return np.delete(pal, sorted(gone), axis=0)


def _draw_thin_lines(labels, rgb, scale):
    """A line thinner than about a pixel is only a faint mix with its ground, so it gets the color of the
    ground. Find such lines as ridges and lower the share of color they need, until each line gets the width
    that its total amount of color stands for. So its outline still follows the real pixels."""
    n = np.bincount(labels.ravel())
    ground = int(n.argmax())
    pick = lambda i: _core_color(rgb, labels == i)[0]
    base, out = pick(ground), labels.copy()
    others = [i for i in np.nonzero(n)[0] if i != ground]
    inks = {i: pick(i) - base for i in others}
    diff = rgb.astype(np.float32) - base
    for i in others:
        power = float((inks[i] ** 2).sum())
        if power < 900:
            continue
        part = diff @ inks[i] / power  # how much of this color is in each pixel, 0 to 1
        off = np.linalg.norm(diff - part[..., None] * inks[i], axis=2) if len(others) > 1 else 0
        part = np.clip(part, 0, 1.2).astype(np.float32)
        clean = off < 0.35 * part * np.sqrt(power) + 6
        line = _lost_lines(part, clean & (labels == ground) | (labels == i), labels == ground, scale)
        gap = _lost_lines(1 - part, (labels == i) | (labels == ground), labels == i, scale)  # thin gaps, such as the hole in an e
        out[line & (labels == ground)] = i
        out[gap & (labels == i)] = ground
    return out


def _lost_lines(part, allowed, lost, scale):
    """Where thin lines are that need a lower level than half of the full color."""
    line, width, level = _ridges(part, scale)
    line &= allowed
    _, cc, stats, _ = cv2.connectedComponentsWithStats(line.astype(np.uint8), connectivity=8)
    line &= (stats[:, [cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT]].max(1) >= 1.5 * scale)[cc]
    k = 2 * int(np.ceil(scale)) + 1
    line &= cv2.dilate((line & lost).astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    if not line.any():
        return line
    far, idx = cv2.distanceTransformWithLabels((~line).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    of_line = np.zeros((idx.max() + 1, 2), np.float32)  # every pixel uses the values of the nearest line pixel
    of_line[idx[line]] = np.stack([width[line], level[line]], 1)
    near = of_line[idx]
    return (far <= near[..., 0] / 2 + 1) & (part >= near[..., 1])


THIN = 0.8


def _ridges(part, scale):
    """Center lines of thin bright lines, their widths, and the value at that width."""
    sigma = 0.7 * scale
    soft = cv2.GaussianBlur(part, (0, 0), sigma)
    d = lambda a, b: cv2.Sobel(soft, cv2.CV_32F, a, b, ksize=3, scale=1 / 4 if a + b == 2 and a * b else 1 / 4)
    xx, yy, xy = d(2, 0), d(0, 2), d(1, 1)
    mean, root = (xx + yy) / 2, np.sqrt(((xx - yy) / 2) ** 2 + xy ** 2)
    bend = (root - mean) * sigma ** 2  # strongest downward bend, and the direction of it:
    angle = 0.5 * np.arctan2(2 * xy, xx - yy) + np.pi / 2
    nx, ny = np.cos(angle), np.sin(angle)
    y, x = np.nonzero(bend > 0.05)
    out, width, level = np.zeros(part.shape, bool), np.zeros(part.shape, np.float32), np.zeros(part.shape, np.float32)
    if not len(x):
        return out, width, level
    nx, ny = nx[y, x], ny[y, x]

    def at(grid, t):
        px, py = (x + t * nx).astype(np.float32), (y + t * ny).astype(np.float32)
        return np.concatenate([cv2.remap(grid, a[:, None], b[:, None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]
                               for a, b in zip(np.array_split(px, len(px) // 30000 + 1), np.array_split(py, len(px) // 30000 + 1))])

    here = soft[y, x]
    top = (here >= at(soft, 1)) & (here >= at(soft, -1)) & (part[y, x] > 0.15)
    x, y, nx, ny = x[top], y[top], nx[top], ny[top]
    if not len(x):
        return out, width, level
    reach = 1.5 * scale
    steps = np.linspace(-reach, reach, 2 * int(np.ceil(reach)) + 1)
    across = np.stack([at(part, t) for t in steps])
    middle = len(steps) // 2
    sides = np.maximum(across[:middle + 1].min(0), across[middle:].min(0))
    out[y, x] = sides < THIN * across[middle]  # it has to fade on both sides: the edge of a large shape does not
    wide = np.clip(np.clip(across, 0, 1).mean(0) * 2 * reach, 0.6 * scale, 2 * scale)
    width[y, x] = wide
    level[y, x] = np.clip((at(part, wide / 2) + at(part, -wide / 2)) / 2, 0.12, 0.5)
    return out, width, level


def _compact(labels, rgb, scale, image, fine):
    """Drop unused labels, sort by area, and use the real median color of each."""
    used, n = np.unique(labels[labels >= 0], return_counts=True)
    out, palette = np.full_like(labels, -1), []
    for new, old in enumerate(used[np.argsort(-n)]):
        m = labels == old
        out[m] = new
        palette.append(tuple(int(v) for v in (_core_color(rgb, m)[0] if fine else np.median(rgb[m], axis=0))))
    return Segmentation(out, palette, scale, image, fine=fine)


def _segment_lines(rgb, inside, scale, denoise, image):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g[~inside] = 255
    if np.median(g[inside]) < 110:  # light lines on a dark ground
        g = np.where(inside, 255 - g, 255).astype(np.uint8)
    if denoise:
        g = cv2.GaussianBlur(g, (0, 0), 0.4 * denoise)
    # flatten uneven lighting from phone photos and scans
    small = cv2.resize(g, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA)
    k = max(3, min(small.shape) // 6 | 1)
    paper = cv2.GaussianBlur(cv2.dilate(small, np.ones((k, k), np.uint8)), (0, 0), k / 2)
    paper = cv2.resize(paper, (g.shape[1], g.shape[0]))
    g = cv2.divide(g, np.maximum(paper, 1), scale=255)
    t, _ = cv2.threshold(g[inside], 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    ink = (g <= t) & inside
    labels = np.where(ink, 0, 1).astype(np.int16)
    labels[~inside] = -1
    color = lambda m, d: tuple(int(v) for v in np.median(rgb[m], axis=0)) if m.any() else d
    return Segmentation(labels, [color(ink, (0, 0, 0)), color(labels == 1, (255, 255, 255))], scale, image, paper=1)


# --------------------------------------------------------------------- tracing

LIGHT = 0.7  # px, a blur that leaves even thin strokes whole


def _blur_labels(labels, used, sigma):
    """Smoothing all colors together keeps their borders shared."""
    best, out = np.full(labels.shape, -1, np.float32), labels.copy()
    for i in used:
        b = cv2.GaussianBlur((labels == i).astype(np.float32), (0, 0), sigma)
        m = b > best
        best[m], out[m] = b[m], i
    return out


def _thin_strokes(labels, used, sigma):
    """Where long strokes are that a blur of this size would break."""
    r = int(np.ceil(1.3 * sigma))
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    found = np.zeros(labels.shape, np.uint8)
    for i in used:
        m = (labels == i).astype(np.uint8)
        _, cc, stats, _ = cv2.connectedComponentsWithStats(m & ~cv2.morphologyEx(m, cv2.MORPH_OPEN, disc), connectivity=8)
        long = stats[:, [cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT]].max(1) > 4 * r
        long[0] = False
        found |= long[cc].astype(np.uint8)
    return cv2.dilate(found, disc) > 0


def _clean(labels, smooth, speck_area, fine=False):
    used = [int(i) for i in np.unique(labels) if i >= 0]
    solid = labels >= 0
    if smooth and len(used):
        everything, plain = used + ([-1] if not solid.all() else []), labels
        labels = _blur_labels(plain, everything, 0.35 * smooth)
        if 0.35 * smooth > LIGHT:  # strong smoothing would wipe out thin strokes: treat those gently
            thin = _thin_strokes(plain, everything, 0.35 * smooth)
            if thin.any():
                labels = np.where(thin, _blur_labels(plain, everything, LIGHT), labels)
    if speck_area > 1:
        bad = np.zeros(labels.shape, bool)
        for i in np.unique(labels):
            _, cc, stats, _ = cv2.connectedComponentsWithStats((labels == i).astype(np.uint8), connectivity=4)
            long = stats[:, [cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT]].max(1) > 2 * np.sqrt(speck_area)
            tiny = (stats[:, cv2.CC_STAT_AREA] < speck_area) & ~(long & fine)  # a thin stroke is no speck
            tiny[0] = False
            bad |= tiny[cc]
        if bad.any() and not bad.all():  # give specks the color of the nearest good pixel
            _, idx = cv2.distanceTransformWithLabels(bad.astype(np.uint8), cv2.DIST_L2, 5,
                                                     labelType=cv2.DIST_LABEL_PIXEL)
            lookup = np.zeros(idx.max() + 1, labels.dtype)
            lookup[idx[~bad]] = labels[~bad]
            labels = lookup[idx]
    return labels


def piece_at(labels, x, y):
    """Mask of the single connected shape at a pixel, or None on empty ground."""
    h, w = labels.shape
    if not (0 <= x < w and 0 <= y < h) or labels[y, x] < 0:
        return None
    _, cc = cv2.connectedComponents((labels == labels[y, x]).astype(np.uint8), connectivity=4)
    return cc == cc[y, x]


def _edit_pieces(labels, edits, table, behind=None, reach=2):
    """edits: [(x, y, what)], what = a label, "delete", "merge" (into the neighbour it touches most),
    ("restore", label) for one removed background area, or ("restore all", label) for its whole color."""
    for x, y, what in edits:
        if isinstance(what, tuple):
            back = piece_at(behind, x, y) if what[0] == "restore" else behind == behind[y, x]
            # grow it a little, to close the seam left by smoothing the two parts separately
            near = cv2.dilate(back.astype(np.uint8), np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)) > 0
            labels[(labels < 0) & (back | near & (behind < 0))] = table[what[1] + 1]
            continue
        piece = piece_at(labels, x, y)
        if piece is None:
            continue
        new = -1
        if what == "merge":
            ring = labels[(cv2.dilate(piece.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~piece]
            ring = ring[ring >= 0]
            if not len(ring):
                continue
            new = np.bincount(ring).argmax()
        elif what != "delete":
            new = table[what + 1]
        labels[piece] = new
    return labels


def trace(seg, smooth=3, speck=4, centerline=False, recolor=None, merge=None, hidden=(), edits=(),
          shapes=True, subpixel=True, corners="auto", radius=0, symmetry=False):
    """recolor: {label: rgb}, merge: {label: target label}, hidden: labels to leave out,
    edits: changes to single shapes (see _edit_pieces), corners: auto, sharp or round,
    radius: in original pixels, symmetry: make mirrored halves match exactly."""
    table = np.arange(-1, len(seg.palette), dtype=np.int16)  # index 0 is label -1
    for i in range(len(seg.palette)):
        j = i
        while merge and j in merge:
            j = merge[j]
        table[i + 1] = -1 if j in hidden else j
    labels = _clean(table[seg.labels + 1], smooth, (speck * seg.scale) ** 2, seg.fine)
    behind = None
    if seg.behind is not None:
        behind = _clean(seg.behind.labels, smooth, (speck * seg.scale) ** 2, seg.fine)
    labels = _edit_pieces(labels, edits, table, behind, 2 + int(np.ceil(seg.scale)))
    h, w = labels.shape
    ids, n = np.unique(labels[labels >= 0], return_counts=True)
    order = [int(i) for i in ids[np.argsort(-n)]]  # big areas at the bottom, details on top
    color = lambda i: (recolor or {}).get(i, seg.palette[i])
    if centerline:
        layers = []
        for i in order:
            paths, width = _centerlines(labels == i, smooth)
            if paths:
                layers.append(Layer(i, color(i), paths, width))
        return Vector(w, h, layers, labels, behind)

    rank = np.full(len(seg.palette) + 1, -1)
    for r, i in enumerate(order):
        rank[i + 1] = r
    rank = rank[labels + 1]
    reach = 3 + int(np.ceil(seg.scale))
    tuck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
    image = seg.image.astype(np.float32) if subpixel else None
    outlines = []
    for r in range(len(order)):
        own = rank == r
        # Tuck each color slightly under the ones above it, so no background shows through.
        mask = own | ((cv2.dilate(own.astype(np.uint8), tuck) > 0) & (rank > r))
        # A hole that is completely covered from above needs no outline at all.
        _, cc = cv2.connectedComponents((~mask).astype(np.uint8), connectivity=8)
        seen = np.zeros(cc.max() + 1, bool)
        seen[cc[rank < r]] = True
        mask |= ~seen[cc]
        outlines.append(_outlines(mask, rank, r, image, max(1.0, seg.scale)))

    style = fit.Style(max(1.0, seg.scale), smooth, corners, radius * seg.scale, shapes, seg.fine)
    mirror = _find_mirror(labels, outlines, style) if symmetry else None
    found, layers = {}, []
    for r, i in enumerate(order):
        loops = _fit_outlines(outlines[r], style, mirror, lambda q: _look(rank, q) > r)
        for _, _, kind in loops:
            found[kind] = found.get(kind, 0) + 1
        layers.append(Layer(i, color(i), _with_holes(loops)))
    return Vector(w, h, layers, labels, behind, found)


def _look(grid, p):
    """Values of a pixel grid at points, -1 outside."""
    h, w = grid.shape
    x, y = np.floor(p).astype(int).T
    ok = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    out = np.full(len(p), -1)
    out[ok] = grid[y[ok], x[ok]]
    return out


def _outlines(mask, rank, r, image, scale):
    """Returns [(points, visible, hole)]. visible marks points that are not under a higher layer."""
    soft = cv2.GaussianBlur(np.pad(mask, 4).astype(np.float32), (0, 0), 0.6)
    out = []
    for c in find_contours(soft, 0.5):
        p = fit.resample(c[:-1, ::-1] - 3.5)  # pad of 4, and pixel centers sit at .5
        area = 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))
        if abs(area) < 3:
            continue
        t = np.roll(p, -2, 0) - np.roll(p, 2, 0)
        normal = np.stack([t[:, 1], -t[:, 0]], 1) / np.maximum(np.hypot(*t.T), 1e-9)[:, None]
        flipped = np.mean(_look(mask, p + normal)) > np.mean(_look(mask, p - normal))
        if flipped:
            normal = -normal  # always points out of the filled side
        hole = flipped == (area > 0)  # the filled side is then outside the loop
        inner, outer = _look(rank, p - normal), _look(rank, p + normal)
        visible = (inner <= r) & (outer <= r)
        if image is not None:
            p = p + normal * _edge_shift(p, normal, visible, rank, image, scale)[:, None]
        out.append((p, visible, hole))
    return out


def _edge_shift(p, normal, visible, rank, image, scale):
    """How far the true edge lies from each point, read from how the pixels blend across it."""
    reach = scale + 1
    steps = np.linspace(-reach, reach, 4 * int(np.ceil(reach)) + 1)
    at = p[:, None] + normal[:, None] * steps[None, :, None] - 0.5
    rows = [cv2.remap(image, part[..., 0].astype(np.float32), part[..., 1].astype(np.float32),
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            for part in np.array_split(at, len(at) // 30000 + 1)]
    profile = np.concatenate(rows)
    inside, outside = profile[:, 0], profile[:, -1]
    contrast = inside - outside
    power = (contrast ** 2).sum(1)
    blend = np.einsum("nsc,nc->ns", profile - outside[:, None], contrast) / np.maximum(power, 1)[:, None]
    shift = np.clip(blend, 0, 1).mean(1) * 2 * reach - reach
    # only trust it where there is one clear edge between two areas
    good = visible & (power > 400)
    good &= _look(rank, p - normal * reach) == _look(rank, p - normal)
    good &= _look(rank, p + normal * reach) == _look(rank, p + normal)
    shift = np.where(good, np.clip(shift, -0.75 * scale, 0.75 * scale), 0)
    k = np.exp(-np.arange(-4, 5) ** 2 / 4.5)
    return np.convolve(np.pad(shift, 4, "wrap"), k / k.sum(), "valid")


def _find_mirror(labels, outlines, style):
    """Looks for a vertical or horizontal mirror line. Returns (axis, position) or None."""
    edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    ground = np.bincount(edge + 1).argmax() - 1
    best = (0.8, None, None)  # at least 80 % of the drawing has to match its mirror image
    step = max(1, max(labels.shape) // 500)
    for axis in (0, 1):
        g = (labels if axis == 0 else labels.T)[::step, ::step]
        n = g.shape[1]
        y, x = np.nonzero(g != ground)
        if not len(x):
            return None
        for twice in range(int(2 * x.mean() - 0.06 * n), int(2 * x.mean() + 0.06 * n) + 1):
            m = twice - x
            ok = (m >= 0) & (m < n)
            score = np.count_nonzero(g[y[ok], m[ok]] == g[y[ok], x[ok]]) / len(x)
            if score > best[0]:
                best = (score, axis, (twice + 1) / 2 * step)
    _, axis, at = best
    if axis is None:
        return None
    # place the line exactly, using the outlines that match their own mirror image
    limit = 1.5 * style.scale + 2 * step
    centers = [((p[:, axis].min() + p[:, axis].max()) / 2, len(p)) for layer in outlines for p, _, _ in layer
               if fit.close_to(fit.flip(p, axis, at), p, limit)]
    if centers:
        at = float(np.average([c[0] for c in centers], weights=[c[1] for c in centers]))
    return axis, at


def _fit_outlines(outlines, style, mirror, covered):
    """Returns [(segments, hole, kind)]."""
    done, out = set(), []
    limit = 1.2 * style.scale + 1
    for k, (p, visible, hole) in enumerate(outlines):
        if k in done:
            continue
        own = twin = None
        if mirror:
            m = fit.flip(p, *mirror)
            if np.hypot(*(m.mean(0) - p.mean(0))) < limit:
                own = mirror if fit.close_to(m, p, limit) and fit.close_to(p, m, limit) else None
            else:
                twin = next((j for j in range(k + 1, len(outlines)) if j not in done and outlines[j][2] == hole
                             and np.hypot(*(outlines[j][0].mean(0) - m.mean(0))) < limit
                             and fit.close_to(m, outlines[j][0], limit) and fit.close_to(outlines[j][0], m, limit)), None)
        segs, kind = fit.fit_loop(p, style.for_size(np.ptp(p, axis=0).max()), visible, covered, own)
        out.append((segs, hole, "mirrored" if own else kind))
        if twin is not None:
            done.add(twin)
            out.append((fit.flip_segments(segs, *mirror), hole, "mirrored"))
    return out


def _with_holes(loops):
    """Attach every hole to the smallest outline around it, as one path."""
    outer = [(segs, Polygon(np.vstack([fit.points_on(s, 4)[:-1] for s in segs]))) for segs, hole, _ in loops if not hole]
    paths = [fit.to_path(segs) for segs, _ in outer]
    tree = shapely.STRtree([shapely.box(*poly.bounds) for _, poly in outer])
    for segs, hole, _ in loops:
        if hole:
            spot = shapely.Point(segs[0][0])
            around = [int(j) for j in tree.query(spot, predicate="intersects")]
            inside = [j for j in around if outer[j][1].buffer(1).contains(spot)] or around
            if inside:
                paths[min(inside, key=lambda j: outer[j][1].area)] += fit.to_path(segs)
    return paths


# ------------------------------------------------------------------ centerline

def _centerlines(mask, smooth):
    """Thin a mask to 1px, then walk it into smooth open (or looped) strokes."""
    padded = np.pad(mask, 1)
    skel = skeletonize(padded)
    if not skel.any():
        return [], 0
    pts = {(int(x), int(y)) for y, x in zip(*np.nonzero(skel))}

    def neighbours(p):
        x, y = p
        near = [(x + a, y + b) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)) if (x + a, y + b) in pts]
        for a, b in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            # ignore a diagonal that only cuts the corner of an existing step
            if (x + a, y + b) in pts and (x + a, y) not in pts and (x, y + b) not in pts:
                near.append((x + a, y + b))
        return near

    links = {p: neighbours(p) for p in pts}
    length = sum(np.hypot(p[0] - q[0], p[1] - q[1]) for p in links for q in links[p]) / 2
    width = float(mask.sum() / max(length, 1))
    lines, seen = [], set()

    def walk(start, nxt):
        line = [start, nxt]
        seen.update({(start, nxt), (nxt, start)})
        while len(links[line[-1]]) == 2 and line[-1] != start:
            a, b = links[line[-1]]
            step = b if a == line[-2] else a
            if (line[-1], step) in seen:
                break
            seen.update({(line[-1], step), (step, line[-1])})
            line.append(step)
        return line

    for ends in (True, False):  # open strokes first, then whatever loops remain
        for p in pts:
            if ends and len(links[p]) == 2:
                continue
            for q in links[p]:
                if (p, q) not in seen:
                    lines.append(walk(p, q))

    ends = {}
    for l in lines:
        for e in (l[0], l[-1]):
            ends[e] = ends.get(e, 0) + 1
    # Thinning leaves little hairs at corners: drop short branches with one loose end.
    keep = [l for l in lines if l[0] == l[-1] or len(l) > width * 1.2
            or (ends[l[0]] > 1) == (ends[l[-1]] > 1)]
    if not keep:
        return [], width
    merged = linemerge([LineString(l) for l in keep])
    strokes = []
    for l in getattr(merged, "geoms", [merged]):
        p = np.array(l.coords) - 0.5  # undo the 1px pad, use pixel centers
        strokes.append(_smooth_line(p, l.is_ring, 1 + 0.6 * smooth + 0.1 * width))
    return strokes, width


def _smooth_line(p, ring, sigma):
    if len(p) > 4:
        r = int(3 * sigma)
        kernel = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma ** 2))
        kernel /= kernel.sum()
        if ring:
            ext = np.pad(p[:-1], ((r, r), (0, 0)), "wrap")
        else:  # odd reflection pins the end points
            ext = np.pad(p, ((r, r), (0, 0)), "reflect", reflect_type="odd")
        q = np.stack([np.convolve(ext[:, c], kernel, "valid") for c in (0, 1)], 1)
        p = np.vstack([q, q[:1]]) if ring else q
    p = np.array(LineString(p).simplify(0.6).coords)
    if len(p) < 3:
        return [("M", tuple(p[0])), ("L", tuple(p[-1]))]
    tan = np.zeros_like(p)
    tan[1:-1] = p[2:] - p[:-2]
    if ring:
        tan[0] = tan[-1] = p[1] - p[-2]
    else:
        tan[0], tan[-1] = p[1] - p[0], p[-1] - p[-2]
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
    out = [("M", tuple(p[0]))]
    for i in range(len(p) - 1):
        d = np.linalg.norm(p[i + 1] - p[i]) / 3
        out.append(("C", tuple(p[i] + tan[i] * d), tuple(p[i + 1] - tan[i + 1] * d), tuple(p[i + 1])))
    return out + [("Z",)] if ring else out


# -------------------------------------------------------------------- geometry

def flatten(path, tol=0.1):
    """Curves -> lists of points, one list per subpath."""
    subs, cur = [], []
    for c in path:
        if c[0] == "M":
            cur = [c[1]]
            subs.append(cur)
        elif c[0] == "L":
            cur.append(c[1])
        elif c[0] == "C":
            a, b, e, d = (np.array(v) for v in (cur[-1], c[1], c[2], c[3]))
            bend = max(np.linalg.norm(a - 2 * b + e), np.linalg.norm(b - 2 * e + d))
            n = max(1, int(np.ceil(np.sqrt(0.75 * bend / tol))))
            t = np.arange(1, n + 1)[:, None] / n
            q = (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t ** 2 * e + t ** 3 * d
            cur.extend(map(tuple, q.tolist()))
        elif cur[0] != cur[-1]:
            cur.append(cur[0])
    return subs


GRID = 0.01  # px; snapping makes neighbouring shapes share exactly the same edge


def polygons(geom):
    if geom.geom_type == "Polygon":
        return [geom] if not geom.is_empty else []
    return [p for g in getattr(geom, "geoms", []) for p in polygons(g)]


def _areas(geom):
    """Drop stray points and lines, which the overlay functions refuse."""
    return MultiPolygon(polygons(geom))


def _layer_shape(layer):
    shapes = []
    for path in layer.paths:
        shape = Polygon()
        for s in flatten(path):
            if len(s) > 3:
                shape = shape.symmetric_difference(shapely.make_valid(Polygon(s)))  # even-odd holes
        shapes += polygons(shape)
    return _areas(shapely.set_precision(unary_union(shapes), GRID))


def visible_regions(vec):
    """What you can actually see of each color: closed shapes that never overlap.
    Returns [(layer, MultiPolygon)], bottom to top. Filled layers only."""
    out, above = [], Polygon()
    for layer in reversed(vec.layers):
        if layer.stroke:
            continue
        shape = _layer_shape(layer)
        seen = shapely.difference(shape, above, grid_size=GRID)
        parts = [p for p in polygons(seen) if not p.buffer(-0.35).is_empty]  # drop hairline slivers
        if parts:
            out.append((layer, MultiPolygon(parts)))
        above = _areas(shapely.union(above, shape, grid_size=GRID))
    return out[::-1]


def borders(regions):
    """Every border once, even where two shapes share it. Snapping to the grid matters: without it, a long
    edge and the same edge split up by a neighbour are a hair apart, and would count as two."""
    return shapely.unary_union([g.boundary for _, g in regions], grid_size=GRID)


def too_small_for_tool(regions, tool_px):
    """Areas a round bit of this diameter cannot cut: thin parts and narrow gaps."""
    r, bad = tool_px / 2, []
    for _, g in regions:
        thin = g.difference(g.buffer(-r).buffer(r * 1.02))
        gaps = g.buffer(r).buffer(-r * 1.02).difference(g)
        # rounded-off corners always remain, only report something bigger than that
        bad += [p for s in (thin, gaps) for p in polygons(s) if p.area > r * r]
    return polygons(unary_union(bad))
