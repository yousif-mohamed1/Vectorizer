"""Run: .venv\\Scripts\\python -m unittest"""
import os
import re
import tempfile
import time
import unittest
import unittest.mock
from pathlib import Path
from xml.etree import ElementTree

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import ezdxf
import ezdxf.path
import numpy as np
import shapely.affinity
from PySide6.QtWidgets import QApplication
from shapely.ops import unary_union

import app
import engine
import export
import fit
import guide
import style
import vectorize

HERE = Path(__file__).parent
qt = QApplication.instance() or QApplication([])


def run(name, kind, **kw):
    p = engine.PRESETS[kind]
    seg = engine.segment(engine.load_image(HERE / "samples" / name), kind, p["colors"], p["denoise"])
    return seg, engine.trace(seg, p["smooth"], p["speck"], hidden={seg.paper} - {-1} | kw.pop("hidden", set()), **kw)


class Engine(unittest.TestCase):
    def test_logo_colors_are_exact(self):
        seg, vec = run("logo.png", "Logo / icon")
        self.assertEqual(set(seg.palette), {(255, 255, 255), (20, 70, 160), (220, 40, 40), (250, 180, 30), (0, 0, 0)})
        self.assertLess(vec.counts()[1], 45)

    def test_regions_fill_the_page_without_overlap(self):
        _, vec = run("logo.png", "Logo / icon")
        shapes = [g for _, g in engine.visible_regions(vec)]
        total = sum(s.area for s in shapes)
        for i, a in enumerate(shapes):
            for b in shapes[i + 1:]:  # rounding to the 0.01 px grid may leave slivers, but nothing wider
                self.assertTrue(a.intersection(b).buffer(-0.006).is_empty)
        self.assertAlmostEqual(total / (vec.width * vec.height), 1, delta=0.001)

    def test_merge_hide_recolor(self):
        seg, vec = run("logo.png", "Logo / icon", merge={1: 2}, hidden={0}, recolor={2: (1, 2, 3)})
        self.assertEqual(sorted(l.label for l in vec.layers), [2, 3, 4])
        self.assertIn((1, 2, 3), [l.color for l in vec.layers])

    def test_centerline_finds_the_strokes(self):
        _, vec = run("sketch.png", "Line art", centerline=True)
        n = vec.counts()[0]
        self.assertTrue(5 <= n <= 8, n)  # wave, circle, rectangle, cross (2 to 4 parts)
        self.assertAlmostEqual(vec.layers[0].stroke / (1600 / 700), 5, delta=2.5)

    def test_transparent_stays_empty(self):
        img = np.zeros((100, 100, 4), np.uint8)
        img[20:80, 20:80] = (255, 0, 0, 255)
        vec = engine.trace(engine.segment(img, "Logo / icon", 4, 0), 0, 0)
        (_, g), = engine.visible_regions(vec)
        self.assertAlmostEqual(g.area / (vec.width * vec.height), 0.36, delta=0.01)


    def test_real_shapes_are_exact(self):
        _, vec = run("logo.png", "Logo / icon")
        self.assertEqual((vec.found["circle"], vec.found["rect"]), (2, 3))  # page, bar and black pill
        ring = [g for l, g in engine.visible_regions(vec) if l.color == (20, 70, 160)][0]
        outer = max(engine.polygons(ring), key=lambda p: p.area).exterior
        r = np.hypot(*(np.array(outer.coords) - 600.5).T)
        self.assertLess(np.ptp(r), 0.4)  # working pixels, a tenth of an original pixel
        self.assertAlmostEqual(r.mean(), 440.3, delta=0.5)

    def test_subpixel_edges(self):
        img = np.full((200, 200, 4), 255, np.uint8)
        img[50:150, 40:120, :3] = 0
        img[50:150, 120, :3] = 178  # covers 30 % of this column
        seg = engine.segment(img, "Logo / icon", 2, 0)
        for shapes in (True, False):
            vec = engine.trace(seg, 1, 0, shapes=shapes)
            box = [g for l, g in engine.visible_regions(vec) if l.color == (0, 0, 0)][0].bounds
            self.assertAlmostEqual(box[2] / seg.scale, 120.3, delta=0.15)
            self.assertAlmostEqual(box[0] / seg.scale, 40, delta=0.15)

    def test_corner_styles(self):
        area = {}
        for style in ("sharp", "auto", "round"):
            _, vec = run("logo.png", "Logo / icon", corners=style, radius=10)
            area[style] = [g.area for l, g in engine.visible_regions(vec) if l.color == (250, 180, 30)][0] / 16
        self.assertAlmostEqual(area["sharp"], area["auto"], delta=5)
        self.assertAlmostEqual(area["sharp"] - area["round"], (4 - np.pi) * 100, delta=8)

    def test_mirrored_halves_are_identical(self):
        _, vec = run("emblem.png", "Logo / icon", symmetry=True)
        star = [g for l, g in engine.visible_regions(vec) if l.color[0] > 150 and l.color[1] < 100][0]
        x = (star.bounds[0] + star.bounds[2]) / 2
        flipped = shapely.affinity.scale(star, -1, 1, origin=(x, 0))
        self.assertLess(star.symmetric_difference(flipped).area / star.area, 1e-4)

    def test_edit_one_shape(self):
        img = np.full((100, 100, 4), 255, np.uint8)
        for x in (10, 60):
            img[30:60, x:x + 30, :3] = (200, 0, 0)
        seg = engine.segment(img, "Logo / icon", 2, 0)
        spot = (int(20 * seg.scale), int(45 * seg.scale))

        def reds(what):
            vec = engine.trace(seg, edits=[(*spot, what)])
            return sum(len(g.geoms) for l, g in engine.visible_regions(vec) if l.label == 1)

        self.assertEqual([reds(w) for w in ("delete", "merge", 0, 1)], [1, 1, 1, 2])
        gone = engine.trace(seg, edits=[(*spot, "delete")]).labels
        self.assertEqual((gone[spot[1], spot[0]], gone[0, 0]), (-1, 0))

    def test_hole_keeps_a_lower_color_visible(self):
        img = np.full((120, 120, 4), 255, np.uint8)
        cv2.circle(img, (60, 60), 40, (200, 0, 0, 255), 14)  # white shows through the ring
        vec = engine.trace(engine.segment(img, "Logo / icon", 2, 0))
        white = [g for l, g in engine.visible_regions(vec) if l.color == (255, 255, 255)][0]
        self.assertEqual(len(white.geoms), 2)


    def test_restore_removed_background(self):
        img = np.full((200, 200, 4), 255, np.uint8)
        img[20:80, 20:80, :3] = (0, 0, 200)     # background, removed
        img[20:80, 120:180, :3] = (0, 0, 200)   # the same color elsewhere
        img[100:180, 60:140, :3] = (200, 0, 0)  # the subject
        cutout = img.copy()
        cutout[..., 3] = 0
        cutout[100:180, 60:140, 3] = 255
        seg = engine.segment_cutout(img, cutout, "Logo / icon", 4, 0)
        self.assertEqual((seg.palette, set(seg.behind.palette)), ([(200, 0, 0)], {(255, 255, 255), (0, 0, 200)}))
        seg.palette.append((0, 0, 200))
        spot = (int(50 * seg.scale), int(50 * seg.scale))

        def blue(*edits):
            got = engine.visible_regions(engine.trace(seg, edits=edits))
            return sum(g.area for l, g in got if l.label == 1) / seg.scale ** 2

        self.assertEqual(blue(), 0)
        self.assertAlmostEqual(blue((*spot, ("restore", 1))), 3600, delta=60)
        self.assertAlmostEqual(blue((*spot, ("restore all", 1))), 7200, delta=120)
        self.assertEqual(blue((*spot, ("restore", 1)), (*spot, "delete")), 0)


    def test_plain_background(self):
        img = np.full((200, 300, 4), 255, np.uint8)
        img[..., :3] = (48, 48, 48)
        for r in (80, 60):  # a white ring, with the background showing inside it
            cv2.circle(img, (150, 100), r, (255, 255, 255, 255) if r == 80 else (48, 48, 48, 255), -1, cv2.LINE_AA)
        self.assertEqual(engine.plain_color(img), (48, 48, 48))
        for inside, want in ((True, {(255, 255, 255)}), (False, {(255, 255, 255), (48, 48, 48)})):
            seg = engine.segment_plain(img, (48, 48, 48), inside, "Logo / icon", 8, 1)
            areas = {l.color: g.area / seg.scale ** 2 for l, g in engine.visible_regions(engine.trace(seg))}
            self.assertEqual(set(areas), want)
            self.assertAlmostEqual(areas[(255, 255, 255)], np.pi * (80 ** 2 - 60 ** 2), delta=150)
        noise = np.random.default_rng(1).integers(0, 255, (50, 50, 4), np.uint8)
        noise[..., 3] = 255
        self.assertIsNone(engine.plain_color(noise))
        with self.assertRaises(ValueError):
            engine.segment_plain(img[:10, :10], (48, 48, 48), True, "Logo / icon", 8, 1)


    def test_thin_strokes_survive(self):
        big = np.full((1600, 2400, 3), 48, np.uint8)
        for y in (400, 800, 1200):
            cv2.line(big, (400, y), (2000, y), (255, 255, 255), 5)  # 0.6 px wide after shrinking
        img = np.dstack([cv2.resize(big, (300, 200), interpolation=cv2.INTER_AREA), np.full((200, 300), 255, np.uint8)])
        seg = engine.segment(img, "Logo / icon", 8, 1)
        white = max(range(len(seg.palette)), key=lambda i: sum(seg.palette[i]))
        for smooth in (3, 10):
            shapes = [p for l, g in engine.visible_regions(engine.trace(seg, smooth=smooth)) if l.label == white for p in g.geoms]
            self.assertEqual(len(shapes), 3)
            for p in shapes:
                self.assertGreater((p.bounds[2] - p.bounds[0]) / seg.scale, 180)  # 200 px long, in one piece


    def test_small_letters_stay_whole(self):
        big = np.zeros((1600, 3200), np.uint8)  # 8 times too large, so that shrinking gives real soft edges
        for k, letter in enumerate("THEAMN"):
            cv2.putText(big, letter, (200 + 480 * k, 900), cv2.FONT_HERSHEY_SIMPLEX, 4, 255, 8)  # 11 px high, 1 px lines
        for blur in (0, 0.7):
            part = cv2.resize(big, (400, 200), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
            part = cv2.GaussianBlur(part, (0, 0), blur) if blur else part
            img = np.dstack([48 + 207 * part] * 3 + [np.full(part.shape, 255)]).round().astype(np.uint8)
            seg = engine.segment_plain(img, (48, 48, 48), True, "Logo / icon", 8, 1)
            self.assertEqual(len(seg.palette), 1)  # no gray pieces from the soft edges
            self.assertGreater(min(seg.palette[0]), 200)
            for smooth in (3, 10):
                vec = engine.trace(seg, smooth=smooth, speck=1)
                shapes = [p for _, g in engine.visible_regions(vec) for p in g.geoms]
                self.assertEqual(len(shapes), 6)
                self.assertEqual(sum(len(p.interiors) for p in shapes), 1)  # the hole in the A

    def test_real_gray_is_kept(self):
        img = np.full((300, 400, 4), 255, np.uint8)
        cv2.rectangle(img, (40, 40), (360, 120), (0, 0, 0, 255), -1)
        for y in range(160, 270, 20):
            cv2.line(img, (40, y), (360, y), (128, 128, 128, 255), 4)
        self.assertIn((128, 128, 128), engine.segment(img, "Logo / icon", 8, 1).palette)


def draw_eps(text, w, h):
    """A tiny PostScript reader for the few commands we write. Independent of the PNG code."""
    body = text[text.index("gsave") + 5:text.index("grestore")].split()
    box = [float(v) for v in text.split("%%HiResBoundingBox:")[1].split()[:4]]
    img = app.QImage(w, h, app.QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(app.Qt.GlobalColor.transparent)
    p = app.QPainter(img)
    p.setRenderHint(app.QPainter.RenderHint.Antialiasing)
    p.translate(0, h)
    p.scale(w / box[2], -h / box[3])
    stack, color, width, cap, path = [], None, 0, 0, app.QPainterPath()
    for t in body:
        if t[0] in "-.0123456789":
            stack.append(float(t))
            continue
        if t == "rgb":
            color = app.QColor.fromRgbF(*stack)
        elif t == "w":
            width = stack[0]
        elif t == "cap":
            cap = stack[0]
        elif t in "mlcz":
            {"m": path.moveTo, "l": path.lineTo, "c": path.cubicTo, "z": path.closeSubpath}[t](*stack)
        elif t == "f":
            path.setFillRule(app.Qt.FillRule.OddEvenFill)
            p.fillPath(path, color)
            path = app.QPainterPath()
        elif t == "s":
            caps = app.Qt.PenCapStyle
            p.strokePath(path, app.QPen(app.QBrush(color), width, app.Qt.PenStyle.SolidLine,
                                        caps.RoundCap if cap else caps.FlatCap, app.Qt.PenJoinStyle.RoundJoin))
            path = app.QPainterPath()
        elif t != "setlinejoin":
            raise ValueError(t)
        stack = []
    p.end()
    return pixels(img)


def pixels(img):
    img = img.convertToFormat(app.QImage.Format.Format_RGBA8888)
    return np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.width(), 4).astype(int)


class Exports(unittest.TestCase):
    def setUp(self):
        self.seg, self.vec = run("logo.png", "Logo / icon", hidden={0})
        self.regions = engine.visible_regions(self.vec)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_dxf_size_and_closed(self):
        layers = export.cut_layers(self.vec, self.regions, "CNC")
        export.cut_dxf(self.vec, layers, self.dir / "a.dxf", 400)  # 1 source pixel = 1 mm
        doc = ezdxf.readfile(self.dir / "a.dxf")
        lines = list(doc.modelspace())
        self.assertTrue(lines and all(l.closed for l in lines))
        bar = [l for l in lines if l.dxf.layer.endswith("fab41e")][0]
        xy = np.array([p[:2] for p in bar])
        self.assertTrue(np.allclose(np.ptp(xy, axis=0), [70.25, 150.25], atol=0.6), np.ptp(xy, axis=0))
        self.assertAlmostEqual(xy[:, 1].max(), 300 - 75, delta=0.6)  # not upside down

    def test_eps_and_png(self):
        looks = (style.Look(), style.Look(outline=True, line_mm=1, line_color=(200, 0, 90)),
                 style.Look(side_by_side=True, fill_gaps=True))
        for look in looks:
            shown = style.apply(self.vec, self.regions, look, 100)
            export.print_eps(shown, self.dir / "a.eps", 100)
            export.print_png(shown, self.dir / "a.png", 800, 100)
            png = pixels(app.QImage(str(self.dir / "a.png")))
            eps = draw_eps((self.dir / "a.eps").read_text(), 800, 600)
            self.assertEqual(png.shape, (600, 800, 4))
            self.assertLess((np.abs(png - eps)[..., 3] > 40).mean(), 0.001)
            self.assertEqual(png[5, 5, 3], 0)  # the hidden white page stays transparent
        text = (self.dir / "a.eps").read_text()
        self.assertIn("%%BoundingBox: 0 0 284 213", text)  # 100 x 75 mm in points
        with self.assertRaises(ValueError):
            export.print_png(self.vec, self.dir / "b.png", 50000, 100)

    def test_outlines_draw_each_border_once(self):
        shown = style.apply(self.vec, self.regions, style.Look(outline=True, line_mm=2), 100)
        self.assertEqual(shown.layers[0].stroke, 2 * self.vec.width / 100)
        drawn = sum(engine.LineString(s).length for p in shown.layers[0].paths for s in engine.flatten(p))
        self.assertAlmostEqual(drawn, engine.borders(self.regions).length, delta=drawn * 0.003)

    def test_side_by_side_gaps_and_groups(self):
        _, vec = run("logo.png", "Logo / icon")
        regions = engine.visible_regions(vec)
        holes = {}
        for gaps in (False, True):
            shown = style.apply(vec, regions, style.Look(side_by_side=True, fill_gaps=gaps), 100)
            export.print_png(shown, self.dir / "a.png", 1600, 100)
            holes[gaps] = int((pixels(app.QImage(str(self.dir / "a.png")))[4:-4, 4:-4, 3] < 200).sum())
        self.assertGreater(holes[False], 1000)
        self.assertLess(holes[True], holes[False] / 20)
        paths = sum(len(l.paths) for l in shown.layers)
        for group in ("color", "none", "parent"):
            export.print_svg(shown, self.dir / "a.svg", 100, group)
            root = ElementTree.parse(self.dir / "a.svg").getroot()
            ns = "{http://www.w3.org/2000/svg}"
            self.assertEqual(len(root.findall(f".//{ns}path")), paths)
            self.assertEqual(bool(root.findall(f".//{ns}g")), group != "none")
        # page > ring > (triangle, two white pieces); page > bar, pill
        page = [g for g in root.findall(f"{ns}g") if g.get("id", "").startswith("shape")]
        self.assertEqual(len(page), 1)
        ring, = page[0].findall(f"{ns}g")
        self.assertEqual((len(page[0].findall(f"{ns}path")), len(ring.findall(f"{ns}path"))), (3, 4))

    def test_dxf_curve_types(self):
        layers = export.cut_layers(self.vec, self.regions, "CNC")
        k = 400 / self.vec.width
        for curves, kinds in (("lines", {"LWPOLYLINE"}), ("arcs", {"LWPOLYLINE", "CIRCLE"}), ("splines", {"SPLINE"})):
            export.cut_dxf(self.vec, layers, self.dir / "c.dxf", 400, curves)
            doc = ezdxf.readfile(self.dir / "c.dxf")
            self.assertFalse(doc.audit().errors)
            self.assertEqual({e.dxftype() for e in doc.modelspace()}, kinds)
            for (pts, _), e in zip([x for l in layers for x in l[3]], doc.modelspace()):
                line = engine.LineString([(p.x, 300 - p.y) for p in ezdxf.path.make_path(e).flattening(0.005)])
                self.assertLess(max(line.distance(shapely.Point(x * k, y * k)) for x, y in pts), 0.06)

    def test_arcs_of_a_pill(self):
        pill = shapely.LineString([(0, 0), (100, 0)]).buffer(10, quad_segs=32)
        arcs = fit.arcs_from(pill.exterior.coords, True, 0.02)
        self.assertLessEqual(len(arcs), 8)
        self.assertTrue(all(b >= 0 for *_, b in arcs) or all(b <= 0 for *_, b in arcs))

    def test_command_line(self):
        (self.dir / "in").mkdir()
        for n in ("logo.png", "emblem.png"):
            (self.dir / "in" / n).write_bytes((HERE / "samples" / n).read_bytes())
        (self.dir / "in" / "broken.png").write_bytes(b"not an image")
        args = [str(self.dir / "in"), "--out", str(self.dir / "out"), "--format", "svg", "pdf", "dxf"]
        self.assertEqual(vectorize.main([str(HERE / "samples" / "logo.png"), "--out", str(self.dir / "part"), "--format",
                                         "png", "eps", "--crop", "270", "60", "90", "180", "--png-scale", "2"]), 0)
        self.assertEqual(app.QImage(str(self.dir / "part" / "logo.png")).width(), 180)
        source = (self.dir / "in" / "logo.png").read_bytes()
        vectorize.main([str(self.dir / "in" / "logo.png"), "--format", "png", "--overwrite"])
        self.assertEqual((self.dir / "in" / "logo.png").read_bytes(), source)  # never replaces the original
        (self.dir / "in" / "logo_vector.png").unlink()
        self.assertEqual(vectorize.main(args), 1)  # reports the broken one, converts the others
        self.assertEqual(len(list((self.dir / "out").iterdir())), 6)
        stamp = (self.dir / "out" / "logo.svg").stat().st_mtime_ns
        vectorize.main(args)
        self.assertEqual((self.dir / "out" / "logo.svg").stat().st_mtime_ns, stamp)  # nothing overwritten

    def test_laser_cuts_shared_edges_once(self):
        layers = export.cut_layers(self.vec, self.regions, "Laser")
        self.assertEqual([l[0] for l in layers], ["CUT"])
        length = sum(np.hypot(*np.diff(np.array(p), axis=0).T).sum() for p, _ in layers[0][3])
        page = engine.visible_regions(run("logo.png", "Logo / icon")[1])  # covers everything: easy to count
        every = sum(g.length for _, g in page)
        frame = 2 * (self.vec.width + self.vec.height)
        self.assertAlmostEqual(engine.borders(page).length, (every + frame) / 2, delta=2)
        self.assertAlmostEqual(length, (every - frame) / 2, delta=2)
        names = [l[0] for l in export.cut_layers(self.vec, self.regions, "Laser", {self.regions[0][0].label})]
        self.assertEqual(names, ["ENGRAVE", "CUT"])

    def test_cnc_warns_only_when_needed(self):
        px = self.vec.width / 400
        self.assertEqual(engine.too_small_for_tool(self.regions, 1 * px), [])
        self.assertTrue(engine.too_small_for_tool(self.regions, 10 * px))  # the black bar is 4 wide

    def test_print_files(self):
        export.print_svg(self.vec, self.dir / "a.svg", 100)
        self.assertIn('width="100mm" height="75mm"', (self.dir / "a.svg").read_text())
        export.print_pdf(self.vec, self.dir / "a.pdf", 100)
        pdf = (self.dir / "a.pdf").read_bytes()
        box = [float(v) for v in re.search(rb"/MediaBox \[([^\]]+)\]", pdf)[1].split()]
        self.assertAlmostEqual(box[2] / 72 * 25.4, 100, delta=0.5)
        self.assertEqual(len(export.ink_films(self.vec, self.dir / "b.svg", 100)), 4)


class Gui(unittest.TestCase):
    def wait(self, w):
        end = time.time() + 60
        while time.time() < end:
            qt.processEvents()
            if not w.busy and not w.timer.isActive():
                return
            time.sleep(0.01)
        self.fail("timed out")

    def test_edit_and_export(self):
        w = app.Window()
        w.open(str(HERE / "samples" / "logo.png"))
        self.wait(w)
        self.assertEqual(w.table.rowCount(), 5)
        w.table.item(0, 0).setCheckState(app.Qt.CheckState.Unchecked)
        w.mode.setCurrentText("Cut")
        self.wait(w)
        self.assertEqual(len(w.regions), 4)
        w.table.selectRow(1)
        w.table.item(2, 0).setSelected(True)
        w.merge_colors()
        self.wait(w)
        self.assertEqual(len(w.regions), 3)
        with tempfile.TemporaryDirectory() as d:
            w.export(str(Path(d) / "x"), "DXF (*.dxf)")
            self.assertTrue((Path(d) / "x.dxf").exists())
        w.kind.setCurrentText("Line art")  # new image type starts with fresh colors
        self.wait(w)
        self.assertEqual((w.merge, w.table.rowCount()), ({}, 2))
        w.close()

    def test_undo_crop_and_background(self):
        w = app.Window()
        w.show()
        w.open(str(HERE / "samples" / "logo.png"))
        self.wait(w)
        look = lambda: sorted(l.color for l in w.vec.layers)
        start = look()
        w.undo()  # nothing to undo yet
        w.ask_piece = lambda label: "delete"
        w.shape_clicked(app.QPointF(1250, 600))
        self.wait(w)
        no_bar = look()
        self.assertEqual(len(no_bar), 4)
        w.table.item(1, 0).setCheckState(app.Qt.CheckState.Unchecked)
        self.wait(w)
        self.assertEqual(len(look()), 3)
        for step, want in ((w.undo, no_bar), (w.undo, start), (w.redo, no_bar), (w.undo, start)):
            step()
            self.wait(w)
            self.assertEqual(look(), want)
        w.reset_colors()
        self.wait(w)
        self.assertFalse(w.future)  # a new change ends the redo list

        traced = w.vec
        for field in (w.draw_as, w.layout_box):
            field.setCurrentIndex(1)
            self.wait(w)
            self.assertIs(w.vec, traced)  # output settings do not trace again
            self.assertIsNot(w.shown, traced)
            field.setCurrentIndex(0)
        with tempfile.TemporaryDirectory() as d:
            self.wait(w)
            for kind in ("EPS (*.eps)", "PNG (*.png)"):
                w.export(str(Path(d) / "x"), kind)
            self.assertEqual(app.QImage(str(Path(d) / "x.png")).width(), 1600)
            self.assertTrue((Path(d) / "x.eps").exists())

        w.crop(app.QRectF(1080, 240, 360, 720))  # around the yellow bar
        self.wait(w)
        self.assertEqual(w.image.shape, (180, 90, 4))
        self.assertEqual(sorted(l.color for l in w.vec.layers), [(250, 180, 30), (255, 255, 255)])
        w.crop(app.QRectF(0, 0, 3, 3))  # too small: ignored
        self.assertEqual(w.image.shape, (180, 90, 4))
        w.full_btn.click()
        self.wait(w)
        self.assertEqual(w.image.shape, (300, 400, 4))

        def only_bar(rgba):
            out = rgba.copy()
            out[:, :275, 3] = 0
            out[235:, :, 3] = 0
            return out

        with unittest.mock.patch.object(engine, "remove_background", only_bar):
            w.bg_method.setCurrentText("AI")
            w.no_bg.setChecked(True)
            self.wait(w)
        self.assertNotIn((20, 70, 160), look())
        w.ask_restore = lambda: "restore"
        w.shape_clicked(app.QPointF(220, 600))  # the faded blue ring
        self.wait(w)
        self.assertIn((20, 70, 160), look())
        w.undo()
        self.wait(w)
        self.assertNotIn((20, 70, 160), look())
        w.close()

    def test_tools_and_explanations(self):
        w = app.Window()
        w.show()
        for t in guide.TOOLS:
            w.select(t.key)
            qt.processEvents()
            self.assertIs(w.stack.currentWidget(), w.pages[t.key])
            self.assertTrue(t.idea and t.steps and t.tips)
            words = " ".join(l.text() for l in w.pages[t.key].findChildren(app.QLabel))
            self.assertIn(t.idea, words)
        shown = lambda: [t.key for t in guide.TOOLS if not w.items[t.key].isHidden()]
        w.search.setText("dust")
        w.open_first()
        self.assertEqual((shown(), w.stack.currentWidget()), (["speck"], w.pages["speck"]))
        w.search.setText("")
        self.assertEqual(len(shown()), len(guide.TOOLS))

        w.open(str(HERE / "samples" / "logo.png"))
        self.wait(w)
        self.assertEqual([w.result[k].text() for k in ("Colors", "Shapes")], ["5", "5"])
        w.numbers["smooth"].setValue(9)  # the number field and the slider belong together
        self.assertEqual(w.sliders["smooth"].value(), 9)
        w.default("smooth")
        self.assertEqual(w.numbers["smooth"].value(), engine.PRESETS["Logo / icon"]["smooth"])
        for key, text in (("machine", "Cut"), ("outline", "Print")):  # unused tools say so and offer a way out
            self.assertIsNotNone(w.why_unused(key))
            w.notes[key][2].click()
            self.assertEqual(w.mode.currentText(), text)
            self.assertIsNone(w.why_unused(key))
        w.lines.setCurrentIndex(1)
        self.assertIsNotNone(w.why_unused("corners"))
        w.set_theme(True)
        self.wait(w)
        w.grab()
        w.set_theme(False)
        w.close()

    def test_click_paste_compare(self):
        w = app.Window()
        w.show()
        w.open(str(HERE / "samples" / "logo.png"))
        self.wait(w)
        w.ask_piece = lambda label: w.label_for((0, 200, 0))
        w.shape_clicked(app.QPointF(1250, 600))  # the yellow bar
        self.wait(w)
        colors = [l.color for l in w.vec.layers]
        self.assertIn((0, 200, 0), colors)
        self.assertNotIn((250, 180, 30), colors)
        self.assertEqual(w.table.rowCount(), 6)
        w.ask_piece = lambda label: None
        w.shape_clicked(app.QPointF(1250, 600))
        self.assertEqual(len(w.edits), 1)  # menu closed without choosing
        w.reset_colors()
        self.wait(w)
        self.assertIn((250, 180, 30), [l.color for l in w.vec.layers])

        w.compare_counts()
        end = time.time() + 60
        while not hasattr(w, "counts") and time.time() < end:
            qt.processEvents()
        buttons = w.counts.findChildren(app.QToolButton)
        self.assertGreater(len(buttons), 1)
        buttons[0].click()
        self.assertEqual(w.sliders["colors"].value(), 3)
        self.wait(w)

        w.slide_btn.click()
        self.assertFalse(w.before_box.isVisible())
        w.grab()
        picture = app.QImage(61, 40, app.QImage.Format.Format_RGB888)  # rows are padded at this width
        picture.fill(app.QColor(10, 20, 30))
        qt.clipboard().setImage(picture)
        w.paste()
        self.wait(w)
        self.assertEqual((w.image.shape, tuple(w.image[5, 60].tolist())), ((40, 61, 4), (10, 20, 30, 255)))
        w.close()


if __name__ == "__main__":
    unittest.main()
