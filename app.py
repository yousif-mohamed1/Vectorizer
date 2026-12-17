"""Desktop window for the vectorizer. Run: python app.py [image]"""
import os
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

if sys.stderr is None:  # started without a console: libraries that print progress would crash
    sys.stdout = sys.stderr = open(os.devnull, "w")

import cv2
import numpy as np
from PySide6.QtCore import (QEvent, QObject, QPointF, QRect, QRectF, QRunnable, QSize, QStandardPaths, Qt, QThreadPool,
                            QTimer, Signal)
from PySide6.QtGui import (QAction, QBrush, QColor, QCursor, QIcon, QImage, QKeySequence, QPainter, QPainterPath, QPen,
                           QPixmap)
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QButtonGroup, QCheckBox, QColorDialog, QComboBox, QDialog,
                               QDoubleSpinBox, QFileDialog, QFrame, QGraphicsScene, QGraphicsView, QGridLayout,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow,
                               QMenu, QMessageBox, QPushButton, QScrollArea, QSlider, QSpinBox, QStackedWidget,
                               QTableWidget, QTableWidgetItem, QToolButton, QVBoxLayout, QWidget)

import engine
import export
import guide
import style
import theme

COUNTS = (3, 4, 6, 8, 12, 16, 24, 32)
CORNERS = {"Automatic": "auto", "All sharp": "sharp", "All rounded": "round"}
METHODS = {"Automatic": "auto", "Plain color": "plain", "AI": "ai"}
CURVES = {"Lines and arcs": "arcs", "Splines": "splines", "Lines only": "lines"}
SAMPLES = Path(__file__).parent / "samples"
IMAGES = "Images (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff)"


class Signals(QObject):
    done = Signal(object, object)  # result, error text


class Job(QRunnable):
    def __init__(self, fn):
        super().__init__()
        self.fn, self.signals = fn, Signals()

    def run(self):
        try:
            result, error = self.fn(), None
        except Exception as e:
            traceback.print_exc()
            result, error = None, str(e) or type(e).__name__
        self.signals.done.emit(result, error)


class View(QGraphicsView):
    """Zoom with the wheel, drag to pan. Two views follow each other.
    Can lay the original picture over the left part, with a divider to drag."""
    clicked = Signal(QPointF)
    cropped = Signal(QRectF)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setAcceptDrops(False)  # let the main window handle dropped files
        self.setFrameShape(QFrame.Shape.NoFrame)
        for bar in (self.setHorizontalScrollBarPolicy, self.setVerticalScrollBarPolicy):
            bar(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)  # drag the picture instead
        self.hint = ""
        self.banner = ""     # shown over the picture while something slow is running
        self.backing = None  # (light, dark) colors of the checkerboard, None = from the theme
        self.other = None
        self.fitted = True
        self.original = QPixmap()
        self.divider = None  # 0..1 across the view, None = off
        self.pressed, self.dragging = None, False
        self.cropping = False
        self.box = None      # corner points of the crop box while it is being drawn
        self.setMouseTracking(True)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)

    def set_cropping(self, on):
        self.cropping, self.box = on, None
        self.viewport().setCursor(Qt.CursorShape.CrossCursor if on else Qt.CursorShape.ArrowCursor)
        self.viewport().update()

    def area(self):
        """Where the picture is, in pixels of this widget."""
        return self.mapFromScene(self.sceneRect()).boundingRect()

    def paint_page(self, painter):
        """Plain paper, with a checkerboard where the picture can be transparent."""
        painter.fillRect(self.viewport().rect(), QColor(theme.C["paper"]))
        if self.sceneRect().isEmpty():
            painter.setPen(QColor(theme.C["muted"]))
            painter.drawText(self.viewport().rect(), Qt.AlignmentFlag.AlignCenter, self.hint)
            return
        tile = QPixmap(20, 20)
        light, dark = self.backing or (theme.C["paper"], theme.C["checker"])
        tile.fill(QColor(light))
        p = QPainter(tile)
        for at in (0, 10):
            p.fillRect(at, at, 10, 10, QColor(dark))
        p.end()
        painter.fillRect(self.area(), QBrush(tile))

    def drawBackground(self, painter, rect):
        painter.save()
        painter.resetTransform()
        self.paint_page(painter)
        painter.restore()

    def show_banner(self, text):
        self.banner = text
        self.viewport().update()

    def drawForeground(self, painter, rect):
        self.paint_picture_frame(painter)
        if self.banner:
            painter.save()
            painter.resetTransform()
            room = self.viewport().rect().adjusted(16, 0, -16, 0)
            flags = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap
            box = painter.boundingRect(room, flags, self.banner).adjusted(-14, -10, 14, 10)
            painter.setPen(QPen(QColor(theme.C["ink"]), 2))
            painter.setBrush(QColor(theme.C["pick"]))
            painter.drawRoundedRect(box, 9, 9)
            painter.setPen(QColor(theme.C["on_pick"]))
            painter.drawText(room, flags, self.banner)
            painter.restore()

    def paint_picture_frame(self, painter):
        if self.sceneRect().isEmpty():
            return
        if self.box:
            outside = QPainterPath()
            outside.addRect(self.sceneRect())
            hole = QPainterPath()
            hole.addRect(QRectF(*self.box).normalized())
            painter.fillPath(outside.subtracted(hole), QColor(0, 0, 0, 130))
        painter.save()
        painter.resetTransform()
        size = self.viewport().rect()
        if self.divider is not None and not self.original.isNull():
            x = int(self.divider * size.width())
            painter.setClipRect(QRect(0, 0, x, size.height()))
            self.paint_page(painter)
            painter.drawPixmap(QRectF(self.area()), self.original, QRectF(self.original.rect()))
            painter.setClipping(False)
            painter.fillRect(x - 1, 0, 3, size.height(), QColor(theme.C["ink"]))
            painter.setBrush(QColor(theme.C["accent"]))
            painter.setPen(QPen(QColor(theme.C["ink"]), 2))
            painter.drawRoundedRect(x - 7, size.height() // 2 - 17, 14, 34, 5, 5)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(theme.C["ink"]), 2))
        painter.drawRect(self.area())
        painter.restore()

    def on_divider(self, e):
        return self.divider is not None and abs(e.position().x() - self.divider * self.viewport().width()) < 10

    def mousePressEvent(self, e):
        if self.cropping:
            if e.button() == Qt.MouseButton.LeftButton:
                at = self.mapToScene(e.position().toPoint())
                self.box = (at, at)
            return
        if e.button() == Qt.MouseButton.LeftButton and self.on_divider(e):
            self.dragging = True
            return
        self.pressed = e.position() if e.button() == Qt.MouseButton.LeftButton else None
        super().mousePressEvent(e)

    def mouseReleaseEvent(self, e):
        if self.cropping:
            if self.box:
                box = QRectF(*self.box).normalized()
                self.box = None
                self.viewport().update()
                self.cropped.emit(box)
            return
        if self.dragging:
            self.dragging = False
            return
        super().mouseReleaseEvent(e)
        start, self.pressed = self.pressed, None
        if start is not None and (e.position() - start).manhattanLength() < 4:
            self.clicked.emit(self.mapToScene(e.position().toPoint()))

    def margins(self):
        m = 0.006 * max(self.sceneRect().width(), self.sceneRect().height())  # room for the frame
        return -m, -m, m, m

    def fit(self):
        self.fitted = True
        if not self.sceneRect().isEmpty():
            self.fitInView(self.sceneRect().adjusted(*self.margins()), Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.fitted:
            self.fit()

    def wheelEvent(self, e):
        f = 1.0015 ** e.angleDelta().y()
        if 0.02 < self.transform().m11() * f < 80:
            self.scale(f, f)
            self.fitted = False
            self.sync()

    def mouseMoveEvent(self, e):
        if self.cropping:
            if self.box:
                self.box = (self.box[0], self.mapToScene(e.position().toPoint()))
                self.viewport().update()
            return
        if self.dragging:
            self.divider = min(max(e.position().x() / self.viewport().width(), 0.0), 1.0)
            self.viewport().update()
            return
        if not e.buttons():
            self.viewport().setCursor(Qt.CursorShape.SplitHCursor if self.on_divider(e) else Qt.CursorShape.ArrowCursor)
        super().mouseMoveEvent(e)
        if e.buttons():
            self.fitted = False
            self.sync()

    def sync(self):
        if self.other:
            self.other.fitted = False
            self.other.setTransform(self.transform())
            self.other.centerOn(self.mapToScene(self.viewport().rect().center()))


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Vectorizer")
        screen = self.screen().availableSize()
        self.resize(min(1500, screen.width() - 40), min(920, screen.height() - 60))
        self.setAcceptDrops(True)
        self.dark = False
        self.started = 0.0  # when the last trace began
        self.image = self.cutout = self.seg = self.vec = None
        self.full = None         # the whole picture, when image is only a part of it
        self.shown = None        # vec in the chosen print style
        self.traced = None       # (settings, vector, regions) of the last trace, to reuse
        self.past, self.future = [], []  # for undo and redo of color and shape edits
        self.line_color = (0, 0, 0)
        self.regions, self.path = [], None
        self.palette = []        # colors of seg, plus any the user added for single shapes
        self.edits = []          # changes to single shapes, see engine.trace
        self.recolor, self.merge, self.hidden, self.engrave = {}, {}, set(), set()
        self.seg_key = None
        self.generation = 0      # goes up with every opened image; late results are ignored
        self.busy = self.again = False
        self.pool = QThreadPool(maxThreadCount=1)
        self.timer = QTimer(self, singleShot=True, interval=250)
        self.timer.timeout.connect(self.process)
        self._build()
        self.apply_preset()

    # ------------------------------------------------------------- layout

    def _build(self):
        theme.load_fonts()
        theme.use(self.dark)
        self._controls()
        desktop = theme.Desktop()
        page = QVBoxLayout(desktop)
        page.setContentsMargins(14, 12, 10, 10)
        page.setSpacing(10)
        self.setCentralWidget(desktop)
        page.addWidget(self._top_bar())
        columns = QHBoxLayout()
        columns.setSpacing(8)
        page.addLayout(columns, 1)
        columns.addWidget(self._tool_list())
        columns.addLayout(self._centre(), 1)
        columns.addWidget(self._inspector())
        columns.addLayout(self._desk_icons())
        for kind in (QSlider, QComboBox, QAbstractSpinBox):
            for w in self.findChildren(kind):
                w.installEventFilter(self)
        self.set_theme(self.dark)
        self.select("kind")
        self.list.setFocus()
        self.mode_changed()
        self.say("Open an image, drop one here, or paste with Ctrl+V.")

    def eventFilter(self, w, e):
        if e.type() == QEvent.Type.Wheel:
            # scrolling past a slider must not change it: scroll the page instead
            QApplication.sendEvent(self.stack.currentWidget().verticalScrollBar(), e)
            return True
        return super().eventFilter(w, e)

    def _controls(self):
        """Every setting. _inspector() spreads them over the pages of the tools."""
        button = self._button
        self.twins = []  # (button, the button it copies): enabled and disabled together
        self.export_btn = button("Export…", self.ask_export)
        self.export_btn.setObjectName("primary")
        self.undo_btn, self.redo_btn = button("Undo", self.undo), button("Redo", self.redo)
        self.undo_btn.setToolTip("Ctrl+Z. Covers changes to colors and shapes.")
        self.redo_btn.setToolTip("Ctrl+Y")
        self.reset_btn = button("Reset", self.reset_colors)
        self.reset_btn.setToolTip("Takes back all changes to colors and shapes. The tracing settings stay.")

        self.info = QLabel("No image yet.", wordWrap=True)
        self.crop_btn = QPushButton("Crop…", checkable=True)
        self.crop_btn.toggled.connect(self.toggle_crop)
        self.full_btn = button("Whole image", lambda: self.set_image(self.full, self.path))
        self.no_bg = QCheckBox("Remove the background")
        self.no_bg.toggled.connect(self.changed)
        self.bg_method = QComboBox()
        self.bg_method.addItems(METHODS)
        self.bg_method.currentIndexChanged.connect(self.changed)
        self.bg_inside = QCheckBox("Also inside shapes")
        self.bg_inside.setChecked(True)
        self.bg_inside.toggled.connect(self.changed)
        self.ghost = QCheckBox("Show removed parts faded")
        self.ghost.toggled.connect(lambda *_: self.vec is not None and not self.busy and self.draw(*self.drawn))
        self.kind = QComboBox()
        self.kind.addItems(engine.PRESETS)
        self.kind.currentTextChanged.connect(self.apply_preset)

        self.sliders, self.numbers = {}, {}
        for key, lo, hi in (("colors", 2, 32), ("denoise", 0, 10), ("smooth", 0, 10), ("speck", 0, 30)):
            s, n = QSlider(Qt.Orientation.Horizontal, minimum=lo, maximum=hi), QSpinBox(minimum=lo, maximum=hi)
            n.setFixedWidth(64)
            n.setAlignment(Qt.AlignmentFlag.AlignRight)
            n.setKeyboardTracking(False)
            s.valueChanged.connect(n.setValue)
            n.valueChanged.connect(s.setValue)
            s.valueChanged.connect(self.changed)
            self.sliders[key], self.numbers[key] = s, n
        self.compare_btn = button("Compare color counts…", self.compare_counts)
        self.corners = QComboBox()
        self.corners.addItems(CORNERS)
        self.corners.currentIndexChanged.connect(self.changed)
        self.radius = QDoubleSpinBox(minimum=0.5, maximum=500, value=5, suffix=" px")
        self.radius.valueChanged.connect(self.changed)
        self.checks = {}
        for key, text in (("shapes", "Fit real shapes"), ("subpixel", "Place edges between pixels"),
                          ("symmetry", "Match mirrored halves")):
            self.checks[key] = QCheckBox(text)
            self.checks[key].toggled.connect(self.changed)
        self.lines = QComboBox()
        self.lines.addItems(["Outline", "Centerline"])
        self.lines.currentIndexChanged.connect(self.changed)

        self.table = QTableWidget(0, 2)
        self.table.setFixedHeight(230)
        self.table.setHorizontalHeaderLabels(["Show", "Laser"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        self.table.setIconSize(QSize(32, 16))
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.itemChanged.connect(self.table_changed)
        self.table.itemDoubleClicked.connect(lambda item: item.column() == 0 and self.pick_color())
        self.table.itemSelectionChanged.connect(self.update_buttons)
        self.color_btn, self.merge_btn = button("Change…", self.pick_color), button("Merge", self.merge_colors)
        self.edit_count = QLabel(wordWrap=True)

        self.mode = QComboBox()
        self.mode.addItems(["Print", "Cut"])
        self.mode.currentIndexChanged.connect(self.mode_changed)
        self.width_mm = QDoubleSpinBox(minimum=1, maximum=10000, value=100, suffix=" mm")
        self.width_mm.valueChanged.connect(self.size_changed)
        self.height_label = QLabel("–", objectName="value")
        self.png_size = QComboBox()
        for n in (1, 2, 4, 8):
            self.png_size.addItem(f"{n}x original", n)
        self.png_size.setCurrentIndex(2)

        self.draw_as = QComboBox()
        self.draw_as.addItems(["Filled shapes", "Outlines"])
        self.line_mm = QDoubleSpinBox(minimum=0.01, maximum=50, value=0.3, singleStep=0.1, suffix=" mm")
        self.line_mm.valueChanged.connect(self.changed)
        self.line_btn = button("Choose…", self.pick_line_color)
        self.layout_box = QComboBox()
        self.layout_box.addItems(["Stacked", "Side by side"])
        self.gaps = QCheckBox("Fill hairline gaps")
        self.gaps.setChecked(True)
        self.gaps.toggled.connect(self.changed)
        self.grouping = QComboBox()
        for text, key in (("By color", "color"), ("By surrounding shape", "parent"), ("No groups", "none")):
            self.grouping.addItem(text, key)
        self.machine = QComboBox()
        self.machine.addItems(["Laser", "Vinyl", "CNC"])
        for box in (self.draw_as, self.layout_box, self.grouping, self.machine):
            box.currentIndexChanged.connect(self.mode_changed)
        self.tool = QDoubleSpinBox(minimum=0.1, maximum=50, value=3, singleStep=0.5, suffix=" mm")
        self.tool.valueChanged.connect(self.changed)
        self.curves = QComboBox()
        self.curves.addItems(CURVES)
        self.curves.currentIndexChanged.connect(self.refresh_tools)

    def _button(self, text, slot, copies=None):
        b = QPushButton(text)
        b.clicked.connect(lambda *_: slot())
        if copies:
            self.twins.append((b, copies))
        return b

    def _action(self, text, slot, *keys):
        a = QAction(text, self)
        a.setShortcuts([QKeySequence(k) for k in keys])
        a.triggered.connect(lambda *_: slot())
        self.addAction(a)  # so that the shortcut works while the menu is closed
        return a

    def _top_bar(self):
        self.samples = QMenu("Samples", self)
        for f in sorted(SAMPLES.glob("*.png")):
            self.samples.addAction(f.stem, lambda f=f: self.open(str(f)))
        file, edit, view = (QMenu(self) for _ in range(3))
        file.addAction(self._action("Open…", self.ask_open, "Ctrl+O"))
        file.addMenu(self.samples)
        file.addAction(self._action("Paste image", self.paste, "Ctrl+V"))
        file.addAction(self._action("Export…", self.export_btn.click, "Ctrl+S"))
        file.addSeparator()
        file.addAction(self._action("Quit", self.close, "Ctrl+Q"))
        edit.addAction(self._action("Undo", self.undo, "Ctrl+Z"))
        edit.addAction(self._action("Redo", self.redo, "Ctrl+Y", "Ctrl+Shift+Z"))
        edit.addAction(self._action("Reset colors and shapes", self.reset_btn.click))
        edit.addAction(self._action("Find a tool", lambda: (self.search.setFocus(), self.search.selectAll()), "Ctrl+F"))
        self.both_btn, self.slide_btn, self.result_btn = (QPushButton(t, objectName="segment", checkable=True)
                                                          for t in ("Both", "Split", "Result"))
        for n, (b, tip) in enumerate(((self.both_btn, "Before and after next to each other"),
                                      (self.slide_btn, "Before and after with a slider to drag"),
                                      (self.result_btn, "Only the result")), 1):
            b.setToolTip(f"{tip} (Ctrl+{n})")
            view.addAction(self._action(tip, b.click, f"Ctrl+{n}"))
        view.addAction(self._action("Fit to window", self.fit, "Ctrl+0"))
        view.addSeparator()
        view.addAction(self._action("Light / dark", lambda: self.set_theme(not self.dark), "Ctrl+D"))
        self.bar = theme.TopBar("Vectorizer", (("File", file), ("Edit", edit), ("View", view)),
                                lambda: self.set_theme(not self.dark))
        return self.bar

    def _tool_list(self):
        panel = theme.RetroWindow("~/vectorizer/tools")
        panel.setFixedWidth(292)
        self.search = QLineEdit(objectName="search", placeholderText="Search  (Ctrl+F)", clearButtonEnabled=True)
        self.search.textChanged.connect(self.filter_tools)
        self.search.returnPressed.connect(self.open_first)
        self.list = QListWidget()
        self.list.setItemDelegate(theme.WithValue(self.list))
        self.list.setIconSize(QSize(20, 20))
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.items = {}
        for group in guide.GROUPS:
            head = QListWidgetItem(group.upper())
            head.setFlags(Qt.ItemFlag.NoItemFlags)
            self.items[group] = head
            self.list.addItem(head)
            for t in guide.TOOLS:
                if t.group == group:
                    self.items[t.key] = item = QListWidgetItem(t.name)
                    item.setData(Qt.ItemDataRole.UserRole, t.key)
                    item.setToolTip(t.idea)
                    self.list.addItem(item)
        self.list.currentItemChanged.connect(lambda item, _: item and self.show_tool(item.data(Qt.ItemDataRole.UserRole)))
        panel.body.addWidget(self.search)
        panel.body.addWidget(self.list, 1)
        self.found_label = QLabel(objectName="muted")
        panel.body.addWidget(self.found_label)
        self.filter_tools("")
        return panel

    def _centre(self):
        col = QVBoxLayout()
        row = QHBoxLayout()
        row.setSpacing(6)
        for b in (self._button("Open", self.ask_open), self.export_btn, self.undo_btn, self.redo_btn, self.reset_btn):
            row.addWidget(b)
        row.addStretch()
        box = QFrame(objectName="segments")
        lay = QHBoxLayout(box)
        lay.setContentsMargins(3, 3, 3, 3)
        lay.setSpacing(2)
        group = QButtonGroup(self)
        for b in (self.both_btn, self.slide_btn, self.result_btn):
            group.addButton(b)
            lay.addWidget(b)
        row.addWidget(box)
        row.addWidget(self._button("Fit", self.fit))
        col.addLayout(row)

        self.before, self.after = View(), View()
        self.before.hint = "Drop an image here,\nor paste with Ctrl+V"
        self.after.hint = "The shapes appear here"
        self.before.other, self.after.other = self.after, self.before
        self.after.clicked.connect(self.shape_clicked)
        self.before.cropped.connect(self.crop)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.before_box, self.after_box = theme.RetroWindow("before"), theme.RetroWindow("after")
        for box, view in ((self.before_box, self.before), (self.after_box, self.after)):
            view.setMinimumSize(160, 160)
            box.body.addWidget(view)
            row.addWidget(box, 1)
        col.addLayout(row, 1)
        for b in (self.both_btn, self.slide_btn, self.result_btn):
            b.toggled.connect(self.view_changed)
        self.both_btn.setChecked(True)

        row = QHBoxLayout()
        self.size_pill, self.undo_pill, self.time_pill = (QLabel(objectName="pill") for _ in range(3))
        self.message = theme.Elided(objectName="pill")
        row.addWidget(self.size_pill)
        row.addWidget(self.message, 1)
        row.addWidget(self.undo_pill)
        row.addWidget(self.time_pill)
        col.addLayout(row)
        return col

    def _inspector(self):
        self.inspector = theme.RetroWindow("inspector")
        self.inspector.setFixedWidth(376)
        self.pages, self.stack, self.rows, self.notes = {}, QStackedWidget(), {}, {}
        number = lambda key, text: [(text, self.numbers[key]), self.sliders[key]]
        fields = {
            "open": [self.info, self._button("Open image…", self.ask_open), self._button("Paste", self.paste)],
            "crop": [self.crop_btn, self.full_btn],
            "background": [self.no_bg, ("Method", self.bg_method), self.bg_inside, self.ghost],
            "kind": [("Type", self.kind)],
            "colors": [*number("colors", "At most"), self.compare_btn],
            "denoise": number("denoise", "Strength"),
            "smooth": number("smooth", "Smoothness"),
            "speck": number("speck", "Smaller than (px)"),
            "corners": [("Corners", self.corners), ("Radius", self.radius)],
            "centerline": [("Draw strokes as", self.lines)],
            "palette": [self.table, (self.color_btn, self.merge_btn),
                        self._button("Reset colors and shapes", self.reset_btn.click, self.reset_btn)],
            "pieces": [self.edit_count, (self._button("Undo", self.undo, self.undo_btn),
                                         self._button("Redo", self.redo, self.redo_btn))],
            "mode": [("Made for", self.mode)],
            "size": [("Width", self.width_mm), ("Height", self.height_label)],
            "export": [("PNG size", self.png_size), self._button("Export…", self.export_btn.click, self.export_btn)],
            "outline": [("Draw as", self.draw_as), ("Line width", self.line_mm), ("Line color", self.line_btn)],
            "layout": [("Layout", self.layout_box), self.gaps],
            "groups": [("Groups", self.grouping)],
            "machine": [("Machine", self.machine), ("Tool diameter", self.tool)],
            "curves": [("Curves", self.curves)],
            **{k: [c] for k, c in self.checks.items()}}
        for t in guide.TOOLS:
            self.pages[t.key] = self._page(t, fields[t.key])
            self.stack.addWidget(self.pages[t.key])
        self.inspector.body.addWidget(self.stack, 1)

        box = QFrame(objectName="card")
        grid = QGridLayout(box)
        grid.setContentsMargins(12, 8, 12, 8)
        self.result = {}
        for c, name in enumerate(("Colors", "Shapes", "Points")):
            self.result[name] = QLabel("–", objectName="value")
            grid.addWidget(QLabel(name, objectName="muted"), 0, c)
            grid.addWidget(self.result[name], 1, c)
        self.extra = QLabel(wordWrap=True)
        grid.addWidget(self.extra, 2, 0, 1, 3)
        self.inspector.body.addWidget(QLabel("RESULT", objectName="section"))
        self.inspector.body.addWidget(box)
        return self.inspector

    def _page(self, t, fields):
        """The inspector page of one tool: what it does, its settings, and how it works."""
        page = QWidget(objectName="page")
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 2, 8, 4)
        lay.setSpacing(8)

        def text(words, name=""):
            label = QLabel(words, wordWrap=True, objectName=name, textFormat=Qt.TextFormat.RichText)
            lay.addWidget(label)
            return label

        row = QHBoxLayout()
        chip = QLabel(t.group.upper(), objectName="chip")
        chip.setStyleSheet(f"background: {guide.GROUPS[t.group]};")
        row.addWidget(chip)
        value = QLabel(objectName="plainChip")
        row.addWidget(value)
        row.addStretch()
        lay.addLayout(row)
        text(t.name, "toolTitle")
        text(t.idea)

        note = QFrame(objectName="note")
        inner = QVBoxLayout(note)
        why = QLabel(wordWrap=True)
        fix = self._button("", lambda: self.why_unused(t.key)[2]())
        inner.addWidget(why)
        inner.addWidget(fix)
        lay.addWidget(note)
        self.notes[t.key] = note, why, fix, value

        lay.addWidget(QLabel("SETTINGS", objectName="section"))
        card = QFrame(objectName="card")
        inner = QVBoxLayout(card)
        inner.setContentsMargins(12, 10, 12, 12)
        for f in fields:
            if isinstance(f, QWidget):
                inner.addWidget(f)
                continue
            holder = QWidget(objectName="page")  # one row, so that it can be hidden as a whole
            row = QHBoxLayout(holder)
            row.setContentsMargins(0, 0, 0, 0)
            for part in f:
                row.addWidget(QLabel(part) if isinstance(part, str) else part)
            if isinstance(f[0], str):
                row.setStretch(0, 1)
                f[1].setAccessibleName(f[0])
                self.rows[f[1]] = holder
            inner.addWidget(holder)
        if t.group == "Tracing":
            inner.addWidget(self._button("Reset to defaults", lambda: self.default(t.key)))
        lay.addWidget(card)

        if t.formula:
            lay.addWidget(QLabel("FORMULA", objectName="section"))
            text(t.formula, "formula")
        lay.addWidget(QLabel("HOW IT WORKS" if t.formula else "YOUR CHOICES", objectName="section"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(9)
        grid.setColumnStretch(1, 1)
        for i, step in enumerate(t.steps):
            number = QLabel(str(i + 1), objectName="stepNumber", alignment=Qt.AlignmentFlag.AlignCenter)
            number.setFixedSize(18, 18)
            grid.addWidget(number, i, 0, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(QLabel(step, wordWrap=True, textFormat=Qt.TextFormat.RichText), i, 1)
        lay.addLayout(grid)
        lay.addWidget(QLabel("GOOD TO KNOW", objectName="section"))
        for tip in t.tips:
            text("→ " + tip)
        lay.addStretch()
        scroll = QScrollArea()
        scroll.setWidget(page)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.viewport().setAutoFillBackground(False)
        return scroll

    def _desk_icons(self):
        col = QVBoxLayout()
        icon = lambda name, text, slot, copies=None: (
            b := theme.DeskIcon(name, text, lambda *_: slot()), copies and self.twins.append((b, copies)))[0]
        col.addWidget(icon("open", "Open", self.ask_open))
        col.addWidget(icon("export", "Export", self.export_btn.click, self.export_btn))
        col.addWidget(icon("samples", "Samples", lambda: self.samples.popup(QCursor.pos())))
        col.addStretch()
        col.addWidget(icon("reset", "Reset", self.reset_btn.click, self.reset_btn))
        return col

    # ------------------------------------------------------- tools and looks

    def say(self, text):
        self.message.setText(text)

    def fit(self):
        self.before.fit()
        self.after.fit()

    def set_theme(self, dark):
        self.dark = dark
        theme.use(dark)
        self.bar.theme_btn.setText("○ Light" if dark else "● Dark")
        self.bar.logo.setPixmap(theme.picture("logo", 26, theme.C["accent"]))
        self.setWindowIcon(QIcon(theme.picture("logo", 64, theme.C["accent"])))
        for group, color in guide.GROUPS.items():
            self.items[group].setIcon(theme.swatch(color, 12, 12))
        for t in guide.TOOLS:
            self.items[t.key].setIcon(theme.plain_icon(theme.picture(t.key, 20, guide.GROUPS[t.group])))
        self.line_btn.setIcon(theme.swatch(QColor(*self.line_color)))
        if self.seg is not None:
            self.fill_table()
        for w in (self.before.viewport(), self.after.viewport(), self.centralWidget()):
            w.update()

    def view_changed(self, *_):
        self.after.divider = 0.5 if self.slide_btn.isChecked() else None
        self.before_box.setVisible(self.both_btn.isChecked())
        self.after.viewport().update()

    def select(self, key):
        self.list.setCurrentItem(self.items[key])

    def show_tool(self, key):
        self.stack.setCurrentWidget(self.pages[key])
        self.inspector.set_title(f"inspector — {guide.BY_KEY[key].name.lower()}")

    def filter_tools(self, words):
        words, shown = words.lower().split(), set()
        for t in guide.TOOLS:
            text = f"{t.name} {t.group} {t.words}".lower()
            hit = all(w in text for w in words)
            self.items[t.key].setHidden(not hit)
            shown |= {t.group, t.key} if hit else set()
        for group in guide.GROUPS:
            self.items[group].setHidden(group not in shown)
        n = sum(k in guide.BY_KEY for k in shown)
        self.found_label.setText(f"{n} of {len(guide.TOOLS)} tools" if n else "No tool found. Try another word.")

    def open_first(self):
        for t in guide.TOOLS:
            if not self.items[t.key].isHidden():
                self.select(t.key)
                self.list.setFocus()
                return

    def default(self, key):
        """Put one tracing tool back to what the image type suggests."""
        preset = engine.PRESETS[self.kind.currentText()]
        if key in self.sliders:
            self.sliders[key].setValue(preset[key])
        elif key in self.checks:
            self.checks[key].setChecked(preset.get(key, False))
        else:
            (self.corners if key == "corners" else self.lines).setCurrentIndex(0)

    def values(self):
        """The current setting of each tool, in a word or two."""
        on = lambda box: "on" if box.isChecked() else "off"
        return {"crop": "on" if self.image is not self.full else "off", "background": on(self.no_bg),
                "kind": self.kind.currentText(), **{k: str(s.value()) for k, s in self.sliders.items()},
                "corners": self.corners.currentText().lower().replace("automatic", "auto").replace("all ", ""),
                **{k: on(c) for k, c in self.checks.items()},
                "centerline": "on" if self.lines.currentIndex() else "off",
                "palette": str(sum(i not in self.merge and i not in self.hidden for i in range(len(self.palette)))),
                "pieces": str(len(self.edits)), "mode": self.mode.currentText(), "size": f"{self.width_mm.value():g} mm",
                "outline": "on" if self.draw_as.currentIndex() else "off",
                "layout": self.layout_box.currentText().lower(),
                "groups": {"color": "by color", "parent": "by shape", "none": "none"}[self.grouping.currentData()],
                "machine": self.machine.currentText(), "curves": CURVES[self.curves.currentText()]}

    def why_unused(self, key):
        """(reason, button text, what the button does) if a tool has no effect right now, else None."""
        group, cut = guide.BY_KEY[key].group, self.mode.currentText() == "Cut"
        if group == "Print" and cut:
            return "Not used now, because the result is made for cutting.", "Switch to Print", \
                lambda: self.mode.setCurrentText("Print")
        if group == "Cutting" and not cut:
            return "Not used now, because the result is made for printing.", "Switch to Cut", \
                lambda: self.mode.setCurrentText("Cut")
        if key == "colors" and self.kind.currentText() == "Line art":
            return "Not used now: line art always has two colors, ink and paper.", "Choose another image type", \
                lambda: self.select("kind")
        if key in ("corners", "shapes", "subpixel", "symmetry") and self.lines.currentIndex():
            return "Not used now: it works on outlines, but Centerline is on.", "Turn Centerline off", \
                lambda: self.lines.setCurrentIndex(0)
        if key in ("layout", "groups") and self.draw_as.currentIndex():
            return "Not used now, because only outlines are drawn.", "Draw filled shapes", \
                lambda: self.draw_as.setCurrentIndex(0)
        return None

    def refresh_tools(self, *_):
        """Show what is set, and say so where a tool has no effect."""
        for key, value in self.values().items():
            unused = self.why_unused(key)
            note, why, fix, chip = self.notes[key]
            self.items[key].setData(theme.WithValue.ROLE, "–" if unused else value)
            chip.setText("NOT USED NOW" if unused else f"NOW: {value}")
            note.setVisible(bool(unused))
            if unused:
                why.setText(unused[0])
                fix.setText(unused[1])
        for key in ("open", "export"):  # these have no setting to show
            for w in (self.notes[key][0], self.notes[key][3]):
                w.hide()
        cut, lines = self.mode.currentText() == "Cut", self.draw_as.currentIndex() == 1
        nested = self.grouping.currentData() == "parent"
        for field, on in ((self.radius, self.corners.currentText() == "All rounded"), (self.line_mm, lines),
                          (self.line_btn, lines), (self.tool, self.machine.currentText() == "CNC")):
            self.rows[field].setVisible(on)
        self.bg_inside.setEnabled(self.bg_method.currentText() != "AI")
        self.layout_box.setEnabled(not nested)  # grouping by shape is always side by side
        self.gaps.setEnabled(nested or self.layout_box.currentIndex() == 1)
        self.table.setColumnHidden(1, not (cut and self.machine.currentText() == "Laser"))
        n = len(self.edits)
        self.edit_count.setText("Click a shape in the After window." + (f" {n} change{'s' * (n > 1)} so far." if n else ""))
        self.undo_pill.setText(f"undo: {len(self.past)} · redo: {len(self.future)}")

    # ------------------------------------------------------------ settings

    def apply_preset(self, *_):
        for key, value in engine.PRESETS[self.kind.currentText()].items():
            if key in self.sliders:
                self.sliders[key].setValue(value)
            else:
                self.checks[key].setChecked(value)
        for w in (self.sliders["colors"], self.numbers["colors"]):
            w.setEnabled(self.kind.currentText() != "Line art")
        self.update_buttons()
        self.changed()

    def changed(self, *_):
        self.refresh_tools()
        if self.image is not None:
            self.timer.start()

    def mode_changed(self, *_):
        self.update_buttons()
        self.changed()

    def size_changed(self, *_):
        if self.image is not None:
            h, w = self.image.shape[:2]
            self.height_label.setText(f"{self.width_mm.value() * h / w:.1f} mm")
        self.refresh_tools()
        cut = self.mode.currentText() == "Cut"
        if cut and self.machine.currentText() == "CNC" or not cut and self.draw_as.currentIndex() == 1:
            self.changed()

    def look(self):
        nested = self.grouping.currentData() == "parent"
        return style.Look(outline=self.draw_as.currentIndex() == 1, line_mm=self.line_mm.value(),
                          line_color=self.line_color, side_by_side=nested or self.layout_box.currentIndex() == 1,
                          fill_gaps=self.gaps.isChecked(), group=self.grouping.currentData())

    def pick_line_color(self):
        c = QColorDialog.getColor(QColor(*self.line_color), self)
        if c.isValid():
            self.line_color = (c.red(), c.green(), c.blue())
            self.line_btn.setIcon(theme.swatch(c))
            self.changed()

    # ------------------------------------------------------------- opening

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.open(e.mimeData().urls()[0].toLocalFile())

    def ask_open(self):
        name, _ = QFileDialog.getOpenFileName(self, "Open image", "", IMAGES)
        if name:
            self.open(name)

    def open(self, name):
        try:
            image = engine.load_image(name)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Cannot open", str(e))
            return
        self.set_image(image, Path(name))

    def paste(self):
        data = QApplication.clipboard().mimeData()
        files = [u.toLocalFile() for u in data.urls() if u.isLocalFile()]
        if files:
            self.open(files[0])
            return
        picture = QApplication.clipboard().image()
        if picture.isNull():
            self.say("There is no image on the clipboard.")
            return
        picture = picture.convertToFormat(QImage.Format.Format_RGBA8888)
        rows = np.frombuffer(picture.constBits(), np.uint8).reshape(picture.height(), picture.bytesPerLine())
        folder = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.PicturesLocation)
        self.set_image(rows[:, :4 * picture.width()].reshape(picture.height(), -1, 4).copy(), Path(folder) / "pasted")

    def toggle_crop(self, on):
        if on:
            self.both_btn.setChecked(True)
            self.say("Drag a box on the Before picture. Click Crop again to cancel.")
        self.before.set_cropping(on)

    def crop(self, box):
        """box is in scene units."""
        h, w = self.image.shape[:2]
        k = w / self.before.sceneRect().width()
        x0, x1 = (min(max(round(v * k), 0), w) for v in (box.left(), box.right()))
        y0, y1 = (min(max(round(v * k), 0), h) for v in (box.top(), box.bottom()))
        if x1 - x0 < 8 or y1 - y0 < 8:
            self.say("That box is too small. Drag a larger one.")
            return
        self.set_image(self.image[y0:y1, x0:x1].copy(), self.path, self.full)

    def set_image(self, image, path, full=None):
        self.image, self.path = image, path
        self.full = image if full is None else full
        self.crop_btn.setChecked(False)
        self.past, self.future = [], []
        self.cutout = self.seg = self.vec = self.shown = self.traced = self.seg_key = None
        self.generation += 1
        self.after.scene().clear()
        self.show_original(image)
        self.setWindowTitle(f"{self.path.name} – Vectorizer")
        h, w = image.shape[:2]
        part = " (cropped)" if self.image is not self.full else ""
        self.bar.path.setText(f"~/vectorizer/{self.path.name}")
        self.before_box.set_title(f"{self.path.name} — {w}×{h}")
        self.after_box.set_title(f"{self.path.stem}.svg")
        self.size_pill.setText(f"{w}×{h} px")
        self.info.setText(f"{self.path.name}{part}\n{w} × {h} pixels"
                          + ("\nHas transparent areas" if (image[..., 3] < 255).any() else ""))
        self.size_changed()
        self.update_buttons()
        self.process()

    def show_original(self, rgba):
        h, w = rgba.shape[:2]
        # Same scene size as the vector, so both views can share one zoom level.
        scale = 1600 / max(w, h)  # until the result says otherwise, see fit_scenes
        pix = QPixmap.fromImage(QImage(rgba.tobytes(), w, h, 4 * w, QImage.Format.Format_RGBA8888))
        self.after.original = pix
        scene = self.before.scene()
        scene.clear()
        item = scene.addPixmap(pix)
        item.setScale(scale)
        item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        for v in (self.before, self.after):
            v.setSceneRect(0, 0, w * scale, h * scale)
            v.fit()

    def fit_scenes(self, width, height):
        """Give both views the size the result was traced at, without changing what they show."""
        old = self.after.sceneRect()
        if not self.before.scene().items() or (old.width(), old.height()) == (width, height):
            return
        item, f = self.before.scene().items()[0], old.width() / width
        for v in (self.before, self.after):
            middle = v.mapToScene(v.viewport().rect().center())
            v.setSceneRect(0, 0, width, height)
            if v.fitted:
                v.fit()
            else:
                v.scale(f, f)
                v.centerOn(middle / f)
        item.setScale(width / item.pixmap().width())

    # ---------------------------------------------------------- processing

    def background(self, kind):
        """How to remove the background: None, ("ai",) or ("plain", color, also inside shapes)."""
        if not self.no_bg.isChecked():
            return None
        method = METHODS[self.bg_method.currentText()]
        color = None
        if method == "plain" or method == "auto" and kind != "Photo":
            color = engine.plain_color(self.image, 0 if method == "plain" else 0.8)
        return ("plain", color, self.bg_inside.isChecked()) if color else ("ai",)

    def process(self):
        if self.image is None:
            return
        if self.busy:
            self.again = True
            return
        kind, s = self.kind.currentText(), {k: v.value() for k, v in self.sliders.items()}
        key = (kind, s["colors"], s["denoise"], self.background(kind))
        image, cutout = self.image, self.cutout
        seg = self.seg if key == self.seg_key else None
        edits = dict(recolor=dict(self.recolor), merge=dict(self.merge), hidden=set(self.hidden),
                     edits=list(self.edits))
        palette = list(self.palette)
        options = {k: c.isChecked() for k, c in self.checks.items()}
        options.update(centerline=self.lines.currentIndex() == 1, radius=self.radius.value(),
                       corners=CORNERS[self.corners.currentText()])
        cut = self.mode.currentText() == "Cut"
        tool = self.tool.value() if cut and self.machine.currentText() == "CNC" else 0
        width_mm, generation = self.width_mm.value(), self.generation
        look, traced = self.look(), self.traced
        settings = repr((generation, key, s["smooth"], s["speck"], options, edits, palette))

        def work():
            nonlocal seg, cutout, edits
            fresh = seg is None
            if fresh:
                args, way = (kind, s["colors"], s["denoise"]), key[3]
                if way == ("ai",) and cutout is None:
                    cutout = engine.remove_background(image)
                seg = (engine.segment(image, *args) if not way else engine.segment_cutout(image, cutout, *args)
                       if way[0] == "ai" else engine.segment_plain(image, *way[1:], *args))
                edits = dict(hidden={seg.paper} - {-1})
            if not fresh and traced and traced[0] == settings:
                _, vec, regions = traced  # only the output settings changed
            else:
                vec, regions = engine.trace(seg if fresh else replace(seg, palette=palette), s["smooth"], s["speck"],
                                            **options, **edits), None
            if regions is None and (cut or look.needs_regions()):
                regions = engine.visible_regions(vec)
            bad = engine.too_small_for_tool(regions, tool * vec.width / width_mm) if tool else []
            shown = vec if cut else style.apply(vec, regions, look, width_mm)
            return generation, key, fresh, seg, cutout, (settings, vec, regions), shown, bad, cut

        self.busy, self.started = True, time.perf_counter()
        slow = key[3] == ("ai",) and cutout is None
        self.say("Removing background (first use downloads the model)…" if slow else "Tracing…")
        if key != self.seg_key:
            self.after.show_banner("Removing the background…\nThis takes a few seconds." if slow else "Tracing…")
        self.update_buttons()
        self.job = self.start(work, self.finished)

    def start(self, work, done):
        job = Job(work)
        job.setAutoDelete(False)
        job.signals.done.connect(done)
        self.pool.start(job)
        return job  # the caller keeps it alive

    def finished(self, result, error):
        self.busy = False
        self.after.show_banner("")
        self.time_pill.setText(f"{time.perf_counter() - self.started:.1f} s")
        stale = self.again
        self.again = False
        if error:
            self.vec = self.shown = self.traced = None
            self.after.scene().clear()
            self.say("Failed: " + error)
            if self.no_bg.isChecked() and self.cutout is None and not stale:
                self.no_bg.setChecked(False)  # e.g. offline during the model download
                QMessageBox.warning(self, "Background removal failed", error)
        elif result[0] == self.generation:
            _, key, fresh, seg, self.cutout, self.traced, self.shown, bad, cut = result
            _, self.vec, self.regions = self.traced
            if fresh:
                self.seg, self.seg_key = seg, key
                self.past, self.future = [], []
                self.forget_edits()
            self.drawn = bad, cut
            self.draw(bad, cut)
            shapes, points = self.vec.counts()
            extra = []
            words = {"circle": "circles", "ellipse": "ellipses", "rect": "rectangles", "mirrored": "mirrored outlines"}
            exact = [f"{n} {words[k][:-1] if n == 1 else words[k]}" for k, n in self.vec.found.items() if k in words]
            if exact:
                extra.append("Exact: " + ", ".join(exact))
            if self.checks["symmetry"].isChecked() and "mirrored" not in self.vec.found and not self.lines.currentIndex():
                extra.append("No mirror symmetry found")
            if bad:
                extra.append(f"⚠ {len(bad)} spots (magenta) are too small for a {self.tool.value():g} mm tool")
            self.extra.setText("\n".join(extra))
            self.extra.setVisible(bool(extra))
            for name, n in (("Colors", len(self.vec.layers)), ("Shapes", shapes), ("Points", points)):
                self.result[name].setText(f"{n:,}")
            self.say("Background removed. Click an empty area to bring it back." if self.seg.behind is not None
                     else "Done. Click any shape in the result to edit it.")
        self.update_buttons()
        if stale:
            self.process()

    def backing(self):
        """A checkerboard that light or dark shapes stand out from. None if the theme's own will do."""
        labels = self.vec.labels
        if (labels >= 0).all():
            return None
        n = np.bincount(labels[labels >= 0], minlength=len(self.palette))
        light = [np.dot(self.color(i), (0.299, 0.587, 0.114)) for i in range(len(self.palette))]
        mean = np.dot(n, light) / max(n.sum(), 1)
        return ("#5B6167", "#4A5055") if mean > 170 else ("#FDF4E5", "#E9DFCB") if mean < 100 else None

    def draw(self, bad, cut):
        scene = self.after.scene()
        scene.clear()
        v = self.shown
        self.fit_scenes(v.width, v.height)
        self.after.backing = self.backing()
        if self.ghost.isChecked() and self.seg.behind is not None and not self.after.original.isNull():
            ghost = scene.addPixmap(self.after.original)  # faded, to show what was removed; never exported
            ghost.setScale(v.width / self.after.original.width())
            ghost.setOpacity(0.25)
        thin = QPen(QColor(0, 0, 0), 1)
        thin.setCosmetic(True)
        none = QPen(Qt.PenStyle.NoPen)
        for l in v.layers:
            if l.stroke or not cut:
                for p in l.paths:
                    scene.addPath(export.qt_path(p), export.stroke_pen(l) if l.stroke else none,
                                  QBrush() if l.stroke else QColor(*l.color))
        for l, g in self.regions if cut else []:
            fill = QColor(*l.color)
            fill.setAlpha(150)
            for p in g.geoms:
                scene.addPath(self.poly_path(p), thin, fill)
        for p in bad:
            scene.addPath(self.poly_path(p), none, QColor(255, 0, 255))

    @staticmethod
    def poly_path(p):
        return export.qt_path([c for r in (p.exterior, *p.interiors)
                               for c in [("M", r.coords[0]), *(("L", q) for q in r.coords[1:]), ("Z",)]])

    # -------------------------------------------------------------- colors

    def forget_edits(self):
        self.palette, self.edits = list(self.seg.palette), []
        self.recolor, self.merge, self.engrave = {}, {}, set()
        self.hidden = {self.seg.paper} - {-1}
        self.fill_table()

    def state(self):
        return (list(self.palette), list(self.edits), dict(self.recolor), dict(self.merge), set(self.hidden),
                set(self.engrave))

    def remember(self, state=None):
        """Call before every change (or pass the state from before it)."""
        self.past.append(state or self.state())
        self.future.clear()

    def step(self, source, target):
        if source and not self.busy and self.seg is not None:
            target.append(self.state())
            # copies, because a state can be visited again
            self.palette, self.edits, self.recolor, self.merge, self.hidden, self.engrave = (
                type(v)(v) for v in source.pop())
            self.fill_table()
            self.changed()

    def undo(self):
        self.step(self.past, self.future)

    def redo(self):
        self.step(self.future, self.past)

    def color(self, label):
        return self.recolor.get(label, self.palette[label])

    def label_for(self, rgb):
        """The label that has this color now, or a new one."""
        for i in range(len(self.palette)):
            if i not in self.merge and i not in self.hidden and self.color(i) == rgb:
                return i
        self.palette.append(rgb)
        self.fill_table()
        return len(self.palette) - 1

    def shape_clicked(self, pos):
        if self.vec is None or self.busy or self.timer.isActive():
            return
        x, y = int(pos.x()), int(pos.y())
        piece, removed = engine.piece_at(self.vec.labels, x, y), False
        if piece is None and self.vec.behind is not None:
            piece, removed = engine.piece_at(self.vec.behind, x, y), True
        if piece is None:
            return
        before = self.state()
        outline = QPainterPath()
        for c in cv2.findContours(piece.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            c = c.reshape(-1, 2) + 0.5
            outline.moveTo(*c[0].tolist())
            for p in c[1:].tolist():
                outline.lineTo(*p)
            outline.closeSubpath()
        pen = QPen(QColor(255, 0, 255), 3)
        pen.setCosmetic(True)
        mark = self.after.scene().addPath(outline, pen)
        if removed:
            what = self.ask_restore()
            if what:
                what = what, self.label_for(self.seg.behind.palette[self.vec.behind[y, x]])
        else:
            what = self.ask_piece(int(self.vec.labels[y, x]))
        self.after.scene().removeItem(mark)
        if what is not None:
            self.remember(before)
            self.edits.append((x, y, what))
            self.process()

    def ask_restore(self):
        menu = QMenu(self)
        menu.addAction("Bring back this area").setData("restore")
        menu.addAction("Bring back everything in this color").setData("restore all")
        chosen = menu.exec(QCursor.pos())
        return chosen.data() if chosen else None

    def ask_piece(self, label):
        """Menu for one shape. Returns what to do with it, in the form engine.trace wants, or None."""
        menu = QMenu(self)
        other = menu.addAction("New color…")
        use = menu.addMenu("Use a color from the list")
        for i in range(len(self.palette)):
            if i != label and i not in self.merge and i not in self.hidden:
                use.addAction(theme.swatch(QColor(*self.color(i))), export.hexa(self.color(i))).setData(i)
        menu.addAction("Merge into neighbor").setData("merge")
        menu.addAction("Delete shape").setData("delete")
        chosen = menu.exec(QCursor.pos())
        if chosen is None:
            return None
        if chosen is not other:
            return chosen.data()
        c = QColorDialog.getColor(QColor(*self.color(label)), self)
        return self.label_for((c.red(), c.green(), c.blue())) if c.isValid() else None

    def compare_counts(self):
        image = self.cutout if self.no_bg.isChecked() and self.cutout is not None else self.image
        kind, denoise, generation = self.kind.currentText(), self.sliders["denoise"].value(), self.generation

        def work():
            out, seen = [], set()
            for n in COUNTS:
                seg = engine.segment(image, kind, n, denoise, quick=True)
                if len(seg.palette) in seen:  # similar colors were joined, so this looks the same
                    continue
                seen.add(len(seg.palette))
                colors = np.array([(*c, 255) for c in seg.palette] + [(255, 255, 255, 255)], np.uint8)
                out.append((n, len(seg.palette), colors[seg.labels]))  # label -1 picks the last one, white
            return out

        def done(result, error):
            self.compare_btn.setEnabled(True)
            if error:
                self.say("Failed: " + error)
            elif generation == self.generation:
                self.show_counts(result)

        self.compare_btn.setEnabled(False)
        self.compare_job = self.start(work, done)

    def show_counts(self, result):
        self.counts = dialog = QDialog(self)
        dialog.setWindowTitle("Pick a number of colors")
        grid = QGridLayout(dialog)
        for k, (n, real, pixels) in enumerate(result):
            h, w = pixels.shape[:2]
            b = QToolButton(text=f"{real} colors", toolButtonStyle=Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            picture = QPixmap.fromImage(QImage(pixels.tobytes(), w, h, 4 * w, QImage.Format.Format_RGBA8888))
            b.setIcon(QIcon(picture.scaled(230, 230, Qt.AspectRatioMode.KeepAspectRatio,
                                           Qt.TransformationMode.SmoothTransformation)))
            b.setIconSize(QSize(230, 230))
            b.clicked.connect(lambda _=False, n=n: (self.sliders["colors"].setValue(n), dialog.accept()))
            grid.addWidget(b, k // 4, k % 4)
        dialog.open()

    def fill_table(self):
        self.table.blockSignals(True)
        rows = [i for i in range(len(self.palette)) if i not in self.merge]
        self.table.setRowCount(len(rows))
        for r, i in enumerate(rows):
            rgb = self.color(i)
            a, b = QTableWidgetItem(theme.swatch(QColor(*rgb)), export.hexa(rgb)), QTableWidgetItem("engrave")
            for item, on in ((a, i not in self.hidden), (b, i in self.engrave)):
                item.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
                item.setData(Qt.ItemDataRole.UserRole, i)
            b.setToolTip("Ticked: engrave this color. Unticked: cut around it.")
            self.table.setItem(r, 0, a)
            self.table.setItem(r, 1, b)
        self.table.blockSignals(False)
        self.update_buttons()

    def table_changed(self, item):
        i, on = item.data(Qt.ItemDataRole.UserRole), item.checkState() == Qt.CheckState.Checked
        self.remember()
        if item.column() == 0:
            (self.hidden.discard if on else self.hidden.add)(i)
            self.changed()
        else:
            (self.engrave.add if on else self.engrave.discard)(i)
        self.update_buttons()

    def selected(self):
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [self.table.item(r, 0).data(Qt.ItemDataRole.UserRole) for r in rows]

    def pick_color(self, *_):
        chosen = self.selected()
        if not chosen:
            return
        c = QColorDialog.getColor(QColor(*self.color(chosen[0])), self)
        if c.isValid():
            self.remember()
            self.recolor.update({i: (c.red(), c.green(), c.blue()) for i in chosen})
            self.fill_table()
            self.changed()

    def merge_colors(self):
        first, *rest = self.selected()
        self.remember()
        self.merge.update({i: first for i in rest})
        self.fill_table()
        self.changed()

    def reset_colors(self):
        self.remember()
        self.forget_edits()
        self.changed()

    def update_buttons(self):
        n = len(self.selected())
        self.color_btn.setEnabled(n > 0)
        self.merge_btn.setEnabled(n > 1)
        self.reset_btn.setEnabled(self.seg is not None)
        self.undo_btn.setEnabled(bool(self.past) and not self.busy)
        self.redo_btn.setEnabled(bool(self.future) and not self.busy)
        self.crop_btn.setEnabled(self.image is not None)
        self.full_btn.setEnabled(self.image is not self.full)
        self.compare_btn.setEnabled(self.image is not None and self.kind.currentText() != "Line art")
        self.export_btn.setEnabled(self.vec is not None and not self.busy)
        for copy, master in self.twins:
            copy.setEnabled(master.isEnabled())
        self.refresh_tools()

    # -------------------------------------------------------------- export

    def ask_export(self):
        cut = self.mode.currentText() == "Cut"
        filters = (["SVG (*.svg)", "DXF (*.dxf)"] if cut else
                   ["SVG (*.svg)", "PDF (*.pdf)", "EPS (*.eps)", "PNG (*.png)", "Ink layers, one SVG per color (*.svg)"])
        if cut and self.machine.currentText() == "CNC":
            filters.reverse()
        name, chosen = QFileDialog.getSaveFileName(self, "Export", str(self.path.with_suffix("")),
                                                   ";;".join(filters))
        if name:
            self.export(name, chosen)

    def export(self, name, chosen):
        if self.timer.isActive() or self.busy or self.vec is None:
            QMessageBox.information(self, "One moment", "Still tracing your last change. Try again when it is done.")
            return
        ext = chosen.split("*")[1].rstrip(")")
        path = Path(name if name.lower().endswith(ext) else name + ext)
        width = self.width_mm.value()
        try:
            if self.mode.currentText() == "Cut":
                layers = export.cut_layers(self.vec, self.regions, self.machine.currentText(), self.engrave)
                if ext == ".dxf":
                    export.cut_dxf(self.vec, layers, path, width, CURVES[self.curves.currentText()])
                else:
                    export.cut_svg(self.vec, layers, path, width)
                saved = path.name
            elif chosen.startswith("Ink"):
                saved = f"{len(export.ink_films(self.vec, path, width))} ink files"
            else:
                if ext == ".svg":
                    export.print_svg(self.shown, path, width, self.grouping.currentData())
                elif ext == ".png":
                    if path.exists() and self.path.exists() and path.samefile(self.path):
                        raise OSError("That would replace your original image. Choose another name.")
                    pixels = self.image.shape[1] * self.png_size.currentData()
                    export.print_png(self.shown, path, pixels, width)
                else:
                    (export.print_pdf if ext == ".pdf" else export.print_eps)(self.shown, path, width)
                saved = path.name
        except Exception as e:
            traceback.print_exc()
            QMessageBox.warning(self, "Export failed", str(e))
            return
        self.say(f"Saved {saved} in {path.parent}")

    def closeEvent(self, e):
        self.timer.stop()
        self.again = False
        self.hide()
        self.pool.waitForDone()
        super().closeEvent(e)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = Window()
    win.show()
    if sys.argv[1:2] == ["--selftest"]:
        import selftest
        sys.exit(selftest.run(app, win, SAMPLES, sys.argv[2]))
    if len(sys.argv) > 1:
        win.open(sys.argv[1])
    sys.exit(app.exec())
